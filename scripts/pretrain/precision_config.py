"""Parse training numeric precision from TOML hyperparameters."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

_MODE_ALIASES = {
    "full": "full",
    "fp32": "full",
    "float32": "full",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "f16": "fp16",
    "float16": "fp16",
}


def parse_precision_config(
    hyperparameter: dict,
    *,
    device: torch.device | None = None,
) -> dict:
    """
    Return ``{"mode", "autocast_dtype", "use_scaler"}`` for ``PrecisionPolicy``.

    Supported ``hyperparameter.precision`` values: ``full``, ``bf16``, ``fp16`` (alias ``f16``).
    """
    raw = str(hyperparameter.get("precision", "full")).strip().lower()
    mode = _MODE_ALIASES.get(raw)
    if mode is None:
        raise ValueError(
            f"unsupported precision={raw!r}; expected one of full, bf16, fp16 (f16)"
        )

    use_amp = mode != "full"
    if use_amp and device is not None and device.type != "cuda":
        print(
            f"Warning: precision={mode} requires CUDA; falling back to full (fp32).",
            flush=True,
        )
        mode = "full"
        use_amp = False

    autocast_dtype = None
    if mode == "bf16":
        autocast_dtype = torch.bfloat16
    elif mode == "fp16":
        autocast_dtype = torch.float16

    return {
        "mode": mode,
        "autocast_dtype": autocast_dtype,
        "use_scaler": mode == "fp16",
    }


@dataclass
class PrecisionPolicy:
    mode: str
    device: torch.device
    autocast_dtype: torch.dtype | None = None
    _scaler: torch.cuda.amp.GradScaler | None = None

    @classmethod
    def from_hyperparameter(
        cls,
        hyperparameter: dict,
        device: torch.device,
    ) -> PrecisionPolicy:
        cfg = parse_precision_config(hyperparameter, device=device)
        scaler = (
            torch.cuda.amp.GradScaler(enabled=cfg["use_scaler"])
            if cfg["use_scaler"]
            else None
        )
        return cls(
            mode=cfg["mode"],
            device=device,
            autocast_dtype=cfg["autocast_dtype"],
            _scaler=scaler,
        )

    @contextmanager
    def autocast(self):
        if self.autocast_dtype is None:
            yield
            return
        with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
            yield

    def backward(self, loss: torch.Tensor) -> None:
        if self._scaler is not None:
            self._scaler.scale(loss).backward()
        else:
            loss.backward()

    def optimizer_step(
        self,
        optimizer: torch.optim.Optimizer,
        net: torch.nn.Module,
        *,
        grad_clip: float = 0.0,
    ) -> None:
        if self._scaler is not None:
            if grad_clip > 0.0:
                self._scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip)
            self._scaler.step(optimizer)
            self._scaler.update()
            return
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip)
        optimizer.step()


def format_precision_log(policy: PrecisionPolicy) -> str:
    if policy.mode == "full":
        return "precision=full (fp32)"
    extra = " + GradScaler" if policy._scaler is not None else ""
    return f"precision={policy.mode} (autocast{extra})"
