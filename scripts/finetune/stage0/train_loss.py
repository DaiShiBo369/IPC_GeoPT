"""Stage0 batch loss: multi-step AR + body-type reporting + volume strain masking."""

from __future__ import annotations

import torch

from scripts.finetune.stage0.target_config import merge_stage0_ar_cfg
from scripts.pretrain.loss_config import is_loss_enabled, loss_weight
from scripts.pretrain.train import _run_ar_batch


def _resolve_batch_body_kind(batch: dict) -> str:
    kind = batch.get("target_body_kind", "unknown")
    if isinstance(kind, (list, tuple)):
        kinds = {str(k) for k in kind}
        if len(kinds) == 1:
            return next(iter(kinds))
        return "mixed"
    if isinstance(kind, torch.Tensor):
        kinds = {str(k) for k in kind.reshape(-1).tolist()}
        if len(kinds) == 1:
            return next(iter(kinds))
        return "mixed"
    return str(kind)


def _resolve_batch_body_slot(batch: dict) -> int:
    slot = batch.get("target_body_slot", -1)
    if isinstance(slot, torch.Tensor):
        if slot.numel() == 1:
            return int(slot.reshape(-1)[0].item())
        return -1
    if isinstance(slot, (list, tuple)):
        slots = {int(s) for s in slot}
        if len(slots) == 1:
            return next(iter(slots))
        return -1
    return int(slot)


def _apply_strain_mask(batch: dict, loss_cfg: dict, data_cfg: dict | None) -> dict:
    """Zero strain targets for volume when masked; scale weight via volume_strain_weight."""
    data_cfg = data_cfg or {}
    kind = batch.get("target_body_kind")
    if kind is None:
        return batch

    strain_flags = batch.get("strain_enabled", True)
    if not isinstance(kind, (list, tuple)):
        masked = not (strain_flags if isinstance(strain_flags, bool) else True)
        if kind == "volume" and masked:
            batch = dict(batch)
            batch["target_strain_seq"] = [
                s.new_zeros(s.shape) for s in batch["target_strain_seq"]
            ]
        return batch

    kinds = [str(k) for k in kind]
    if isinstance(strain_flags, list):
        flags = [bool(f) for f in strain_flags]
    else:
        flags = [bool(strain_flags)] * len(kinds)
    mask_b = [k == "volume" and not f for k, f in zip(kinds, flags)]
    if not any(mask_b):
        return batch

    batch = dict(batch)
    new_seq = []
    for step in batch["target_strain_seq"]:
        masked = step.clone()
        for b, zero in enumerate(mask_b):
            if zero:
                masked[b] = 0
        new_seq.append(masked)
    batch["target_strain_seq"] = new_seq
    return batch


def effective_rollout_steps(hp: dict, data_cfg: dict, loss_cfg: dict | None = None) -> int:
    """Dataset AR sequence length from ``rollout_train_steps``."""
    del data_cfg, loss_cfg
    return max(1, int(hp.get("rollout_train_steps", 8)))


def compute_stage0_batch_loss(
    net: torch.nn.Module,
    batch: dict,
    normalizers: dict,
    criterion,
    loss_cfg: dict,
    hp: dict,
    ar_cfg: dict,
    *,
    rollout_steps: int,
    epoch: int,
    data_cfg: dict | None = None,
    backward: bool = True,
    loss_scale: float = 1.0,
    precision=None,
) -> tuple[torch.Tensor | float, dict]:
    batch = _apply_strain_mask(batch, loss_cfg, data_cfg)
    data_cfg = data_cfg or {}
    ar_cfg = merge_stage0_ar_cfg(ar_cfg, data_cfg, hp, epoch=epoch)

    total_loss, metrics = _run_ar_batch(
        net,
        batch,
        normalizers,
        criterion,
        loss_cfg,
        hp,
        ar_cfg,
        rollout_steps=rollout_steps,
        epoch=epoch,
        backward=backward,
        loss_scale=loss_scale,
        precision=precision,
    )

    body_kind = _resolve_batch_body_kind(batch)
    metrics["target_body_kind"] = body_kind
    metrics["target_body_slot"] = _resolve_batch_body_slot(batch)
    if body_kind in ("cloth", "volume"):
        for key in (
            "loss_acc",
            "loss_strain",
            "loss_pos",
            "loss_pos_rel",
            "loss_pos_abs",
            "loss_edge",
            "loss_pen",
            "loss_ccd",
            "loss_ar",
        ):
            metrics[f"loss_{body_kind}_{key.split('_', 1)[-1]}"] = metrics.get(key, 0.0)

    if body_kind == "volume" and data_cfg:
        vol_w = float(data_cfg.get("volume_strain_weight", 0.0))
        if vol_w > 0.0 and vol_w < 1.0 and is_loss_enabled(loss_cfg, "strain"):
            metrics["loss_strain"] = metrics["loss_strain"] * vol_w

    if backward:
        device = next(net.parameters()).device
        return torch.tensor(total_loss, device=device), metrics
    return total_loss, metrics
