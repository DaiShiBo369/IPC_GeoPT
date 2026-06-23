"""Load pseudo-pretrain checkpoints into Transolver."""

from __future__ import annotations

from pathlib import Path

import torch


def version_checkpoint_dir(assets_root: Path | str, version: str) -> Path:
    """Per-version checkpoint root, e.g. assets/checkpoints/pretrain_v1-2/."""
    return Path(assets_root) / "checkpoints" / version


def best_checkpoint_path(assets_root: Path | str, model_name: str, version: str) -> Path:
    return version_checkpoint_dir(assets_root, version) / f"{model_name}_pretrain_best_{version}.pt"


def best_rollout_checkpoint_path(
    assets_root: Path | str,
    model_name: str,
    version: str,
    rollout_k: int,
) -> Path:
    """Best checkpoint by inline val rollout metric @K (pos_rmse or drift_ratio)."""
    return (
        version_checkpoint_dir(assets_root, version)
        / f"{model_name}_pretrain_best_rollout@K{int(rollout_k)}_{version}.pt"
    )


def periodic_checkpoint_path(
    assets_root: Path | str,
    model_name: str,
    version: str,
    epoch: int,
) -> Path:
    return (
        version_checkpoint_dir(assets_root, version)
        / f"{model_name}_pretrain_epoch_{int(epoch):04d}_{version}.pt"
    )


def legacy_best_checkpoint_path(assets_root: Path | str, model_name: str, version: str) -> Path:
    """Flat layout used before per-version subfolders."""
    return Path(assets_root) / "checkpoints" / f"{model_name}_pretrain_best_{version}.pt"


def checkpoint_resolution_candidates(
    assets_root: Path | str,
    model_name: str,
    version: str,
    *,
    rollout_k: int | None = None,
    prefer_rollout: bool = False,
) -> list[Path]:
    assets_root = Path(assets_root)
    val_best = best_checkpoint_path(assets_root, model_name, version)
    legacy = legacy_best_checkpoint_path(assets_root, model_name, version)
    rollout_best = (
        best_rollout_checkpoint_path(assets_root, model_name, version, rollout_k)
        if rollout_k is not None
        else None
    )
    if rollout_best is None:
        return [val_best, legacy]
    if prefer_rollout:
        return [rollout_best, val_best, legacy]
    return [val_best, rollout_best, legacy]


def resolve_checkpoint_path(
    assets_root: Path | str,
    model_name: str,
    version: str,
    checkpoint_path: Path | str | None = None,
    *,
    rollout_k: int | None = None,
    prefer_rollout: bool = False,
) -> Path:
    """Resolve explicit path or default best checkpoint (version subdir, then legacy flat)."""
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if path.is_file():
            return path
        # Flat path after migration: checkpoints/foo_best_pretrain_v1-2.pt
        name = path.name
        if name.endswith(f"_{version}.pt"):
            alt = version_checkpoint_dir(assets_root, version) / name
            if alt.is_file():
                return alt
        raise FileNotFoundError(f"checkpoint not found: {path}")

    tried: list[Path] = []
    for candidate in checkpoint_resolution_candidates(
        assets_root,
        model_name,
        version,
        rollout_k=rollout_k,
        prefer_rollout=prefer_rollout,
    ):
        tried.append(candidate)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"checkpoint not found for {version}: tried "
        + ", ".join(str(p) for p in tried)
    )


def resolve_pretrain_checkpoint(
    config: dict,
    checkpoint_path: Path | str | None = None,
) -> Path:
    """Resolve checkpoint for eval/vis from pretrain config (and optional CLI override)."""
    if checkpoint_path is not None:
        return resolve_checkpoint_path(
            config["pretrain"]["assets_root"],
            config["pretrain"]["model_name"],
            config["pretrain"]["version"],
            checkpoint_path=checkpoint_path,
        )

    frozen = (config.get("eval") or {}).get("run", {}).get("checkpoint")
    if frozen:
        path = Path(frozen)
        if path.is_file():
            return path

    pre = config["pretrain"]
    # Lazy import avoids cycle: checkpoint -> metric -> rollout -> checkpoint
    from scripts.metric.config import parse_metric_config, primary_rollout_k

    metric_cfg = parse_metric_config(pre)
    rollout_k = primary_rollout_k(metric_cfg)
    prefer_rollout = bool(metric_cfg.get("checkpoint_prefer_rollout", False))
    return resolve_checkpoint_path(
        pre["assets_root"],
        pre["model_name"],
        pre["version"],
        checkpoint_path=None,
        rollout_k=rollout_k,
        prefer_rollout=prefer_rollout,
    )


def load_pretrain_into_transolver(
    model: torch.nn.Module,
    checkpoint_path: str,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = False,
) -> tuple[list[str], list[str]]:
    """
    Load weights from a pseudo-pretrain checkpoint.

    Returns ``(missing_keys, unexpected_keys)`` from ``load_state_dict``.
    """
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    elif isinstance(payload, dict):
        state_dict = payload
    else:
        raise TypeError(f"unsupported checkpoint type: {type(payload)}")

    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    return model.load_state_dict(state_dict, strict=strict)
