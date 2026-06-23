"""Load pseudo-pretrain checkpoints into Transolver for stage0 finetune."""

from __future__ import annotations

from pathlib import Path

import torch

from scripts.pretrain.checkpoint import load_pretrain_into_transolver


def version_checkpoint_dir(assets_root: Path | str, version: str) -> Path:
    return Path(assets_root) / "checkpoints" / version


def best_checkpoint_path(assets_root: Path | str, model_name: str, version: str) -> Path:
    """Best val_loss checkpoint (train_loop saves ``*_pretrain_best_*``)."""
    return version_checkpoint_dir(assets_root, version) / f"{model_name}_pretrain_best_{version}.pt"


def legacy_finetune_best_path(assets_root: Path | str, model_name: str, version: str) -> Path:
    return version_checkpoint_dir(assets_root, version) / f"{model_name}_finetune_best_{version}.pt"


def periodic_checkpoint_path(
    assets_root: Path | str,
    model_name: str,
    version: str,
    epoch: int,
) -> Path:
    return (
        version_checkpoint_dir(assets_root, version)
        / f"{model_name}_finetune_epoch_{int(epoch):04d}_{version}.pt"
    )


def resolve_init_checkpoint(config: dict, repo_root: Path) -> Path | None:
    fin = config.get("finetune", {})
    raw = fin.get("init_checkpoint") or fin.get("pretrain_checkpoint") or config.get("init_checkpoint")
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = repo_root / path
    if not path.is_file():
        raise FileNotFoundError(f"init checkpoint not found: {path}")
    return path


def resolve_finetune_checkpoint(
    config: dict,
    checkpoint_path: Path | str | None = None,
) -> Path:
    """Resolve finetune checkpoint for eval (explicit path or best under version dir)."""
    if checkpoint_path is not None:
        path = Path(checkpoint_path).expanduser()
        if path.is_file():
            return path
        pre = config.get("pretrain") or config.get("finetune") or {}
        assets_root = Path(pre["assets_root"])
        version = pre["version"]
        alt = version_checkpoint_dir(assets_root, version) / path.name
        if alt.is_file():
            return alt
        raise FileNotFoundError(f"checkpoint not found: {path}")

    pre = config.get("pretrain") or config.get("finetune") or {}
    assets_root = Path(pre["assets_root"])
    model_name = pre["model_name"]
    version = pre["version"]
    tried = [
        best_checkpoint_path(assets_root, model_name, version),
        legacy_finetune_best_path(assets_root, model_name, version),
    ]
    for candidate in tried:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"checkpoint not found for {version}: tried " + ", ".join(str(p) for p in tried)
    )


def load_init_weights(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = False,
) -> tuple[list[str], list[str]]:
    return load_pretrain_into_transolver(
        model,
        str(checkpoint_path),
        map_location=map_location,
        strict=strict,
    )
