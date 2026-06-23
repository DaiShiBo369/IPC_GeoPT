"""Normalize nested stage0 TOML sections into flat runtime dicts."""

from __future__ import annotations

from typing import Any

DATA_SUBSECTIONS = ("paths", "split", "scene", "target", "sampling")
TRAIN_SUBSECTIONS = ("optimizer", "batch", "schedule", "ar")
DATALOADER_KEY_MAP = {
    "workers": "dataloader_workers",
    "prefetch_factor": "dataloader_prefetch_factor",
    "pin_memory": "pin_memory",
}


def _merge_subsections(parent: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in names:
        sub = parent.get(name)
        if isinstance(sub, dict):
            out.update(sub)
    return out


def normalize_data_cfg(data: dict[str, Any] | None) -> dict[str, Any]:
    """
    Flatten ``[section.data]`` and nested ``data.{paths,split,scene,target,sampling}``.

    Nested keys override legacy flat keys in ``[section.data]``.
    """
    if not data:
        return {}
    flat = {k: v for k, v in data.items() if not isinstance(v, dict)}
    flat.update(_merge_subsections(data, DATA_SUBSECTIONS))
    return flat


def normalize_hyperparameter(block: dict[str, Any]) -> dict[str, Any]:
    """
    Flatten ``hyperparameter``, ``train.*``, and ``infra.*`` into one runtime dict.

    Order (later wins): legacy ``hyperparameter`` → ``train.*`` → ``infra.*``.
    """
    hp = dict(block.get("hyperparameter") or {})

    train = block.get("train")
    if isinstance(train, dict):
        hp.update(_merge_subsections(train, TRAIN_SUBSECTIONS))

    infra = block.get("infra")
    if isinstance(infra, dict):
        for key, value in infra.items():
            if key == "dataloader" and isinstance(value, dict):
                for src, dst in DATALOADER_KEY_MAP.items():
                    if src in value:
                        hp[dst] = value[src]
            elif not isinstance(value, dict):
                hp[key] = value

    return hp


def normalize_section_block(block: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``block`` with canonical flat ``data`` and ``hyperparameter``."""
    out = {
        k: v
        for k, v in block.items()
        if k not in ("data", "hyperparameter", "train", "infra")
    }
    out["data"] = normalize_data_cfg(dict(block.get("data") or {}))
    out["hyperparameter"] = normalize_hyperparameter(block)
    return out


__all__ = [
    "normalize_data_cfg",
    "normalize_hyperparameter",
    "normalize_section_block",
]
