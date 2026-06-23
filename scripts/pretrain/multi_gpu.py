"""GPU selection: TOML ``gpu_ids`` are physical GPU indices.

Training uses ``scripts.pretrain.training_runtime`` (DDP). This module re-exports
GPU helpers for eval/export and legacy call sites.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from scripts.pretrain.training_runtime import (
    apply_gpu_config,
    parse_physical_gpu_ids,
    resolve_eval_devices,
    unwrap_module,
)


def resolve_training_devices(
    hyperparameter: dict,
    *,
    override: str | int | list[int] | None = None,
) -> tuple[str, list[int] | None, bool, list[int]]:
    """
    Legacy single-process device resolver (eval/export).

    For training, prefer ``training_runtime.launch_training``.
    """
    device_str, physical = resolve_eval_devices(hyperparameter, override=override)
    n_visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_dp = n_visible > 1
    logical = list(range(n_visible)) if use_dp else None
    return device_str, logical, use_dp, physical


def wrap_data_parallel(net: nn.Module, device_ids: list[int]) -> nn.Module:
    """Deprecated: use ``training_runtime.wrap_model_for_training`` with DDP."""
    primary = f"cuda:{device_ids[0]}"
    net = net.to(primary)
    return nn.DataParallel(net, device_ids=device_ids)


__all__ = [
    "apply_gpu_config",
    "parse_physical_gpu_ids",
    "resolve_eval_devices",
    "resolve_training_devices",
    "unwrap_module",
    "wrap_data_parallel",
]
