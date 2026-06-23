"""Parse metric settings from pretrain TOML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def parse_metric_config(pretrain_cfg: dict[str, Any]) -> dict[str, Any]:
    mc = dict(pretrain_cfg.get("metric") or {})
    steps = mc.get("rollout_steps", mc.get("rollout_step", 80))
    if isinstance(steps, int):
        steps = [steps]
    elif isinstance(steps, float):
        steps = [int(steps)]
    rollout_steps = [int(s) for s in steps]

    criterion = str(mc.get("checkpoint_criterion", "pos_rmse")).strip().lower()
    if criterion not in ("pos_rmse", "drift_ratio"):
        raise ValueError(
            f"metric.checkpoint_criterion must be 'pos_rmse' or 'drift_ratio', got {criterion!r}"
        )

    return {
        "enabled": bool(mc.get("enabled", True)),
        "rollout_steps": rollout_steps or [80],
        "drift_early_frame": int(mc.get("drift_early_frame", 10)),
        "full_mesh": bool(mc.get("full_mesh", True)),
        "val_only": bool(mc.get("val_only", True)),
        "eval_config": mc.get("eval_config"),
        "save_rollout_checkpoint": bool(mc.get("save_rollout_checkpoint", True)),
        "checkpoint_criterion": criterion,
        "checkpoint_prefer_rollout": bool(mc.get("checkpoint_prefer_rollout", False)),
    }


def resolve_metric_eval_config_path(
    train_config: dict[str, Any],
    *,
    repo_root: Path,
) -> Path:
    """Eval TOML with [[variants]] for per-obj metrics during training."""
    pretrain = train_config.get("pretrain") or {}
    mc = pretrain.get("metric") or {}
    env_path = os.environ.get("METRIC_EVAL_CONFIG", "").strip()
    if env_path:
        return Path(env_path)
    if mc.get("eval_config"):
        p = Path(mc["eval_config"])
        return p if p.is_absolute() else repo_root / p
    return repo_root / "scripts/pretrain/configs/pseudo_pretrain_eval.toml"


def primary_rollout_k(metric_cfg: dict[str, Any]) -> int:
    """Primary K for rollout checkpoint naming/selection (first entry in rollout_steps)."""
    steps = metric_cfg.get("rollout_steps") or [80]
    if isinstance(steps, int):
        return int(steps)
    if not steps:
        return 80
    return int(steps[0])
