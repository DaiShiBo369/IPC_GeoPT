"""DCCL soft blending and Pushforward+NOG helpers for AR pretraining."""

from __future__ import annotations

import torch

# deformable: pos(3) + vel(3) + material/pad(7)
_DYNAMICS_DIM = 6


def parse_ar_strategy_config(pretrain_cfg: dict) -> dict:
    """Merge ``[pretrain.ar_strategy]`` with sensible defaults."""
    hp = pretrain_cfg.get("hyperparameter") or {}
    ar = dict(pretrain_cfg.get("ar_strategy") or {})
    ar_warmup = int(hp.get("ar_warmup_epochs", 20))

    return {
        "dccl_enabled": bool(ar.get("dccl_enabled", True)),
        "dccl_alpha_start": float(ar.get("dccl_alpha_start", 1.0)),
        "dccl_alpha_end": float(ar.get("dccl_alpha_end", 0.0)),
        "dccl_anneal_start_epoch": int(ar.get("dccl_anneal_start_epoch", ar_warmup)),
        "dccl_anneal_epochs": int(ar.get("dccl_anneal_epochs", 100)),
        "pushforward_enabled": bool(ar.get("pushforward_enabled", True)),
        "pushforward_steps": ar.get("pushforward_steps", "auto"),
        "ar_decay_gamma": float(ar.get("ar_decay_gamma", 1.0)),
        "ar_strain_k0_only": bool(ar.get("ar_strain_k0_only", False)),
    }


def dccl_alpha(epoch: int, ar_cfg: dict) -> float:
    """
    Linear DCCL mix weight for GT in ``alpha * gt + (1-alpha) * pred``.

    Before anneal start: ``dccl_alpha_start``. After anneal window: ``dccl_alpha_end``.
    """
    if not ar_cfg.get("dccl_enabled", True):
        return 0.0

    start = float(ar_cfg["dccl_alpha_start"])
    end = float(ar_cfg["dccl_alpha_end"])
    t0 = int(ar_cfg["dccl_anneal_start_epoch"])
    duration = max(1, int(ar_cfg["dccl_anneal_epochs"]))

    if epoch < t0:
        return start
    if epoch >= t0 + duration:
        return end

    progress = (epoch - t0) / duration
    return start + (end - start) * progress


def dccl_blend_state(
    gt_state: torch.Tensor,
    pred_state: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """
    Convex blend of GT and predicted deformable states (DCCL).

    Blends position/velocity only; material scalars and padding stay at GT.
    ``alpha=1`` → pure GT; ``alpha=0`` → pure prediction.
    """
    if alpha >= 1.0 - 1e-8:
        return gt_state
    if alpha <= 1e-8:
        return pred_state

    out = pred_state.clone()
    a = pred_state.new_tensor(alpha)
    out[..., :_DYNAMICS_DIM] = (
        a * gt_state[..., :_DYNAMICS_DIM] + (1.0 - a) * pred_state[..., :_DYNAMICS_DIM]
    )
    if gt_state.shape[-1] > _DYNAMICS_DIM:
        out[..., _DYNAMICS_DIM:] = gt_state[..., _DYNAMICS_DIM:]
    return out


def resolve_pushforward_steps(rollout_steps: int, ar_cfg: dict) -> int:
    """
    Number of initial AR steps that are forward-only (Pushforward, no loss/backward).

    Clamped to ``[0, rollout_steps - 1]`` so at least one supervised step remains.
    """
    if rollout_steps <= 1 or not ar_cfg.get("pushforward_enabled", True):
        return 0

    raw = ar_cfg.get("pushforward_steps", "auto")
    if raw == "auto" or raw is None:
        push = max(0, rollout_steps // 2)
    else:
        push = int(raw)

    return min(max(0, push), rollout_steps - 1)


def ar_rollout_step_weights(n_supervised: int, gamma: float) -> list[float]:
    """
    Normalized exponential weights for AR steps ``supervised_k = 1 .. n_supervised-1``.

    Weight for step j is proportional to ``gamma**j``; ``gamma=1`` recovers uniform averaging.
    """
    if n_supervised <= 1:
        return []
    gam = float(gamma)
    if gam <= 0.0:
        raise ValueError(f"ar_decay_gamma must be > 0, got {gam}")
    raw = [gam**j for j in range(1, n_supervised)]
    total = sum(raw)
    if total <= 0.0:
        n_ar = max(1, n_supervised - 1)
        return [1.0 / n_ar] * n_ar
    return [w / total for w in raw]


def ar_rollout_step_scale(
    supervised_k: int,
    n_supervised: int,
    *,
    rollout_w: float,
    gamma: float,
) -> float:
    """Loss multiplier for one supervised AR step (``supervised_k >= 1``)."""
    if supervised_k <= 0 or n_supervised <= 1 or rollout_w <= 0.0:
        return 0.0
    weights = ar_rollout_step_weights(n_supervised, gamma)
    idx = supervised_k - 1
    if idx < 0 or idx >= len(weights):
        return 0.0
    return rollout_w * weights[idx]


def format_ar_strategy_log(
    epoch: int,
    rollout_steps: int,
    ar_cfg: dict,
) -> str:
    alpha = dccl_alpha(epoch, ar_cfg)
    push = resolve_pushforward_steps(rollout_steps, ar_cfg)
    dccl_on = ar_cfg.get("dccl_enabled", True)
    pf_on = ar_cfg.get("pushforward_enabled", True) and rollout_steps > 1
    gamma = float(ar_cfg.get("ar_decay_gamma", 1.0))
    strain_k0 = bool(ar_cfg.get("ar_strain_k0_only", False))
    return (
        f"dccl={'on' if dccl_on else 'off'} alpha={alpha:.3f} "
        f"pushforward={'on' if pf_on else 'off'} push_steps={push} "
        f"ar_gamma={gamma:.3f} strain_k0={'on' if strain_k0 else 'off'}"
    )
