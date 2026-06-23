"""Factory-consistent integration and canonical-space physics metrics."""

from __future__ import annotations

import torch

# deformable layout: pos(3) + vel(3) + log_k + log_c + mass + dt + pad(3)
DT_INDEX = 9


def state_dt(state: torch.Tensor) -> torch.Tensor:
    """Per-vertex dt from deformable state; shape (..., 1)."""
    return state[..., DT_INDEX : DT_INDEX + 1]


def integrate_state(state: torch.Tensor, pred_acc: torch.Tensor) -> torch.Tensor:
    """
    Semi-implicit Euler matching ``geometry_pretrain_factory`` dynamics:

    ``v_{t+1} = v_t + a_t * dt``, ``x_{t+1} = x_t + v_{t+1} * dt``.
    """
    dt = state_dt(state)
    pred_vel = state[..., 3:6] + pred_acc * dt
    pred_pos = state[..., :3] + pred_vel * dt
    tail = state[..., 6:] if state.shape[-1] > 6 else None
    out = torch.cat((pred_pos, pred_vel), dim=-1)
    if tail is not None and tail.numel() > 0:
        out = torch.cat((out, tail), dim=-1)
    return out


def rmse(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((pred - gt) ** 2))


def trajectory_metrics(
    pred_x: torch.Tensor,
    gt_x: torch.Tensor,
    pred_v: torch.Tensor,
    gt_v: torch.Tensor,
) -> dict[str, float]:
    """Canonical-space RMSE for positions and velocities. Tensors: (T, N, 3)."""
    return {
        "pos_rmse_mean": float(rmse(pred_x, gt_x).item()),
        "vel_rmse_mean": float(rmse(pred_v, gt_v).item()),
        "pos_l2_mean": float(torch.linalg.norm(pred_x - gt_x, dim=-1).mean().item()),
        "vel_l2_mean": float(torch.linalg.norm(pred_v - gt_v, dim=-1).mean().item()),
    }


RELATIVE_LOSS_EPS = 1e-6
POS_LOSS_MODES = ("relative", "hybrid", "absolute")


def absolute_step_mse(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Canonical-space MSE between predicted and GT one-step positions."""
    err = pred - gt
    return (err**2).mean()


def scaled_absolute_step_mse(
    pred: torch.Tensor,
    gt: torch.Tensor,
    state_value: torch.Tensor,
    next_value: torch.Tensor,
    abs_floor: float = 1.0,
) -> torch.Tensor:
    """
    Plan-B absolute: ``mean( (err / max(||Δx_gt||, abs_floor))² )``.
    """
    ref = next_value - state_value
    err = pred - gt
    scale = torch.linalg.norm(ref, dim=-1, keepdim=True).clamp_min(float(abs_floor))
    return ((err / scale) ** 2).mean()


def relative_step_mse(
    pred: torch.Tensor,
    gt: torch.Tensor,
    state_value: torch.Tensor,
    next_value: torch.Tensor,
    eps: float = RELATIVE_LOSS_EPS,
    min_step_scale: float = 0.0,
) -> torch.Tensor:
    """
    MSE of per-point error normalized by the GT single-step change magnitude.

    For position: ``state_value=x_t``, ``next_value=x_{t+1}``, compare ``pred`` vs ``gt``
    with scale ``||x_{t+1}-x_t||``. Velocity uses the same pattern on ``v``.
    """
    ref = next_value - state_value
    err = pred - gt
    scale = torch.linalg.norm(ref, dim=-1, keepdim=True)
    floor = max(float(min_step_scale), float(eps))
    scale = scale.clamp_min(floor)
    rel_err = err / scale
    return (rel_err**2).mean()


def compute_pos_step_loss_parts(
    pred: torch.Tensor,
    gt: torch.Tensor,
    state_value: torch.Tensor,
    next_value: torch.Tensor,
    loss_cfg: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns ``(total, relative, absolute_contrib)``.

    Modes (``loss_cfg['pos_mode']`` or ``loss_cfg['pose']['mode']``):
    - ``relative``: legacy ``relative_step_mse`` (``eps`` only)
    - ``absolute``: ``abs_weight * scaled_absolute_step_mse`` (``abs_floor``)
    - ``hybrid``: relative + absolute contrib
    """
    loss_cfg = loss_cfg or {}
    mode = str(loss_cfg.get("pos_mode", "relative"))
    eps = float(loss_cfg.get("pos_rel_eps", RELATIVE_LOSS_EPS))
    abs_floor = float(loss_cfg.get("pos_abs_floor", 1.0))
    abs_w = float(loss_cfg.get("pos_abs_weight", 1.0))
    zero = pred.new_tensor(0.0)

    rel = relative_step_mse(
        pred,
        gt,
        state_value,
        next_value,
        eps=eps,
        min_step_scale=0.0,
    )
    abs_scaled = scaled_absolute_step_mse(
        pred,
        gt,
        state_value,
        next_value,
        abs_floor=abs_floor,
    )
    abs_contrib = abs_w * abs_scaled

    if mode == "relative":
        return rel, rel, zero
    if mode == "absolute":
        return abs_contrib, zero, abs_contrib
    if mode == "hybrid":
        return rel + abs_contrib, rel, abs_contrib
    raise ValueError(f"unknown pos_mode={mode!r}; expected one of {POS_LOSS_MODES}")


def compute_pos_step_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    state_value: torch.Tensor,
    next_value: torch.Tensor,
    loss_cfg: dict | None = None,
) -> torch.Tensor:
    """
    Position one-step loss.

    ``relative`` (default): legacy relative only.
    ``absolute`` / ``hybrid``: see ``compute_pos_step_loss_parts``.
    """
    total, _, _ = compute_pos_step_loss_parts(pred, gt, state_value, next_value, loss_cfg)
    return total


def step_physics_metrics(
    pred_pos: torch.Tensor,
    gt_pos: torch.Tensor,
    pred_vel: torch.Tensor,
    gt_vel: torch.Tensor,
) -> dict[str, float]:
    """One-step metrics; tensors (B, N, 3) or (N, 3)."""
    if pred_pos.ndim == 2:
        pred_pos = pred_pos.unsqueeze(0)
        gt_pos = gt_pos.unsqueeze(0)
        pred_vel = pred_vel.unsqueeze(0)
        gt_vel = gt_vel.unsqueeze(0)
    pos_rmse = torch.sqrt(((pred_pos - gt_pos) ** 2).mean(dim=(0, 1, 2)))
    vel_rmse = torch.sqrt(((pred_vel - gt_vel) ** 2).mean(dim=(0, 1, 2)))
    return {
        "pos_rmse": float(pos_rmse.item()),
        "vel_rmse": float(vel_rmse.item()),
    }
