"""Rollout metric primitives (geometry + strain + drift)."""

from __future__ import annotations

import math
from typing import Any

import torch


def _import_vertex_mean_abs_strain():
    try:
        from scripts.pretrain.cloth_physics_loss import vertex_mean_abs_strain

        return vertex_mean_abs_strain
    except ImportError:
        from utils.cloth_physics_loss import vertex_mean_abs_strain

        return vertex_mean_abs_strain


def rmse(pred: torch.Tensor, gt: torch.Tensor) -> float:
    return float(torch.sqrt(((pred - gt) ** 2).mean()).item())


def frame_pos_rmse(pred_x: torch.Tensor, gt_x: torch.Tensor, frame: int) -> float:
    """Per-frame position RMSE; tensors ``(T, N, 3)``."""
    frame = int(frame)
    err = torch.linalg.norm(pred_x[frame] - gt_x[frame], dim=-1)
    return float(torch.sqrt((err**2).mean()).item())


def _strain_rmse_over_frames(
    pred_x: torch.Tensor,
    gt_x: torch.Tensor,
    x_rest: torch.Tensor,
    edge_index: torch.Tensor,
) -> float:
    vertex_mean_abs_strain = _import_vertex_mean_abs_strain()
    if edge_index.numel() == 0:
        return float("nan")

    rest = x_rest
    if rest.ndim == 2:
        rest = rest.unsqueeze(0)

    per_frame: list[float] = []
    for t in range(pred_x.shape[0]):
        pred_s = vertex_mean_abs_strain(
            pred_x[t : t + 1],
            rest,
            edge_index,
        ).squeeze(-1)
        gt_s = vertex_mean_abs_strain(
            gt_x[t : t + 1],
            rest,
            edge_index,
        ).squeeze(-1)
        per_frame.append(rmse(pred_s, gt_s))
    return float(sum(per_frame) / max(1, len(per_frame)))


def compute_rollout_metrics(
    pred_x: torch.Tensor,
    gt_x: torch.Tensor,
    pred_v: torch.Tensor,
    gt_v: torch.Tensor,
    x_rest: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    rollout_steps: int,
    drift_early_frame: int = 10,
) -> dict[str, Any]:
    """
    Standard metrics for one rollout trajectory.

    Returns pos/vel/strain RMSE over the first ``rollout_steps`` frames and
    ``drift_ratio = pos_rmse@K / pos_rmse@early`` (per-frame geometry drift).
    """
    k = min(int(rollout_steps), pred_x.shape[0] - 1, gt_x.shape[0] - 1)
    k = max(1, k)
    dev = pred_x.device
    pred_x = pred_x[: k + 1]
    gt_x = gt_x[: k + 1].to(dev)
    pred_v = pred_v[: k + 1]
    gt_v = gt_v[: k + 1].to(dev)
    x_rest = x_rest.to(dev)
    edge_index = edge_index.to(dev)

    pos_rmse = rmse(pred_x, gt_x)
    vel_rmse = rmse(pred_v, gt_v)
    strain_rmse = _strain_rmse_over_frames(pred_x, gt_x, x_rest, edge_index)

    early = max(1, min(int(drift_early_frame), k))
    pos_early = frame_pos_rmse(pred_x, gt_x, early)
    pos_late = frame_pos_rmse(pred_x, gt_x, k)
    drift_ratio = pos_late / max(pos_early, 1e-8)

    return {
        "rollout_steps": k,
        "drift_early_frame": early,
        "pos_rmse": pos_rmse,
        "vel_rmse": vel_rmse,
        "strain_rmse": strain_rmse,
        "drift_ratio": float(drift_ratio),
        "pos_rmse_at_early": pos_early,
        "pos_rmse_at_late": pos_late,
    }


def metric_key_suffix(rollout_steps: int) -> str:
    return f"@{int(rollout_steps)}"


def labeled_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """``pos_rmse@80`` style keys for tables."""
    k = int(metrics["rollout_steps"])
    suffix = metric_key_suffix(k)
    return {
        f"pos_rmse{suffix}": float(metrics["pos_rmse"]),
        f"vel_rmse{suffix}": float(metrics["vel_rmse"]),
        f"strain_rmse{suffix}": float(metrics["strain_rmse"]),
        f"drift_ratio{suffix}": float(metrics["drift_ratio"]),
    }
