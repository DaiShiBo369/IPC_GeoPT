"""Cloth geometric losses on fixed point-cloud connectivity."""

from __future__ import annotations

import torch


def edges_from_index(xyz: torch.Tensor, edge_index: torch.Tensor) -> list:
    """
    Build ``[edge_attr, edge_idx]`` like ``knn_edge_builder`` from fixed edges.

    ``xyz``: (B, N, 3), ``edge_index``: (E, 2) with valid indices only.
    """
    if edge_index.numel() == 0:
        b = xyz.shape[0]
        empty_idx = torch.zeros((b, 0, 2), device=xyz.device, dtype=torch.long)
        empty_attr = torch.zeros((b, 0, 1), device=xyz.device, dtype=xyz.dtype)
        return [empty_attr, empty_idx]

    idx = edge_index.to(device=xyz.device, dtype=torch.long)
    src = xyz[:, idx[:, 0]]
    dst = xyz[:, idx[:, 1]]
    attr = torch.norm(src - dst, dim=-1, keepdim=True)
    edge_idx = idx.unsqueeze(0).expand(xyz.shape[0], -1, -1)
    return [attr, edge_idx]


def edge_lengths(xyz: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Per-edge Euclidean lengths; ``xyz`` (B, N, 3) → (B, E)."""
    if edge_index.numel() == 0:
        return xyz.new_zeros((xyz.shape[0], 0))
    idx = edge_index.to(device=xyz.device, dtype=torch.long)
    i, j = idx[:, 0], idx[:, 1]
    return torch.norm(xyz[:, i] - xyz[:, j], dim=-1)


def edge_strain(
    xyz: torch.Tensor,
    rest_xyz: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Rest-referenced strain ``L / L_rest - 1``; shapes (B, E)."""
    lr = edge_lengths(rest_xyz, edge_index).clamp_min(eps)
    return edge_lengths(xyz, edge_index) / lr - 1.0


def edge_strain_loss(
    pred_xyz: torch.Tensor,
    gt_xyz: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    eps: float = 1e-6,
    max_strain: float = 10.0,
) -> torch.Tensor:
    """Mean squared relative edge-length error with robust denominator and cap."""
    if edge_index.numel() == 0:
        return pred_xyz.new_tensor(0.0)
    lp = edge_lengths(pred_xyz, edge_index)
    lg = edge_lengths(gt_xyz, edge_index)
    lg_ref = torch.median(lg).clamp(min=eps)
    denom = torch.maximum(lg, 0.1 * lg_ref)
    strain = (lp - lg) / denom
    if max_strain > 0.0:
        strain = torch.clamp(strain, min=-max_strain, max=max_strain)
    return torch.mean(strain**2)


def vertex_mean_abs_strain(
    xyz: torch.Tensor,
    rest_xyz: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mean |rest-referenced edge strain| over incident edges; ``(B, N, 1)``."""
    if edge_index.numel() == 0:
        return xyz.new_zeros(xyz.shape[0], xyz.shape[1], 1)
    if rest_xyz.ndim == 2:
        rest_xyz = rest_xyz.unsqueeze(0).expand(xyz.shape[0], -1, -1)
    abs_eps = edge_strain(xyz, rest_xyz, edge_index, eps=eps).abs()
    idx = edge_index.to(device=xyz.device, dtype=torch.long)
    i, j = idx[:, 0], idx[:, 1]
    b, _n = xyz.shape[0], xyz.shape[1]
    out = xyz.new_zeros(b, xyz.shape[1])
    cnt = xyz.new_zeros(b, xyz.shape[1])
    for bi in range(b):
        out[bi].index_add_(0, i, abs_eps[bi])
        out[bi].index_add_(0, j, abs_eps[bi])
        cnt[bi].index_add_(0, i, torch.ones_like(abs_eps[bi]))
        cnt[bi].index_add_(0, j, torch.ones_like(abs_eps[bi]))
    return (out / cnt.clamp_min(1.0)).unsqueeze(-1)


def vertex_mean_abs_strain_batched(
    xyz: torch.Tensor,
    rest_xyz: torch.Tensor,
    edge_index: torch.Tensor | list[torch.Tensor],
) -> torch.Tensor:
    if isinstance(edge_index, list):
        strains = [
            vertex_mean_abs_strain(xyz[b : b + 1], rest_xyz[b : b + 1], ei)
            for b, ei in enumerate(edge_index)
            if ei.numel() > 0
        ]
        if not strains:
            return xyz.new_zeros(xyz.shape[0], xyz.shape[1], 1)
        return torch.cat(strains, dim=0)
    if edge_index.ndim == 3:
        return torch.cat(
            [
                vertex_mean_abs_strain(xyz[b : b + 1], rest_xyz[b : b + 1], edge_index[b])
                for b in range(edge_index.shape[0])
            ],
            dim=0,
        )
    return vertex_mean_abs_strain(xyz, rest_xyz, edge_index)
