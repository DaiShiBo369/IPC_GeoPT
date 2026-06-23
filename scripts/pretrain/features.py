"""Feature construction for GeoPT pseudo-pretrain (pos + 22D fx)."""

from __future__ import annotations

import math
from typing import Any

import torch

FX_DIM = 22
INPUT_DEFORMABLE_DIM = 13
LOAD_DIM = 12
OUTPUT_DIM = 3
STRAIN_DIM = 1
MODEL_OUT_DIM = OUTPUT_DIM + STRAIN_DIM

# Transolver input layout: pos(3) separate + fx(22) where fx = vel(3)+mat(7)+load(12).
# Internal deformable stream is pos(3)+vel(3)+mat(7)=13D — NOT 13+12=22 total input.
assert FX_DIM == (INPUT_DEFORMABLE_DIM - 3) + LOAD_DIM  # vel+mat + load


def _safe_log10(value: float, eps: float = 1e-12) -> float:
    return float(math.log10(max(float(value), eps)))


def canonicalize_rollout(
    x: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    x_rest: torch.Tensor,
    f_ext: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Per-rollout center + scale from rest geometry.

    ``x, v, a, f_ext``: [T, N, *]; ``x_rest``: [N, 3].
    """
    center = x_rest.mean(dim=0, keepdim=True)
    scale = (x_rest - center).norm(dim=-1).max().clamp(min=1e-6)
    x_c = (x - center.unsqueeze(0)) / scale
    v_c = v / scale
    a_c = a / scale
    f_c = f_ext / scale
    rest_c = (x_rest - center) / scale
    return x_c, v_c, a_c, rest_c, f_c, scale


def material_scalars(material: dict[str, Any], meta: dict[str, Any]) -> tuple[float, float, float, float]:
    stiffness = float(material.get("stiffness", meta.get("stiffness", 1.0)))
    damping = float(material.get("damping", meta.get("damping", 1.0)))
    mass = float(material.get("mass", meta.get("mass", 1.0)))
    dt = float(meta.get("dt", 0.005))
    return stiffness, damping, mass, dt


def build_deformable_features(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    *,
    log_stiffness: float,
    log_damping: float,
    mass: float,
    dt: float,
) -> torch.Tensor:
    """(N, 13): pos(3) + vel(3) + log_k + log_c + mass + dt + pad(3)."""
    n = x_t.shape[0]
    mat = x_t.new_tensor(
        [log_stiffness, log_damping, mass, dt, 0.0, 0.0, 0.0],
    ).unsqueeze(0).expand(n, -1)
    return torch.cat((x_t, v_t, mat), dim=-1)


def build_load_features(
    f_ext_t: torch.Tensor,
    dense_w: torch.Tensor,
    meta: dict[str, Any],
    *,
    log_stiffness: float,
    log_damping: float,
    dt: float,
    mass: float,
) -> torch.Tensor:
    """
    (N, 12): f_ext(3) + dense_w(1) + force_dir(3) + force_strength(1)
             + log_k + log_c + dt + mass.
    """
    force_dir = torch.as_tensor(meta["force_direction"], dtype=f_ext_t.dtype, device=f_ext_t.device)
    if force_dir.ndim == 1:
        force_dir = force_dir.unsqueeze(0).expand(f_ext_t.shape[0], -1)
    strength = f_ext_t.new_full((f_ext_t.shape[0], 1), float(meta.get("force_strength", 1.0)))
    globals_ = f_ext_t.new_tensor([log_stiffness, log_damping, dt, mass])
    globals_ = globals_.unsqueeze(0).expand(f_ext_t.shape[0], -1)
    dense_col = dense_w.reshape(-1, 1) if dense_w.ndim == 1 else dense_w
    return torch.cat((f_ext_t, dense_col, force_dir, strength, globals_), dim=-1)


def build_geopt_features(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    f_ext_t: torch.Tensor,
    dense_w: torch.Tensor,
    meta: dict[str, Any],
    *,
    log_stiffness: float,
    log_damping: float,
    mass: float,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Map Unisoma deformable + load streams to Transolver ``(pos, fx)``.

    ``pos``: (N, 3) canonicalized position; ``fx``: (N, 22) = vel(3) + mat(7) + load(12).
    """
    deform = build_deformable_features(
        x_t,
        v_t,
        log_stiffness=log_stiffness,
        log_damping=log_damping,
        mass=mass,
        dt=dt,
    )
    load = build_load_features(
        f_ext_t,
        dense_w,
        meta,
        log_stiffness=log_stiffness,
        log_damping=log_damping,
        dt=dt,
        mass=mass,
    )
    pos = deform[..., :3]
    fx = torch.cat((deform[..., 3:], load), dim=-1)
    return pos, fx


def deform_load_to_pos_fx(deform: torch.Tensor, load: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert batched deformable (B,N,13) + load (B,N,12) to GeoPT inputs."""
    pos = deform[..., :3]
    fx = torch.cat((deform[..., 3:], load), dim=-1)
    return pos, fx


def extract_material_logs(material: dict[str, Any], meta: dict[str, Any]) -> tuple[float, float, float, float]:
    k, c, mass, dt = material_scalars(material, meta)
    return _safe_log10(k), _safe_log10(c), mass, dt
