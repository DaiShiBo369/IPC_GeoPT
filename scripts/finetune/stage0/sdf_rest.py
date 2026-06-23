"""Rest SDF grid I/O and trilinear sampling (phi + unit normal) for stage0."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SDF_REST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SdfRestGrid:
    sdf: torch.Tensor
    origin: torch.Tensor
    voxel_size: float
    grid_res: int
    body_kind: str = ""
    normalize_phi: bool = True
    phi_clip: float = 2.0

    @property
    def extent(self) -> float:
        return float(self.voxel_size) * float(self.grid_res)


def sdf_rest_npz_name(kind: str, slot: int) -> str:
    return f"{kind}{int(slot):03d}_sdf_rest.npz"


def sdf_rest_npz_path(scene_dir: Path | str, kind: str, slot: int) -> Path:
    from scripts.finetune.stage0.plan_b_layout import BODY_DIR

    return Path(scene_dir) / BODY_DIR / sdf_rest_npz_name(kind, slot)


def parse_sdf_rest_cfg(data_cfg: dict | None) -> dict[str, Any]:
    data_cfg = data_cfg or {}
    block = dict(data_cfg.get("sdf_rest") or {})
    enabled = bool(block.get("enabled", data_cfg.get("sdf_rest_enabled", True)))
    return {
        "enabled": enabled,
        "grid_res": int(block.get("grid_res", data_cfg.get("sdf_grid_res", 128))),
        "padding": float(block.get("padding", 0.05)),
        "normalize_phi": bool(block.get("normalize_phi", True)),
        "phi_clip": float(block.get("phi_clip", 2.0)),
        "allow_missing": bool(block.get("allow_missing", False)),
    }


def load_sdf_rest_npz(path: Path | str, *, device: torch.device | None = None) -> SdfRestGrid:
    path = Path(path)
    data = np.load(path)
    grid_res = int(data["grid_res"])
    sdf = torch.from_numpy(np.asarray(data["sdf"], dtype=np.float32))
    if sdf.shape != (grid_res, grid_res, grid_res):
        raise ValueError(f"{path}: sdf shape {tuple(sdf.shape)} != ({grid_res},)³")
    origin = torch.from_numpy(np.asarray(data["origin"], dtype=np.float32).reshape(3))
    out = SdfRestGrid(
        sdf=sdf,
        origin=origin,
        voxel_size=float(data["voxel_size"]),
        grid_res=grid_res,
        body_kind=str(data["body_kind"]) if "body_kind" in data.files else "",
        normalize_phi=bool(int(data["normalize_phi"])) if "normalize_phi" in data.files else True,
        phi_clip=float(data["phi_clip"]) if "phi_clip" in data.files else 2.0,
    )
    if device is not None:
        return SdfRestGrid(
            sdf=out.sdf.to(device),
            origin=out.origin.to(device),
            voxel_size=out.voxel_size,
            grid_res=out.grid_res,
            body_kind=out.body_kind,
            normalize_phi=out.normalize_phi,
            phi_clip=out.phi_clip,
        )
    return out


def try_load_sdf_rest(
    path: Path | str,
    *,
    device: torch.device | None = None,
) -> SdfRestGrid | None:
    path = Path(path)
    if not path.is_file():
        return None
    return load_sdf_rest_npz(path, device=device)


def _coords_to_grid_norm(x: torch.Tensor, grid: SdfRestGrid) -> torch.Tensor:
    """Map canonical positions to ``grid_sample`` coordinates in [-1, 1]."""
    extent = grid.extent
    if extent <= 0:
        raise ValueError("invalid sdf grid extent")
    rel = (x - grid.origin.unsqueeze(0)) / extent
    return (2.0 * rel - 1.0).clamp(-1.05, 1.05)


def _sample_volume(
    volume: torch.Tensor,
    x: torch.Tensor,
    grid: SdfRestGrid,
) -> torch.Tensor:
    """Trilinear sample ``volume`` (R,R,R) at ``x`` (N,3) -> (N,)."""
    if x.numel() == 0:
        return x.new_zeros((0,))
    norm = _coords_to_grid_norm(x, grid)
    # grid_sample 5D: (N, C, D, H, W) + grid (N, D_out, H_out, W_out, 3)
    vol = volume.to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    g = norm.reshape(1, 1, 1, -1, 3)
    sampled = F.grid_sample(
        vol,
        g,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.reshape(-1)


def _sdf_gradient_grid(sdf: torch.Tensor, voxel_size: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Central differences on a uniform grid; returns dphi/dx, dphi/dy, dphi/dz."""
    h = float(voxel_size)
    gx = torch.zeros_like(sdf)
    gy = torch.zeros_like(sdf)
    gz = torch.zeros_like(sdf)
    gx[1:-1] = (sdf[2:, :, :] - sdf[:-2, :, :]) / (2.0 * h)
    gy[:, 1:-1] = (sdf[:, 2:, :] - sdf[:, :-2, :]) / (2.0 * h)
    gz[:, :, 1:-1] = (sdf[:, :, 2:] - sdf[:, :, :-2]) / (2.0 * h)
    gx[0] = (sdf[1] - sdf[0]) / h
    gx[-1] = (sdf[-1] - sdf[-2]) / h
    gy[:, 0] = (sdf[:, 1] - sdf[:, 0]) / h
    gy[:, -1] = (sdf[:, -1] - sdf[:, -2]) / h
    gz[:, :, 0] = (sdf[:, :, 1] - sdf[:, :, 0]) / h
    gz[:, :, -1] = (sdf[:, :, -1] - sdf[:, :, -2]) / h
    return gx, gy, gz


def sample_phi_and_normal(
    grid: SdfRestGrid,
    x: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample rest SDF features at canonical positions.

    Returns:
        phi: (N, 1)
        normal: (N, 3) unit vector n = grad(phi) / |grad(phi)|
    """
    if x.ndim != 2 or x.shape[-1] != 3:
        raise ValueError(f"expected x shape (N, 3), got {tuple(x.shape)}")

    sdf = grid.sdf.to(device=x.device, dtype=x.dtype)
    phi = _sample_volume(sdf, x, grid)
    if grid.phi_clip > 0:
        phi = phi.clamp(-grid.phi_clip, grid.phi_clip)

    gx, gy, gz = _sdf_gradient_grid(sdf, grid.voxel_size)
    grad_x = _sample_volume(gx, x, grid)
    grad_y = _sample_volume(gy, x, grid)
    grad_z = _sample_volume(gz, x, grid)
    grad = torch.stack((grad_x, grad_y, grad_z), dim=-1)
    norm = grad.norm(dim=-1, keepdim=True).clamp(min=eps)
    normal = grad / norm
    return phi.unsqueeze(-1), normal


def sample_sdf_rest_features(
    grid: SdfRestGrid | dict[str, Any],
    x: torch.Tensor,
) -> torch.Tensor:
    """Concatenate ``phi`` and unit normal -> (N, 4)."""
    if isinstance(grid, dict):
        grid = SdfRestGrid(
            sdf=grid["sdf"],
            origin=grid["origin"],
            voxel_size=float(grid["voxel_size"]),
            grid_res=int(grid["grid_res"]),
            body_kind=str(grid.get("body_kind", "")),
            normalize_phi=bool(grid.get("normalize_phi", True)),
            phi_clip=float(grid.get("phi_clip", 2.0)),
        )
    phi, normal = sample_phi_and_normal(grid, x)
    return torch.cat((phi, normal), dim=-1)


def sdf_rest_to_batch_dict(grid: SdfRestGrid) -> dict[str, Any]:
    return {
        "sdf": grid.sdf,
        "origin": grid.origin,
        "voxel_size": grid.voxel_size,
        "grid_res": grid.grid_res,
        "body_kind": grid.body_kind,
        "normalize_phi": grid.normalize_phi,
        "phi_clip": grid.phi_clip,
    }


def build_sdf_grid_from_mesh(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    grid_res: int = 128,
    padding: float = 0.05,
    normalize_phi: bool = True,
    phi_clip: float = 2.0,
) -> dict[str, np.ndarray]:
    """Rasterize signed point-to-triangle distance onto a uniform grid."""
    import open3d as o3d

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices must be (V, 3), got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.size == 0:
        raise ValueError(f"triangles must be (T, 3), got {tris.shape}")

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    extent = np.maximum(hi - lo, 1e-6)
    pad = extent * float(padding)
    origin = lo - pad
    upper = hi + pad
    span = np.maximum(upper - origin, 1e-6)
    voxel_size = float(np.max(span / float(grid_res)))

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts),
        o3d.utility.Vector3iVector(tris),
    )
    mesh.compute_triangle_normals()
    tm = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tm)

    lin = np.arange(grid_res, dtype=np.float64) + 0.5
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    pts = np.stack(
        (
            origin[0] + gx.reshape(-1) * voxel_size,
            origin[1] + gy.reshape(-1) * voxel_size,
            origin[2] + gz.reshape(-1) * voxel_size,
        ),
        axis=-1,
    ).astype(np.float32)

    chunk = 65536
    dist = np.empty((pts.shape[0],), dtype=np.float32)
    for start in range(0, pts.shape[0], chunk):
        end = min(start + chunk, pts.shape[0])
        t_pts = o3d.core.Tensor(pts[start:end])
        dist[start:end] = scene.compute_signed_distance(t_pts).numpy().astype(np.float32)

    sdf = dist.reshape(grid_res, grid_res, grid_res)
    if phi_clip > 0:
        sdf = np.clip(sdf, -phi_clip, phi_clip)

    return {
        "sdf": sdf.astype(np.float32),
        "grid_res": np.int32(grid_res),
        "origin": origin.astype(np.float32),
        "voxel_size": np.float32(voxel_size),
        "normalize_phi": np.int32(int(normalize_phi)),
        "phi_clip": np.float32(phi_clip),
        "schema_version": np.int32(SDF_REST_SCHEMA_VERSION),
    }


__all__ = [
    "SDF_REST_SCHEMA_VERSION",
    "SdfRestGrid",
    "build_sdf_grid_from_mesh",
    "load_sdf_rest_npz",
    "parse_sdf_rest_cfg",
    "sample_phi_and_normal",
    "sample_sdf_rest_features",
    "sdf_rest_npz_name",
    "sdf_rest_npz_path",
    "sdf_rest_to_batch_dict",
    "try_load_sdf_rest",
]
