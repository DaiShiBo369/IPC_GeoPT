"""Load IPC ground mesh for stage0 eval visualization (viz only, not training)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scripts.finetune.stage0.objects import load_scene_meta


def _object_slice(vertex_offset: np.ndarray, total: int, object_index: int) -> slice:
    offsets = [int(v) for v in vertex_offset] + [total]
    return slice(offsets[object_index], offsets[object_index + 1])


def load_ground_mesh_world(raw_root: Path, scene_id: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Ground surface mesh from raw libuipc scene (frame 0 positions).

    Returns ``(vertices, faces)`` with vertices (N, 3) and faces (F, 3).
    """
    scene_dir = Path(raw_root) / scene_id
    meta = load_scene_meta(scene_dir)
    ground = meta.get("ground") or {}
    gidx = ground.get("object_index")
    if gidx is None:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    frame_path = scene_dir / "frames" / "frame_0000.npz"
    if not frame_path.is_file():
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    frame = np.load(frame_path)
    sl = _object_slice(frame["vertex_offset"], len(frame["x"]), int(gidx))
    vertices = np.asarray(frame["x"][sl], dtype=np.float64)
    if vertices.size == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    topo_path = scene_dir / "objects" / f"obj_{int(gidx):02d}_topology.npz"
    if not topo_path.is_file():
        return vertices, np.zeros((0, 3), dtype=np.int64)

    topo = np.load(topo_path)
    if "surface_triangles" in topo.files and topo["surface_triangles"].size:
        faces = np.asarray(topo["surface_triangles"], dtype=np.int64)
    elif "triangles" in topo.files:
        faces = np.asarray(topo["triangles"], dtype=np.int64)
    else:
        faces = np.zeros((0, 3), dtype=np.int64)

    n_verts = vertices.shape[0]
    faces = faces[(faces >= 0).all(axis=1) & (faces < n_verts).all(axis=1)]
    return vertices, faces


def extract_ground_top_cap(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Floor viz: keep only the top horizontal cap (world +Y up).

    IPC ground is often a thin box; side/bottom faces occlude the target in mpl 3D.
    """
    if vertices.size == 0:
        return vertices, faces
    verts = np.asarray(vertices, dtype=np.float64)
    y = verts[:, 1]
    y_top = float(y.max())
    thickness = max(float(y.max() - y.min()), 1e-6)
    tol = max(thickness * 0.25, 1e-5)
    top_mask = y >= y_top - tol
    top_idx = np.flatnonzero(top_mask)
    if top_idx.size < 3:
        return verts, faces

    if faces.size:
        keep = []
        top_set = set(int(i) for i in top_idx)
        for tri in np.asarray(faces, dtype=np.int64):
            if len(tri) == 3 and all(int(v) in top_set for v in tri):
                keep.append(tri)
        if keep:
            return verts, np.asarray(keep, dtype=np.int64)

    # Box fallback: quad at y_top → two triangles.
    order = top_idx[np.argsort(verts[top_idx, 0])]
    if order.size >= 4:
        a, b, c, d = order[:4]
        cap = np.asarray([[a, b, c], [a, c, d]], dtype=np.int64)
        return verts, cap
    return verts, np.zeros((0, 3), dtype=np.int64)


def canonicalize_ground_mesh(
    vertices: np.ndarray,
    center: torch.Tensor | np.ndarray,
    scale: torch.Tensor | float,
) -> np.ndarray:
    if vertices.size == 0:
        return vertices
    if isinstance(center, torch.Tensor):
        center = center.detach().cpu().numpy()
    if isinstance(scale, torch.Tensor):
        scale = float(scale.item())
    scale = max(float(scale), 1e-6)
    return ((vertices - np.asarray(center, dtype=np.float64)) / scale).astype(np.float64)


def load_ground_mesh_canonical(
    raw_root: Path,
    scene_id: str,
    scene: dict,
) -> dict[str, np.ndarray]:
    """Ground mesh in the same canonical frame as rollout cloth."""
    verts, faces = load_ground_mesh_world(raw_root, scene_id)
    if verts.size == 0:
        return {"vertices": verts, "faces": faces}
    verts_c = canonicalize_ground_mesh(verts, scene["center"], scene["scale"])
    return {"vertices": verts_c, "faces": faces}
