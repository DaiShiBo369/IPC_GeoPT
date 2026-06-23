"""Load subsampled cloth triangle faces for stage0 GIF export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def linspace_vertex_indices(count: int, sample_num: int) -> np.ndarray:
    """Match ``preprocess._linspace_indices`` (fixed stratified sample)."""
    if count <= 0:
        raise ValueError("cannot sample zero vertices")
    if count == 1:
        return np.zeros((sample_num,), dtype=np.int64)
    return np.linspace(0, count - 1, sample_num, dtype=np.int64)


def _remap_triangles(
    triangles: np.ndarray,
    full_to_local: dict[int, int],
) -> np.ndarray:
    remapped: list[list[int]] = []
    for tri in np.asarray(triangles, dtype=np.int64):
        if len(tri) != 3:
            continue
        a, b, c = (int(tri[0]), int(tri[1]), int(tri[2]))
        if a in full_to_local and b in full_to_local and c in full_to_local:
            remapped.append([full_to_local[a], full_to_local[b], full_to_local[c]])
    if not remapped:
        return np.zeros((0, 3), dtype=np.int64)
    return np.asarray(remapped, dtype=np.int64)


def load_scene_cloth_faces(
    *,
    raw_root: Path,
    scene_id: str,
    scene_data: dict[str, np.ndarray],
    cloth_slot: int,
    vert_idx: torch.Tensor | None = None,
) -> np.ndarray:
    """
    Triangle faces aligned with rollout vertices.

    Maps raw IPC topology → preprocess linspace sample (scene.npz) → optional
    eval subsample (``vert_idx`` into scene vertex indices).
    """
    object_index = int(scene_data["cloth_object_indices"][cloth_slot])
    if object_index < 0:
        return np.zeros((0, 3), dtype=np.int64)

    topo_path = Path(raw_root) / scene_id / "objects" / f"obj_{object_index:02d}_topology.npz"
    if not topo_path.is_file():
        return np.zeros((0, 3), dtype=np.int64)

    topo = np.load(topo_path)
    if "surface_triangles" in topo.files and topo["surface_triangles"].size:
        triangles = np.asarray(topo["surface_triangles"], dtype=np.int64)
    elif "triangles" in topo.files:
        triangles = np.asarray(topo["triangles"], dtype=np.int64)
    else:
        return np.zeros((0, 3), dtype=np.int64)

    full_count = int(len(topo["vertices_rest"]))
    scene_sample_num = int(
        scene_data.get(
            "dynamic_sample_num",
            scene_data.get("cloth_sample_num", full_count),
        )
    )
    lin_idx = linspace_vertex_indices(full_count, scene_sample_num)
    full_to_scene = {int(full): i for i, full in enumerate(lin_idx)}
    scene_faces = _remap_triangles(triangles, full_to_scene)

    if vert_idx is None or vert_idx.numel() == 0:
        return scene_faces

    idx = vert_idx.detach().cpu().numpy().astype(np.int64)
    scene_to_local = {int(old): i for i, old in enumerate(idx)}
    return _remap_triangles(scene_faces, scene_to_local)


def load_object_surface_tris(
    scene_dir: Path,
    object_index: int,
    sample_indices: np.ndarray,
) -> np.ndarray:
    """Remap raw IPC surface triangles onto preprocess linspace vertex indices."""
    topo_path = scene_dir / "objects" / f"obj_{int(object_index):02d}_topology.npz"
    if not topo_path.is_file():
        return np.zeros((0, 3), dtype=np.int64)

    topo = np.load(topo_path)
    if "surface_triangles" in topo.files and topo["surface_triangles"].size:
        triangles = np.asarray(topo["surface_triangles"], dtype=np.int64)
    elif "triangles" in topo.files:
        triangles = np.asarray(topo["triangles"], dtype=np.int64)
    else:
        return np.zeros((0, 3), dtype=np.int64)

    full_to_scene = {int(full): i for i, full in enumerate(np.asarray(sample_indices, dtype=np.int64))}
    return _remap_triangles(triangles, full_to_scene)


DEFAULT_MAX_SURFACE_TRIS = 4096


def pack_surface_tris(
    tris_list: list[np.ndarray],
    max_slots: int,
    *,
    max_tris: int = DEFAULT_MAX_SURFACE_TRIS,
) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((max_slots, max_tris, 3), dtype=np.int64)
    counts = np.zeros((max_slots,), dtype=np.int32)
    for i, tris in enumerate(tris_list):
        n = min(int(len(tris)), max_tris)
        if n > 0:
            out[i, :n] = np.asarray(tris[:n], dtype=np.int64)
            counts[i] = n
    return out, counts
