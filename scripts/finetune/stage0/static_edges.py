"""Fixed cloth connectivity on subsampled IPC points (frame-0 rest geometry)."""

from __future__ import annotations

import numpy as np

DEFAULT_MAX_EDGES_PER_CLOTH = 5120


def build_static_knn_edges(xyz: np.ndarray, k: int = 3) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must be (N, 3), got {xyz.shape}")
    n = xyz.shape[0]
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    k = min(int(k), n - 1)

    diff = xyz[:, None, :] - xyz[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(d2, np.inf)
    nn_idx = np.argpartition(d2, kth=range(k), axis=1)[:, :k]

    edges = set()
    for i in range(n):
        for j in nn_idx[i]:
            j = int(j)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            edges.add((a, b))
            edges.add((b, a))
    if not edges:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(sorted(edges), dtype=np.int64)


def pack_rest_edges(
    edge_list: list[np.ndarray],
    max_cloth: int,
    *,
    max_edges: int = DEFAULT_MAX_EDGES_PER_CLOTH,
) -> tuple[np.ndarray, np.ndarray]:
    out = np.full((max_cloth, max_edges, 2), -1, dtype=np.int64)
    counts = np.zeros((max_cloth,), dtype=np.int32)
    for j, ei in enumerate(edge_list):
        if j >= max_cloth:
            break
        ei = np.asarray(ei, dtype=np.int64)
        if ei.size == 0:
            continue
        e = ei.shape[0]
        if e > max_edges:
            raise ValueError(f"cloth {j} has {e} edges > max_edges={max_edges}")
        out[j, :e] = ei
        counts[j] = e
    return out, counts
