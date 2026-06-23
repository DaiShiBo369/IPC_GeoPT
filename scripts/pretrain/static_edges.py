"""Static mesh edge subsampling for variable point counts."""

from __future__ import annotations

import torch


def to_edge_index_e2(edge_index: torch.Tensor) -> torch.Tensor:
    """Return ``(E, 2)`` edge list for ``edges_from_index`` / ``edge_strain_loss``."""
    if edge_index.numel() == 0:
        return edge_index.reshape(0, 2).long()
    if edge_index.ndim != 2:
        raise ValueError(f"edge_index must be 2D, got shape {tuple(edge_index.shape)}")
    if edge_index.shape[-1] == 2 and edge_index.shape[0] != 2:
        return edge_index.long().contiguous()
    if edge_index.shape[0] == 2:
        return edge_index.t().contiguous().long()
    raise ValueError(f"cannot infer edge layout from shape {tuple(edge_index.shape)}")


def subsample_vertex_indices(num_vertices: int, sample_num: int | None, rng) -> torch.Tensor:
    if sample_num is None or sample_num <= 0 or sample_num >= num_vertices:
        return torch.arange(num_vertices, dtype=torch.long)
    perm = torch.randperm(num_vertices, generator=rng)
    return perm[:sample_num].sort().values


def subsample_edge_index(
    edge_index: torch.Tensor,
    vertex_idx: torch.Tensor,
    num_vertices: int | None = None,
) -> torch.Tensor:
    """Keep edges whose endpoints lie in ``vertex_idx``; reindex to [0, len(vertex_idx)).

    Returns ``(E, 2)`` with endpoint indices in subsampled vertex space.
    """
    if edge_index.numel() == 0:
        return torch.zeros((0, 2), dtype=torch.long)

    edge_index = to_edge_index_e2(edge_index).t().contiguous()
    src = edge_index[0].long()
    dst = edge_index[1].long()

    if num_vertices is None:
        num_vertices = int(max(vertex_idx.max().item(), src.max().item(), dst.max().item())) + 1
    old_to_new = torch.full((num_vertices,), -1, dtype=torch.long)
    old_to_new[vertex_idx.long()] = torch.arange(vertex_idx.numel(), dtype=torch.long)

    new_src = old_to_new[src]
    new_dst = old_to_new[dst]
    keep = (new_src >= 0) & (new_dst >= 0)
    if not bool(keep.any()):
        return torch.zeros((0, 2), dtype=torch.long)
    return torch.stack((new_src[keep], new_dst[keep]), dim=-1)


def build_knn_edge_index(xyz: torch.Tensor, k: int) -> torch.Tensor:
    """Directed KNN edges ``(E, 2)`` from a single point cloud ``(N, 3)``."""
    if xyz.ndim != 2 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz must be (N, 3), got {tuple(xyz.shape)}")
    n = int(xyz.shape[0])
    if n < 2 or k <= 0:
        return torch.zeros((0, 2), dtype=torch.long)
    k = min(int(k), n - 1)

    # Full pairwise cdist is O(N^2) memory; use cKDTree for large clouds.
    if n > 8192:
        from scipy.spatial import cKDTree

        pts = xyz.detach().cpu().float().numpy()
        _, nn = cKDTree(pts).query(pts, k=k + 1)
        if nn.ndim == 1:
            nn = nn[:, None]
        nn = nn[:, 1:]
        src = torch.arange(n, dtype=torch.long).unsqueeze(1).expand(-1, k).reshape(-1)
        dst = torch.from_numpy(nn.reshape(-1)).long()
        return torch.stack((src, dst), dim=-1)

    d2 = torch.cdist(xyz.float(), xyz.float(), p=2).pow(2)
    d2.fill_diagonal_(float("inf"))
    _, nn = torch.topk(d2, k=k, dim=1, largest=False)
    src = torch.arange(n, dtype=torch.long).unsqueeze(1).expand(-1, k).reshape(-1)
    dst = nn.reshape(-1).long()
    return torch.stack((src, dst), dim=-1)


def resolve_edge_index(
    static_edge_index: torch.Tensor,
    x_rest: torch.Tensor,
    *,
    knn_k: int = 0,
) -> torch.Tensor:
    """Connectivity for edge loss / Unisoma forward: KNN on rest geometry or static mesh edges."""
    if knn_k and knn_k > 0:
        return build_knn_edge_index(x_rest, knn_k)
    return to_edge_index_e2(static_edge_index)
