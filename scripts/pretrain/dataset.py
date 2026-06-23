"""PyTorch Dataset for GeoPT-style pseudo pretraining rollouts."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.pretrain.features import (
    INPUT_DEFORMABLE_DIM,
    LOAD_DIM,
    OUTPUT_DIM,
    build_deformable_features,
    build_load_features,
    canonicalize_rollout,
    extract_material_logs,
)
from scripts.pretrain.manifest import RolloutRef, limit_refs, resolve_train_val_refs
from scripts.pretrain.cloth_physics_loss import vertex_mean_abs_strain
from scripts.pretrain.static_edges import (
    resolve_edge_index,
    subsample_edge_index,
    subsample_vertex_indices,
)


def _load_rollout_pt(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


class PseudoPretrainDataset(Dataset):
    """
    One sample = one (rollout, time t) pair.

    Returns deformable/load sequences for Unisoma-parity normalization; train.py
    maps them to Transolver ``(pos, fx)``.
    """

    def __init__(
        self,
        refs: list[RolloutRef],
        *,
        point_sample_num: int | None = 512,
        max_ar_steps: int = 3,
        numeric_type=np.float32,
        seed: int = 0,
        use_static_edges: bool = True,
        edge_knn_k: int = 0,
    ):
        self.refs = list(refs)
        self.point_sample_num = point_sample_num
        self.max_ar_steps = max(1, int(max_ar_steps))
        self.numeric_type = numeric_type
        self.seed = seed
        self.use_static_edges = use_static_edges
        self.edge_knn_k = int(edge_knn_k)

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, index: int) -> dict:
        ref = self.refs[index]
        data = _load_rollout_pt(ref.pt_path)

        x = data["x"].float()
        v = data["v"].float()
        a = data["a"].float()
        x_rest = data["x_rest"].float()
        f_ext = data["f_ext_schedule"].float()
        dense_w = data["dense_field_weight"].float()
        edge_index = data["edge_index"].long()
        material = data.get("material", {})
        meta = dict(data.get("meta", {}))

        x, v, a, x_rest, f_ext, _scale = canonicalize_rollout(x, v, a, x_rest, f_ext)

        t_max = x.shape[0] - self.max_ar_steps - 1
        if t_max < 0:
            raise RuntimeError(f"rollout too short for AR steps: {ref.pt_path}")
        rng = random.Random(self.seed + index * 9973 + ref.rollout_id)
        t0 = rng.randint(0, t_max)

        n_full = x.shape[1]
        g = torch.Generator()
        g.manual_seed(self.seed + index + ref.rollout_id * 17)
        vert_idx = subsample_vertex_indices(n_full, self.point_sample_num, g)

        def _take_vert(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.ndim == 3:
                return tensor[:, vert_idx]
            if tensor.ndim == 2:
                return tensor[vert_idx]
            if tensor.ndim == 1:
                return tensor[vert_idx]
            return tensor

        x = _take_vert(x)
        v = _take_vert(v)
        a = _take_vert(a)
        f_ext = _take_vert(f_ext)
        dense_w = _take_vert(dense_w)
        x_rest = _take_vert(x_rest.unsqueeze(0)).squeeze(0)
        static_edges = subsample_edge_index(edge_index, vert_idx, num_vertices=n_full)
        if self.use_static_edges or self.edge_knn_k > 0:
            edge_index = resolve_edge_index(
                static_edges,
                x_rest,
                knn_k=self.edge_knn_k,
            )
        else:
            edge_index = torch.zeros((0, 2), dtype=torch.long)

        log_k, log_c, mass, dt = extract_material_logs(material, meta)

        k_steps = self.max_ar_steps
        states = []
        loads = []
        targets = []
        target_strains = []
        next_positions = []
        next_velocities = []
        for k in range(k_steps):
            t = t0 + k
            if t + 1 >= x.shape[0]:
                break
            deform = build_deformable_features(
                x[t],
                v[t],
                log_stiffness=log_k,
                log_damping=log_c,
                mass=mass,
                dt=dt,
            )
            load_f = build_load_features(
                f_ext[t],
                dense_w,
                meta,
                log_stiffness=log_k,
                log_damping=log_c,
                dt=dt,
                mass=mass,
            )
            states.append(deform.unsqueeze(0))
            loads.append(load_f.unsqueeze(0))
            targets.append(a[t].unsqueeze(0))
            target_strains.append(
                vertex_mean_abs_strain(
                    x[t].unsqueeze(0),
                    x_rest.unsqueeze(0),
                    edge_index,
                )
            )
            next_positions.append(x[t + 1].unsqueeze(0))
            next_velocities.append(v[t + 1].unsqueeze(0))

        return {
            "deformable_seq": states,
            "load_seq": loads,
            "target_acc_seq": targets,
            "target_strain_seq": target_strains,
            "next_pos_seq": next_positions,
            "next_vel_seq": next_velocities,
            "edge_index": edge_index,
            "x_rest": x_rest.unsqueeze(0),
            "mesh_key": ref.mesh_key,
            "rollout_id": ref.rollout_id,
            "t0": t0,
        }


def _stack_seq(key: str, items: list[dict]) -> list[torch.Tensor]:
    k_len = len(items[0][key])
    if any(len(it[key]) != k_len for it in items):
        raise ValueError(f"inconsistent AR length in {key}")
    stacked: list[torch.Tensor] = []
    for ki in range(k_len):
        tensors = [it[key][ki] for it in items]
        ref = tensors[0].shape
        if any(t.shape != ref for t in tensors):
            raise ValueError(f"shape mismatch in {key}[{ki}]")
        stacked.append(torch.cat(tensors, dim=0))
    return stacked


def _collate_edge_index(items: list[dict]) -> torch.Tensor | list[torch.Tensor]:
    """Stack edges when E matches; otherwise keep per-sample lists (different meshes)."""
    edge_indices = [it["edge_index"] for it in items]
    if all(e.shape == edge_indices[0].shape for e in edge_indices):
        return torch.stack(edge_indices, dim=0)
    return edge_indices


def collate_pretrain_batch(items: list[dict]) -> dict:
    """Stack samples when N and K match (for DataParallel)."""
    if len(items) == 1:
        return items[0]

    ref = items[0]
    n_steps = len(ref["deformable_seq"])
    n_pts = ref["deformable_seq"][0].shape[1]

    for it in items[1:]:
        if len(it["deformable_seq"]) != n_steps:
            raise ValueError("rollout AR length mismatch in batch")
        if it["deformable_seq"][0].shape[1] != n_pts:
            raise ValueError("vertex count mismatch in batch")

    out = {
        "deformable_seq": _stack_seq("deformable_seq", items),
        "load_seq": _stack_seq("load_seq", items),
        "target_acc_seq": _stack_seq("target_acc_seq", items),
        "target_strain_seq": _stack_seq("target_strain_seq", items),
        "next_pos_seq": _stack_seq("next_pos_seq", items),
        "next_vel_seq": _stack_seq("next_vel_seq", items),
        "edge_index": _collate_edge_index(items),
        "x_rest": torch.cat([it["x_rest"] for it in items], dim=0),
        "mesh_key": ref["mesh_key"],
        "rollout_id": ref["rollout_id"],
        "t0": ref["t0"],
    }
    if all("ground_top_y" in it for it in items):
        out["ground_top_y"] = torch.tensor(
            [float(it["ground_top_y"]) for it in items],
            dtype=torch.float32,
        )
    return out


def build_datasets(
    data_cfg: dict,
    *,
    point_sample_num: int | None = 512,
    max_ar_steps: int = 3,
    max_train_meshes: int | None = None,
    max_train_rollouts: int | None = None,
    max_val_rollouts: int | None = None,
    seed: int = 42,
):
    train_refs, val_refs, summary = resolve_train_val_refs(data_cfg, seed=seed)
    train_refs = limit_refs(
        train_refs,
        max_meshes=max_train_meshes,
        max_rollouts=max_train_rollouts,
        seed=seed,
    )
    val_refs = limit_refs(val_refs, max_rollouts=max_val_rollouts, seed=seed + 99)
    use_static_edges = bool(data_cfg.get("use_static_edges", True))
    edge_knn_k = int(data_cfg.get("edge_knn_k", 0))
    train_ds = PseudoPretrainDataset(
        train_refs,
        point_sample_num=point_sample_num,
        max_ar_steps=max_ar_steps,
        seed=seed,
        use_static_edges=use_static_edges,
        edge_knn_k=edge_knn_k,
    )
    val_ds = PseudoPretrainDataset(
        val_refs,
        point_sample_num=point_sample_num,
        max_ar_steps=max_ar_steps,
        seed=seed + 1,
        use_static_edges=use_static_edges,
        edge_knn_k=edge_knn_k,
    )
    return train_ds, val_ds, summary
