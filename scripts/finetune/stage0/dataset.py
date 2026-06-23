"""PyTorch Dataset for stage0 meshground finetune (Plan-B body units)."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.finetune.stage0.dynamic_body import BodyKind, DynamicBodyRef
from scripts.finetune.stage0.feature_schema import log_feature_schema
from scripts.finetune.stage0.features import build_deformable_features_for_target, build_load_features
from scripts.finetune.stage0.manifest import BodyUnitRef, resolve_train_test_body_refs
from scripts.finetune.stage0.plan_b_layout import body_sdf_rest_npz_path
from scripts.finetune.stage0.scene_state import load_plan_b_body, load_plan_b_context
from scripts.finetune.stage0.sdf_rest import parse_sdf_rest_cfg, sdf_rest_to_batch_dict, try_load_sdf_rest
from scripts.finetune.stage0.target_config import parse_volume_strain_cfg
from scripts.pretrain.cloth_physics_loss import vertex_mean_abs_strain
from scripts.pretrain.dataset import collate_pretrain_batch


class Stage0FinetuneDataset(Dataset):
    """
    One sample = one preprocessed body unit (``bodies/{kind}{slot}.npz``) at random ``t0``.

    Shared scene coupling for load features comes from ``context.npz`` (GT other bodies).
    """

    _schema_logged = False

    def __init__(
        self,
        body_refs: list[BodyUnitRef],
        *,
        max_ar_steps: int = 1,
        train_start: int = 0,
        train_stop: int = 209,
        seed: int = 0,
        use_static_edges: bool = True,
        use_contact_load: bool = True,
        use_triangle_contact: bool = False,
        volume_strain_masked: bool = False,
        volume_strain_weight: float = 0.1,
        project_ground: bool = True,
        sdf_rest_enabled: bool = True,
        sdf_grid_res: int = 128,
        sdf_allow_missing: bool = False,
    ):
        self.body_refs = list(body_refs)
        self.max_ar_steps = max(1, int(max_ar_steps))
        self.train_start = int(train_start)
        self.train_stop = int(train_stop)
        self.seed = seed
        self.use_static_edges = bool(use_static_edges)
        self.use_contact_load = bool(use_contact_load)
        self.use_triangle_contact = bool(use_triangle_contact)
        self.volume_strain_masked = bool(volume_strain_masked)
        self.volume_strain_weight = float(volume_strain_weight)
        self.project_ground = bool(project_ground)
        self.sdf_rest_enabled = bool(sdf_rest_enabled)
        self.sdf_grid_res = int(sdf_grid_res)
        self.sdf_allow_missing = bool(sdf_allow_missing)
        self._context_cache: dict[str, dict] = {}
        self._body_cache: dict[str, dict] = {}
        self._sdf_cache: dict[str, dict | None] = {}
        if not Stage0FinetuneDataset._schema_logged:
            log_feature_schema("stage0_finetune")
            Stage0FinetuneDataset._schema_logged = True

    def __len__(self) -> int:
        return len(self.body_refs)

    def _load_context(self, ref: BodyUnitRef) -> dict:
        key = str(ref.scene_dir)
        if key not in self._context_cache:
            self._context_cache[key] = load_plan_b_context(ref.scene_dir)
        return self._context_cache[key]

    def _load_body(self, ref: BodyUnitRef) -> dict:
        key = str(ref.body_path)
        if key not in self._body_cache:
            self._body_cache[key] = load_plan_b_body(ref.body_path)
        return self._body_cache[key]

    def _load_sdf_rest(self, ref: BodyUnitRef) -> dict | None:
        if not self.sdf_rest_enabled:
            return None
        key = str(ref.body_path)
        if key not in self._sdf_cache:
            sdf_path = body_sdf_rest_npz_path(ref.scene_dir, ref.target.body_kind, ref.target.slot)
            grid = try_load_sdf_rest(sdf_path)
            if grid is None:
                if not self.sdf_allow_missing:
                    raise FileNotFoundError(
                        f"missing rest SDF grid: {sdf_path} "
                        "(run scripts/finetune/stage0/export_sdf_rest.py)"
                    )
                self._sdf_cache[key] = None
            else:
                if int(grid.grid_res) != self.sdf_grid_res:
                    raise ValueError(
                        f"{sdf_path}: grid_res {grid.grid_res} != config {self.sdf_grid_res}"
                    )
                self._sdf_cache[key] = sdf_rest_to_batch_dict(grid)
        return self._sdf_cache[key]

    def __getitem__(self, index: int) -> dict:
        ref = self.body_refs[index]
        target = ref.target
        scene = self._load_context(ref)
        body = self._load_body(ref)

        x = body["pos"]
        v = body["vel"]
        a = body["acc"]
        x_rest = body["rest"]
        material = body["material"]
        edge_index = body["edge_index"] if self.use_static_edges else torch.zeros((0, 2), dtype=torch.long)

        t_min = self.train_start
        t_max = min(self.train_stop, int(x.shape[0]) - self.max_ar_steps - 1)
        if t_max < t_min:
            raise RuntimeError(
                f"{ref.scene_id}/{target.dir_name()}: not enough frames "
                f"for AR (need {self.max_ar_steps + 1}, have {x.shape[0]})"
            )
        rng = random.Random(self.seed + index * 9973)
        t0 = rng.randint(t_min, t_max) if t_max > t_min else t_min

        use_contact = self.use_contact_load and int(scene.get("schema_version", 3)) >= 3
        cloth_pos = scene["cloth_pos"]
        volume_pos = scene["volume_pos"]
        cloth_active = scene["cloth_active"]
        volume_active = scene["volume_active"]
        volume_mat = scene["volume_mat"]

        strain_enabled = target.kind == BodyKind.CLOTH or (
            not self.volume_strain_masked and self.volume_strain_weight > 0.0
        )

        k_steps = self.max_ar_steps
        states = []
        loads = []
        target_acc = []
        target_strains = []
        next_positions = []
        next_velocities = []

        for k in range(k_steps):
            t = t0 + k
            if t + 1 >= x.shape[0]:
                break

            cloth_t = cloth_pos[:, t]
            cloth_tp1 = cloth_pos[:, t + 1]
            cloth_delta = cloth_tp1 - cloth_t
            vol_t = volume_pos[:, t]
            vol_tp1 = volume_pos[:, t + 1]
            vol_delta = vol_tp1 - vol_t

            deform = build_deformable_features_for_target(x[t], v[t], material, target)
            load_f = build_load_features(
                x[t],
                use_contact_load=use_contact,
                target=target,
                ground_top_y=float(scene["ground_top_y"]),
                gap_scale=float(scene["gap_scale"]),
                ground_friction=float(scene["ground_friction"]),
                ground_log_e=float(scene["ground_log_e"]),
                cloth_pos_t=cloth_t,
                cloth_delta_t=cloth_delta,
                cloth_materials=scene["cloth_mat"],
                cloth_active=cloth_active,
                cloth_tris=None,
                cloth_tri_counts=None,
                volume_pos_t=vol_t,
                volume_delta_t=vol_delta,
                volume_materials=volume_mat,
                volume_active=volume_active,
                volume_tris=None,
                volume_tri_counts=None,
                use_triangles=self.use_triangle_contact,
            )
            states.append(deform.unsqueeze(0))
            loads.append(load_f.unsqueeze(0))
            target_acc.append(a[t].unsqueeze(0))
            if strain_enabled and edge_index.numel() > 0:
                target_strains.append(
                    vertex_mean_abs_strain(
                        x[t].unsqueeze(0),
                        x_rest.unsqueeze(0),
                        edge_index,
                    )
                )
            else:
                target_strains.append(x.new_zeros((1, x.shape[1], 1)))
            next_positions.append(x[t + 1].unsqueeze(0))
            next_velocities.append(v[t + 1].unsqueeze(0))

        return {
            "deformable_seq": states,
            "load_seq": loads,
            "target_acc_seq": target_acc,
            "target_strain_seq": target_strains,
            "next_pos_seq": next_positions,
            "next_vel_seq": next_velocities,
            "edge_index": edge_index,
            "x_rest": x_rest.unsqueeze(0),
            "sdf_rest": self._load_sdf_rest(ref),
            "mesh_key": ref.mesh_key,
            "rollout_id": target.rollout_id,
            "target_body_kind": target.body_kind,
            "target_body_slot": target.slot,
            "target_body_type": target.body_kind,
            "strain_enabled": strain_enabled,
            "t0": t0,
            "project_ground": self.project_ground,
            "ground_top_y": float(scene["ground_top_y"]),
        }


def build_datasets(
    data_cfg: dict,
    *,
    max_ar_steps: int = 1,
    seed: int = 42,
    loss_cfg: dict | None = None,
):
    train_refs, test_refs, summary = resolve_train_test_body_refs(data_cfg)
    use_static_edges = bool(data_cfg.get("use_static_edges", True))
    train_start = int(data_cfg.get("train_start", 0))
    train_stop = int(data_cfg.get("train_stop", 209))
    use_contact_load = bool(data_cfg.get("use_contact_load", True))
    use_triangle_contact = bool(data_cfg.get("use_triangle_contact", False))
    vol_strain = parse_volume_strain_cfg(data_cfg, loss_cfg)
    sdf_cfg = parse_sdf_rest_cfg(data_cfg)

    common = dict(
        max_ar_steps=max_ar_steps,
        use_static_edges=use_static_edges,
        use_contact_load=use_contact_load,
        use_triangle_contact=use_triangle_contact,
        volume_strain_masked=vol_strain["masked"],
        volume_strain_weight=vol_strain["weight"],
        project_ground=bool(data_cfg.get("project_ground", True)),
        sdf_rest_enabled=bool(sdf_cfg["enabled"]),
        sdf_grid_res=int(sdf_cfg["grid_res"]),
        sdf_allow_missing=bool(sdf_cfg["allow_missing"]),
    )

    train_ds = Stage0FinetuneDataset(
        train_refs,
        train_start=train_start,
        train_stop=train_stop,
        seed=seed,
        **common,
    )
    test_ds = Stage0FinetuneDataset(
        test_refs,
        train_start=int(data_cfg.get("test_rollout_start", train_start)),
        train_stop=int(data_cfg.get("test_rollout_stop", data_cfg.get("frames_num", 211) - 2)),
        seed=seed + 1,
        **common,
    )
    return train_ds, test_ds, summary


def collate_stage0_batch(items: list[dict]) -> dict:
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

    out = collate_pretrain_batch(items)
    out["target_body_kind"] = [it["target_body_kind"] for it in items]
    out["target_body_slot"] = torch.tensor([int(it["target_body_slot"]) for it in items], dtype=torch.long)
    out["strain_enabled"] = [bool(it.get("strain_enabled", True)) for it in items]
    out["project_ground"] = all(bool(it.get("project_ground", False)) for it in items)
    if all("sdf_rest" in it for it in items):
        out["sdf_rest"] = [it["sdf_rest"] for it in items] if len(items) > 1 else items[0]["sdf_rest"]
    return out


__all__ = [
    "Stage0FinetuneDataset",
    "build_datasets",
    "collate_pretrain_batch",
    "collate_stage0_batch",
]
