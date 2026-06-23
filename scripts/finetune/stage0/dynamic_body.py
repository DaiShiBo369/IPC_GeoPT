"""Dynamic-body target abstraction for stage0 multi-body IPC scenes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.finetune.stage0.static_edges import build_static_knn_edges


class BodyKind(str, Enum):
    CLOTH = "cloth"
    VOLUME = "volume"


@dataclass(frozen=True)
class DynamicBodyRef:
    """One simulating deformable body eligible as AR target (never ground/static)."""

    kind: BodyKind
    slot: int

    @property
    def body_kind(self) -> str:
        return self.kind.value

    @property
    def rollout_id(self) -> int:
        return int(self.slot)

    def dir_name(self) -> str:
        return f"{self.kind.value}{self.slot:03d}"

    def matches(self, other: DynamicBodyRef | None) -> bool:
        return other is not None and self.kind == other.kind and self.slot == other.slot

    def is_active(self, scene: dict) -> bool:
        key = f"{self.kind.value}_active"
        active = scene[key]
        return float(active[self.slot]) > 0.5


def list_dynamic_bodies(scene: dict) -> list[DynamicBodyRef]:
    """All active cloth + volume instances; excludes ground and inactive slots."""
    refs: list[DynamicBodyRef] = []
    n_cloth = int(scene.get("n_cloth", 0))
    n_volume = int(scene.get("n_volume", 0))
    for c in range(n_cloth):
        ref = DynamicBodyRef(BodyKind.CLOTH, c)
        if ref.is_active(scene):
            refs.append(ref)
    for v in range(n_volume):
        ref = DynamicBodyRef(BodyKind.VOLUME, v)
        if ref.is_active(scene):
            refs.append(ref)
    return refs


def parse_dynamic_body_ref(kind: str, slot: int) -> DynamicBodyRef:
    return DynamicBodyRef(BodyKind(str(kind)), int(slot))


def target_tracks(scene: dict, target: DynamicBodyRef) -> dict[str, torch.Tensor]:
    """Canonical pos/vel/acc/rest/material for one dynamic target body."""
    if target.kind == BodyKind.CLOTH:
        return {
            "pos": scene["cloth_pos"][target.slot],
            "vel": scene["cloth_vel"][target.slot],
            "acc": scene["cloth_acc"][target.slot],
            "rest": scene["cloth_rest"][target.slot],
            "material": scene["cloth_mat"][target.slot],
        }
    return {
        "pos": scene["volume_pos"][target.slot],
        "vel": scene["volume_vel"][target.slot],
        "acc": scene["volume_acc"][target.slot],
        "rest": scene["volume_rest"][target.slot],
        "material": scene["volume_mat"][target.slot],
    }


def target_edge_index(
    target: DynamicBodyRef,
    scene_data: dict[str, np.ndarray],
    *,
    use_static_edges: bool,
    volume_knn_k: int = 6,
) -> torch.Tensor:
    """Rest connectivity for strain: cloth rest edges or volume KNN on rest positions."""
    if not use_static_edges:
        return torch.zeros((0, 2), dtype=torch.long)
    if target.kind == BodyKind.CLOTH:
        from scripts.pretrain.static_edges import to_edge_index_e2

        rest_edges = np.asarray(scene_data["cloth_rest_edges"][target.slot], dtype=np.int64)
        counts = int(scene_data["cloth_rest_edge_counts"][target.slot])
        if counts <= 0:
            return torch.zeros((0, 2), dtype=torch.long)
        return to_edge_index_e2(torch.from_numpy(rest_edges[:counts].copy()))
    # Volume: KNN on frame-0 rest positions (no stored rest edges in scene.npz).
    rest = np.asarray(scene_data["volume_pos"][target.slot, 0], dtype=np.float64)
    edges = build_static_knn_edges(rest, k=volume_knn_k)
    if edges.size == 0:
        return torch.zeros((0, 2), dtype=torch.long)
    return torch.from_numpy(edges.copy()).long()


def rollout_ref_dict(
    scene_id: str,
    mesh_key: str,
    scene_path: Path | str,
    target: DynamicBodyRef,
    *,
    body_path: Path | str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "scene_id": scene_id,
        "mesh_key": mesh_key,
        "mesh_id": mesh_key,
        "rollout_id": target.rollout_id,
        "body_kind": target.body_kind,
        "target_kind": target.body_kind,
        "target_slot": target.slot,
        "cloth_slot": target.slot if target.kind == BodyKind.CLOTH else None,
        "volume_slot": target.slot if target.kind == BodyKind.VOLUME else None,
        "scene_path": Path(scene_path),
    }
    if body_path is not None:
        out["body_path"] = Path(body_path)
    return out
