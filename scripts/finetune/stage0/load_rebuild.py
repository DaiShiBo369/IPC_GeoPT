"""Rebuild stage0 contact load features from current AR state (train/eval parity)."""

from __future__ import annotations

import torch

from scripts.finetune.stage0.dynamic_body import BodyKind, DynamicBodyRef
from scripts.finetune.stage0.features import build_load_features


def _stack_contact_ctx(name: str, items: list[dict], step_k: int) -> torch.Tensor:
    return torch.stack([it["contact_ctx_seq"][step_k][name] for it in items], dim=0)


def _contact_ctx_at(batch: dict, sample_b: int, step_k: int) -> dict:
    seq = batch["contact_ctx_seq"]
    if seq and isinstance(seq[0], list):
        return seq[sample_b][step_k]
    return seq[step_k]


def _contact_scene_at(batch: dict, sample_b: int) -> dict:
    scene = batch["contact_scene"]
    if isinstance(scene, list):
        return scene[sample_b]
    return scene


def rebuild_stage0_load_batch(
    batch: dict,
    step_k: int,
    target_pos: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Build per-vertex load from *target_pos* and frozen GT context bodies at ``t0 + step_k``.

    ``target_pos``: ``(B, N, 3)`` or ``(N, 3)``.
    Returns ``(B, N, 12)`` on *device*.
    """
    scene = _contact_scene_at(batch, 0)
    if target_pos.ndim == 2:
        target_pos = target_pos.unsqueeze(0)
    batch_size = target_pos.shape[0]

    loads: list[torch.Tensor] = []
    for b in range(batch_size):
        ctx = _contact_ctx_at(batch, b, step_k)
        scene = _contact_scene_at(batch, b)
        kind = batch["target_body_kind"]
        slot_raw = batch["target_body_slot"]
        if isinstance(kind, (list, tuple)):
            kind_b = kind[b]
        elif isinstance(kind, torch.Tensor):
            kind_b = str(kind[b].item()) if kind.ndim > 0 else str(kind.item())
        else:
            kind_b = str(kind)
        if isinstance(slot_raw, torch.Tensor):
            slot = int(slot_raw[b].item()) if slot_raw.ndim > 0 else int(slot_raw.item())
        else:
            slot = int(slot_raw)
        target = DynamicBodyRef(BodyKind(kind_b), slot)

        gy = batch["ground_top_y"]
        if isinstance(gy, torch.Tensor):
            gy_b = float(gy[b].item()) if gy.numel() > 1 else float(gy.reshape(-1)[0].item())
        else:
            gy_b = float(gy)

        load_b = build_load_features(
            target_pos[b],
            use_contact_load=bool(scene["use_contact_load"]),
            target=target,
            ground_top_y=gy_b,
            gap_scale=float(scene["gap_scale"]),
            ground_friction=float(scene["ground_friction"]),
            ground_log_e=float(scene["ground_log_e"]),
            cloth_pos_t=ctx["cloth_pos_t"].to(device, non_blocking=True),
            cloth_delta_t=ctx["cloth_delta_t"].to(device, non_blocking=True),
            cloth_materials=scene["cloth_mat"].to(device, non_blocking=True),
            cloth_active=scene["cloth_active"].to(device, non_blocking=True),
            cloth_tris=scene.get("cloth_tris"),
            cloth_tri_counts=scene.get("cloth_tri_counts"),
            volume_pos_t=ctx["volume_pos_t"].to(device, non_blocking=True),
            volume_delta_t=ctx["volume_delta_t"].to(device, non_blocking=True),
            volume_materials=scene["volume_mat"].to(device, non_blocking=True),
            volume_active=scene["volume_active"].to(device, non_blocking=True),
            volume_tris=scene.get("volume_tris"),
            volume_tri_counts=scene.get("volume_tri_counts"),
            use_triangles=bool(scene["use_triangle_contact"]),
        )
        loads.append(load_b.unsqueeze(0))

    return torch.cat(loads, dim=0)


__all__ = ["rebuild_stage0_load_batch"]
