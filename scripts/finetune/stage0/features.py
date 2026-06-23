"""Stage0 IPC features mapped to GeoPT Transolver (11D deformable + 12D load + 4D sdf)."""

from __future__ import annotations

import torch

from scripts.finetune.stage0.contact_geom import build_contact_load_batch
from scripts.finetune.stage0.dynamic_body import BodyKind, DynamicBodyRef
from scripts.finetune.stage0.feature_schema import (
    FX_DIM,
    INPUT_DEFORMABLE_DIM,
    LOAD_DIM,
    STAGE0_MAT_DIM,
    STAGE0_SDF_DIM,
    assert_feature_schema,
)
from scripts.pretrain.features import MODEL_OUT_DIM, OUTPUT_DIM

__all__ = [
    "FX_DIM",
    "INPUT_DEFORMABLE_DIM",
    "LOAD_DIM",
    "STAGE0_MAT_DIM",
    "STAGE0_SDF_DIM",
    "MODEL_OUT_DIM",
    "OUTPUT_DIM",
    "deform_load_to_pos_fx",
    "deform_load_sdf_to_pos_fx",
    "assert_feature_schema",
    "canonicalize_scene_cloth",
    "build_deformable_features",
    "build_deformable_features_for_target",
    "load_material_6d_from_cloth",
    "load_material_6d_from_volume",
    "build_load_features_nearest_body",
    "build_load_features_nearest_volume",
    "build_load_features",
    "exclude_target_slot",
]


def canonicalize_scene_cloth(
    x: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    x_rest: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Per-slot cloth center + scale from frame-0 rest positions.

    Prefer ``scene_state.build_scene_dynamic_tracks`` for multi-object scenes.
    """
    center = x_rest.mean(dim=0, keepdim=True)
    scale = (x_rest - center).norm(dim=-1).max().clamp(min=1e-6)
    x_c = (x - center.unsqueeze(0)) / scale
    v_c = v / scale
    a_c = a / scale
    rest_c = (x_rest - center) / scale
    return x_c, v_c, a_c, rest_c, scale


def _mat_block_from_material(material: torch.Tensor, *, body_kind: str | BodyKind) -> torch.Tensor:
    """
    Unified 5D mat: log_k, log_c, mass, dt, friction.

    Raw stored layouts (unchanged in npz):
    - cloth 7D: log10(E), nu, log10(rho), log10(thickness), friction, log10(d_hat), dt
    - volume 6D: log10(E), nu, log10(rho), friction, log10(d_hat), dt
    """
    kind = BodyKind(body_kind) if isinstance(body_kind, str) else body_kind
    log_k = material[0]
    log_c = material[1]
    mass = material[2]
    if kind == BodyKind.VOLUME:
        friction = material[3]
        dt = material[5]
    else:
        friction = material[4]
        dt = material[6]
    return torch.stack([log_k, log_c, mass, dt, friction])


def build_deformable_features(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    material: torch.Tensor,
    *,
    body_kind: str | BodyKind = BodyKind.CLOTH,
) -> torch.Tensor:
    """(N, 11): pos(3) + vel(3) + mat(5). Thickness / body_type are omitted."""
    n = x_t.shape[0]
    mat = _mat_block_from_material(material, body_kind=body_kind).unsqueeze(0).expand(n, -1)
    out = torch.cat((x_t, v_t, mat), dim=-1)
    assert_feature_schema(deformable=out)
    return out


def build_deformable_features_for_target(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    material: torch.Tensor,
    target: DynamicBodyRef,
) -> torch.Tensor:
    return build_deformable_features(x_t, v_t, material, body_kind=target.kind)


def deform_load_to_pos_fx(
    deform: torch.Tensor,
    load: torch.Tensor,
    sdf_feat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert deformable + load (+ optional sdf) to Transolver ``(pos, fx)``."""
    return deform_load_sdf_to_pos_fx(deform, load, sdf_feat)


def deform_load_sdf_to_pos_fx(
    deform: torch.Tensor,
    load: torch.Tensor,
    sdf_feat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = deform[..., :3]
    if sdf_feat is None:
        sdf_feat = deform.new_zeros((*deform.shape[:-1], STAGE0_SDF_DIM))
    fx = torch.cat((deform[..., 3:], load, sdf_feat), dim=-1)
    assert_feature_schema(fx=fx)
    return pos, fx


def load_material_6d_from_cloth(cloth_mat: torch.Tensor) -> torch.Tensor:
    """Map 7D cloth material to 6D load material (matches volume layout)."""
    return torch.stack(
        [
            cloth_mat[0],
            cloth_mat[1],
            cloth_mat[2],
            cloth_mat[4],
            cloth_mat[5],
            cloth_mat[6],
        ],
    )


def load_material_6d_from_volume(volume_mat: torch.Tensor) -> torch.Tensor:
    return volume_mat


def exclude_target_slot(target: DynamicBodyRef | None) -> tuple[int, int]:
    """Return (exclude_cloth_slot, exclude_volume_slot); inactive slot = -1."""
    if target is None:
        return -1, -1
    if target.kind == BodyKind.CLOTH:
        return target.slot, -1
    return -1, target.slot


def build_load_features_nearest_body(
    target_pos: torch.Tensor,
    *,
    exclude_cloth_slot: int = -1,
    exclude_volume_slot: int = -1,
    target_cloth_slot: int | None = None,
    cloth_pos_t: torch.Tensor,
    cloth_delta_t: torch.Tensor,
    cloth_materials: torch.Tensor,
    cloth_active: torch.Tensor,
    volume_pos_t: torch.Tensor,
    volume_delta_t: torch.Tensor,
    volume_materials: torch.Tensor,
    volume_active: torch.Tensor,
) -> torch.Tensor:
    """
    12D load per target point from the nearest **other** dynamic body.

    Legacy ``target_cloth_slot`` maps to ``exclude_cloth_slot``.
    """
    if target_cloth_slot is not None and exclude_cloth_slot < 0:
        exclude_cloth_slot = int(target_cloth_slot)

    n = target_pos.shape[0]
    centers: list[torch.Tensor] = []
    deltas: list[torch.Tensor] = []
    mats: list[torch.Tensor] = []

    for v in range(volume_pos_t.shape[0]):
        if v == exclude_volume_slot or float(volume_active[v]) <= 0.5:
            continue
        centers.append(volume_pos_t[v].mean(dim=0))
        deltas.append(volume_delta_t[v].mean(dim=0))
        mats.append(load_material_6d_from_volume(volume_materials[v]))

    for c in range(cloth_pos_t.shape[0]):
        if c == exclude_cloth_slot or float(cloth_active[c]) <= 0.5:
            continue
        centers.append(cloth_pos_t[c].mean(dim=0))
        deltas.append(cloth_delta_t[c].mean(dim=0))
        mats.append(load_material_6d_from_cloth(cloth_materials[c]))

    if not centers:
        out = target_pos.new_zeros((n, LOAD_DIM))
        assert_feature_schema(load=out)
        return out

    body_centers = torch.stack(centers, dim=0)
    body_deltas = torch.stack(deltas, dim=0)
    body_mats = torch.stack(mats, dim=0)

    diff = target_pos.unsqueeze(1) - body_centers.unsqueeze(0)
    nearest = diff.pow(2).sum(dim=-1).argmin(dim=1)
    load_kin = torch.cat((body_centers[nearest], body_deltas[nearest]), dim=-1)
    load_mat = body_mats[nearest]
    out = torch.cat((load_kin, load_mat), dim=-1)
    assert_feature_schema(load=out)
    return out


def build_load_features_nearest_volume(
    cloth_pos: torch.Tensor,
    volume_pos_t: torch.Tensor,
    volume_delta_t: torch.Tensor,
    volume_materials: torch.Tensor,
    volume_active: torch.Tensor,
) -> torch.Tensor:
    """Legacy wrapper: nearest volume only (no other cloth)."""
    n_cloth = 0
    cloth_pos_t = cloth_pos.new_zeros((n_cloth, 0, 3))
    cloth_delta_t = cloth_pos.new_zeros((n_cloth, 0, 3))
    cloth_materials = cloth_pos.new_zeros((n_cloth, 7))
    cloth_active = cloth_pos.new_zeros((n_cloth,))
    return build_load_features_nearest_body(
        cloth_pos,
        exclude_cloth_slot=-1,
        cloth_pos_t=cloth_pos_t,
        cloth_delta_t=cloth_delta_t,
        cloth_materials=cloth_materials,
        cloth_active=cloth_active,
        volume_pos_t=volume_pos_t,
        volume_delta_t=volume_delta_t,
        volume_materials=volume_materials,
        volume_active=volume_active,
    )


def build_load_features(
    target_pos: torch.Tensor,
    *,
    use_contact_load: bool,
    target: DynamicBodyRef | None = None,
    exclude_cloth_slot: int = -1,
    exclude_volume_slot: int = -1,
    target_cloth_slot: int | None = None,
    ground_top_y: float,
    gap_scale: float,
    ground_friction: float,
    ground_log_e: float,
    cloth_pos_t: torch.Tensor,
    cloth_delta_t: torch.Tensor,
    cloth_materials: torch.Tensor,
    cloth_active: torch.Tensor,
    cloth_tris: torch.Tensor | None,
    cloth_tri_counts: torch.Tensor | None,
    volume_pos_t: torch.Tensor,
    volume_delta_t: torch.Tensor,
    volume_materials: torch.Tensor,
    volume_active: torch.Tensor,
    volume_tris: torch.Tensor | None,
    volume_tri_counts: torch.Tensor | None,
    use_triangles: bool = True,
) -> torch.Tensor:
    if target is not None:
        exclude_cloth_slot, exclude_volume_slot = exclude_target_slot(target)
    elif target_cloth_slot is not None:
        exclude_cloth_slot = int(target_cloth_slot)

    if use_contact_load:
        out = build_contact_load_batch(
            target_pos,
            exclude_cloth_slot=exclude_cloth_slot,
            exclude_volume_slot=exclude_volume_slot,
            ground_top_y=ground_top_y,
            gap_scale=gap_scale,
            ground_friction=ground_friction,
            ground_log_e=ground_log_e,
            cloth_pos_t=cloth_pos_t,
            cloth_delta_t=cloth_delta_t,
            cloth_materials=cloth_materials,
            cloth_active=cloth_active,
            cloth_tris=cloth_tris,
            cloth_tri_counts=cloth_tri_counts,
            volume_pos_t=volume_pos_t,
            volume_delta_t=volume_delta_t,
            volume_materials=volume_materials,
            volume_active=volume_active,
            volume_tris=volume_tris,
            volume_tri_counts=volume_tri_counts,
            use_triangles=use_triangles,
        )
    else:
        out = build_load_features_nearest_body(
            target_pos,
            exclude_cloth_slot=exclude_cloth_slot,
            exclude_volume_slot=exclude_volume_slot,
            cloth_pos_t=cloth_pos_t,
            cloth_delta_t=cloth_delta_t,
            cloth_materials=cloth_materials,
            cloth_active=cloth_active,
            volume_pos_t=volume_pos_t,
            volume_delta_t=volume_delta_t,
            volume_materials=volume_materials,
            volume_active=volume_active,
        )
    assert_feature_schema(load=out)
    return out
