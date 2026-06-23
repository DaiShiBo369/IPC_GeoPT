"""Stage0 Transolver forward path with rest SDF features (phi + unit normal)."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch

from scripts.finetune.stage0.feature_schema import (
    FX_DIM,
    INPUT_DEFORMABLE_DIM,
    LOAD_DIM,
    STAGE0_SDF_DIM,
)
from scripts.finetune.stage0.features import deform_load_sdf_to_pos_fx
from scripts.finetune.stage0.sdf_rest import SdfRestGrid, sample_sdf_rest_features, sdf_rest_to_batch_dict
from scripts.pretrain.features import MODEL_OUT_DIM, OUTPUT_DIM
from scripts.pretrain.normalizers import Normalizer

# fx split: vel(3)+mat(5)=8, then load(12)+sdf(4)=16
_FX_DEFORM_TAIL = INPUT_DEFORMABLE_DIM - 3
_FX_LOAD_SDF_TAIL = LOAD_DIM + STAGE0_SDF_DIM

_current_sdf_rest_batch: ContextVar[list[SdfRestGrid | dict[str, Any]] | None] = ContextVar(
    "stage0_current_sdf_rest_batch",
    default=None,
)

_patches_applied = False


def build_stage0_normalizers(device: torch.device) -> dict:
    normalizers = {"points": {}, "edges": {}}
    normalizers["points"]["current_deformable_0"] = Normalizer(
        size=INPUT_DEFORMABLE_DIM,
        name="current_deformable_0",
        device=str(device),
    )
    normalizers["points"]["load_0"] = Normalizer(
        size=LOAD_DIM + STAGE0_SDF_DIM,
        name="load_0",
        device=str(device),
    )
    normalizers["points"]["target_deformable_0"] = Normalizer(
        size=MODEL_OUT_DIM,
        name="target_deformable_0",
        device=str(device),
    )
    normalizers["edges"]["current_deformable_0"] = Normalizer(
        size=1,
        name="current_deformable_0_edges",
        device=str(device),
    )
    return normalizers


def normalize_stage0_pos_fx(
    pos: torch.Tensor,
    fx: torch.Tensor,
    normalizers: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    deform_equiv = torch.cat((pos, fx[..., :_FX_DEFORM_TAIL]), dim=-1)
    load_equiv = fx[..., _FX_DEFORM_TAIL:]
    n_deform = normalizers["points"]["current_deformable_0"](deform_equiv)
    n_load = normalizers["points"]["load_0"](load_equiv)
    n_pos = n_deform[..., :3]
    n_fx = torch.cat((n_deform[..., 3:], n_load), dim=-1)
    return n_pos, n_fx


def _coerce_sdf_grid(sdf_rest: SdfRestGrid | dict[str, Any], device: torch.device) -> SdfRestGrid:
    if isinstance(sdf_rest, SdfRestGrid):
        if sdf_rest.sdf.device != device:
            return SdfRestGrid(
                sdf=sdf_rest.sdf.to(device),
                origin=sdf_rest.origin.to(device),
                voxel_size=sdf_rest.voxel_size,
                grid_res=sdf_rest.grid_res,
                body_kind=sdf_rest.body_kind,
                normalize_phi=sdf_rest.normalize_phi,
                phi_clip=sdf_rest.phi_clip,
            )
        return sdf_rest
    sdf = sdf_rest["sdf"]
    if not isinstance(sdf, torch.Tensor):
        sdf = torch.as_tensor(sdf)
    origin = sdf_rest["origin"]
    if not isinstance(origin, torch.Tensor):
        origin = torch.as_tensor(origin)
    return SdfRestGrid(
        sdf=sdf.to(device),
        origin=origin.to(device, dtype=sdf.dtype),
        voxel_size=float(sdf_rest["voxel_size"]),
        grid_res=int(sdf_rest["grid_res"]),
        body_kind=str(sdf_rest.get("body_kind", "")),
        normalize_phi=bool(sdf_rest.get("normalize_phi", False)),
        phi_clip=float(sdf_rest.get("phi_clip", 2.0)),
    )


def _batch_sdf_grids_from_batch(batch: dict | None) -> list[SdfRestGrid | dict[str, Any]] | None:
    if batch is None:
        return _current_sdf_rest_batch.get()
    sdf_rest = batch.get("sdf_rest")
    if sdf_rest is None:
        return None
    if isinstance(sdf_rest, list):
        return sdf_rest
    return [sdf_rest]


def _sdf_feat_for_pos(pos: torch.Tensor, grids: list[SdfRestGrid | dict[str, Any]] | None) -> torch.Tensor:
    if grids is None:
        return pos.new_zeros((*pos.shape[:-1], STAGE0_SDF_DIM))
    if pos.ndim == 2:
        grid = _coerce_sdf_grid(grids[0], pos.device)
        return sample_sdf_rest_features(grid, pos)
    if pos.ndim == 3:
        if len(grids) != pos.shape[0]:
            raise ValueError(f"sdf_rest batch ({len(grids)}) != pos batch ({pos.shape[0]})")
        feats = []
        for b, grid_raw in enumerate(grids):
            grid = _coerce_sdf_grid(grid_raw, pos.device)
            feats.append(sample_sdf_rest_features(grid, pos[b]))
        return torch.stack(feats, dim=0)
    raise ValueError(f"unsupported pos shape {tuple(pos.shape)}")


def stage0_forward_out(
    net: torch.nn.Module,
    deform: torch.Tensor,
    load: torch.Tensor,
    normalizers: dict,
    *,
    precision=None,
) -> torch.Tensor:
    from contextlib import nullcontext

    grids = _current_sdf_rest_batch.get()
    sdf_feat = _sdf_feat_for_pos(deform[..., :3], grids)
    pos, fx = deform_load_sdf_to_pos_fx(deform, load, sdf_feat)
    n_pos, n_fx = normalize_stage0_pos_fx(pos, fx, normalizers)
    ctx = precision.autocast() if precision is not None else nullcontext()
    with ctx:
        out = net(n_pos, n_fx)
    return normalizers["points"]["target_deformable_0"].inverse(out)


def stage0_forward_pred_acc(
    net: torch.nn.Module,
    deform: torch.Tensor,
    load: torch.Tensor,
    normalizers: dict,
    *,
    noise_sigma: float,
    precision=None,
) -> torch.Tensor:
    pos = deform[..., :3]
    sigma = float(noise_sigma)
    noisy_pos = pos if sigma <= 0.0 else pos + torch.randn_like(pos) * sigma
    noisy_deform = torch.cat((noisy_pos, deform[..., 3:]), dim=-1)
    pred_full = stage0_forward_out(
        net,
        noisy_deform,
        load,
        normalizers,
        precision=precision,
    )
    return pred_full[..., :OUTPUT_DIM]


def stage0_forward_acc(
    net: torch.nn.Module,
    deform: torch.Tensor,
    load: torch.Tensor,
    normalizers: dict,
    *,
    sdf_rest: SdfRestGrid | dict[str, Any] | list | None = None,
) -> torch.Tensor:
    if sdf_rest is None:
        pred_full = stage0_forward_out(net, deform, load, normalizers)
        return pred_full[..., :OUTPUT_DIM]
    grids = sdf_rest if isinstance(sdf_rest, list) else [sdf_rest]
    with stage0_sdf_rest_context(grids):
        pred_full = stage0_forward_out(net, deform, load, normalizers)
    return pred_full[..., :OUTPUT_DIM]


def stage0_accumulate_normalizers(batch: dict, normalizers: dict, device: torch.device) -> None:
    from scripts.pretrain.train import _accumulate_edge_normalizer

    deform = batch["deformable_seq"][0].to(device)
    load = batch["load_seq"][0].to(device)
    target_acc = batch["target_acc_seq"][0].to(device)
    target_strain = batch["target_strain_seq"][0].to(device)
    target_full = torch.cat((target_acc, target_strain), dim=-1)

    grids = _batch_sdf_grids_from_batch(batch)
    if grids is not None:
        sdf_feat = _sdf_feat_for_pos(deform[..., :3], grids)
        load = torch.cat((load, sdf_feat), dim=-1)

    normalizers["points"]["current_deformable_0"](deform, accumulate=True)
    normalizers["points"]["load_0"](load, accumulate=True)
    normalizers["points"]["target_deformable_0"](target_full, accumulate=True)
    _accumulate_edge_normalizer(deform, batch["edge_index"], normalizers, device)


@contextmanager
def stage0_sdf_rest_context(grids: list[SdfRestGrid | dict[str, Any]] | None):
    token = _current_sdf_rest_batch.set(grids)
    try:
        yield
    finally:
        _current_sdf_rest_batch.reset(token)


def _wrap_run_ar_batch(orig_fn):
    def _run_ar_batch(net, batch, normalizers, criterion, loss_cfg, hp, ar_cfg, **kwargs):
        grids = _batch_sdf_grids_from_batch(batch)
        if grids is None:
            return orig_fn(net, batch, normalizers, criterion, loss_cfg, hp, ar_cfg, **kwargs)
        with stage0_sdf_rest_context(grids):
            return orig_fn(net, batch, normalizers, criterion, loss_cfg, hp, ar_cfg, **kwargs)

    return _run_ar_batch


def load_stage0_saved_normalizers(
    assets_root: Path,
    model_name: str,
    version: str,
    device: torch.device,
) -> dict:
    normalizers = build_stage0_normalizers(device)
    norm_dir = Path(assets_root) / "normalizers"
    for group, items in normalizers.items():
        for key, norm in items.items():
            path = norm_dir / f"{model_name}_pretrain_{group}_{key}_{version}.pth"
            if not path.is_file():
                raise FileNotFoundError(f"normalizer not found: {path}")
            norm.load_variable(path)
    return normalizers


def apply_stage0_forward_patches(*, enabled: bool = True) -> None:
    global _patches_applied
    if _patches_applied or not enabled:
        return
    import scripts.pretrain.train as pt

    pt._forward_out = stage0_forward_out
    pt._forward_pred_acc = stage0_forward_pred_acc
    pt._accumulate_normalizers = stage0_accumulate_normalizers
    pt._run_ar_batch = _wrap_run_ar_batch(pt._run_ar_batch)
    _patches_applied = True


def load_sdf_rest_for_body(body_path, scene_dir, *, device: torch.device | None = None) -> dict[str, Any] | None:
    from pathlib import Path

    from scripts.finetune.stage0.plan_b_layout import body_sdf_rest_npz_path
    from scripts.finetune.stage0.sdf_rest import try_load_sdf_rest

    body_path = Path(body_path)
    data = __import__("numpy").load(body_path)
    kind_raw = data["body_kind"]
    kind = str(kind_raw.reshape(-1)[0]) if kind_raw.dtype.kind in "SU" else str(kind_raw.item())
    slot = int(data["slot"])
    sdf_path = body_sdf_rest_npz_path(scene_dir, kind, slot)
    grid = try_load_sdf_rest(sdf_path, device=device)
    if grid is None:
        return None
    return sdf_rest_to_batch_dict(grid)


__all__ = [
    "FX_DIM",
    "apply_stage0_forward_patches",
    "build_stage0_normalizers",
    "load_sdf_rest_for_body",
    "load_stage0_saved_normalizers",
    "normalize_stage0_pos_fx",
    "stage0_forward_acc",
    "stage0_forward_out",
    "stage0_sdf_rest_context",
]
