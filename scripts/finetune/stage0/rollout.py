"""Stage0 IPC scene rollout for finetune eval (autoregressive target body, GT context)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from scripts.finetune.stage0.dynamic_body import BodyKind, DynamicBodyRef, target_edge_index, target_tracks
from scripts.finetune.stage0.features import (
    build_deformable_features_for_target,
    build_load_features,
    build_load_features_nearest_body,
    exclude_target_slot,
)
from scripts.finetune.stage0.forward import load_sdf_rest_for_body, stage0_forward_acc
from scripts.finetune.stage0.plan_b_layout import body_npz_path
from scripts.finetune.stage0.scene_state import (
    is_plan_b_scene_dir,
    load_plan_b_body,
    load_scene_for_rollout,
    resolve_scene_dir,
)
from scripts.pretrain.kinematics import integrate_state
from scripts.pretrain.rollout import (
    build_transolver_args,
    load_saved_normalizers,
)
from scripts.pretrain.static_edges import subsample_edge_index, subsample_vertex_indices, to_edge_index_e2


class ProgressUpdater(Protocol):
    def update(self, n: int = 1) -> None: ...
    def set_postfix_str(self, s: str, *, refresh: bool = True) -> None: ...


CONTEXT_GT_PIN = "gt_pin"
CONTEXT_SCENE_COUPLED = "scene_coupled"


def parse_rollout_context_mode(data_cfg: dict) -> str:
    mode = str(
        data_cfg.get(
            "rollout_context_mode",
            data_cfg.get("eval_rollout_context", CONTEXT_GT_PIN),
        )
    )
    if mode not in (CONTEXT_GT_PIN, CONTEXT_SCENE_COUPLED):
        raise ValueError(f"unknown rollout_context_mode={mode!r}")
    return mode


class SceneRolloutContext:
    """
    Maintain predicted cloth positions for non-target bodies during AR rollout.

    ``gt_pin``: always use GT cloth positions/deltas from the scene.
    ``scene_coupled``: non-target active cloth slots use rolling predictions.
    Volume slots always follow GT kinematics.
    """

    def __init__(self, scene: dict, target: DynamicBodyRef, *, mode: str = CONTEXT_GT_PIN):
        self.scene = scene
        self.target = target
        self.mode = mode
        self._cloth_pos: torch.Tensor | None = None
        self._cloth_prev: torch.Tensor | None = None

    def reset(self, t: int, device: torch.device) -> None:
        cloth = self.scene["cloth_pos"][:, t].to(device, non_blocking=True)
        self._cloth_pos = cloth.clone()
        if t > 0:
            prev = self.scene["cloth_pos"][:, t - 1].to(device, non_blocking=True)
        else:
            prev = cloth.clone()
        self._cloth_prev = prev.clone()

    def cloth_for_load(self, t: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        gt_t = self.scene["cloth_pos"][:, t].to(device, non_blocking=True)
        if t > 0:
            gt_prev = self.scene["cloth_pos"][:, t - 1].to(device, non_blocking=True)
        else:
            gt_prev = gt_t.clone()
        gt_delta = gt_t - gt_prev

        if self.mode == CONTEXT_GT_PIN or self._cloth_pos is None:
            return gt_t, gt_delta

        cloth_active = self.scene["cloth_active"]
        pos = gt_t.clone()
        delta = gt_delta.clone()
        for j in range(pos.shape[0]):
            if float(cloth_active[j].item()) < 0.5:
                continue
            if self.target.kind == BodyKind.CLOTH and j == self.target.slot:
                continue
            if self._cloth_pos is not None:
                pos[j] = self._cloth_pos[j]
            if self._cloth_prev is not None:
                delta[j] = self._cloth_pos[j] - self._cloth_prev[j]
        return pos, delta

    def advance(self, target_pos: torch.Tensor, t: int, device: torch.device) -> None:
        if self.mode == CONTEXT_GT_PIN:
            return
        if self._cloth_pos is None:
            self.reset(t, device)
        self._cloth_prev = self._cloth_pos.clone()
        if self.target.kind == BodyKind.CLOTH:
            slot = self.target.slot
            n = min(target_pos.shape[0], self._cloth_pos[slot].shape[0])
            self._cloth_pos[slot, :n] = target_pos[:n].detach()


def load_scene_arrays(scene_path: Path) -> dict:
    """Load scene context for eval helpers (Plan-B or legacy)."""
    scene = load_scene_for_rollout(scene_path)
    return scene


def prepare_stage0_target_pack(
    scene_loc: Path | str,
    target: DynamicBodyRef,
    *,
    sample_num: int | None = None,
    seed: int = 0,
    index: int = 0,
    use_static_edges: bool = True,
    use_contact_load: bool = False,
    use_triangle_contact: bool = False,
    project_ground: bool | None = None,
    rollout_context_mode: str | None = None,
    body_path: Path | None = None,
) -> dict[str, Any]:
    """Build rollout tensors for one dynamic target body."""
    scene_dir = resolve_scene_dir(scene_loc)
    scene = load_scene_for_rollout(scene_dir)
    dt = float(scene["dt"])
    scale = scene["scale"]

    if is_plan_b_scene_dir(scene_dir):
        body_path = body_path or body_npz_path(scene_dir, target.body_kind, target.slot)
        body = load_plan_b_body(body_path)
        x = body["pos"]
        v = body["vel"]
        a = body["acc"]
        x_rest = body["rest"]
        material = body["material"]
        edge_index = body["edge_index"] if use_static_edges else torch.zeros((0, 2), dtype=torch.long)
    else:
        data = np.load(scene_dir / "scene.npz", allow_pickle=False)
        scene_data = {k: data[k] for k in data.files}
        tracks = target_tracks(scene, target)
        x = tracks["pos"]
        v = tracks["vel"]
        a = tracks["acc"]
        x_rest = tracks["rest"]
        material = tracks["material"]
        edge_index = target_edge_index(target, scene_data, use_static_edges=use_static_edges)

    n_verts = x.shape[1]
    vert_idx = None
    if sample_num is not None and 0 < sample_num < n_verts:
        g = torch.Generator()
        g.manual_seed(seed + index + target.slot * 17 + (100 if target.kind.value == "volume" else 0))
        vert_idx = subsample_vertex_indices(n_verts, sample_num, g)

        def _take_vert(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.ndim == 3:
                return tensor[:, vert_idx]
            if tensor.ndim == 2:
                return tensor[vert_idx]
            return tensor

        x = _take_vert(x)
        v = _take_vert(v)
        a = _take_vert(a)
        x_rest = _take_vert(x_rest.unsqueeze(0)).squeeze(0)
        if edge_index.numel() > 0:
            edge_index = subsample_edge_index(edge_index, vert_idx, num_vertices=n_verts)

    exclude_cloth, exclude_vol = exclude_target_slot(target)
    use_contact = bool(use_contact_load) and int(scene.get("schema_version", 2)) >= 3
    if project_ground is None:
        project_ground = False

    ctx_mode = rollout_context_mode if rollout_context_mode is not None else parse_rollout_context_mode({})

    sdf_rest = None
    if is_plan_b_scene_dir(scene_dir):
        sdf_rest = load_sdf_rest_for_body(body_path or body_npz_path(scene_dir, target.body_kind, target.slot), scene_dir)

    return {
        "x": x,
        "v": v,
        "a": a,
        "x_rest": x_rest,
        "scale": scale,
        "scene": scene,
        "material": material,
        "target": target,
        "target_body_kind": target.body_kind,
        "target_body_slot": target.slot,
        "cloth_slot": target.slot if target.kind.value == "cloth" else None,
        "volume_slot": target.slot if target.kind.value == "volume" else None,
        "exclude_cloth_slot": exclude_cloth,
        "exclude_volume_slot": exclude_vol,
        "edge_index": edge_index,
        "dt": dt,
        "vert_idx": vert_idx,
        "use_contact_load": use_contact,
        "use_triangle_contact": bool(use_triangle_contact),
        "project_ground": bool(project_ground),
        "rollout_context_mode": ctx_mode,
        "sdf_rest": sdf_rest,
    }


def prepare_stage0_cloth_pack(
    scene_loc: Path | str,
    cloth_slot: int,
    *,
    cloth_sample_num: int | None = None,
    sample_num: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Legacy wrapper for cloth-only baseline."""
    from scripts.finetune.stage0.dynamic_body import BodyKind

    sn = sample_num if sample_num is not None else cloth_sample_num
    return prepare_stage0_target_pack(
        scene_loc,
        DynamicBodyRef(BodyKind.CLOTH, cloth_slot),
        sample_num=sn,
        **kwargs,
    )


@torch.no_grad()
def autoregressive_stage0_trajectory(
    net: torch.nn.Module,
    pack: dict[str, Any],
    normalizers: dict,
    *,
    start_t: int = 0,
    num_steps: int | None = None,
    device: torch.device,
    pbar: ProgressUpdater | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(pred_x, gt_x, pred_v, gt_v)`` each ``(T, N, 3)`` on *device*."""
    net.eval()
    scene = pack["scene"]
    x_gt = pack["x"].to(device, non_blocking=True)
    v_gt = pack["v"].to(device, non_blocking=True)
    material = pack["material"].to(device, non_blocking=True)
    target: DynamicBodyRef = pack["target"]
    cloth_active = scene["cloth_active"]
    cloth_materials = scene["cloth_mat"]
    volume_pos = scene["volume_pos"].to(device, non_blocking=True)
    volume_mat = scene["volume_mat"].to(device, non_blocking=True)
    volume_active = scene["volume_active"].to(device, non_blocking=True)
    use_contact = bool(pack.get("use_contact_load", False)) and int(scene.get("schema_version", 2)) >= 3
    use_triangles = bool(pack.get("use_triangle_contact", True))
    context_mode = str(pack.get("rollout_context_mode", "gt_pin"))
    scene_ctx = SceneRolloutContext(scene, target, mode=context_mode) if use_contact else None

    t_end = x_gt.shape[0] - 1
    if num_steps is None:
        num_steps = t_end - start_t
    num_steps = min(int(num_steps), t_end - start_t)

    state = build_deformable_features_for_target(x_gt[start_t], v_gt[start_t], material, target).to(device)
    if scene_ctx is not None:
        scene_ctx.reset(start_t, device)
    pred_positions = [state[..., :3]]
    pred_velocities = [state[..., 3:6]]
    gt_positions = [x_gt[start_t]]
    gt_velocities = [v_gt[start_t]]

    for step in range(num_steps):
        t = start_t + step

        if scene_ctx is not None:
            cloth_t, cloth_delta = scene_ctx.cloth_for_load(t, device)
        else:
            cloth_t = scene["cloth_pos"][:, t].to(device, non_blocking=True)
            cloth_tp1 = scene["cloth_pos"][:, t + 1].to(device, non_blocking=True)
            cloth_delta = cloth_tp1 - cloth_t

        vol_t = volume_pos[:, t]
        vol_tp1 = volume_pos[:, t + 1]
        vol_delta = vol_tp1 - vol_t

        if use_contact:
            load = build_load_features(
                state[..., :3],
                use_contact_load=True,
                target=target,
                ground_top_y=float(scene["ground_top_y"]),
                gap_scale=float(scene["gap_scale"]),
                ground_friction=float(scene["ground_friction"]),
                ground_log_e=float(scene["ground_log_e"]),
                cloth_pos_t=cloth_t,
                cloth_delta_t=cloth_delta,
                cloth_materials=cloth_materials.to(device),
                cloth_active=cloth_active.to(device),
                cloth_tris=None,
                cloth_tri_counts=None,
                volume_pos_t=vol_t,
                volume_delta_t=vol_delta,
                volume_materials=volume_mat,
                volume_active=volume_active,
                volume_tris=None,
                volume_tri_counts=None,
                use_triangles=use_triangles,
            ).unsqueeze(0)
        else:
            load = build_load_features_nearest_body(
                state[..., :3],
                exclude_cloth_slot=int(pack.get("exclude_cloth_slot", -1)),
                exclude_volume_slot=int(pack.get("exclude_volume_slot", -1)),
                cloth_pos_t=cloth_t,
                cloth_delta_t=cloth_delta,
                cloth_materials=cloth_materials.to(device),
                cloth_active=cloth_active.to(device),
                volume_pos_t=vol_t,
                volume_delta_t=vol_delta,
                volume_materials=volume_mat,
                volume_active=volume_active,
            ).unsqueeze(0)
        pred_acc = stage0_forward_acc(
            net,
            state.unsqueeze(0),
            load,
            normalizers,
            sdf_rest=pack.get("sdf_rest"),
        )[0]
        prev_state = state
        state = integrate_state(state, pred_acc)
        if pack.get("project_ground", False):
            from scripts.finetune.stage0.contact_geom import ground_ccd_project_step

            state = ground_ccd_project_step(prev_state, state, float(scene["ground_top_y"]))
        if scene_ctx is not None:
            scene_ctx.advance(state[..., :3], t + 1, device)
        pred_positions.append(state[..., :3])
        pred_velocities.append(state[..., 3:6])
        gt_positions.append(x_gt[t + 1])
        gt_velocities.append(v_gt[t + 1])
        if pbar is not None:
            pbar.update(1)

    return (
        torch.stack(pred_positions, dim=0),
        torch.stack(gt_positions, dim=0),
        torch.stack(pred_velocities, dim=0),
        torch.stack(gt_velocities, dim=0),
    )


def load_finetune_model_bundle(
    config: dict,
    *,
    checkpoint_path: Path | None = None,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict, dict, Path]:
    """Load Transolver + finetune normalizers from eval/training config."""
    from models.model_factory import get_model
    from scripts.finetune.stage0.checkpoint import resolve_finetune_checkpoint
    from scripts.finetune.stage0.forward import apply_stage0_forward_patches, load_stage0_saved_normalizers
    from scripts.finetune.stage0.sdf_rest import parse_sdf_rest_cfg
    from scripts.pretrain.checkpoint import load_pretrain_into_transolver
    from scripts.pretrain.compare_config import merge_hyperparameter_from_checkpoint
    from scripts.pretrain.multi_gpu import apply_gpu_config

    hp = config["pretrain"]["hyperparameter"]
    transolver_cfg = config["pretrain"]["transolver"]
    assets_root = Path(config["pretrain"]["assets_root"])
    model_name = config["pretrain"]["model_name"]
    version = config["pretrain"]["version"]
    data_cfg = config["pretrain"].get("data", {})

    if device is None:
        apply_gpu_config(hp)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    sdf_cfg = parse_sdf_rest_cfg(data_cfg)
    apply_stage0_forward_patches(enabled=bool(sdf_cfg["enabled"]))

    ckpt_path = resolve_finetune_checkpoint(config, checkpoint_path=checkpoint_path)
    net = get_model(build_transolver_args(transolver_cfg)).to(device)
    load_pretrain_into_transolver(net, str(ckpt_path), map_location=device)
    normalizers = load_stage0_saved_normalizers(assets_root, model_name, version, device)
    hp = merge_hyperparameter_from_checkpoint(dict(hp), ckpt_path)
    return net, normalizers, hp, ckpt_path
