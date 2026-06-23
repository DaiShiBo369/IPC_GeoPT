"""Eval GIF context: GT bounds + IPC pane_grid floor + Unisoma-style scene layers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.finetune.stage0.dynamic_body import BodyKind, DynamicBodyRef
from scripts.finetune.stage0.ground_mesh import load_ground_mesh_canonical
from scripts.finetune.stage0.mpl_ground_viz import DEFAULT_CONTEXT_POINT_SIZE, compute_world_bounds

VOLUME_CONTEXT_COLOR = "#6e6e6e"
OTHER_CLOTH_CONTEXT_COLORS = ["#98df8a", "#ff9896", "#c5b0d5", "#aec7e8"]
DEFAULT_ELEV = 22.0
DEFAULT_AZIM = -58.0
GT_CONTEXT_LABEL = "GT context"
VIZ_MODE_SCENE = "scene"
VIZ_MODE_TARGET = "target"
VALID_VIZ_MODES = (VIZ_MODE_SCENE, VIZ_MODE_TARGET)


def normalize_viz_mode(mode: str | None) -> str:
    """``scene`` = full scene + GT context; ``target`` = zoom on target body only."""
    if mode is None or mode in ("scene", "full", "context"):
        return VIZ_MODE_SCENE
    if mode in ("target", "focus", "zoom", "zoom_in"):
        return VIZ_MODE_TARGET
    raise ValueError(
        f"unknown viz_mode={mode!r}; use scene (full scene) or target (focus on target body)"
    )


def _to_numpy_traj(traj: torch.Tensor | np.ndarray, n_frames: int) -> np.ndarray:
    if isinstance(traj, torch.Tensor):
        traj = traj.detach().cpu().numpy()
    arr = np.asarray(traj[:n_frames], dtype=np.float64)
    return arr


def build_scene_context_layers(
    scene: dict,
    *,
    target: DynamicBodyRef,
    n_frames: int,
    label_prefix: str = GT_CONTEXT_LABEL,
    context_point_size: float = DEFAULT_CONTEXT_POINT_SIZE,
) -> list[dict[str, Any]]:
    """
    Unisoma-style GT context: all non-target active dynamic bodies (teacher-forced GT).

    Shown on GT panel / GT side of concat only; pred panel draws target body alone.
    """
    layers: list[dict[str, Any]] = []
    cloth_pos = scene["cloth_pos"]
    cloth_active = scene["cloth_active"]
    n_cloth = int(scene.get("n_cloth", cloth_pos.shape[0]))

    for c in range(n_cloth):
        ref = DynamicBodyRef(BodyKind.CLOTH, c)
        if ref.matches(target) or float(cloth_active[c]) <= 0.5:
            continue
        layers.append(
            {
                "x": _to_numpy_traj(cloth_pos[c], n_frames),
                "color": OTHER_CLOTH_CONTEXT_COLORS[c % len(OTHER_CLOTH_CONTEXT_COLORS)],
                "point_size": context_point_size,
                "alpha": 0.45,
                "label": f"{label_prefix} cloth {c}",
            }
        )

    volume_pos = scene["volume_pos"]
    volume_active = scene["volume_active"]
    n_volume = int(scene.get("n_volume", volume_pos.shape[0]))
    for v in range(n_volume):
        ref = DynamicBodyRef(BodyKind.VOLUME, v)
        if ref.matches(target) or float(volume_active[v]) <= 0.5:
            continue
        layers.append(
            {
                "x": _to_numpy_traj(volume_pos[v], n_frames),
                "color": VOLUME_CONTEXT_COLOR,
                "point_size": context_point_size,
                "alpha": 0.45,
                "label": f"{label_prefix} volume {v}",
            }
        )
    return layers


def build_scene_context_layers_legacy(
    scene: dict,
    *,
    target_cloth_slot: int,
    n_frames: int,
) -> list[dict[str, Any]]:
    return build_scene_context_layers(
        scene,
        target=DynamicBodyRef(BodyKind.CLOTH, target_cloth_slot),
        n_frames=n_frames,
    )


def _scene_view_from_points(
    points: np.ndarray,
    *,
    ground_y: float | None,
    margin: float,
) -> dict[str, Any]:
    lo, hi = compute_world_bounds(
        points.reshape(-1, 3),
        margin=margin,
        ground_y=ground_y if ground_y is not None else None,
    )
    return {
        "world_bounds": (lo, hi),
        "ground_y": ground_y,
        "elev": DEFAULT_ELEV,
        "azim": DEFAULT_AZIM,
        "draw_ground": ground_y is not None,
        "ground_style": "pane_grid",
        "ground_grid_lines": 14,
        "margin": margin,
    }


def attach_scene_viz(
    payload: dict[str, Any],
    scene: dict,
    *,
    raw_root: Path | None = None,
    scene_id: str | None = None,
) -> dict[str, Any]:
    """Attach ground_y for pane/grid floor (no ground mesh body)."""
    out = dict(payload)
    out.setdefault("context_layers", [])
    out["ground_y"] = None
    if raw_root is not None and scene_id is not None:
        gm = load_ground_mesh_canonical(Path(raw_root), scene_id, scene)
        gv = np.asarray(gm.get("vertices"), dtype=np.float64)
        if gv.size:
            out["ground_y"] = float(gv[:, 1].max())
    return out


def compute_target_view(
    gt_payload: dict[str, Any],
    pred_payload: dict[str, Any],
    *,
    margin: float = 0.12,
) -> dict[str, Any]:
    """Camera bounds from target GT + Pred trajectories only (no context bodies)."""
    gt_x = np.asarray(gt_payload["x"], dtype=np.float64).reshape(-1, 3)
    pred_x = np.asarray(pred_payload["x"], dtype=np.float64).reshape(-1, 3)
    all_pts = np.concatenate([gt_x, pred_x], axis=0) if pred_x.size else gt_x
    return _scene_view_from_points(
        all_pts,
        ground_y=gt_payload.get("ground_y"),
        margin=margin,
    )


def compute_scene_view(
    gt_payload: dict[str, Any],
    *,
    margin: float = 0.12,
) -> dict[str, Any]:
    chunks = [np.asarray(gt_payload["x"], dtype=np.float64).reshape(-1, 3)]
    for layer in gt_payload.get("context_layers") or []:
        chunks.append(np.asarray(layer["x"], dtype=np.float64).reshape(-1, 3))
    all_pts = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3))
    return _scene_view_from_points(
        all_pts,
        ground_y=gt_payload.get("ground_y"),
        margin=margin,
    )


def finalize_scene_viz(
    gt_payload: dict[str, Any],
    pred_payload: dict[str, Any],
    *,
    margin: float = 0.12,
    pred_overlay_context: bool = False,
    viz_mode: str = VIZ_MODE_SCENE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    GT trajectory + context define static bounds (scene mode).

    Target mode zooms to target GT+Pred union; context layers are omitted.
    """
    mode = normalize_viz_mode(viz_mode)
    if mode == VIZ_MODE_TARGET:
        view = compute_target_view(gt_payload, pred_payload, margin=margin)
    else:
        view = compute_scene_view(gt_payload, margin=margin)
    gt_out = dict(gt_payload)
    pred_out = dict(pred_payload)
    gt_out["scene_view"] = view
    pred_out["scene_view"] = view
    gt_out["static_camera"] = view
    pred_out["static_camera"] = view
    gt_out["viz_mode"] = mode
    pred_out["viz_mode"] = mode
    if mode == VIZ_MODE_TARGET:
        gt_out["context_layers"] = []
        pred_out["context_layers"] = []
        gt_out["panel_title_gt"] = "GT (target)"
        pred_out["panel_title_pred"] = "Pred (target)"
    elif not pred_overlay_context:
        pred_out["context_layers"] = []
        gt_out["panel_title_gt"] = "GT (target + context)"
        pred_out["panel_title_pred"] = "Pred (target)"
    else:
        pred_out["context_layers"] = list(gt_out.get("context_layers") or [])
        gt_out["panel_title_gt"] = "GT (target + context)"
        pred_out["panel_title_pred"] = "Pred (target + context)"
    return gt_out, pred_out


def attach_unisoma_scene_context(
    gt_payload: dict[str, Any],
    pred_payload: dict[str, Any],
    scene: dict,
    *,
    target: DynamicBodyRef | None = None,
    target_cloth_slot: int | None = None,
    raw_root: Path,
    scene_id: str,
    margin: float = 0.12,
    pred_overlay_context: bool = False,
    point_size: float | None = None,
    context_point_size: float | None = None,
    viz_mode: str = VIZ_MODE_SCENE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Attach GT-only context layers (non-target bodies) and shared scene camera."""
    if target is None:
        if target_cloth_slot is None:
            raise ValueError("attach_unisoma_scene_context requires target or target_cloth_slot")
        target = DynamicBodyRef(BodyKind.CLOTH, target_cloth_slot)
    mode = normalize_viz_mode(viz_mode)
    n_frames = int(np.asarray(gt_payload["x"]).shape[0])
    gt_out = attach_scene_viz(gt_payload, scene, raw_root=raw_root, scene_id=scene_id)
    pred_out = attach_scene_viz(pred_payload, scene, raw_root=raw_root, scene_id=scene_id)
    if mode == VIZ_MODE_SCENE:
        ctx_pt = (
            float(context_point_size)
            if context_point_size is not None
            else DEFAULT_CONTEXT_POINT_SIZE
        )
        gt_out["context_layers"] = build_scene_context_layers(
            scene,
            target=target,
            n_frames=n_frames,
            context_point_size=ctx_pt,
        )
    else:
        gt_out["context_layers"] = []
    if point_size is not None:
        gt_out["point_size"] = float(point_size)
        pred_out["point_size"] = float(point_size)
    return finalize_scene_viz(
        gt_out,
        pred_out,
        margin=margin,
        pred_overlay_context=pred_overlay_context,
        viz_mode=mode,
    )
