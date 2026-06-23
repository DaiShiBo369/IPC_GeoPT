"""Short-horizon (K-step) rollout GIFs, concat, and position-error maps."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from scripts.finetune.stage0.mpl_ground_viz import (
    DEFAULT_CONTEXT_POINT_SIZE,
    DEFAULT_POINT_SIZE,
    add_dynamic_mesh,
    apply_scene_view,
    clear_ax_3d,
)

_FACTORY_ROOT = Path("/essfs10/qianrui/code/geometry_pretrain_factory")


def _load_visualize_module():
    name = "_pseudo_data_visualize"
    if name in sys.modules:
        return sys.modules[name]
    path = _FACTORY_ROOT / "pseudo_data" / "visualize.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load visualize from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_viz = _load_visualize_module()
_display_positions = _viz._display_positions
_format_deformation_title = _viz._format_deformation_title
_world_to_plot = _viz._world_to_plot
_deformation_stats = _viz._deformation_stats
_face_deformation_colors = _viz._face_deformation_colors
save_rollout_preview_gif = _viz.save_rollout_preview_gif

TrackCamera = str | bool | None

def _rollout_point_size(rollout: dict[str, Any]) -> float:
    return float(rollout.get("point_size", DEFAULT_POINT_SIZE))


def _rollout_viz_mode(rollout: dict[str, Any]) -> str:
    mode = rollout.get("viz_mode")
    if mode in ("target", "scene"):
        return str(mode)
    return "scene"


def _normalize_track_camera(track_camera: TrackCamera) -> str:
    """``fixed`` = frame-0 bbox; ``global`` = union over trajectory; ``frame`` = per-frame; ``scene`` = static scene bbox."""
    if track_camera in (False, None, "fixed", "t0"):
        return "fixed"
    if track_camera in (True, "global", "trajectory"):
        return "global"
    if track_camera == "frame":
        return "frame"
    if track_camera in ("scene", "static"):
        return "scene"
    raise ValueError(f"unknown track_camera={track_camera!r}; use fixed/global/frame/scene")


def _camera_center_radius(points: np.ndarray, *, margin: float = 1.2) -> tuple[np.ndarray, float]:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        return np.zeros(3, dtype=np.float64), 0.05
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = 0.5 * (lo + hi)
    radius = max(0.5 * float(np.max(hi - lo)), 0.05) * margin
    return center, radius


def _resolve_camera(
    mode: str,
    *,
    plot_pts: np.ndarray,
    displayed_pos: np.ndarray,
    ref_pos: np.ndarray,
) -> tuple[np.ndarray, float]:
    if mode == "global":
        return _camera_center_radius(plot_pts)
    if mode == "frame":
        return _camera_center_radius(displayed_pos)
    return _camera_center_radius(ref_pos)


def _apply_camera(ax: Any, center: np.ndarray, radius: float) -> None:
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.view_init(elev=22, azim=-58)


def _parse_scene_view(rollout: dict[str, Any]) -> dict[str, Any] | None:
    cfg = rollout.get("scene_view") or rollout.get("static_camera")
    if not isinstance(cfg, dict) or "world_bounds" not in cfg:
        return None
    lo, hi = cfg["world_bounds"]
    return {
        "bounds": (np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)),
        "ground_y": cfg.get("ground_y"),
        "elev": float(cfg.get("elev", 22.0)),
        "azim": float(cfg.get("azim", -58.0)),
        "draw_ground": bool(cfg.get("draw_ground", True)),
        "ground_style": str(cfg.get("ground_style", "pane_grid")),
        "ground_grid_lines": int(cfg.get("ground_grid_lines", 14)),
    }


def _setup_scene_axes(
    ax: Any,
    rollout: dict[str, Any],
    *,
    track_mode: str,
    center: np.ndarray,
    radius: float,
) -> bool:
    """Return True if pane/grid floor + world bounds were applied."""
    if track_mode != "scene":
        ax.clear()
        _apply_camera(ax, center, radius)
        return False
    sv = _parse_scene_view(rollout)
    if sv is None:
        ax.clear()
        _apply_camera(ax, center, radius)
        return False
    clear_ax_3d(ax)
    apply_scene_view(
        ax,
        sv["bounds"],
        ground_y=float(sv["ground_y"]) if sv["draw_ground"] and sv["ground_y"] is not None else None,
        elev=sv["elev"],
        azim=sv["azim"],
        show_ground=sv["draw_ground"] and sv["ground_y"] is not None,
        ground_style=sv["ground_style"],
        ground_grid_lines=sv["ground_grid_lines"],
    )
    return True


def _setup_scene_axes_from_cfg(
    ax: Any,
    scene_view: dict[str, Any] | None,
    *,
    center: np.ndarray,
    radius: float,
) -> bool:
    if scene_view is None:
        ax.clear()
        _apply_camera(ax, center, radius)
        return False
    return _setup_scene_axes(
        ax,
        {"scene_view": scene_view},
        track_mode="scene",
        center=center,
        radius=radius,
    )


def _face_scalar_colors(
    vertex_scalar: np.ndarray,
    faces: np.ndarray,
    *,
    vmax: float,
    cmap_name: str = "hot",
) -> np.ndarray:
    if faces.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    face_val = vertex_scalar[faces].mean(axis=1)
    cmap = plt.get_cmap(cmap_name)
    norm = np.clip(face_val / max(vmax, 1e-12), 0.0, 1.0)
    return cmap(norm)


def _camera_bounds(ref_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    lo = ref_pos.min(axis=0)
    hi = ref_pos.max(axis=0)
    center = 0.5 * (lo + hi)
    radius = max(0.5 * float(np.max(hi - lo)), 0.05) * 1.05
    return center, lo, radius


def _fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[:, :, :3].copy()


def _vertex_scalar_stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def _disp_from_t0(x: np.ndarray, frame_idx: int) -> np.ndarray:
    """Per-vertex L2 displacement from frame 0 (canonical rollout coordinates)."""
    return np.linalg.norm(x[frame_idx] - x[0], axis=1)


def _error_frame_stats(gt_x: np.ndarray, pred_x: np.ndarray, err_frame: np.ndarray, frame_idx: int) -> dict[str, Any]:
    return {
        "frame": int(frame_idx),
        "gt_disp_from_t0": _vertex_scalar_stats(_disp_from_t0(gt_x, frame_idx)),
        "pred_disp_from_t0": _vertex_scalar_stats(_disp_from_t0(pred_x, frame_idx)),
        "err_pred_minus_gt": _vertex_scalar_stats(err_frame),
    }


def _format_error_frame_title(stats: dict[str, Any]) -> str:
    g = stats["gt_disp_from_t0"]
    p = stats["pred_disp_from_t0"]
    e = stats["err_pred_minus_gt"]
    fi = stats["frame"]
    return (
        f"frame {fi}\n"
        f"GT|t-t0| min={g['min']:.4g} max={g['max']:.4g} mean={g['mean']:.4g}\n"
        f"Pred|t-t0| min={p['min']:.4g} max={p['max']:.4g} mean={p['mean']:.4g}\n"
        f"Err|p-g| min={e['min']:.4g} max={e['max']:.4g} mean={e['mean']:.4g}"
    )


def _make_error_figure(
    *,
    width: float,
    height: float,
    dpi: int,
    vmax: float,
) -> tuple[plt.Figure, Any]:
    """3D error axes plus a thin vertical colorbar on the right."""
    fig = plt.figure(figsize=(width + 0.45, height), dpi=dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.035], wspace=0.05)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    cax = fig.add_subplot(gs[0, 1])
    sm = plt.cm.ScalarMappable(cmap="hot", norm=mcolors.Normalize(vmin=0, vmax=vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.set_label("|pred-gt|", fontsize=7, labelpad=2)
    cb.ax.tick_params(labelsize=6, width=0.6, length=2)
    return fig, ax


def _draw_error_frame(
    ax: Any,
    *,
    pos: np.ndarray,
    err_frame: np.ndarray,
    faces: np.ndarray,
    vmax: float,
    center: np.ndarray,
    radius: float,
    title: str,
    scene_view: dict[str, Any] | None = None,
    point_size: float = DEFAULT_POINT_SIZE,
) -> None:
    center = np.asarray(center, dtype=np.float64)
    used_scene = _setup_scene_axes_from_cfg(
        ax,
        scene_view,
        center=center,
        radius=radius,
    )
    if not used_scene:
        ax.clear()
    if faces.size > 0:
        colors = _face_scalar_colors(err_frame, faces, vmax=vmax, cmap_name="hot")
        ax.add_collection3d(
            Poly3DCollection(
                pos[faces],
                facecolor=colors,
                edgecolor="k",
                linewidth=0.06,
                alpha=1.0,
            )
        )
    else:
        ax.scatter(
            pos[:, 0], pos[:, 1], pos[:, 2],
            c=err_frame, s=point_size, cmap="hot", vmin=0, vmax=vmax, depthshade=False,
        )
    if not used_scene:
        _apply_camera(ax, center, radius)
    ax.set_title(title, fontsize=7, loc="left")


def _static_camera_from_rollout(rollout: dict[str, Any]) -> tuple[np.ndarray, float] | None:
    cam = rollout.get("static_camera")
    if not cam or "world_bounds" in cam:
        return None
    center = np.asarray(cam["center"], dtype=np.float64)
    radius = float(cam["radius"])
    return center, radius


def _draw_context_layers(ax: Any, rollout: dict[str, Any], frame_idx: int) -> None:
    """Draw other cloth / volume GT context (Unisoma GT panel only)."""
    for layer in rollout.get("context_layers") or []:
        x = np.asarray(layer["x"], dtype=np.float64)
        if frame_idx >= len(x):
            continue
        pts = np.asarray(x[frame_idx], dtype=np.float64).reshape(-1, 3)
        if pts.size == 0:
            continue
        plot_pts = _world_to_plot(pts)
        ax.scatter(
            plot_pts[:, 0],
            plot_pts[:, 1],
            plot_pts[:, 2],
            s=float(layer.get("point_size", DEFAULT_CONTEXT_POINT_SIZE)),
            c=str(layer.get("color", "#888888")),
            alpha=float(layer.get("alpha", 0.45)),
            depthshade=False,
        )


def _context_points_at_frame(rollout: dict[str, Any], frame_idx: int) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for layer in rollout.get("context_layers") or []:
        x = np.asarray(layer["x"], dtype=np.float64)
        if frame_idx < len(x) and x[frame_idx].size:
            chunks.append(_world_to_plot(x[frame_idx]))
    ground = rollout.get("ground_mesh") or {}
    gv = np.asarray(ground.get("vertices"), dtype=np.float64)
    if gv.size:
        chunks.append(_world_to_plot(gv))
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def _save_tracked_rollout_gif(
    rollout: dict[str, Any],
    out_path: Path,
    *,
    faces: np.ndarray,
    fps: float,
    dpi: int,
    width: float,
    height: float,
    deformation_exaggeration: float,
    track_mode: str,
    quiet: bool,
) -> None:
    import imageio.v2 as imageio

    x = np.asarray(rollout["x"], dtype=np.float64)
    exaggeration = max(1.0, float(deformation_exaggeration))
    plot_pts = _world_to_plot(x.reshape(-1, 3)).reshape(x.shape[0], -1, 3)
    ref_pos = plot_pts[0]
    if track_mode == "global":
        global_center, global_radius = _resolve_camera(
            "global",
            plot_pts=plot_pts,
            displayed_pos=ref_pos,
            ref_pos=ref_pos,
        )
    else:
        global_center, global_radius = None, None
    all_disp = np.linalg.norm(plot_pts - ref_pos[None, :, :], axis=2)
    color_vmax = max(float(np.percentile(all_disp, 92)), float(all_disp.max()) * 0.2, 1e-12)

    fig = plt.figure(figsize=(width, height), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    images: list[np.ndarray] = []

    for fi in range(len(x)):
        pos = _world_to_plot(_display_positions(x, frame_idx=fi, exaggeration=exaggeration))
        static_cam = _static_camera_from_rollout(rollout)
        scene_sv = _parse_scene_view(rollout) if track_mode == "scene" else None
        if scene_sv is not None:
            center, radius = np.zeros(3, dtype=np.float64), 1.0
        elif track_mode == "scene" and static_cam is not None:
            center, radius = static_cam
        elif track_mode == "global":
            center, radius = global_center, global_radius
        else:
            center, radius = _resolve_camera(
                track_mode,
                plot_pts=plot_pts,
                displayed_pos=pos,
                ref_pos=ref_pos,
            )
            if track_mode == "frame":
                ctx_pts = _context_points_at_frame(rollout, fi)
                if ctx_pts.size:
                    center, radius = _camera_center_radius(np.concatenate([pos, ctx_pts], axis=0))
        _setup_scene_axes(
            ax,
            rollout,
            track_mode=track_mode,
            center=center,
            radius=radius,
        )
        if _rollout_viz_mode(rollout) != "target":
            _draw_context_layers(ax, rollout, fi)
        point_size = _rollout_point_size(rollout)
        point_color = str(rollout.get("point_color", "#4C72B0"))
        if faces.size > 0:
            disp = np.linalg.norm(plot_pts[fi] - ref_pos, axis=1)
            fc = _face_deformation_colors(disp, faces, vmax=color_vmax)
            add_dynamic_mesh(ax, pos, faces, face_colors=fc)
        else:
            add_dynamic_mesh(
                ax,
                pos,
                faces,
                color=point_color,
                point_size=point_size,
                is_point_cloud=True,
            )
        stats = _deformation_stats(x, fi)
        ax.set_title(_format_deformation_title(fi, stats), fontsize=8)
        images.append(_fig_to_rgb(fig))

    plt.close(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    imageio.mimsave(out_path, images, duration=1000.0 / max(fps, 1e-6), loop=0)
    if not quiet:
        print(f"[viz] wrote preview {out_path} ({len(images)} frames, camera={track_mode})")


def save_error_preview(
    gt_x: np.ndarray,
    pred_x: np.ndarray,
    out_gif: Path,
    out_png: Path,
    *,
    faces: np.ndarray,
    fps: float = 8.0,
    dpi: int = 90,
    width: float = 5.0,
    height: float = 4.5,
    track_camera: TrackCamera = False,
    static_camera: dict[str, Any] | None = None,
    ground_mesh: dict[str, Any] | None = None,
    quiet: bool = False,
) -> None:
    """Animated per-frame position error GIF + final-step PNG."""
    try:
        import imageio.v2 as imageio
    except ImportError:
        if not quiet:
            print(f"[viz] imageio not installed, skip error map: {out_gif}")
        return

    gt_x = np.asarray(gt_x, dtype=np.float64)
    pred_x = np.asarray(pred_x, dtype=np.float64)
    n_frames = min(len(gt_x), len(pred_x))
    err = np.linalg.norm(pred_x[:n_frames] - gt_x[:n_frames], axis=2)
    vmax = float(np.percentile(err, 95)) if err.size else 1.0
    vmax = max(vmax, 1e-8)

    plot_gt = _world_to_plot(gt_x.reshape(-1, 3)).reshape(gt_x.shape[0], -1, 3)
    plot_pred = _world_to_plot(pred_x.reshape(-1, 3)).reshape(pred_x.shape[0], -1, 3)
    ref_pos = plot_gt[0]
    track_mode = _normalize_track_camera(track_camera)
    scene_view_cfg = None
    static_cam = None
    if static_camera is not None:
        if "world_bounds" in static_camera:
            scene_view_cfg = static_camera
        else:
            static_cam = (
                np.asarray(static_camera["center"], dtype=np.float64),
                float(static_camera["radius"]),
            )
    fixed_center, fixed_radius = _resolve_camera(
        "fixed",
        plot_pts=plot_gt,
        displayed_pos=ref_pos,
        ref_pos=ref_pos,
    )
    global_center, global_radius = _resolve_camera(
        "global",
        plot_pts=np.concatenate([plot_gt, plot_pred], axis=0),
        displayed_pos=ref_pos,
        ref_pos=ref_pos,
    )

    frame_stats: list[dict[str, Any]] = []
    fig, ax = _make_error_figure(width=width, height=height + 0.35, dpi=dpi, vmax=vmax)
    images: list[np.ndarray] = []

    for fi in range(n_frames):
        stats = _error_frame_stats(gt_x, pred_x, err[fi], fi)
        frame_stats.append(stats)
        if track_mode == "scene" and scene_view_cfg is not None:
            center, radius = np.zeros(3, dtype=np.float64), 1.0
        elif track_mode == "scene" and static_cam is not None:
            center, radius = static_cam
        elif track_mode == "frame":
            center, radius = _camera_center_radius(
                np.concatenate([plot_gt[fi], plot_pred[fi]], axis=0)
            )
        elif track_mode == "global":
            center, radius = global_center, global_radius
        else:
            center, radius = fixed_center, fixed_radius
        _draw_error_frame(
            ax,
            pos=plot_gt[fi],
            err_frame=err[fi],
            faces=faces,
            vmax=vmax,
            center=center,
            radius=radius,
            title=_format_error_frame_title(stats),
            scene_view=scene_view_cfg if track_mode == "scene" else None,
        )
        images.append(_fig_to_rgb(fig))

    plt.close(fig)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    if out_gif.exists():
        out_gif.unlink()
    imageio.mimsave(out_gif, images, duration=1000.0 / max(fps, 1e-6), loop=0)

    fi = n_frames - 1
    final_stats = frame_stats[fi] if frame_stats else _error_frame_stats(gt_x, pred_x, err[fi], fi)
    if track_mode == "scene" and scene_view_cfg is not None:
        center, radius = np.zeros(3, dtype=np.float64), 1.0
    elif track_mode == "scene" and static_cam is not None:
        center, radius = static_cam
    elif track_mode == "frame":
        center, radius = _camera_center_radius(
            np.concatenate([plot_gt[fi], plot_pred[fi]], axis=0)
        )
    elif track_mode == "global":
        center, radius = global_center, global_radius
    else:
        center, radius = fixed_center, fixed_radius
    fig2, ax2 = _make_error_figure(width=width, height=height + 0.35, dpi=dpi, vmax=vmax)
    _draw_error_frame(
        ax2,
        pos=plot_gt[fi],
        err_frame=err[fi],
        faces=faces,
        vmax=vmax,
        center=center,
        radius=radius,
        title=_format_error_frame_title(final_stats),
        scene_view=scene_view_cfg if track_mode == "scene" else None,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if out_png.exists():
        out_png.unlink()
    fig2.savefig(out_png, bbox_inches="tight")
    plt.close(fig2)

    stats_path = out_png.with_name(f"{out_png.stem}_stats.json")
    stats_path.write_text(
        json.dumps(
            {
                "disp_reference": "L2 norm relative to frame 0 (t0)",
                "colorbar_vmax_err_p95": vmax,
                "num_frames": n_frames,
                "per_frame": frame_stats,
                "final_frame": final_stats,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if not quiet:
        print(
            f"[viz] wrote error {out_gif.name} + {out_png.name} + {stats_path.name} ({n_frames} frames)",
            flush=True,
        )


def save_concat_preview_gif(
    gt_rollout: dict[str, Any],
    pred_rollout: dict[str, Any],
    out_path: Path,
    *,
    faces: np.ndarray,
    fps: float = 8.0,
    dpi: int = 90,
    panel_width: float = 4.5,
    height: float = 4.5,
    deformation_exaggeration: float = 1.0,
    track_camera: TrackCamera = False,
    quiet: bool = False,
) -> None:
    """Side-by-side GT | Pred GIF (same frames as inputs)."""
    try:
        import imageio.v2 as imageio
    except ImportError:
        if not quiet:
            print(f"[viz] imageio not installed, skip concat: {out_path}")
        return

    gt_x = np.asarray(gt_rollout["x"], dtype=np.float64)
    pred_x = np.asarray(pred_rollout["x"], dtype=np.float64)
    n_frames = min(len(gt_x), len(pred_x))
    exaggeration = max(1.0, float(deformation_exaggeration))

    _deformation_stats = _viz._deformation_stats
    _face_deformation_colors = _viz._face_deformation_colors

    plot_gt = _world_to_plot(gt_x.reshape(-1, 3)).reshape(gt_x.shape[0], -1, 3)
    plot_pred = _world_to_plot(pred_x.reshape(-1, 3)).reshape(pred_x.shape[0], -1, 3)
    ref_pos = plot_gt[0]
    track_mode = _normalize_track_camera(track_camera)
    fixed_center, fixed_radius = _resolve_camera(
        "fixed",
        plot_pts=plot_gt,
        displayed_pos=ref_pos,
        ref_pos=ref_pos,
    )
    gt_global_center, gt_global_radius = _resolve_camera(
        "global",
        plot_pts=plot_gt,
        displayed_pos=ref_pos,
        ref_pos=ref_pos,
    )
    pred_global_center, pred_global_radius = _resolve_camera(
        "global",
        plot_pts=plot_pred,
        displayed_pos=ref_pos,
        ref_pos=ref_pos,
    )
    static_cam = _static_camera_from_rollout(gt_rollout)
    scene_sv = _parse_scene_view(gt_rollout)
    all_disp = np.linalg.norm(plot_gt - ref_pos[None, :, :], axis=2)
    color_vmax = max(float(np.percentile(all_disp, 92)), float(all_disp.max()) * 0.2, 1e-12)

    fig = plt.figure(figsize=(panel_width * 2, height), dpi=dpi)
    ax_gt = fig.add_subplot(121, projection="3d")
    ax_pd = fig.add_subplot(122, projection="3d")
    images: list[np.ndarray] = []

    for fi in range(n_frames):
        gt_title = str(gt_rollout.get("panel_title_gt", "GT (target + context)"))
        pred_title = str(pred_rollout.get("panel_title_pred", "Pred (target)"))
        for ax, plot_pts, x_src, title, global_center, global_radius, rollout_src, show_context in (
            (ax_gt, plot_gt, gt_x, gt_title, gt_global_center, gt_global_radius, gt_rollout, True),
            (ax_pd, plot_pred, pred_x, pred_title, pred_global_center, pred_global_radius, pred_rollout, False),
        ):
            pos = _world_to_plot(
                _display_positions(x_src, frame_idx=fi, exaggeration=exaggeration)
            )
            if scene_sv is not None:
                center, radius = np.zeros(3, dtype=np.float64), 1.0
            elif track_mode == "scene" and static_cam is not None:
                center, radius = static_cam
            elif track_mode == "frame":
                ctx_fi = _context_points_at_frame(gt_rollout, fi)
                cam_pts = np.concatenate([pos, ctx_fi], axis=0) if ctx_fi.size else pos
                center, radius = _camera_center_radius(cam_pts)
            elif track_mode == "global":
                center, radius = global_center, global_radius
            else:
                center, radius = fixed_center, fixed_radius
            _setup_scene_axes(
                ax,
                gt_rollout,
                track_mode=track_mode,
                center=center,
                radius=radius,
            )
            if show_context and _rollout_viz_mode(rollout_src) != "target":
                _draw_context_layers(ax, rollout_src, fi)
            point_size = _rollout_point_size(rollout_src)
            point_color = str(rollout_src.get("point_color", "#4C72B0"))
            if faces.size > 0:
                disp = np.linalg.norm(plot_pts[fi] - ref_pos, axis=1)
                fc = _face_deformation_colors(disp, faces, vmax=color_vmax)
                add_dynamic_mesh(ax, pos, faces, face_colors=fc)
            else:
                add_dynamic_mesh(
                    ax,
                    pos,
                    faces,
                    color=point_color,
                    point_size=point_size,
                    is_point_cloud=True,
                )
            stats = _deformation_stats(x_src, fi)
            ax.set_title(f"{title}  " + _format_deformation_title(fi, stats), fontsize=7)
        images.append(_fig_to_rgb(fig))

    plt.close(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    imageio.mimsave(out_path, images, duration=1000.0 / max(fps, 1e-6), loop=0)
    if not quiet:
        print(f"[viz] wrote concat {out_path} ({n_frames} frames)")


def save_short_rollout_gif(
    rollout: dict[str, Any],
    out_path: Path,
    *,
    faces: np.ndarray,
    fps: float = 8.0,
    dpi: int = 90,
    width: float = 5.0,
    height: float = 4.5,
    deformation_exaggeration: float = 1.0,
    track_camera: TrackCamera = False,
    quiet: bool = False,
) -> None:
    """GIF over all frames in rollout['x'] (caller truncates to K+1)."""
    track_mode = _normalize_track_camera(track_camera)
    if track_mode != "fixed":
        _save_tracked_rollout_gif(
            rollout,
            out_path,
            faces=faces,
            fps=fps,
            dpi=dpi,
            width=width,
            height=height,
            deformation_exaggeration=deformation_exaggeration,
            track_mode=track_mode,
            quiet=quiet,
        )
        return
    save_rollout_preview_gif(
        rollout,
        out_path,
        faces=faces,
        fps=fps,
        stride=1,
        max_frames=None,
        dpi=dpi,
        width=width,
        height=height,
        deformation_exaggeration=deformation_exaggeration,
        show_rest_ghost=True,
        show_anchor_vertices=False,
        quiet=quiet,
    )
