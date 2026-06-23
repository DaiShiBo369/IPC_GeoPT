"""Matplotlib 3D ground + axis helpers (IPC export_gif pane_grid style)."""

from __future__ import annotations

from typing import Any

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

DISPLAY_AXIS = (0, 2, 1)

# Matplotlib scatter ``s`` is marker area in pt^2; keep small for ~1k IPC samples.
DEFAULT_POINT_SIZE = 2.5
DEFAULT_CONTEXT_POINT_SIZE = 1.5


def world_to_plot(points: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64)[..., list(DISPLAY_AXIS)]


def compute_world_bounds(
    points: np.ndarray,
    *,
    margin: float = 0.12,
    ground_y: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cube bounds in world XYZ from trajectory union (+ optional floor drop)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        lo = np.array([-0.5, -0.5, -0.5], dtype=np.float64)
        return lo, -lo
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = 0.5 * float(np.max(maxs - mins))
    radius = max(radius * (1.0 + margin), 0.05)
    lo = center - radius
    hi = center + radius
    if ground_y is not None:
        lo = lo.copy()
        y_drop = 0.04 * max(hi[1] - lo[1], 0.05)
        lo[1] = min(float(lo[1]), float(ground_y) - y_drop)
    return lo, hi


def bounds_with_ground(
    bounds: tuple[np.ndarray, np.ndarray],
    ground_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = bounds
    lo = np.asarray(lo, dtype=np.float64).copy()
    y_drop = 0.04 * max(float(hi[1] - lo[1]), 0.05)
    lo[1] = min(float(lo[1]), float(ground_y) - y_drop)
    return lo, hi


def set_plot_limits(ax: Any, bounds: tuple[np.ndarray, np.ndarray]) -> None:
    lo, hi = bounds
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[2], hi[2])
    ax.set_zlim(lo[1], hi[1])


def disable_pane_grids(ax: Any) -> None:
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"]["linewidth"] = 0
        axis._axinfo["grid"]["color"] = (1.0, 1.0, 1.0, 0.0)


def setup_floor_pane(ax: Any) -> None:
    """Gray bottom pane (plot Z = world Y). Does not occlude meshes."""
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = True
    ax.zaxis.pane.set_facecolor((0.88, 0.88, 0.88, 1.0))
    ax.zaxis.pane.set_edgecolor((0.55, 0.55, 0.55, 1.0))
    edge = (0.35, 0.35, 0.35, 1.0)
    ax.xaxis.pane.set_edgecolor(edge)
    ax.yaxis.pane.set_edgecolor(edge)


def draw_ground_grid(
    ax: Any,
    bounds: tuple[np.ndarray, np.ndarray],
    ground_y: float,
    n_lines: int,
) -> None:
    lo, hi = bounds
    x0, x1 = lo[0], hi[0]
    z0, z1 = lo[2], hi[2]
    xs = np.linspace(x0, x1, n_lines)
    zs = np.linspace(z0, z1, n_lines)
    kw = dict(color="#6E6E6E", linewidth=0.45, alpha=0.7)
    for x in xs:
        ax.plot([x, x], [z0, z1], [ground_y, ground_y], **kw)
    for z in zs:
        ax.plot([x0, x1], [z, z], [ground_y, ground_y], **kw)


def draw_ground(
    ax: Any,
    bounds: tuple[np.ndarray, np.ndarray],
    ground_y: float,
    *,
    style: str = "pane_grid",
    grid_lines: int = 14,
) -> None:
    style = style.lower()
    if style in ("pane", "pane_grid", "both", "default"):
        setup_floor_pane(ax)
    if style in ("grid", "pane_grid", "both", "default"):
        draw_ground_grid(ax, bounds, ground_y, grid_lines)


def clear_ax_3d(ax: Any) -> None:
    while ax.collections:
        ax.collections[0].remove()
    while ax.patches:
        ax.patches[0].remove()
    while ax.lines:
        ax.lines[0].remove()
    ax.clear()


def apply_scene_view(
    ax: Any,
    bounds: tuple[np.ndarray, np.ndarray],
    *,
    ground_y: float | None,
    elev: float = 22.0,
    azim: float = -58.0,
    show_ground: bool = True,
    ground_style: str = "pane_grid",
    ground_grid_lines: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Axis limits + pane/grid floor (call before drawing meshes)."""
    plot_bounds = bounds
    if show_ground and ground_y is not None:
        plot_bounds = bounds_with_ground(bounds, ground_y)
    ax.view_init(elev=elev, azim=azim)
    set_plot_limits(ax, plot_bounds)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:  # noqa: BLE001
        pass
    if show_ground and ground_y is not None:
        disable_pane_grids(ax)
        draw_ground(
            ax,
            plot_bounds,
            ground_y,
            style=ground_style,
            grid_lines=ground_grid_lines,
        )
    return plot_bounds


def add_dynamic_mesh(
    ax: Any,
    pos_plot: np.ndarray,
    faces: np.ndarray,
    *,
    face_colors: Any | None = None,
    color: str = "#4C72B0",
    point_size: float = DEFAULT_POINT_SIZE,
    is_point_cloud: bool = False,
) -> None:
    if faces.size == 0 or is_point_cloud:
        ax.scatter(
            pos_plot[:, 0],
            pos_plot[:, 1],
            pos_plot[:, 2],
            s=point_size,
            c=color,
            alpha=0.9,
            depthshade=False,
        )
        return
    fc = face_colors if face_colors is not None else color
    mesh = Poly3DCollection(
        pos_plot[faces],
        facecolor=fc,
        edgecolor="k",
        linewidth=0.15,
        alpha=0.88,
    )
    mesh.set_zsort("max")
    ax.add_collection3d(mesh)
