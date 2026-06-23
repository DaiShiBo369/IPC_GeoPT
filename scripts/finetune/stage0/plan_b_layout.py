"""Plan-B ready_data layout: per-body units + shared scene context."""

from __future__ import annotations

LAYOUT_PLAN_B = "plan_b"
BODY_DIR = "bodies"
CONTEXT_BASENAME = "context.npz"
LEGACY_SCENE_BASENAME = "scene.npz"

__all__ = [
    "LAYOUT_PLAN_B",
    "BODY_DIR",
    "CONTEXT_BASENAME",
    "LEGACY_SCENE_BASENAME",
    "body_npz_name",
    "body_npz_path",
    "body_sdf_rest_npz_name",
    "body_sdf_rest_npz_path",
]


def body_npz_name(kind: str, slot: int) -> str:
    return f"{kind}{int(slot):03d}.npz"


def body_sdf_rest_npz_name(kind: str, slot: int) -> str:
    return f"{kind}{int(slot):03d}_sdf_rest.npz"


def body_npz_path(scene_dir, kind: str, slot: int):
    from pathlib import Path

    return Path(scene_dir) / BODY_DIR / body_npz_name(kind, slot)


def body_sdf_rest_npz_path(scene_dir, kind: str, slot: int):
    from pathlib import Path

    return Path(scene_dir) / BODY_DIR / body_sdf_rest_npz_name(kind, slot)
