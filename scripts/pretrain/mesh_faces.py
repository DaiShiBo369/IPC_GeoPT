"""Load source mesh faces for factory-style rollout GIF rendering."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

DEFAULT_DATASET_ROOT = Path(
    "/essfs10/qianrui/code/geometry_dataset_factory/data/processed/small"
)
FACTORY_ROOT = Path("/essfs10/qianrui/code/geometry_pretrain_factory")


def _load_mesh_module():
    name = "_pseudo_data_mesh"
    if name in sys.modules:
        return sys.modules[name]
    path = FACTORY_ROOT / "pseudo_data" / "mesh.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load mesh from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_faces_for_meta(meta: dict, *, dataset_root: Path | None = None) -> np.ndarray:
    """Return triangle faces [F, 3] for a geometry_factory rollout."""
    group = str(meta.get("group", "")).strip()
    mesh_id = str(meta.get("mesh_id", "")).strip()
    if not group or not mesh_id:
        raise ValueError(f"rollout meta missing group/mesh_id: {meta.keys()}")

    root = Path(dataset_root or DEFAULT_DATASET_ROOT)
    mesh_dir = root / group / mesh_id
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"mesh source not found: {mesh_dir}")

    load_triangle_mesh = _load_mesh_module().load_triangle_mesh
    _verts, faces = load_triangle_mesh(mesh_dir)
    return np.asarray(faces, dtype=np.int64)
