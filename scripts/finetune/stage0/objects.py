"""IPC stage0 scene object discovery and material vectors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 3

CLOTH_MATERIAL_DIM = 4
VOLUME_MATERIAL_DIM = 3
GLOBAL_MATERIAL_DIM = 3

KINEMATIC_DIM = 6
INPUT_DEFORMABLE_DIM = KINEMATIC_DIM + CLOTH_MATERIAL_DIM + GLOBAL_MATERIAL_DIM
LOAD_DIM = 6 + VOLUME_MATERIAL_DIM + GLOBAL_MATERIAL_DIM

DEFAULT_MAX_CLOTH = 4
DEFAULT_MAX_VOLUME = 4
DEFAULT_DYNAMIC_SAMPLE_NUM = 1024
# Legacy aliases (same default)
DEFAULT_CLOTH_SAMPLE_NUM = DEFAULT_DYNAMIC_SAMPLE_NUM
DEFAULT_VOLUME_SAMPLE_NUM = DEFAULT_DYNAMIC_SAMPLE_NUM


def resolve_dynamic_sample_num(data_cfg: dict | None) -> int:
    """
    Point subsample count for every dynamic body (cloth + volume).

    Prefer ``dynamic_sample_num``; fall back to legacy ``cloth_sample_num`` /
    ``volume_sample_num`` when only those are set.
    """
    data_cfg = data_cfg or {}
    if "dynamic_sample_num" in data_cfg:
        return int(data_cfg["dynamic_sample_num"])
    cloth = data_cfg.get("cloth_sample_num")
    volume = data_cfg.get("volume_sample_num")
    if cloth is not None and volume is not None and int(cloth) != int(volume):
        raise ValueError(
            f"cloth_sample_num={cloth} != volume_sample_num={volume}; "
            "use dynamic_sample_num for a single value shared by all dynamic bodies"
        )
    if cloth is not None:
        return int(cloth)
    if volume is not None:
        return int(volume)
    return DEFAULT_DYNAMIC_SAMPLE_NUM


@dataclass(frozen=True)
class SceneObjects:
    cloth_indices: tuple[int, ...]
    volume_indices: tuple[int, ...]
    ground_indices: tuple[int, ...]

    @property
    def n_cloth(self) -> int:
        return len(self.cloth_indices)

    @property
    def n_volume(self) -> int:
        return len(self.volume_indices)


def _safe_log10(value: float, eps: float = 1e-12) -> float:
    return float(np.log10(max(float(value), eps)))


def classify_scene_objects(meta: dict) -> SceneObjects:
    cloth, volume, ground = [], [], []
    for obj in meta["objects"]:
        idx = int(obj["object_index"])
        kind = obj["kind"]
        if kind == "cloth":
            cloth.append(idx)
        elif kind == "volume":
            volume.append(idx)
        elif "ground" in kind:
            ground.append(idx)
    return SceneObjects(
        cloth_indices=tuple(sorted(cloth)),
        volume_indices=tuple(sorted(volume)),
        ground_indices=tuple(sorted(ground)),
    )


def global_material_features(meta: dict) -> np.ndarray:
    contact = meta.get("contact", {})
    return np.asarray(
        [
            float(contact.get("friction", 0.0)),
            _safe_log10(contact.get("d_hat", 1e-4)),
            float(meta.get("dt", 0.01)),
        ],
        dtype=np.float32,
    )


def cloth_material_features(meta: dict, object_index: int) -> np.ndarray:
    objects = {int(o["object_index"]): o for o in meta["objects"]}
    mat = objects[object_index]["material"]
    return np.asarray(
        [
            _safe_log10(mat["youngs_modulus"]),
            float(mat["poisson_ratio"]),
            _safe_log10(mat["density"]),
            _safe_log10(mat.get("thickness", 1e-4)),
        ],
        dtype=np.float32,
    )


def volume_material_features(meta: dict, object_index: int) -> np.ndarray:
    objects = {int(o["object_index"]): o for o in meta["objects"]}
    mat = objects[object_index]["material"]
    return np.asarray(
        [
            _safe_log10(mat["youngs_modulus"]),
            float(mat["poisson_ratio"]),
            _safe_log10(mat["density"]),
        ],
        dtype=np.float32,
    )


def deformable_material_vector(meta: dict, cloth_object_index: int) -> np.ndarray:
    return np.concatenate(
        [
            cloth_material_features(meta, cloth_object_index),
            global_material_features(meta),
        ]
    ).astype(np.float32)


def volume_body_material_vector(meta: dict, volume_object_index: int) -> np.ndarray:
    return np.concatenate(
        [
            volume_material_features(meta, volume_object_index),
            global_material_features(meta),
        ]
    ).astype(np.float32)


def load_scene_meta(scene_dir: Path) -> dict:
    return json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))
