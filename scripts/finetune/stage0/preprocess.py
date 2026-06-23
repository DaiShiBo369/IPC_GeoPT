"""Export IPC stage0 raw scenes to Plan-B ready_data (per-body units + context)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.finetune.stage0.dynamic_body import BodyKind, DynamicBodyRef, list_dynamic_bodies
from scripts.finetune.stage0.mesh_faces import load_object_surface_tris
from scripts.finetune.stage0.objects import (
    SCHEMA_VERSION,
    classify_scene_objects,
    deformable_material_vector,
    load_scene_meta,
    volume_body_material_vector,
)
from scripts.finetune.stage0.plan_b_layout import (
    BODY_DIR,
    CONTEXT_BASENAME,
    LAYOUT_PLAN_B,
    body_npz_name,
)
from scripts.finetune.stage0.scene_state import build_scene_dynamic_tracks
from scripts.finetune.stage0.static_edges import build_static_knn_edges
from scripts.pretrain.static_edges import to_edge_index_e2

METADATA_NAME = "metadata.json"
VOLUME_EDGE_K = 6


def _sorted_frame_paths(frames_dir: Path) -> list[Path]:
    paths = list(frames_dir.glob("frame_*.npz"))
    return sorted(paths, key=lambda p: int(p.stem.split("_")[1]))


def _object_slices(vertex_offset: np.ndarray, total: int) -> list[slice]:
    offsets = [int(v) for v in vertex_offset] + [total]
    return [slice(offsets[i], offsets[i + 1]) for i in range(len(offsets) - 1)]


def _linspace_indices(count: int, sample_num: int) -> np.ndarray:
    if count <= 0:
        raise ValueError("cannot sample zero vertices")
    if count == 1:
        return np.zeros((sample_num,), dtype=np.int64)
    return np.linspace(0, count - 1, sample_num, dtype=np.int64)


def _sample_object_track(
    frame_paths: list[Path],
    obj_slice: slice,
    sample_num: int,
) -> tuple[np.ndarray, np.ndarray]:
    first = np.load(frame_paths[0])
    count = obj_slice.stop - obj_slice.start
    if count <= 0:
        raise ValueError(f"object slice empty: {obj_slice}")
    indices = _linspace_indices(count, sample_num)
    pos = np.empty((len(frame_paths), indices.shape[0], 3), dtype=np.float32)
    for t, fp in enumerate(frame_paths):
        x = np.load(fp)["x"].astype(np.float32)
        pos[t] = x[obj_slice][indices]
    return pos, indices


def _ground_top_y(meta: dict, scene_dir: Path) -> float:
    ground = meta.get("ground") or {}
    proc = ground.get("procedural") or {}
    if "top_y" in proc:
        return float(proc["top_y"])
    gidx = ground.get("object_index")
    if gidx is None:
        return 0.0
    frame_path = scene_dir / "frames" / "frame_0000.npz"
    if not frame_path.is_file():
        return 0.0
    frame = np.load(frame_path)
    offsets = [int(v) for v in frame["vertex_offset"]] + [len(frame["x"])]
    sl = slice(offsets[int(gidx)], offsets[int(gidx) + 1])
    y = np.asarray(frame["x"][sl], dtype=np.float32)[:, 1]
    return float(y.max()) if y.size else 0.0


def process_scene_world_arrays(
    scene_dir: Path,
    *,
    dynamic_sample_num: int = 1024,
    cloth_sample_num: int | None = None,
    volume_sample_num: int | None = None,
    edge_k: int = 3,
) -> dict[str, np.ndarray]:
    """Sample world-space cloth/volume tracks (unpadded slot stacks)."""
    if cloth_sample_num is not None or volume_sample_num is not None:
        cloth_n = int(cloth_sample_num if cloth_sample_num is not None else dynamic_sample_num)
        volume_n = int(volume_sample_num if volume_sample_num is not None else dynamic_sample_num)
    else:
        cloth_n = volume_n = int(dynamic_sample_num)

    scene_dir = Path(scene_dir)
    meta = load_scene_meta(scene_dir)
    objects = classify_scene_objects(meta)
    if objects.n_cloth == 0:
        raise ValueError(f"{meta.get('scene_id')} has no cloth objects")
    if objects.n_volume == 0:
        raise ValueError(f"{meta.get('scene_id')} has no volume objects")

    frame_paths = _sorted_frame_paths(scene_dir / "frames")
    if not frame_paths:
        raise FileNotFoundError(f"No frames under {scene_dir / 'frames'}")

    first = np.load(frame_paths[0])
    slices0 = _object_slices(first["vertex_offset"], len(first["x"]))

    cloth_stack = []
    cloth_mat = []
    cloth_idx = []
    for oidx in objects.cloth_indices:
        pos, _indices = _sample_object_track(frame_paths, slices0[oidx], cloth_n)
        cloth_stack.append(pos)
        cloth_mat.append(deformable_material_vector(meta, oidx))
        cloth_idx.append(oidx)

    volume_stack = []
    volume_mat = []
    volume_idx = []
    for oidx in objects.volume_indices:
        pos, _indices = _sample_object_track(frame_paths, slices0[oidx], volume_n)
        volume_stack.append(pos)
        volume_mat.append(volume_body_material_vector(meta, oidx))
        volume_idx.append(oidx)

    cloth_arr = np.stack(cloth_stack, axis=0)
    volume_arr = np.stack(volume_stack, axis=0)
    contact = meta.get("contact") or {}
    dt = float(meta.get("dt", 0.01))

    return {
        "schema_version": np.int32(SCHEMA_VERSION),
        "dt": np.float32(dt),
        "ground_top_y": np.float32(_ground_top_y(meta, scene_dir)),
        "sampled_d_hat": np.float32(float(contact.get("sampled_d_hat", contact.get("d_hat", 1e-4)))),
        "cloth_pos": cloth_arr,
        "volume_pos": volume_arr,
        "cloth_active_mask": np.ones((objects.n_cloth,), dtype=np.float32),
        "volume_active_mask": np.ones((objects.n_volume,), dtype=np.float32),
        "cloth_material": np.stack(cloth_mat, axis=0).astype(np.float32),
        "volume_material": np.stack(volume_mat, axis=0).astype(np.float32),
        "n_cloth": np.int32(objects.n_cloth),
        "n_volume": np.int32(objects.n_volume),
        "cloth_object_indices": np.asarray(cloth_idx, dtype=np.int32),
        "volume_object_indices": np.asarray(volume_idx, dtype=np.int32),
        "dynamic_sample_num": np.int32(cloth_n if cloth_n == volume_n else max(cloth_n, volume_n)),
    }


def _tensor_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float32)


def _body_edge_index(
    target: DynamicBodyRef,
    scene: dict,
    *,
    edge_k: int = 3,
) -> np.ndarray:
    if target.kind == BodyKind.CLOTH:
        rest = scene["cloth_rest"][target.slot].detach().cpu().numpy()
        edges = build_static_knn_edges(rest, k=edge_k)
    else:
        rest = scene["volume_rest"][target.slot].detach().cpu().numpy()
        edges = build_static_knn_edges(rest, k=VOLUME_EDGE_K)
    if edges.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    return edges.astype(np.int64)


def export_plan_b_scene(
    scene_dir: Path,
    out_dir: Path,
    *,
    dynamic_sample_num: int = 1024,
    cloth_sample_num: int | None = None,
    volume_sample_num: int | None = None,
    edge_k: int = 3,
) -> list[dict]:
    """Write ``context.npz`` and ``bodies/{kind}{slot}.npz``; return body unit metadata rows."""
    world = process_scene_world_arrays(
        scene_dir,
        dynamic_sample_num=dynamic_sample_num,
        cloth_sample_num=cloth_sample_num,
        volume_sample_num=volume_sample_num,
        edge_k=edge_k,
    )
    scene = build_scene_dynamic_tracks(dict(world))

    out_dir = Path(out_dir)
    bodies_dir = out_dir / BODY_DIR
    bodies_dir.mkdir(parents=True, exist_ok=True)

    ctx = {
        "schema_version": np.int32(SCHEMA_VERSION),
        "dt": np.float32(scene["dt"]),
        "n_cloth": np.int32(scene["n_cloth"]),
        "n_volume": np.int32(scene["n_volume"]),
        "ground_top_y": np.float32(scene["ground_top_y"]),
        "ground_top_y_world": np.float32(scene["ground_top_y_world"]),
        "gap_scale": np.float32(scene["gap_scale"]),
        "ground_friction": np.float32(scene["ground_friction"]),
        "ground_log_e": np.float32(scene["ground_log_e"]),
        "center": _tensor_np(scene["center"]),
        "scale": np.float32(scene["scale"].item()),
        "cloth_pos": _tensor_np(scene["cloth_pos"]),
        "cloth_vel": _tensor_np(scene["cloth_vel"]),
        "volume_pos": _tensor_np(scene["volume_pos"]),
        "volume_vel": _tensor_np(scene["volume_vel"]),
        "cloth_mat": _tensor_np(scene["cloth_mat"]),
        "volume_mat": _tensor_np(scene["volume_mat"]),
        "cloth_active": _tensor_np(scene["cloth_active"]),
        "volume_active": _tensor_np(scene["volume_active"]),
    }
    np.savez(out_dir / CONTEXT_BASENAME, **ctx)

    units: list[dict] = []
    for target in list_dynamic_bodies(scene):
        tracks = {
            "pos": scene["cloth_pos" if target.kind == BodyKind.CLOTH else "volume_pos"][target.slot],
            "vel": scene["cloth_vel" if target.kind == BodyKind.CLOTH else "volume_vel"][target.slot],
            "acc": scene["cloth_acc" if target.kind == BodyKind.CLOTH else "volume_acc"][target.slot],
            "rest": scene["cloth_rest" if target.kind == BodyKind.CLOTH else "volume_rest"][target.slot],
            "material": scene["cloth_mat" if target.kind == BodyKind.CLOTH else "volume_mat"][target.slot],
        }
        edge_index = _body_edge_index(target, scene, edge_k=edge_k)
        body_path = bodies_dir / body_npz_name(target.body_kind, target.slot)
        np.savez(
            body_path,
            body_kind=np.asarray(target.body_kind),
            slot=np.int32(target.slot),
            dt=np.float32(scene["dt"]),
            pos=_tensor_np(tracks["pos"]),
            vel=_tensor_np(tracks["vel"]),
            acc=_tensor_np(tracks["acc"]),
            rest=_tensor_np(tracks["rest"]),
            material=_tensor_np(tracks["material"]),
            edge_index=edge_index.astype(np.int64),
        )
        units.append(
            {
                "scene_id": scene_dir.name,
                "body_kind": target.body_kind,
                "slot": int(target.slot),
                "path": f"{scene_dir.name}/{BODY_DIR}/{body_npz_name(target.body_kind, target.slot)}",
            }
        )
    return units


def _resolve_raw_root(raw_root: Path) -> Path:
    raw_root = Path(raw_root)
    nested = raw_root / "raw_data"
    if nested.is_dir() and any(nested.glob("stage0_*")):
        return nested
    return raw_root


def build_stage0_ready_dataset(
    raw_root: str | Path,
    ready_root: str | Path,
    *,
    scene_glob: str = "stage0_*",
    dynamic_sample_num: int = 1024,
    cloth_sample_num: int | None = None,
    volume_sample_num: int | None = None,
    edge_k: int = 3,
    overwrite: bool = False,
    max_cloth: int | None = None,
    max_volume: int | None = None,
) -> Path:
    del max_cloth, max_volume  # Plan-B exports all active bodies; no slot padding cap in config.
    raw_root = _resolve_raw_root(Path(raw_root))
    ready_root = Path(ready_root)
    ready_root.mkdir(parents=True, exist_ok=True)

    scene_dirs = sorted(p for p in raw_root.glob(scene_glob) if p.is_dir())
    if not scene_dirs:
        raise FileNotFoundError(f"No scenes matching {scene_glob} under {raw_root}")

    scene_ids: list[str] = []
    body_units: list[dict] = []
    frames_num = 0

    for scene_dir in scene_dirs:
        if not (scene_dir / "meta.json").exists():
            continue
        scene_id = scene_dir.name
        out_dir = ready_root / scene_id
        context_path = out_dir / CONTEXT_BASENAME
        if context_path.exists() and not overwrite:
            scene_ids.append(scene_id)
            for body_file in sorted((out_dir / BODY_DIR).glob("*.npz")):
                stem = body_file.stem
                if stem.startswith("cloth"):
                    kind, slot = "cloth", int(stem[5:])
                elif stem.startswith("volume"):
                    kind, slot = "volume", int(stem[6:])
                else:
                    continue
                body_units.append(
                    {
                        "scene_id": scene_id,
                        "body_kind": kind,
                        "slot": slot,
                        "path": f"{scene_id}/{BODY_DIR}/{body_file.name}",
                    }
                )
            if frames_num == 0:
                frames_num = int(np.load(context_path)["cloth_pos"].shape[1])
            continue
        units = export_plan_b_scene(
            scene_dir,
            out_dir,
            dynamic_sample_num=dynamic_sample_num,
            cloth_sample_num=cloth_sample_num,
            volume_sample_num=volume_sample_num,
            edge_k=edge_k,
        )
        body_units.extend(units)
        scene_ids.append(scene_id)
        if frames_num == 0:
            frames_num = int(np.load(context_path)["cloth_pos"].shape[1])

    if not scene_ids:
        raise RuntimeError(f"No valid scenes exported from {raw_root}")

    if not body_units:
        meta_path = ready_root / METADATA_NAME
        if meta_path.is_file():
            body_units = json.loads(meta_path.read_text(encoding="utf-8")).get("body_units", [])

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "layout": LAYOUT_PLAN_B,
        "raw_root": str(raw_root),
        "ready_root": str(ready_root),
        "scene_count": len(scene_ids),
        "scene_ids": scene_ids,
        "body_unit_count": len(body_units),
        "body_units": body_units,
        "frames_num": frames_num,
        "dynamic_sample_num": dynamic_sample_num,
        "cloth_sample_num": cloth_sample_num if cloth_sample_num is not None else dynamic_sample_num,
        "volume_sample_num": volume_sample_num if volume_sample_num is not None else dynamic_sample_num,
        "scene_layout": f"stage0_XXXX/{CONTEXT_BASENAME} + stage0_XXXX/{BODY_DIR}/{{kind}}{{slot}}.npz",
        "mapping": {
            "unit": "one training/eval sample = one dynamic body npz + shared scene context",
            "context": "canonical cloth/volume GT tracks for load features",
            "deformable": "target body pos/vel/acc/rest/material in bodies/*.npz",
        },
    }
    with open(ready_root / METADATA_NAME, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return ready_root / METADATA_NAME
