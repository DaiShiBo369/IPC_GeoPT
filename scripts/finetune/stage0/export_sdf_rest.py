#!/usr/bin/env python3
"""Export per-body rest SDF grids (cloth + volume) into Plan-B ready_data sidecars."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finetune.stage0.mesh_faces import load_object_surface_tris
from scripts.finetune.stage0.preprocess import METADATA_NAME, _resolve_raw_root
from scripts.finetune.stage0.scene_state import load_plan_b_context
from scripts.finetune.stage0.sdf_rest import (
    SDF_REST_SCHEMA_VERSION,
    build_sdf_grid_from_mesh,
    sdf_rest_npz_path,
)


def _canonicalize_vertices(
    vertices: np.ndarray,
    center: np.ndarray,
    scale: float,
) -> np.ndarray:
    return ((vertices.astype(np.float64) - center.reshape(1, 3)) / float(scale)).astype(np.float64)


def _load_rest_vertices(scene_dir: Path, object_index: int) -> np.ndarray:
    topo_path = scene_dir / "objects" / f"obj_{int(object_index):02d}_topology.npz"
    if not topo_path.is_file():
        raise FileNotFoundError(f"missing topology: {topo_path}")
    topo = np.load(topo_path)
    return np.asarray(topo["vertices_rest"], dtype=np.float64)


def _load_surface_triangles(scene_dir: Path, object_index: int) -> np.ndarray:
    tris = load_object_surface_tris(scene_dir, object_index, np.array([0], dtype=np.int64))
    if tris.size == 0:
        topo_path = scene_dir / "objects" / f"obj_{int(object_index):02d}_topology.npz"
        topo = np.load(topo_path)
        if "surface_triangles" in topo.files and topo["surface_triangles"].size:
            return np.asarray(topo["surface_triangles"], dtype=np.int64)
        if "triangles" in topo.files:
            return np.asarray(topo["triangles"], dtype=np.int64)
        raise ValueError(f"no surface triangles for obj_{object_index:02d}")
    # Full mesh triangles (not remapped to subsample).
    topo_path = scene_dir / "objects" / f"obj_{int(object_index):02d}_topology.npz"
    topo = np.load(topo_path)
    if "surface_triangles" in topo.files and topo["surface_triangles"].size:
        return np.asarray(topo["surface_triangles"], dtype=np.int64)
    return np.asarray(topo["triangles"], dtype=np.int64)


def export_body_sdf_rest(
    *,
    raw_scene_dir: Path,
    ready_scene_dir: Path,
    body_kind: str,
    slot: int,
    object_index: int,
    grid_res: int,
    padding: float,
    normalize_phi: bool,
    phi_clip: float,
    overwrite: bool,
) -> Path | None:
    out_path = sdf_rest_npz_path(ready_scene_dir, body_kind, slot)
    if out_path.is_file() and not overwrite:
        return out_path

    ctx = load_plan_b_context(ready_scene_dir)
    center = np.asarray(ctx["center"].detach().cpu().numpy(), dtype=np.float64)
    scale = float(ctx["scale"])

    verts_world = _load_rest_vertices(raw_scene_dir, object_index)
    tris = _load_surface_triangles(raw_scene_dir, object_index)
    verts = _canonicalize_vertices(verts_world, center, scale)

    grid = build_sdf_grid_from_mesh(
        verts,
        tris,
        grid_res=grid_res,
        padding=padding,
        normalize_phi=normalize_phi,
        phi_clip=phi_clip,
    )
    np.savez(
        out_path,
        body_kind=np.asarray(body_kind),
        slot=np.int32(slot),
        object_index=np.int32(object_index),
        center=center.astype(np.float32),
        scale=np.float32(scale),
        **grid,
    )
    return out_path


def export_ready_sdf_rest(
    *,
    raw_root: Path,
    ready_root: Path,
    grid_res: int = 128,
    padding: float = 0.05,
    normalize_phi: bool = False,
    phi_clip: float = 2.0,
    overwrite: bool = False,
) -> dict:
    raw_root = _resolve_raw_root(Path(raw_root))
    ready_root = Path(ready_root)
    meta_path = ready_root / METADATA_NAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing {meta_path}; run stage0 preprocess first")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    body_units = meta.get("body_units") or []
    if not body_units:
        raise RuntimeError(f"no body_units in {meta_path}")

    exported: list[str] = []
    skipped: list[str] = []
    for row in body_units:
        kind = str(row["body_kind"])
        if kind not in ("cloth", "volume"):
            continue
        slot = int(row["slot"])
        scene_id = str(row["scene_id"])
        raw_scene = raw_root / scene_id
        ready_scene = ready_root / scene_id
        ctx_path = ready_scene / "context.npz"
        if not ctx_path.is_file():
            skipped.append(f"{scene_id}/{kind}{slot:03d}: missing context")
            continue

        from scripts.finetune.stage0.objects import classify_scene_objects, load_scene_meta

        objects = classify_scene_objects(load_scene_meta(raw_scene))
        if kind == "cloth":
            if slot >= len(objects.cloth_indices):
                skipped.append(f"{scene_id}/{kind}{slot:03d}: slot out of range")
                continue
            object_index = objects.cloth_indices[slot]
        else:
            if slot >= len(objects.volume_indices):
                skipped.append(f"{scene_id}/{kind}{slot:03d}: slot out of range")
                continue
            object_index = objects.volume_indices[slot]

        rel = f"{scene_id}/{kind}{slot:03d}"
        try:
            out = export_body_sdf_rest(
                raw_scene_dir=raw_scene,
                ready_scene_dir=ready_scene,
                body_kind=kind,
                slot=slot,
                object_index=object_index,
                grid_res=grid_res,
                padding=padding,
                normalize_phi=normalize_phi,
                phi_clip=phi_clip,
                overwrite=overwrite,
            )
            if out is not None:
                exported.append(str(out.relative_to(ready_root)))
        except Exception as exc:
            skipped.append(f"{rel}: {exc}")

    sdf_meta = {
        "schema_version": SDF_REST_SCHEMA_VERSION,
        "grid_res": grid_res,
        "padding": padding,
        "normalize_phi": normalize_phi,
        "phi_clip": phi_clip,
        "layout": "stage0_XXXX/bodies/{kind}{slot}_sdf_rest.npz",
        "exported_count": len(exported),
        "skipped": skipped,
    }
    meta["sdf_rest"] = sdf_meta
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {"exported": exported, "skipped": skipped, "metadata": sdf_meta}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default="/essfs10/qianrui/data/stage0_random_drop_1k_meshground_a/raw_data",
    )
    parser.add_argument(
        "--ready-root",
        type=Path,
        default="/Node10_nvme/iat2/geopt_cache/stage0_meshground_a/ready_data",
    )
    parser.add_argument("--grid-res", type=int, default=128)
    parser.add_argument("--padding", type=float, default=0.05)
    parser.add_argument("--normalize-phi", action="store_true")
    parser.add_argument("--phi-clip", type=float, default=2.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = export_ready_sdf_rest(
        raw_root=args.raw_root,
        ready_root=args.ready_root,
        grid_res=args.grid_res,
        padding=args.padding,
        normalize_phi=bool(args.normalize_phi),
        phi_clip=args.phi_clip,
        overwrite=args.overwrite,
    )
    print(f"exported {len(summary['exported'])} sdf_rest grids")
    if summary["skipped"]:
        print(f"skipped {len(summary['skipped'])}:")
        for line in summary["skipped"][:20]:
            print(f"  {line}")
        if len(summary["skipped"]) > 20:
            print(f"  ... and {len(summary['skipped']) - 20} more")


if __name__ == "__main__":
    main()
