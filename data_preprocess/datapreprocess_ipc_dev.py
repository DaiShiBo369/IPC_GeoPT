#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv


DEFAULT_RAW_ROOT = Path(
    "data_ipc/dev/raw/cybertetic_hands_affine_parts_selfcontact_210f"
)
DEFAULT_OUT_ROOT = Path(
    "data_ipc/dev/processed_11d/cybertetic_hands_affine_parts_selfcontact_210f"
)
FEATURE_LAYOUT = [
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "normal_x",
    "normal_y",
    "normal_z",
    "type_embed",
    "part_embed",
]
TARGET_LAYOUT = ["accel_x", "accel_y", "accel_z"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess IPC dev cloth/hand OBJ sequence into 11D node features "
            "and 3D cloth acceleration targets."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--downsample",
        type=int,
        default=1,
        help=(
            "Point-level downsample stride applied after full x/y assembly. "
            "For example, 4 keeps row indices 0, 4, 8, ..."
        ),
    )
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--end-frame", type=int, default=209)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N frames in the selected frame range.",
    )
    return parser.parse_args()


def frame_name(prefix: str, frame: int) -> str:
    return f"{prefix}_{frame:06d}.obj"


def cloth_path(raw_root: Path, frame: int) -> Path:
    return raw_root / "cloth_sequence" / frame_name("cloth", frame)


def merged_path(raw_root: Path, frame: int) -> Path:
    return raw_root / "merged_surface" / frame_name("scene_surface", frame)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return data


def read_surface(path: Path) -> pv.PolyData:
    if not path.is_file():
        raise FileNotFoundError(f"Missing OBJ file: {path}")

    mesh = pv.read(path)
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()

    if mesh.n_points <= 0:
        raise RuntimeError(f"Mesh has no points: {path}")
    if mesh.n_cells <= 0:
        raise RuntimeError(f"Mesh has no cells: {path}")

    return mesh


def point_positions_and_normals(path: Path) -> tuple[np.ndarray, np.ndarray]:
    mesh = read_surface(path)
    with_normals = mesh.compute_normals(
        point_normals=True,
        cell_normals=False,
        split_vertices=False,
        consistent_normals=True,
        auto_orient_normals=False,
        inplace=False,
    )

    if with_normals.n_points != mesh.n_points:
        raise RuntimeError(
            f"Normal computation changed point count for {path}: "
            f"{mesh.n_points} -> {with_normals.n_points}"
        )
    if "Normals" not in with_normals.point_data:
        raise KeyError(f"PyVista did not produce point Normals for {path}")

    positions = np.asarray(with_normals.points, dtype=np.float64)
    normals = np.asarray(with_normals.point_data["Normals"], dtype=np.float64)
    if normals.shape != positions.shape:
        raise RuntimeError(
            f"Normal shape mismatch for {path}: positions={positions.shape}, "
            f"normals={normals.shape}"
        )

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1.0e-12)
    return positions, normals


@lru_cache(maxsize=8)
def load_cloth_frame(raw_root_str: str, frame: int) -> tuple[np.ndarray, np.ndarray]:
    return point_positions_and_normals(cloth_path(Path(raw_root_str), frame))


@lru_cache(maxsize=8)
def load_merged_frame(raw_root_str: str, frame: int) -> tuple[np.ndarray, np.ndarray]:
    return point_positions_and_normals(merged_path(Path(raw_root_str), frame))


def build_part_embed(component_vertex_counts: list[int], dtype: np.dtype) -> np.ndarray:
    total_hand_vertices = int(sum(component_vertex_counts))
    part_embed = np.empty(total_hand_vertices, dtype=dtype)
    cursor = 0
    for part_index, count in enumerate(component_vertex_counts, start=1):
        next_cursor = cursor + int(count)
        part_embed[cursor:next_cursor] = float(part_index)
        cursor = next_cursor
    if cursor != total_hand_vertices:
        raise RuntimeError("Internal part embedding length mismatch")
    return part_embed


def validate_args(args: argparse.Namespace) -> None:
    if args.start_frame < 1:
        raise ValueError("--start-frame must be >= 1 because cloth acceleration uses t-1")
    if args.end_frame < args.start_frame:
        raise ValueError("--end-frame must be >= --start-frame")
    if args.downsample < 1:
        raise ValueError("--downsample must be >= 1")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when provided")


def selected_frames(args: argparse.Namespace) -> list[int]:
    frames = list(range(args.start_frame, args.end_frame + 1))
    if args.limit is not None:
        frames = frames[: args.limit]
    if not frames:
        raise ValueError("No frames selected")
    return frames


def ensure_can_write(out_root: Path, frames: list[int], overwrite: bool) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    if overwrite:
        return

    existing: list[Path] = []
    for frame in frames:
        existing.extend(
            path
            for path in (
                out_root / f"x_{frame:06d}.npy",
                out_root / f"y_{frame:06d}.npy",
            )
            if path.exists()
        )
    manifest = out_root / "preprocess_manifest.json"
    if manifest.exists():
        existing.append(manifest)

    if existing:
        sample = ", ".join(str(path) for path in existing[:5])
        raise FileExistsError(
            f"Output files already exist under {out_root}. "
            f"Use --overwrite to replace them. Existing sample: {sample}"
        )


def validate_required_files(raw_root: Path, frames: list[int]) -> None:
    first = frames[0]
    last = frames[-1]
    required = [
        raw_root / "simulation_manifest.json",
        cloth_path(raw_root, first - 1),
        cloth_path(raw_root, first),
        cloth_path(raw_root, last + 1),
        merged_path(raw_root, first),
        merged_path(raw_root, last + 1),
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required input files:\n" + "\n".join(str(path) for path in missing)
        )


def load_component_counts(raw_root: Path) -> list[int]:
    manifest = load_json(raw_root / "simulation_manifest.json")
    counts = manifest.get("component_vertex_counts")
    if not isinstance(counts, list) or not counts:
        raise KeyError("simulation_manifest.json missing component_vertex_counts")
    if not all(isinstance(count, int) and count > 0 for count in counts):
        raise ValueError("component_vertex_counts must contain positive integers")

    component_count = manifest.get("component_count")
    if component_count is not None and int(component_count) != len(counts):
        raise ValueError(
            f"component_count={component_count} does not match "
            f"len(component_vertex_counts)={len(counts)}"
        )
    return counts


def validate_topology(
    raw_root_str: str,
    sample_frame: int,
    component_vertex_counts: list[int],
) -> tuple[int, int, int]:
    cloth_pos, _ = load_cloth_frame(raw_root_str, sample_frame)
    merged_pos, _ = load_merged_frame(raw_root_str, sample_frame)

    cloth_vertices = int(cloth_pos.shape[0])
    hand_vertices = int(sum(component_vertex_counts))
    merged_vertices = int(merged_pos.shape[0])
    expected_merged = cloth_vertices + hand_vertices

    if merged_vertices != expected_merged:
        raise RuntimeError(
            f"Merged vertex count mismatch at frame {sample_frame:06d}: "
            f"merged={merged_vertices}, cloth={cloth_vertices}, "
            f"sum(component_vertex_counts)={hand_vertices}, "
            f"expected={expected_merged}"
        )
    return cloth_vertices, hand_vertices, merged_vertices


def assemble_frame(
    raw_root_str: str,
    frame: int,
    cloth_vertices: int,
    hand_vertices: int,
    part_embed: np.ndarray,
    dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    cloth_prev, _ = load_cloth_frame(raw_root_str, frame - 1)
    cloth_pos, cloth_normals = load_cloth_frame(raw_root_str, frame)
    cloth_next, _ = load_cloth_frame(raw_root_str, frame + 1)
    merged_pos, merged_normals = load_merged_frame(raw_root_str, frame)
    merged_next, _ = load_merged_frame(raw_root_str, frame + 1)

    total_vertices = cloth_vertices + hand_vertices
    if cloth_pos.shape != (cloth_vertices, 3):
        raise RuntimeError(f"Unexpected cloth shape at frame {frame:06d}: {cloth_pos.shape}")
    if cloth_prev.shape != cloth_pos.shape or cloth_next.shape != cloth_pos.shape:
        raise RuntimeError(f"Cloth topology changed near frame {frame:06d}")
    if merged_pos.shape != (total_vertices, 3):
        raise RuntimeError(f"Unexpected merged shape at frame {frame:06d}: {merged_pos.shape}")
    if merged_next.shape != merged_pos.shape:
        raise RuntimeError(f"Merged topology changed near frame {frame:06d}")

    hand_pos = merged_pos[cloth_vertices:]
    hand_next = merged_next[cloth_vertices:]
    hand_normals = merged_normals[cloth_vertices:]

    x = np.empty((total_vertices, len(FEATURE_LAYOUT)), dtype=dtype)
    y = np.zeros((total_vertices, len(TARGET_LAYOUT)), dtype=dtype)

    x[:cloth_vertices, 0:3] = cloth_pos
    x[:cloth_vertices, 3:6] = cloth_pos - cloth_prev
    x[:cloth_vertices, 6:9] = cloth_normals
    x[:cloth_vertices, 9] = 1.0
    x[:cloth_vertices, 10] = 0.0

    x[cloth_vertices:, 0:3] = hand_pos
    x[cloth_vertices:, 3:6] = hand_next - hand_pos
    x[cloth_vertices:, 6:9] = hand_normals
    x[cloth_vertices:, 9] = 0.0
    x[cloth_vertices:, 10] = part_embed

    y[:cloth_vertices] = cloth_next + cloth_prev - 2.0 * cloth_pos

    if not np.isfinite(x).all():
        raise RuntimeError(f"Non-finite values found in x for frame {frame:06d}")
    if not np.isfinite(y).all():
        raise RuntimeError(f"Non-finite values found in y for frame {frame:06d}")

    return x, y


def write_manifest(
    out_root: Path,
    args: argparse.Namespace,
    frames: list[int],
    cloth_vertices: int,
    hand_vertices: int,
    component_vertex_counts: list[int],
    dtype: np.dtype,
    processed_point_count: int,
) -> None:
    total_vertices = cloth_vertices + hand_vertices
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(args.raw_root),
        "out_root": str(args.out_root),
        "simulation_manifest": str(args.raw_root / "simulation_manifest.json"),
        "requested_frame_range": {
            "start_frame": args.start_frame,
            "end_frame": args.end_frame,
            "limit": args.limit,
        },
        "processed_frames": frames,
        "frame_rule": "skip endpoint frames; each sample at frame t uses t-1, t, and t+1",
        "vertex_counts": {
            "cloth": cloth_vertices,
            "hand": hand_vertices,
            "total": total_vertices,
            "component_count": len(component_vertex_counts),
            "component_vertex_counts": component_vertex_counts,
        },
        "processed_point_count": processed_point_count,
        "downsample": args.downsample,
        "downsample_rule": (
            "after assembling full x/y for each frame, keep rows [0::downsample]; "
            "1-based selected point ids are 1, 1+downsample, 1+2*downsample, ..."
        ),
        "point_order": "cloth vertices first, merged-surface hand vertices second",
        "feature_layout": FEATURE_LAYOUT,
        "target_layout": TARGET_LAYOUT,
        "dtype": str(dtype),
        "velocity_rule": {
            "cloth": "cloth_pos[t] - cloth_pos[t-1], no dt division",
            "hand": "hand_pos[t+1] - hand_pos[t], no dt division",
        },
        "target_rule": "acceleration",
        "target_formula": {
            "cloth": "cloth_pos[t+1] + cloth_pos[t-1] - 2 * cloth_pos[t]",
            "hand": "[0, 0, 0]",
        },
        "normal_rule": {
            "cloth": "PyVista compute_normals(point_normals=True) on cloth_sequence OBJ",
            "hand": (
                "PyVista compute_normals(point_normals=True) on merged_surface OBJ, "
                "then slice vertices [cloth_count:]"
            ),
        },
        "embed_rule": {
            "type_embed": {"cloth": 1.0, "hand": 0.0},
            "part_embed": {
                "cloth": 0.0,
                "hand": "component ranges from simulation_manifest.json mapped to 1.0..190.0",
            },
        },
        "output_files": {
            "x": "x_%06d.npy, shape=(processed_point_count, 11)",
            "y": "y_%06d.npy, shape=(processed_point_count, 3)",
        },
    }
    with (out_root / "preprocess_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def main() -> None:
    args = parse_args()
    validate_args(args)

    raw_root = args.raw_root
    out_root = args.out_root
    frames = selected_frames(args)
    dtype = np.dtype(args.dtype)
    raw_root_str = str(raw_root)

    validate_required_files(raw_root, frames)
    ensure_can_write(out_root, frames, args.overwrite)

    component_vertex_counts = load_component_counts(raw_root)
    cloth_vertices, hand_vertices, merged_vertices = validate_topology(
        raw_root_str, frames[0], component_vertex_counts
    )
    part_embed = build_part_embed(component_vertex_counts, dtype)

    print(
        "[Info] "
        f"frames={frames[0]:06d}..{frames[-1]:06d} count={len(frames)} "
        f"cloth={cloth_vertices} hand={hand_vertices} merged={merged_vertices} "
        f"downsample={args.downsample} dtype={dtype}"
    )

    processed_point_count: int | None = None
    for index, frame in enumerate(frames, start=1):
        x, y = assemble_frame(
            raw_root_str=raw_root_str,
            frame=frame,
            cloth_vertices=cloth_vertices,
            hand_vertices=hand_vertices,
            part_embed=part_embed,
            dtype=dtype,
        )
        x = np.ascontiguousarray(x[:: args.downsample])
        y = np.ascontiguousarray(y[:: args.downsample])
        if processed_point_count is None:
            processed_point_count = int(x.shape[0])
        elif x.shape[0] != processed_point_count:
            raise RuntimeError(
                f"Processed point count changed at frame {frame:06d}: "
                f"{x.shape[0]} != {processed_point_count}"
            )
        x_path = out_root / f"x_{frame:06d}.npy"
        y_path = out_root / f"y_{frame:06d}.npy"
        np.save(x_path, x)
        np.save(y_path, y)
        print(f"[OK] {index:04d}/{len(frames):04d} frame={frame:06d} x={x.shape} y={y.shape}")

    if processed_point_count is None:
        raise RuntimeError("No frames were processed")

    write_manifest(
        out_root=out_root,
        args=args,
        frames=frames,
        cloth_vertices=cloth_vertices,
        hand_vertices=hand_vertices,
        component_vertex_counts=component_vertex_counts,
        dtype=dtype,
        processed_point_count=int(processed_point_count),
    )
    print(f"[Done] wrote manifest: {out_root / 'preprocess_manifest.json'}")


if __name__ == "__main__":
    main()
