#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import site
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

user_site = site.getusersitepackages()
if isinstance(user_site, str):
    user_site_paths = {user_site}
else:
    user_site_paths = set(user_site)
sys.path = [path for path in sys.path if path not in user_site_paths]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-geopt")

import numpy as np
import pyvista as pv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_preprocess.datapreprocess_ipc_dev import (  # noqa: E402
    FEATURE_LAYOUT,
    TARGET_LAYOUT,
    cloth_path,
    load_json,
    merged_path,
    read_surface,
)


DEFAULT_RAW_ROOT = Path(
    "data_ipc/dev/raw/cybertetic_hands_affine_parts_selfcontact_210f"
)
DEFAULT_PROCESSED_ROOT = Path(
    "data_ipc/dev/processed_11d_full/cybertetic_hands_affine_parts_selfcontact_210f"
)
DEFAULT_CHECKPOINT = Path("checkpoints/ipc_geopt_finetune_500ep.pt")
DEFAULT_OUTPUT_DIR = Path("results/ipc_geopt_finetune_500ep_rollout_full")

EXPECTED_FEATURE_LAYOUT = [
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
EXPECTED_TARGET_LAYOUT = ["accel_x", "accel_y", "accel_z"]


@dataclass
class RolloutFrame:
    frame_id: int
    combined_positions: np.ndarray
    cloth_positions: np.ndarray
    hand_positions: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Autoregressively roll out the full-point IPC test frames and make "
            "a simple cloth/hand geometry preview video."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--start-frame", type=int, default=180)
    parser.add_argument("--rollout-frames", type=int, default=29)
    parser.add_argument("--ntrain", type=int, default=180)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gpu", type=str, default="0", help="GPU index, or 'cpu'.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--render-hand-stride", type=int, default=4)
    parser.add_argument("--render-cloth-face-stride", type=int, default=1)
    parser.add_argument("--ffmpeg", type=str, default="ffmpeg")
    parser.add_argument("--keep-pngs", action="store_true")
    parser.add_argument("--expected-cloth-points", type=int, default=16641)
    parser.add_argument("--expected-hand-points", type=int, default=96532)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.start_frame < 1:
        raise ValueError("--start-frame must be >= 1")
    if args.rollout_frames <= 0:
        raise ValueError("--rollout-frames must be positive")
    if args.ntrain <= 0:
        raise ValueError("--ntrain must be positive")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.video_width <= 0 or args.video_height <= 0:
        raise ValueError("--video-width and --video-height must be positive")
    if args.render_hand_stride <= 0:
        raise ValueError("--render-hand-stride must be positive")
    if args.render_cloth_face_stride <= 0:
        raise ValueError("--render-cloth-face-stride must be positive")


def as_repo_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def discover_frame_ids(processed_root: Path) -> list[int]:
    pattern = re.compile(r"x_(\d{6})\.npy$")
    x_ids = sorted(
        int(match.group(1))
        for path in processed_root.iterdir()
        if (match := pattern.match(path.name))
    )
    y_ids = sorted(
        int(path.stem.split("_")[1])
        for path in processed_root.glob("y_*.npy")
    )
    if not x_ids:
        raise RuntimeError(f"No x_*.npy files found under {processed_root}")
    if x_ids != y_ids:
        raise RuntimeError("Processed x/y frame ids do not match")
    expected = list(range(x_ids[0], x_ids[-1] + 1))
    if x_ids != expected:
        missing = sorted(set(expected) - set(x_ids))
        raise RuntimeError(f"Processed frame ids are not continuous; missing {missing[:20]}")
    return x_ids


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def load_processed_x(processed_root: Path, frame_id: int) -> np.ndarray:
    path = processed_root / f"x_{frame_id:06d}.npy"
    require_file(path)
    x = np.load(path)
    if x.ndim != 2 or x.shape[1] != 11:
        raise RuntimeError(f"{path} must have shape (N, 11), got {x.shape}")
    if not np.isfinite(x).all():
        raise RuntimeError(f"Non-finite values found in {path}")
    return np.ascontiguousarray(x, dtype=np.float32)


def validate_finite(name: str, array: np.ndarray, frame_id: int) -> None:
    if not np.isfinite(array).all():
        raise RuntimeError(f"Non-finite {name} values at frame {frame_id:06d}")


def validate_manifest(
    raw_root: Path,
    processed_root: Path,
    expected_cloth_points: int,
    expected_hand_points: int,
) -> tuple[dict[str, Any], int, int, int]:
    manifest_path = processed_root / "preprocess_manifest.json"
    require_file(manifest_path)
    manifest = load_json(manifest_path)
    if int(manifest.get("downsample", -1)) != 1:
        raise RuntimeError(f"{manifest_path} must have downsample=1")
    if manifest.get("feature_layout") != EXPECTED_FEATURE_LAYOUT:
        raise RuntimeError(f"{manifest_path} feature_layout is not the expected 11D IPC layout")
    if manifest.get("target_layout") != EXPECTED_TARGET_LAYOUT:
        raise RuntimeError(f"{manifest_path} target_layout is not the expected 3D acceleration layout")

    counts = manifest.get("vertex_counts")
    if not isinstance(counts, dict):
        raise RuntimeError(f"{manifest_path} missing vertex_counts")
    cloth_vertices = int(counts["cloth"])
    hand_vertices = int(counts["hand"])
    total_vertices = int(counts["total"])
    if cloth_vertices != expected_cloth_points or hand_vertices != expected_hand_points:
        raise RuntimeError(
            "Unexpected full IPC vertex counts: "
            f"cloth={cloth_vertices}, hand={hand_vertices}, "
            f"expected cloth={expected_cloth_points}, hand={expected_hand_points}"
        )
    if total_vertices != cloth_vertices + hand_vertices:
        raise RuntimeError("Manifest total vertex count does not match cloth + hand")
    if int(manifest.get("processed_point_count", -1)) != total_vertices:
        raise RuntimeError("Full processed data must keep all points when downsample=1")

    raw_manifest = load_json(raw_root / "simulation_manifest.json")
    component_counts = raw_manifest.get("component_vertex_counts")
    if not isinstance(component_counts, list) or sum(component_counts) != hand_vertices:
        raise RuntimeError("Raw hand component counts do not match processed manifest")
    return manifest, cloth_vertices, hand_vertices, total_vertices


def validate_raw_counts_for_frame(
    raw_root: Path,
    frame_id: int,
    cloth_vertices: int,
    hand_vertices: int,
) -> None:
    cloth_mesh = read_surface(cloth_path(raw_root, frame_id))
    merged_mesh = read_surface(merged_path(raw_root, frame_id))
    total_vertices = cloth_vertices + hand_vertices
    if cloth_mesh.n_points != cloth_vertices:
        raise RuntimeError(
            f"Cloth count changed at frame {frame_id:06d}: "
            f"{cloth_mesh.n_points} != {cloth_vertices}"
        )
    if merged_mesh.n_points != total_vertices:
        raise RuntimeError(
            f"Merged count changed at frame {frame_id:06d}: "
            f"{merged_mesh.n_points} != {total_vertices}"
        )


def compute_cloth_target_stats(
    processed_root: Path,
    train_frame_ids: list[int],
) -> dict[str, np.ndarray | int]:
    target_sum = np.zeros(3, dtype=np.float64)
    target_sq_sum = np.zeros(3, dtype=np.float64)
    cloth_points = 0
    for frame_id in train_frame_ids:
        x = np.load(processed_root / f"x_{frame_id:06d}.npy", mmap_mode="r")
        y = np.load(processed_root / f"y_{frame_id:06d}.npy", mmap_mode="r")
        if x.ndim != 2 or x.shape[1] != 11:
            raise RuntimeError(f"x_{frame_id:06d}.npy must have shape (N, 11)")
        if y.ndim != 2 or y.shape[1] != 3 or y.shape[0] != x.shape[0]:
            raise RuntimeError(f"y_{frame_id:06d}.npy must have shape (N, 3)")
        cloth_y = np.asarray(y[x[:, 9] > 0.5], dtype=np.float64)
        if cloth_y.size == 0:
            raise RuntimeError(f"Frame {frame_id:06d} has no cloth targets")
        target_sum += cloth_y.sum(axis=0)
        target_sq_sum += np.square(cloth_y).sum(axis=0)
        cloth_points += int(cloth_y.shape[0])

    mean = target_sum / cloth_points
    variance = np.maximum(target_sq_sum / cloth_points - np.square(mean), 0.0)
    std = np.maximum(np.sqrt(variance), 1.0e-8)
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "count": cloth_points,
    }


def make_model_args(total_vertices: int) -> SimpleNamespace:
    return SimpleNamespace(
        space_dim=3,
        fun_dim=11,
        out_dim=3,
        geotype="unstructured",
        model="Transolver",
        n_hidden=256,
        n_layers=8,
        n_heads=8,
        act="gelu",
        mlp_ratio=2,
        dropout=0.0,
        checkpoint=0,
        slice_num=32,
        shapelist=[total_vertices],
        unified_pos=False,
    )


def load_model(checkpoint_path: Path, total_vertices: int, gpu: str):
    if gpu.lower() != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    import torch
    from models.model_factory import get_model

    device = torch.device("cuda" if gpu.lower() != "cpu" and torch.cuda.is_available() else "cpu")
    model = get_model(make_model_args(total_vertices)).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(checkpoint)
    model.eval()
    return torch, model, device


def compute_predicted_cloth_normals(
    cloth_template: pv.PolyData,
    positions: np.ndarray,
    frame_id: int,
) -> np.ndarray:
    if positions.shape != (cloth_template.n_points, 3):
        raise RuntimeError(
            f"Predicted cloth shape mismatch at frame {frame_id:06d}: "
            f"{positions.shape} != ({cloth_template.n_points}, 3)"
        )
    mesh = cloth_template.copy(deep=True)
    mesh.points = np.asarray(positions, dtype=np.float64)
    with_normals = mesh.compute_normals(
        point_normals=True,
        cell_normals=False,
        split_vertices=False,
        consistent_normals=True,
        auto_orient_normals=False,
        inplace=False,
    )
    if "Normals" not in with_normals.point_data:
        raise RuntimeError(f"PyVista did not compute cloth normals for frame {frame_id:06d}")
    normals = np.asarray(with_normals.point_data["Normals"], dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1.0e-12)
    normals = np.ascontiguousarray(normals, dtype=np.float32)
    validate_finite("cloth normal", normals, frame_id)
    return normals


def assemble_next_input(
    raw_next_x: np.ndarray,
    cloth_positions: np.ndarray,
    cloth_velocity: np.ndarray,
    cloth_normals: np.ndarray,
    cloth_vertices: int,
) -> np.ndarray:
    next_x = np.ascontiguousarray(raw_next_x.copy(), dtype=np.float32)
    next_x[:cloth_vertices, 0:3] = cloth_positions
    next_x[:cloth_vertices, 3:6] = cloth_velocity
    next_x[:cloth_vertices, 6:9] = cloth_normals
    next_x[:cloth_vertices, 9] = 1.0
    next_x[:cloth_vertices, 10] = 0.0
    return next_x


def ensure_output_dir(output_dir: Path, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = []
    for pattern in (
        "pred_positions_*.npy",
        "cloth_state_*.npz",
        "rollout_manifest.json",
        "rollout_test_*.mp4",
    ):
        existing.extend(output_dir.glob(pattern))
    frames_dir = output_dir / "frames"
    if frames_dir.exists():
        existing.extend(frames_dir.glob("*.png"))
    if existing and not overwrite:
        sample = ", ".join(str(path) for path in sorted(existing)[:5])
        raise FileExistsError(f"Output files already exist. Use --overwrite. Sample: {sample}")
    if overwrite:
        for path in existing:
            path.unlink()


def save_rollout_frame(
    output_dir: Path,
    frame_id: int,
    next_x: np.ndarray,
    cloth_velocity: np.ndarray,
    cloth_accel: np.ndarray,
    cloth_normals: np.ndarray,
) -> None:
    np.save(output_dir / f"pred_positions_{frame_id:06d}.npy", next_x[:, 0:3])
    np.savez_compressed(
        output_dir / f"cloth_state_{frame_id:06d}.npz",
        frame_id=np.array(frame_id, dtype=np.int64),
        cloth_positions=next_x[: cloth_velocity.shape[0], 0:3],
        cloth_velocity=cloth_velocity,
        cloth_accel=cloth_accel,
        cloth_normals=cloth_normals,
    )


def predict_acceleration(
    torch,
    model,
    device,
    current_x: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    expected_shape: tuple[int, int, int],
) -> np.ndarray:
    pos = torch.from_numpy(current_x[:, 0:3]).unsqueeze(0).to(device=device, dtype=torch.float32)
    fx = torch.from_numpy(current_x).unsqueeze(0).to(device=device, dtype=torch.float32)
    if tuple(fx.shape) != expected_shape:
        raise RuntimeError(f"Model input tensor shape mismatch: {tuple(fx.shape)} != {expected_shape}")
    mean = torch.as_tensor(target_mean, device=device, dtype=torch.float32).view(1, 1, 3)
    std = torch.as_tensor(target_std, device=device, dtype=torch.float32).view(1, 1, 3)
    with torch.inference_mode():
        raw_accel = model(pos, fx)
        if tuple(raw_accel.shape) != (expected_shape[0], expected_shape[1], 3):
            raise RuntimeError(f"Model output shape mismatch: {tuple(raw_accel.shape)}")
        accel = raw_accel * std + mean
    accel_np = accel.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
    return np.ascontiguousarray(accel_np)


def faces_to_triangles(faces: np.ndarray, stride: int) -> np.ndarray:
    triangles: list[list[int]] = []
    cursor = 0
    while cursor < faces.size:
        n_points = int(faces[cursor])
        point_ids = faces[cursor + 1 : cursor + 1 + n_points]
        if point_ids.size != n_points:
            raise RuntimeError("Malformed mesh faces")
        for face_index in range(1, n_points - 1):
            triangles.append(
                [
                    int(point_ids[0]),
                    int(point_ids[face_index]),
                    int(point_ids[face_index + 1]),
                ]
            )
        cursor += n_points + 1
    if not triangles:
        raise RuntimeError("No triangular faces could be built from mesh")
    return np.asarray(triangles[::stride], dtype=np.int64)


def compute_bounds(frames: list[RolloutFrame]) -> tuple[float, float, float, float, float, float]:
    mins = np.full(3, np.inf, dtype=np.float64)
    maxs = np.full(3, -np.inf, dtype=np.float64)
    for frame in frames:
        mins = np.minimum(mins, frame.combined_positions.min(axis=0))
        maxs = np.maximum(maxs, frame.combined_positions.max(axis=0))
    pad = max(float(np.max(maxs - mins)) * 0.05, 1.0e-6)
    mins -= pad
    maxs += pad
    return (mins[0], maxs[0], mins[1], maxs[1], mins[2], maxs[2])


def render_png_frames(
    output_dir: Path,
    frames: list[RolloutFrame],
    cloth_faces: np.ndarray,
    video_width: int,
    video_height: int,
    render_hand_stride: int,
    render_cloth_face_stride: int,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    bounds = compute_bounds(frames)
    cloth_triangles = faces_to_triangles(cloth_faces, render_cloth_face_stride)
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    extents = np.array([xmax - xmin, ymax - ymin, zmax - zmin], dtype=np.float64)
    dpi = 100
    for index, frame in enumerate(frames):
        fig = plt.figure(
            figsize=(video_width / dpi, video_height / dpi),
            dpi=dpi,
            facecolor="white",
        )
        ax = fig.add_subplot(111, projection="3d")
        hand_points = frame.hand_positions[::render_hand_stride]
        ax.scatter(
            hand_points[:, 0],
            hand_points[:, 1],
            hand_points[:, 2],
            c="#C44E52",
            s=0.25,
            marker=".",
            depthshade=False,
            linewidths=0,
        )
        ax.plot_trisurf(
            frame.cloth_positions[:, 0],
            frame.cloth_positions[:, 1],
            frame.cloth_positions[:, 2],
            triangles=cloth_triangles,
            color="#2F7CBF",
            linewidth=0,
            antialiased=False,
            shade=True,
        )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_zlim(zmin, zmax)
        ax.set_box_aspect(extents)
        ax.view_init(elev=22, azim=-62)
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        fig.savefig(frames_dir / f"frame_{index:06d}.png", dpi=dpi)
        plt.close(fig)
    return frames_dir


def encode_video(
    frames_dir: Path,
    output_path: Path,
    ffmpeg: str,
    fps: int,
) -> None:
    ffmpeg_bin = shutil.which(ffmpeg) if os.sep not in ffmpeg else ffmpeg
    if ffmpeg_bin is None:
        raise FileNotFoundError(f"ffmpeg executable not found: {ffmpeg}")
    command = [
        ffmpeg_bin,
        "-v",
        "error",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%06d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    subprocess.run(command, check=True)


def write_manifest(
    output_dir: Path,
    args: argparse.Namespace,
    processed_manifest: dict[str, Any],
    target_stats: dict[str, np.ndarray | int],
    frames: list[RolloutFrame],
    input_shape: tuple[int, int, int],
    device: str,
    video_path: Path | None,
) -> None:
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(args.raw_root),
        "processed_root": str(args.processed_root),
        "checkpoint": str(args.checkpoint),
        "start_frame": args.start_frame,
        "rollout_frames": args.rollout_frames,
        "predicted_frames": [frame.frame_id for frame in frames],
        "model_input_shape": list(input_shape),
        "model_config": vars(make_model_args(input_shape[1])),
        "device": device,
        "feature_layout": FEATURE_LAYOUT,
        "target_layout": TARGET_LAYOUT,
        "target_normalization": {
            "mean": np.asarray(target_stats["mean"]).tolist(),
            "std": np.asarray(target_stats["std"]).tolist(),
            "count": int(target_stats["count"]),
        },
        "vertex_counts": processed_manifest["vertex_counts"],
        "video": None if video_path is None else str(video_path),
    }
    with (output_dir / "rollout_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def run_rollout(args: argparse.Namespace) -> tuple[list[RolloutFrame], dict[str, Any], dict[str, Any], str]:
    raw_root = as_repo_path(args.raw_root)
    processed_root = as_repo_path(args.processed_root)
    checkpoint = as_repo_path(args.checkpoint)
    output_dir = as_repo_path(args.output_dir)

    require_file(checkpoint)
    frame_ids = discover_frame_ids(processed_root)
    final_frame = args.start_frame + args.rollout_frames
    required_frames = set(range(args.start_frame, final_frame + 1))
    missing = sorted(required_frames - set(frame_ids))
    if missing:
        raise RuntimeError(f"Processed rollout frames missing: {missing[:20]}")
    if len(frame_ids) < args.ntrain:
        raise RuntimeError(f"--ntrain={args.ntrain} exceeds available frames={len(frame_ids)}")

    processed_manifest, cloth_vertices, hand_vertices, total_vertices = validate_manifest(
        raw_root,
        processed_root,
        args.expected_cloth_points,
        args.expected_hand_points,
    )
    if FEATURE_LAYOUT != EXPECTED_FEATURE_LAYOUT or TARGET_LAYOUT != EXPECTED_TARGET_LAYOUT:
        raise RuntimeError("Imported IPC preprocessing layout constants do not match expected layout")

    ensure_output_dir(output_dir, args.overwrite)

    train_frame_ids = frame_ids[: args.ntrain]
    target_stats = compute_cloth_target_stats(processed_root, train_frame_ids)
    torch, model, device = load_model(checkpoint, total_vertices, args.gpu)
    input_shape = (1, total_vertices, 11)

    current_x = load_processed_x(processed_root, args.start_frame)
    if current_x.shape != (total_vertices, 11):
        raise RuntimeError(
            f"Initial full input x_{args.start_frame:06d}.npy has shape "
            f"{current_x.shape}, expected {(total_vertices, 11)}"
        )
    current_cloth_pos = np.ascontiguousarray(current_x[:cloth_vertices, 0:3], dtype=np.float32)
    current_cloth_vel = np.ascontiguousarray(current_x[:cloth_vertices, 3:6], dtype=np.float32)
    validate_finite("initial cloth position", current_cloth_pos, args.start_frame)
    validate_finite("initial cloth velocity", current_cloth_vel, args.start_frame)
    validate_raw_counts_for_frame(raw_root, args.start_frame, cloth_vertices, hand_vertices)

    cloth_template = read_surface(cloth_path(raw_root, args.start_frame))
    if cloth_template.n_points != cloth_vertices:
        raise RuntimeError("Raw cloth template count does not match processed cloth count")

    frames: list[RolloutFrame] = []
    for step in range(args.rollout_frames):
        source_frame = args.start_frame + step
        next_frame = source_frame + 1
        validate_raw_counts_for_frame(raw_root, next_frame, cloth_vertices, hand_vertices)

        accel = predict_acceleration(
            torch=torch,
            model=model,
            device=device,
            current_x=current_x,
            target_mean=np.asarray(target_stats["mean"], dtype=np.float32),
            target_std=np.asarray(target_stats["std"], dtype=np.float32),
            expected_shape=input_shape,
        )
        validate_finite("model acceleration", accel, source_frame)
        cloth_accel = np.ascontiguousarray(accel[:cloth_vertices], dtype=np.float32)
        current_cloth_vel = np.ascontiguousarray(current_cloth_vel + cloth_accel, dtype=np.float32)
        current_cloth_pos = np.ascontiguousarray(current_cloth_pos + current_cloth_vel, dtype=np.float32)
        validate_finite("predicted cloth velocity", current_cloth_vel, next_frame)
        validate_finite("predicted cloth position", current_cloth_pos, next_frame)

        cloth_normals = compute_predicted_cloth_normals(
            cloth_template,
            current_cloth_pos,
            next_frame,
        )
        raw_next_x = load_processed_x(processed_root, next_frame)
        if raw_next_x.shape != (total_vertices, 11):
            raise RuntimeError(
                f"x_{next_frame:06d}.npy has shape {raw_next_x.shape}, "
                f"expected {(total_vertices, 11)}"
            )
        next_x = assemble_next_input(
            raw_next_x=raw_next_x,
            cloth_positions=current_cloth_pos,
            cloth_velocity=current_cloth_vel,
            cloth_normals=cloth_normals,
            cloth_vertices=cloth_vertices,
        )
        validate_finite("assembled model input", next_x, next_frame)
        save_rollout_frame(output_dir, next_frame, next_x, current_cloth_vel, cloth_accel, cloth_normals)

        frames.append(
            RolloutFrame(
                frame_id=next_frame,
                combined_positions=np.ascontiguousarray(next_x[:, 0:3], dtype=np.float32),
                cloth_positions=np.ascontiguousarray(next_x[:cloth_vertices, 0:3], dtype=np.float32),
                hand_positions=np.ascontiguousarray(next_x[cloth_vertices:, 0:3], dtype=np.float32),
            )
        )
        current_x = next_x
        print(
            f"[OK] rollout {step + 1:03d}/{args.rollout_frames:03d} frame={next_frame:06d}",
            flush=True,
        )

    if len(frames) != args.rollout_frames:
        raise RuntimeError(f"Rollout frame count mismatch: {len(frames)} != {args.rollout_frames}")
    return frames, processed_manifest, target_stats, str(device)


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.raw_root = as_repo_path(args.raw_root)
    args.processed_root = as_repo_path(args.processed_root)
    args.checkpoint = as_repo_path(args.checkpoint)
    args.output_dir = as_repo_path(args.output_dir)

    frames, processed_manifest, target_stats, device = run_rollout(args)
    video_path: Path | None = None
    if not args.skip_video:
        cloth_template = read_surface(cloth_path(args.raw_root, args.start_frame))
        cloth_faces = np.asarray(cloth_template.faces, dtype=np.int64)
        frames_dir = render_png_frames(
            output_dir=args.output_dir,
            frames=frames,
            cloth_faces=cloth_faces,
            video_width=args.video_width,
            video_height=args.video_height,
            render_hand_stride=args.render_hand_stride,
            render_cloth_face_stride=args.render_cloth_face_stride,
        )
        first_frame = frames[0].frame_id
        last_frame = frames[-1].frame_id
        video_path = args.output_dir / f"rollout_test_{first_frame}_{last_frame}.mp4"
        encode_video(frames_dir, video_path, args.ffmpeg, args.fps)
        if not args.keep_pngs:
            for png_path in frames_dir.glob("*.png"):
                png_path.unlink()
    write_manifest(
        output_dir=args.output_dir,
        args=args,
        processed_manifest=processed_manifest,
        target_stats=target_stats,
        frames=frames,
        input_shape=(1, int(processed_manifest["vertex_counts"]["total"]), 11),
        device=device,
        video_path=video_path,
    )
    print(f"[Done] wrote rollout outputs to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
