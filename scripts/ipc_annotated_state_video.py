#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ipc_rollout_video import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_RAW_ROOT,
    as_repo_path,
    cloth_path,
    faces_to_triangles,
    load_processed_x,
    read_surface,
    validate_manifest,
)


@dataclass
class StateFrame:
    frame_id: int
    state_label: str
    combined_positions: np.ndarray
    cloth_positions: np.ndarray
    hand_positions: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render annotated IPC state videos: ground-truth context frames "
            "followed by rollout inference frames."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--rollout-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--true-start-frame", type=int, default=150)
    parser.add_argument("--true-end-frame", type=int, default=180)
    parser.add_argument("--pred-start-frame", type=int, default=181)
    parser.add_argument("--pred-end-frame", type=int, default=209)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--render-hand-stride", type=int, default=4)
    parser.add_argument("--render-cloth-face-stride", type=int, default=1)
    parser.add_argument("--ffmpeg", type=str, default="ffmpeg")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-pngs", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.true_start_frame > args.true_end_frame:
        raise ValueError("--true-start-frame must be <= --true-end-frame")
    if args.pred_start_frame > args.pred_end_frame:
        raise ValueError("--pred-start-frame must be <= --pred-end-frame")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.video_width <= 0 or args.video_height <= 0:
        raise ValueError("--video-width and --video-height must be positive")
    if args.render_hand_stride <= 0:
        raise ValueError("--render-hand-stride must be positive")
    if args.render_cloth_face_stride <= 0:
        raise ValueError("--render-cloth-face-stride must be positive")


def compute_bounds(frames: list[StateFrame]) -> tuple[float, float, float, float, float, float]:
    mins = np.full(3, np.inf, dtype=np.float64)
    maxs = np.full(3, -np.inf, dtype=np.float64)
    for frame in frames:
        mins = np.minimum(mins, frame.combined_positions.min(axis=0))
        maxs = np.maximum(maxs, frame.combined_positions.max(axis=0))
    pad = max(float(np.max(maxs - mins)) * 0.05, 1.0e-6)
    mins -= pad
    maxs += pad
    return (mins[0], maxs[0], mins[1], maxs[1], mins[2], maxs[2])


def load_true_frames(
    processed_root: Path,
    start_frame: int,
    end_frame: int,
    cloth_vertices: int,
    total_vertices: int,
) -> list[StateFrame]:
    frames = []
    for frame_id in range(start_frame, end_frame + 1):
        x = load_processed_x(processed_root, frame_id)
        if x.shape != (total_vertices, 11):
            raise RuntimeError(f"x_{frame_id:06d}.npy has shape {x.shape}")
        positions = np.ascontiguousarray(x[:, 0:3], dtype=np.float32)
        frames.append(
            StateFrame(
                frame_id=frame_id,
                state_label="STATE: GROUND TRUTH",
                combined_positions=positions,
                cloth_positions=positions[:cloth_vertices],
                hand_positions=positions[cloth_vertices:],
            )
        )
    return frames


def load_prediction_frames(
    rollout_dir: Path,
    start_frame: int,
    end_frame: int,
    cloth_vertices: int,
    total_vertices: int,
) -> list[StateFrame]:
    frames = []
    for frame_id in range(start_frame, end_frame + 1):
        path = rollout_dir / f"pred_positions_{frame_id:06d}.npy"
        if not path.is_file():
            raise FileNotFoundError(path)
        positions = np.load(path)
        if positions.shape != (total_vertices, 3):
            raise RuntimeError(f"{path} has shape {positions.shape}")
        if not np.isfinite(positions).all():
            raise RuntimeError(f"Non-finite positions in {path}")
        positions = np.ascontiguousarray(positions, dtype=np.float32)
        frames.append(
            StateFrame(
                frame_id=frame_id,
                state_label="STATE: INFERENCE",
                combined_positions=positions,
                cloth_positions=positions[:cloth_vertices],
                hand_positions=positions[cloth_vertices:],
            )
        )
    return frames


def render_frames(
    frames_dir: Path,
    frames: list[StateFrame],
    cloth_faces: np.ndarray,
    video_width: int,
    video_height: int,
    render_hand_stride: int,
    render_cloth_face_stride: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
        fig.text(
            0.03,
            0.94,
            frame.state_label,
            fontsize=20,
            color="black",
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 5},
        )
        fig.text(
            0.03,
            0.885,
            f"REAL FRAME: {frame.frame_id:06d}",
            fontsize=18,
            color="black",
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 5},
        )
        fig.savefig(frames_dir / f"frame_{index:06d}.png", dpi=dpi)
        plt.close(fig)
        print(f"[OK] rendered {index + 1:03d}/{len(frames):03d} frame={frame.frame_id:06d}", flush=True)


def encode_video(
    frames_dir: Path,
    output_path: Path,
    ffmpeg: str,
    fps: int,
    frame_count: int | None = None,
) -> None:
    ffmpeg_bin = shutil.which(ffmpeg) if "/" not in ffmpeg else ffmpeg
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
    ]
    if frame_count is not None:
        command.extend(["-frames:v", str(frame_count)])
    command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(output_path)])
    subprocess.run(command, check=True)


def clean_outputs(
    rollout_dir: Path,
    frames_dir: Path,
    output_paths: list[Path],
    overwrite: bool,
) -> None:
    existing = [path for path in output_paths if path.exists()]
    if frames_dir.exists():
        existing.extend(frames_dir.glob("*.png"))
    if existing and not overwrite:
        sample = ", ".join(str(path) for path in sorted(existing)[:5])
        raise FileExistsError(f"Output files already exist. Use --overwrite. Sample: {sample}")
    rollout_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for path in existing:
            path.unlink()


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.raw_root = as_repo_path(args.raw_root)
    args.processed_root = as_repo_path(args.processed_root)
    args.rollout_dir = as_repo_path(args.rollout_dir)

    processed_manifest, cloth_vertices, _, total_vertices = validate_manifest(
        args.raw_root,
        args.processed_root,
        expected_cloth_points=16641,
        expected_hand_points=96532,
    )
    _ = processed_manifest

    gt_video = args.rollout_dir / f"ground_truth_{args.true_start_frame}_{args.true_end_frame}.mp4"
    combined_video = (
        args.rollout_dir
        / f"ground_truth_{args.true_start_frame}_{args.true_end_frame}_plus_inference_{args.pred_start_frame}_{args.pred_end_frame}.mp4"
    )
    frames_dir = args.rollout_dir / "annotated_state_frames"
    clean_outputs(args.rollout_dir, frames_dir, [gt_video, combined_video], args.overwrite)

    true_frames = load_true_frames(
        args.processed_root,
        args.true_start_frame,
        args.true_end_frame,
        cloth_vertices,
        total_vertices,
    )
    prediction_frames = load_prediction_frames(
        args.rollout_dir,
        args.pred_start_frame,
        args.pred_end_frame,
        cloth_vertices,
        total_vertices,
    )
    frames = true_frames + prediction_frames
    cloth_template = read_surface(cloth_path(args.raw_root, args.true_start_frame))
    cloth_faces = np.asarray(cloth_template.faces, dtype=np.int64)
    render_frames(
        frames_dir,
        frames,
        cloth_faces,
        args.video_width,
        args.video_height,
        args.render_hand_stride,
        args.render_cloth_face_stride,
    )
    encode_video(frames_dir, gt_video, args.ffmpeg, args.fps, frame_count=len(true_frames))
    encode_video(frames_dir, combined_video, args.ffmpeg, args.fps)
    if not args.keep_pngs:
        for png_path in frames_dir.glob("*.png"):
            png_path.unlink()
    print(f"[Done] wrote {gt_video}", flush=True)
    print(f"[Done] wrote {combined_video}", flush=True)


if __name__ == "__main__":
    main()
