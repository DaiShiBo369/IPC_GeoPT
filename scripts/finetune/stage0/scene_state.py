"""Scene-level canonicalization and dynamic object tracks for stage0 IPC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def compute_velocity(pos: np.ndarray, dt: float) -> np.ndarray:
    """Central difference velocity; endpoints use forward/backward difference."""
    t = pos.shape[0]
    vel = np.zeros_like(pos, dtype=np.float32)
    if t == 1:
        return vel
    vel[1:-1] = (pos[2:] - pos[:-2]) / (2.0 * dt)
    vel[0] = (pos[1] - pos[0]) / dt
    vel[-1] = (pos[-1] - pos[-2]) / dt
    return vel


def compute_acceleration(vel: np.ndarray, dt: float) -> np.ndarray:
    t = vel.shape[0]
    acc = np.zeros_like(vel, dtype=np.float32)
    if t == 1:
        return acc
    acc[1:-1] = (vel[2:] - vel[:-2]) / (2.0 * dt)
    acc[0] = (vel[1] - vel[0]) / dt
    acc[-1] = (vel[-1] - vel[-2]) / dt
    return acc


def compute_scene_canonical_frame(
    cloth_pos: torch.Tensor,
    volume_pos: torch.Tensor,
    cloth_active: torch.Tensor,
    volume_active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Shared center/scale from frame-0 positions of all active dynamic bodies.

    ``cloth_pos``: (C, T, P, 3), ``volume_pos``: (V, T, P, 3).
    """
    parts: list[torch.Tensor] = []
    for c in range(cloth_pos.shape[0]):
        if float(cloth_active[c]) > 0.5:
            parts.append(cloth_pos[c, 0].reshape(-1, 3))
    for v in range(volume_pos.shape[0]):
        if float(volume_active[v]) > 0.5:
            parts.append(volume_pos[v, 0].reshape(-1, 3))
    if not parts:
        raise ValueError("scene has no active dynamic objects for canonicalization")
    all0 = torch.cat(parts, dim=0)
    center = all0.mean(dim=0)
    scale = (all0 - center).norm(dim=-1).max().clamp(min=1e-6)
    return center, scale


def canonicalize_positions(
    pos: torch.Tensor,
    center: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """``pos``: (T, P, 3) or (P, 3)."""
    if pos.ndim == 2:
        return (pos - center.unsqueeze(0)) / scale
    return (pos - center.unsqueeze(0).unsqueeze(0)) / scale


def canonicalize_vel_acc(
    vel: torch.Tensor,
    acc: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return vel / scale, acc / scale


def _load_surface_tris(data: dict, key_tris: str) -> torch.Tensor | None:
    if key_tris not in data:
        return None
    tris = np.asarray(data[key_tris], dtype=np.int64)
    return torch.from_numpy(tris.copy())


def build_scene_dynamic_tracks(
    data: dict,
) -> dict[str, torch.Tensor | float | int]:
    """
    Load scene.npz arrays and canonicalize all cloth + volume tracks together.

    Ground remains excluded (not present in tensors).
    """
    dt = float(data["dt"])
    n_cloth = int(data["n_cloth"])
    n_volume = int(data["n_volume"])
    schema_version = int(data.get("schema_version", 2))
    ground_top_y_world = float(data["ground_top_y"]) if "ground_top_y" in data else 0.0
    sampled_d_hat = float(data["sampled_d_hat"]) if "sampled_d_hat" in data else 1e-4

    cloth_pos_raw = torch.from_numpy(np.asarray(data["cloth_pos"][:n_cloth], dtype=np.float32))
    volume_pos_raw = torch.from_numpy(np.asarray(data["volume_pos"], dtype=np.float32))
    cloth_active = torch.from_numpy(np.asarray(data["cloth_active_mask"][:n_cloth], dtype=np.float32))
    volume_active = torch.from_numpy(np.asarray(data["volume_active_mask"], dtype=np.float32))
    cloth_mat = torch.from_numpy(np.asarray(data["cloth_material"][:n_cloth], dtype=np.float32))
    volume_mat = torch.from_numpy(np.asarray(data["volume_material"], dtype=np.float32))

    center, scale = compute_scene_canonical_frame(
        cloth_pos_raw,
        volume_pos_raw,
        cloth_active,
        volume_active,
    )

    cloth_pos = torch.empty_like(cloth_pos_raw)
    cloth_vel = torch.empty_like(cloth_pos_raw)
    cloth_acc = torch.empty_like(cloth_pos_raw)
    cloth_rest: list[torch.Tensor] = []
    for c in range(n_cloth):
        pos_np = cloth_pos_raw[c].numpy()
        vel_np = compute_velocity(pos_np, dt)
        acc_np = compute_acceleration(vel_np, dt)
        cloth_pos[c] = canonicalize_positions(cloth_pos_raw[c], center, scale)
        v_c, a_c = canonicalize_vel_acc(
            torch.from_numpy(vel_np),
            torch.from_numpy(acc_np),
            scale,
        )
        cloth_vel[c] = v_c
        cloth_acc[c] = a_c
        cloth_rest.append(canonicalize_positions(cloth_pos_raw[c, 0], center, scale))

    volume_pos = torch.empty_like(volume_pos_raw)
    volume_vel = torch.empty_like(volume_pos_raw)
    volume_acc = torch.empty_like(volume_pos_raw)
    volume_rest: list[torch.Tensor] = []
    for v in range(volume_pos.shape[0]):
        rest_v = canonicalize_positions(volume_pos_raw[v, 0], center, scale)
        if float(volume_active[v]) <= 0.5:
            volume_pos[v] = canonicalize_positions(volume_pos_raw[v], center, scale)
            volume_vel[v] = 0.0
            volume_acc[v] = 0.0
            volume_rest.append(rest_v)
            continue
        pos_np = volume_pos_raw[v].numpy()
        vel_np = compute_velocity(pos_np, dt)
        acc_np = compute_acceleration(vel_np, dt)
        volume_pos[v] = canonicalize_positions(volume_pos_raw[v], center, scale)
        v_c, a_c = canonicalize_vel_acc(
            torch.from_numpy(vel_np),
            torch.from_numpy(acc_np),
            scale,
        )
        volume_vel[v] = v_c
        volume_acc[v] = a_c
        volume_rest.append(rest_v)

    ground_top_y = float((ground_top_y_world - center[1].item()) / scale.item())
    gap_scale = max(float(sampled_d_hat) / scale.item(), 1e-8)
    ground_friction = float(cloth_mat[0, 4]) if cloth_mat.numel() else 0.5
    ground_log_e = 10.0

    cloth_tris = _load_surface_tris(data, "cloth_surface_tris")
    volume_tris = _load_surface_tris(data, "volume_surface_tris")
    cloth_tri_counts = (
        torch.from_numpy(np.asarray(data["cloth_surface_tri_counts"], dtype=np.int64).copy())
        if "cloth_surface_tri_counts" in data
        else None
    )
    volume_tri_counts = (
        torch.from_numpy(np.asarray(data["volume_surface_tri_counts"], dtype=np.int64).copy())
        if "volume_surface_tri_counts" in data
        else None
    )

    return {
        "dt": dt,
        "schema_version": schema_version,
        "n_cloth": n_cloth,
        "n_volume": n_volume,
        "center": center,
        "scale": scale,
        "ground_top_y": ground_top_y,
        "ground_top_y_world": ground_top_y_world,
        "gap_scale": gap_scale,
        "ground_friction": ground_friction,
        "ground_log_e": ground_log_e,
        "cloth_tris": cloth_tris,
        "volume_tris": volume_tris,
        "cloth_tri_counts": cloth_tri_counts,
        "volume_tri_counts": volume_tri_counts,
        "cloth_pos": cloth_pos,
        "cloth_vel": cloth_vel,
        "cloth_acc": cloth_acc,
        "cloth_rest": torch.stack(cloth_rest, dim=0),
        "cloth_mat": cloth_mat,
        "cloth_active": cloth_active,
        "volume_pos": volume_pos,
        "volume_vel": volume_vel,
        "volume_acc": volume_acc,
        "volume_rest": torch.stack(volume_rest, dim=0),
        "volume_mat": volume_mat,
        "volume_active": volume_active,
    }


def load_plan_b_context(scene_dir: str | Path) -> dict[str, torch.Tensor | float | int]:
    """Load canonical scene context tensors from ``context.npz``."""
    from scripts.finetune.stage0.plan_b_layout import CONTEXT_BASENAME

    data = np.load(Path(scene_dir) / CONTEXT_BASENAME, allow_pickle=False)
    out: dict[str, torch.Tensor | float | int] = {
        "schema_version": int(data["schema_version"]),
        "dt": float(data["dt"]),
        "n_cloth": int(data["n_cloth"]),
        "n_volume": int(data["n_volume"]),
        "ground_top_y": float(data["ground_top_y"]),
        "ground_top_y_world": float(data["ground_top_y_world"]),
        "gap_scale": float(data["gap_scale"]),
        "ground_friction": float(data["ground_friction"]),
        "ground_log_e": float(data["ground_log_e"]),
        "center": torch.from_numpy(np.asarray(data["center"], dtype=np.float32)),
        "scale": torch.tensor(float(data["scale"]), dtype=torch.float32),
        "cloth_pos": torch.from_numpy(np.asarray(data["cloth_pos"], dtype=np.float32)),
        "cloth_vel": torch.from_numpy(np.asarray(data["cloth_vel"], dtype=np.float32)),
        "volume_pos": torch.from_numpy(np.asarray(data["volume_pos"], dtype=np.float32)),
        "volume_vel": torch.from_numpy(np.asarray(data["volume_vel"], dtype=np.float32)),
        "cloth_mat": torch.from_numpy(np.asarray(data["cloth_mat"], dtype=np.float32)),
        "volume_mat": torch.from_numpy(np.asarray(data["volume_mat"], dtype=np.float32)),
        "cloth_active": torch.from_numpy(np.asarray(data["cloth_active"], dtype=np.float32)),
        "volume_active": torch.from_numpy(np.asarray(data["volume_active"], dtype=np.float32)),
    }
    n_cloth = int(out["n_cloth"])
    n_volume = int(out["n_volume"])
    dt = float(out["dt"])
    cloth_acc = torch.empty_like(out["cloth_pos"])
    volume_acc = torch.empty_like(out["volume_pos"])
    cloth_rest = out["cloth_pos"][:, 0].clone()
    volume_rest = out["volume_pos"][:, 0].clone()
    for c in range(n_cloth):
        cloth_acc[c] = torch.from_numpy(compute_acceleration(out["cloth_vel"][c].numpy(), dt))
    for v in range(n_volume):
        volume_acc[v] = torch.from_numpy(compute_acceleration(out["volume_vel"][v].numpy(), dt))
    out["cloth_acc"] = cloth_acc
    out["volume_acc"] = volume_acc
    out["cloth_rest"] = cloth_rest
    out["volume_rest"] = volume_rest
    return out


def load_plan_b_body(body_path: str | Path) -> dict[str, torch.Tensor | str | int | float]:
    data = np.load(Path(body_path), allow_pickle=False)
    kind_raw = data["body_kind"]
    if kind_raw.dtype.kind in "SU":
        kind = str(kind_raw.reshape(-1)[0])
    else:
        kind = str(kind_raw.item())
    edge = np.asarray(data["edge_index"], dtype=np.int64)
    return {
        "body_kind": kind,
        "slot": int(data["slot"]),
        "dt": float(data["dt"]),
        "pos": torch.from_numpy(np.asarray(data["pos"], dtype=np.float32)),
        "vel": torch.from_numpy(np.asarray(data["vel"], dtype=np.float32)),
        "acc": torch.from_numpy(np.asarray(data["acc"], dtype=np.float32)),
        "rest": torch.from_numpy(np.asarray(data["rest"], dtype=np.float32)),
        "material": torch.from_numpy(np.asarray(data["material"], dtype=np.float32)),
        "edge_index": torch.from_numpy(edge.copy()).long(),
    }


def is_plan_b_scene_dir(scene_dir: str | Path) -> bool:
    return (Path(scene_dir) / "context.npz").is_file()


def resolve_scene_dir(path: str | Path) -> Path:
    path = Path(path)
    if path.is_file():
        return path.parent
    return path


def load_scene_for_rollout(path: str | Path) -> dict[str, torch.Tensor | float | int]:
    """Load canonical scene dict for rollout/eval (Plan-B or legacy scene.npz)."""
    scene_dir = resolve_scene_dir(path)
    legacy = scene_dir / "scene.npz"
    if is_plan_b_scene_dir(scene_dir):
        return load_plan_b_context(scene_dir)
    if legacy.is_file():
        data = np.load(legacy, allow_pickle=False)
        return build_scene_dynamic_tracks({k: data[k] for k in data.files})
    raise FileNotFoundError(f"no Plan-B context or legacy scene.npz under {scene_dir}")
