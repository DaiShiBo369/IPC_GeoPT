"""Contact-rich frame scoring and weighted t0 sampling for stage0 training."""

from __future__ import annotations

import random

import numpy as np
import torch

from scripts.finetune.stage0.dynamic_body import BodyKind, DynamicBodyRef

DEFAULT_CONTACT_BAND = 2.0
MAX_INTERBODY_QUERY_PTS = 256


def compute_frame_contact_richness(
    target_pos: torch.Tensor,
    scene: dict,
    target: DynamicBodyRef,
    *,
    time_index: int,
    ground_top_y: float,
    gap_scale: float,
    contact_band: float = DEFAULT_CONTACT_BAND,
) -> float:
    """
    Scalar in [0, 1]: how contact-rich the target body is at this frame.

    Combines ground proximity and proximity to other active dynamic bodies (GT context).
    """
    if target_pos.numel() == 0:
        return 0.0

    band = max(float(contact_band) * max(float(gap_scale), 1e-8), 1e-8)
    pos = target_pos.detach()
    if pos.ndim != 2:
        pos = pos.reshape(-1, 3)

    ground_gap = pos[:, 1] - float(ground_top_y)
    near_ground = (ground_gap < band).float().mean().item()

    other_pts: list[torch.Tensor] = []
    t = int(time_index)
    cloth_pos = scene["cloth_pos"]
    cloth_active = scene["cloth_active"]
    for c in range(int(scene.get("n_cloth", cloth_pos.shape[0]))):
        ref = DynamicBodyRef(BodyKind.CLOTH, c)
        if ref.matches(target) or float(cloth_active[c]) <= 0.5:
            continue
        other_pts.append(cloth_pos[c, t].reshape(-1, 3))

    volume_pos = scene["volume_pos"]
    volume_active = scene["volume_active"]
    for v in range(int(scene.get("n_volume", volume_pos.shape[0]))):
        ref = DynamicBodyRef(BodyKind.VOLUME, v)
        if ref.matches(target) or float(volume_active[v]) <= 0.5:
            continue
        other_pts.append(volume_pos[v, t].reshape(-1, 3))

    near_body = 0.0
    if other_pts:
        others = torch.cat(other_pts, dim=0)
        if others.shape[0] > MAX_INTERBODY_QUERY_PTS:
            idx = torch.linspace(0, others.shape[0] - 1, MAX_INTERBODY_QUERY_PTS).long()
            others = others[idx]
        n_q = pos.shape[0]
        if n_q > MAX_INTERBODY_QUERY_PTS:
            qidx = torch.linspace(0, n_q - 1, MAX_INTERBODY_QUERY_PTS).long()
            queries = pos[qidx]
        else:
            queries = pos
        diff = queries.unsqueeze(1) - others.unsqueeze(0)
        min_dist = diff.norm(dim=-1).min(dim=1).values
        near_body = float((min_dist < band).float().mean().item())

    return float(max(near_ground, near_body))


def build_frame_sampling_weights(
    scene: dict,
    target: DynamicBodyRef,
    tracks: dict[str, torch.Tensor],
    *,
    t_min: int,
    t_max: int,
    ground_top_y: float,
    gap_scale: float,
    contact_rich_oversample: float,
    contact_band: float = DEFAULT_CONTACT_BAND,
) -> np.ndarray:
    """Per-frame weights for ``t0`` in ``[t_min, t_max]`` (inclusive)."""
    n = t_max - t_min + 1
    if n <= 0:
        return np.ones((1,), dtype=np.float64)
    oversample = float(contact_rich_oversample)
    if oversample <= 1.0 + 1e-8:
        return np.ones((n,), dtype=np.float64)

    x = tracks["pos"]
    richness = np.zeros((n,), dtype=np.float64)
    for i, t in enumerate(range(t_min, t_max + 1)):
        richness[i] = compute_frame_contact_richness(
            x[t],
            scene,
            target,
            time_index=t,
            ground_top_y=ground_top_y,
            gap_scale=gap_scale,
            contact_band=contact_band,
        )
    return 1.0 + (oversample - 1.0) * richness


def sample_t0_weighted(
    rng: random.Random,
    t_min: int,
    t_max: int,
    weights: np.ndarray,
) -> int:
    """Sample ``t0`` in ``[t_min, t_max]`` with normalized ``weights`` (same length)."""
    if t_max <= t_min:
        return t_min
    w = np.asarray(weights[: t_max - t_min + 1], dtype=np.float64)
    w = np.clip(w, 1e-8, None)
    total = w.sum()
    if total <= 0.0 or not np.isfinite(total):
        return rng.randint(t_min, t_max)
    r = rng.random() * total
    acc = 0.0
    for i, wt in enumerate(w):
        acc += wt
        if r <= acc:
            return t_min + i
    return t_max
