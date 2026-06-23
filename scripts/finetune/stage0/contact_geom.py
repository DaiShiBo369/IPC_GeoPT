"""Contact geometry for stage0 load features (ground plane + surface KNN / triangles)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from scripts.finetune.stage0.feature_schema import (
    CONTACT_SOURCE_CLOTH,
    CONTACT_SOURCE_GROUND,
    CONTACT_SOURCE_VOLUME,
)

DEFAULT_KNN_K = 8
MAX_TRIS_QUERY = 512


@dataclass(frozen=True)
class ContactCandidate:
    rel: torch.Tensor
    delta: torch.Tensor
    normal: torch.Tensor
    gap: torch.Tensor
    friction: torch.Tensor
    log_e: torch.Tensor
    source_type: torch.Tensor | float = CONTACT_SOURCE_GROUND


def _safe_log10_tensor(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.log10(x.clamp(min=eps))


def _normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp(min=eps)


def ground_plane_contact(
    points: torch.Tensor,
    *,
    ground_top_y: float,
    friction: float,
    log_e: float,
) -> ContactCandidate:
    """World +Y up: gap = y - ground_top_y (negative => penetration)."""
    n = points.shape[0]
    device, dtype = points.device, points.dtype
    gy = points.new_tensor(float(ground_top_y))
    contact_pt = torch.stack(
        (points[:, 0], gy.expand(n), points[:, 2]),
        dim=-1,
    )
    rel = contact_pt - points
    gap = points[:, 1] - gy
    normal = torch.zeros((n, 3), device=device, dtype=dtype)
    normal[:, 1] = 1.0
    delta = torch.zeros((n, 3), device=device, dtype=dtype)
    return ContactCandidate(
        rel=rel,
        delta=delta,
        normal=normal,
        gap=gap,
        friction=points.new_full((n,), float(friction)),
        log_e=points.new_full((n,), float(log_e)),
        source_type=points.new_full((n,), float(CONTACT_SOURCE_GROUND)),
    )


def knn_surface_contact(
    points: torch.Tensor,
    surface_pts: torch.Tensor,
    surface_delta: torch.Tensor,
    *,
    friction: float,
    log_e: float,
    k: int = DEFAULT_KNN_K,
    source_type: float = CONTACT_SOURCE_VOLUME,
) -> ContactCandidate:
    """Nearest surface sample; normal ≈ outward from surface point toward query."""
    if surface_pts.numel() == 0:
        n = points.shape[0]
        z = points.new_zeros((n, 3))
        return ContactCandidate(
            rel=z,
            delta=z.clone(),
            normal=z.clone(),
            gap=points.new_full((n,), 1e6),
            friction=points.new_full((n,), float(friction)),
            log_e=points.new_full((n,), float(log_e)),
            source_type=points.new_full((n,), float(source_type)),
        )
    diff = points.unsqueeze(1) - surface_pts.unsqueeze(0)
    dist2 = diff.pow(2).sum(dim=-1)
    k = min(int(k), int(surface_pts.shape[0]))
    _, idx = dist2.topk(k, dim=1, largest=False)
    best_i = idx[:, 0]
    nearest = surface_pts[best_i]
    rel = nearest - points
    gap = rel.norm(dim=-1)
    normal = _normalize(-rel)
    delta = surface_delta[best_i]
    n = points.shape[0]
    return ContactCandidate(
        rel=rel,
        delta=delta,
        normal=normal,
        gap=gap,
        friction=points.new_full((n,), float(friction)),
        log_e=points.new_full((n,), float(log_e)),
        source_type=points.new_full((n,), float(source_type)),
    )


def _point_triangle_vectors(
    points: np.ndarray,
    tri_a: np.ndarray,
    tri_b: np.ndarray,
    tri_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Closest point on triangle (M,3) for each query (N,3). Returns cp (N,M,3), gap (N,M)."""
    p = points[:, None, :]
    a = tri_a[None, :, :]
    b = tri_b[None, :, :]
    c = tri_c[None, :, :]
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = (ab * ap).sum(axis=-1)
    d2 = (ac * ap).sum(axis=-1)
    mask_a = (d1 <= 0) & (d2 <= 0)
    cp = np.where(mask_a[..., None], a, 0.0)
    gap_a = np.linalg.norm(p - a, axis=-1)

    bp = p - b
    d3 = (ab * bp).sum(axis=-1)
    d4 = (ac * bp).sum(axis=-1)
    mask_b = (d3 >= 0) & (d4 <= d3)
    cp_b = b
    gap_b = np.linalg.norm(p - b, axis=-1)

    cp = np.where(mask_a[..., None], a, cp)
    cp = np.where(mask_b[..., None], cp_b, cp)
    gap = np.where(mask_a, gap_a, np.linalg.norm(p - cp, axis=-1))
    gap = np.where(mask_b, gap_b, gap)

    vc = d1 * d4 - d3 * d2
    mask_c = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    v = d1[..., None] * ab + d2[..., None] * ac
    denom = (d1 * d1 + d2 * d2)[..., None].clip(min=1e-12)
    cp_c = a + v / denom
    gap_c = np.linalg.norm(p - cp_c, axis=-1)
    cp = np.where(mask_c[..., None], cp_c, cp)
    gap = np.where(mask_c, gap_c, gap)

    vb = d3 * d2 - d1 * d4
    mask_d = (vb <= 0) & (d2 >= 0) & (d4 >= 0)
    w = (d4[..., None] * ac - d2[..., None] * ab)
    denom2 = (d4 * d4 + d2 * d2)[..., None].clip(min=1e-12)
    cp_d = a + w / denom2
    gap_d = np.linalg.norm(p - cp_d, axis=-1)
    cp = np.where(mask_d[..., None], cp_d, cp)
    gap = np.where(mask_d, gap_d, gap)

    denom_e = (vc + vb)[..., None].clip(min=1e-12)
    v_e = vb[..., None] * ab - vc[..., None] * ac
    cp_e = a + v_e / denom_e
    gap_e = np.linalg.norm(p - cp_e, axis=-1)
    inside = ~(mask_a | mask_b | mask_c | mask_d)
    cp = np.where(inside[..., None], cp_e, cp)
    gap = np.where(inside, gap_e, gap)
    return cp, gap


def triangle_surface_contact(
    points: torch.Tensor,
    verts: torch.Tensor,
    tris: torch.Tensor,
    vert_delta: torch.Tensor,
    *,
    friction: float,
    log_e: float,
    max_tris: int = MAX_TRIS_QUERY,
    source_type: float = CONTACT_SOURCE_VOLUME,
) -> ContactCandidate:
    if tris.numel() == 0 or verts.numel() == 0:
        return knn_surface_contact(
            points,
            verts,
            vert_delta,
            friction=friction,
            log_e=log_e,
            k=DEFAULT_KNN_K,
            source_type=points.new_full((n,), float(source_type)),
        )
    t = tris.long()
    if t.shape[0] > max_tris:
        step = max(1, t.shape[0] // max_tris)
        t = t[::step][:max_tris]
    pts_np = points.detach().cpu().numpy()
    v_np = verts.detach().cpu().numpy()
    d_np = vert_delta.detach().cpu().numpy()
    ta, tb, tc = v_np[t[:, 0]], v_np[t[:, 1]], v_np[t[:, 2]]
    cp, gap = _point_triangle_vectors(pts_np, ta, tb, tc)
    best = gap.argmin(axis=1)
    n_pts = points.shape[0]
    cp_best = cp[np.arange(n_pts), best]
    rel = torch.from_numpy(cp_best - pts_np).to(device=points.device, dtype=points.dtype)
    gap_t = torch.from_numpy(gap[np.arange(n_pts), best]).to(device=points.device, dtype=points.dtype)
    normal = _normalize(-rel)
    da, db, dc = d_np[t[:, 0]], d_np[t[:, 1]], d_np[t[:, 2]]
    delta_stack = np.stack([da, db, dc], axis=1)
    delta_best = delta_stack[best].mean(axis=1)
    delta = torch.from_numpy(delta_best).to(device=points.device, dtype=points.dtype)
    n = points.shape[0]
    return ContactCandidate(
        rel=rel,
        delta=delta,
        normal=normal,
        gap=gap_t,
        friction=points.new_full((n,), float(friction)),
        log_e=points.new_full((n,), float(log_e)),
        source_type=points.new_full((n,), float(source_type)),
    )


def _pick_best(candidates: list[ContactCandidate]) -> ContactCandidate:
    if len(candidates) == 1:
        return candidates[0]
    gaps = torch.stack([c.gap for c in candidates], dim=1)
    best = gaps.argmin(dim=1)
    n = gaps.shape[0]
    ar = torch.arange(n, device=gaps.device)

    def pick(tensors: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(tensors, dim=1)
        return stacked[ar, best]

    return ContactCandidate(
        rel=pick([c.rel for c in candidates]),
        delta=pick([c.delta for c in candidates]),
        normal=pick([c.normal for c in candidates]),
        gap=gaps[ar, best],
        friction=pick([c.friction for c in candidates]),
        log_e=pick([c.log_e for c in candidates]),
        source_type=pick([c.source_type if isinstance(c.source_type, torch.Tensor) else c.rel.new_full((n,), float(c.source_type)) for c in candidates]),
    )


def pack_contact_load(
    contact: ContactCandidate,
    *,
    gap_scale: float,
) -> torch.Tensor:
    """
    12D load (compatibility mode):

    rel(3) + delta(3) + normal(3) + gap_norm(1) + friction(1) + log_e(1)

    ``log_e`` stores material log(E) plus a small source-type offset:
    ground +0.00, volume +0.01, cloth +0.02 (see ``feature_schema``).
    """
    scale = max(float(gap_scale), 1e-8)
    gap_norm = (contact.gap / scale).clamp(-2.0, 2.0)
    log_e_enc = contact.log_e + (
        contact.source_type
        if isinstance(contact.source_type, torch.Tensor)
        else contact.log_e.new_full(contact.log_e.shape, float(contact.source_type))
    )
    return torch.cat(
        (
            contact.rel,
            contact.delta,
            contact.normal,
            gap_norm.unsqueeze(-1),
            contact.friction.unsqueeze(-1),
            log_e_enc.unsqueeze(-1),
        ),
        dim=-1,
    )


def _slot_tris(
    tris: torch.Tensor | None,
    counts: torch.Tensor | None,
    slot: int,
) -> torch.Tensor | None:
    if tris is None or counts is None:
        return None
    n = int(counts[slot].item())
    if n <= 0:
        return None
    return tris[slot, :n]


def build_contact_load_batch(
    target_pos: torch.Tensor,
    *,
    exclude_cloth_slot: int = -1,
    exclude_volume_slot: int = -1,
    target_cloth_slot: int | None = None,
    ground_top_y: float,
    gap_scale: float,
    ground_friction: float,
    ground_log_e: float,
    cloth_pos_t: torch.Tensor,
    cloth_delta_t: torch.Tensor,
    cloth_materials: torch.Tensor,
    cloth_active: torch.Tensor,
    cloth_tris: torch.Tensor | None,
    cloth_tri_counts: torch.Tensor | None,
    volume_pos_t: torch.Tensor,
    volume_delta_t: torch.Tensor,
    volume_materials: torch.Tensor,
    volume_active: torch.Tensor,
    volume_tris: torch.Tensor | None,
    volume_tri_counts: torch.Tensor | None,
    knn_k: int = DEFAULT_KNN_K,
    use_triangles: bool = True,
) -> torch.Tensor:
    if target_cloth_slot is not None and exclude_cloth_slot < 0:
        exclude_cloth_slot = int(target_cloth_slot)

    candidates: list[ContactCandidate] = [
        ground_plane_contact(
            target_pos,
            ground_top_y=ground_top_y,
            friction=ground_friction,
            log_e=ground_log_e,
        )
    ]

    for v in range(volume_pos_t.shape[0]):
        if v == exclude_volume_slot or float(volume_active[v]) <= 0.5:
            continue
        pts = volume_pos_t[v]
        dlt = volume_delta_t[v]
        mat = volume_materials[v]
        friction = float(mat[3]) if mat.numel() > 3 else 0.5
        log_e = float(mat[0])
        tris = _slot_tris(volume_tris, volume_tri_counts, v)
        if use_triangles and tris is not None and tris.numel() > 0:
            candidates.append(
                triangle_surface_contact(
                    target_pos,
                    pts,
                    tris,
                    dlt,
                    friction=friction,
                    log_e=log_e,
                    source_type=CONTACT_SOURCE_VOLUME,
                )
            )
        else:
            candidates.append(
                knn_surface_contact(
                    target_pos,
                    pts,
                    dlt,
                    friction=friction,
                    log_e=log_e,
                    k=knn_k,
                    source_type=CONTACT_SOURCE_VOLUME,
                )
            )

    for c in range(cloth_pos_t.shape[0]):
        if c == exclude_cloth_slot or float(cloth_active[c]) <= 0.5:
            continue
        pts = cloth_pos_t[c]
        dlt = cloth_delta_t[c]
        mat = cloth_materials[c]
        friction = float(mat[4]) if mat.numel() > 4 else 0.5
        log_e = float(mat[0])
        tris = _slot_tris(cloth_tris, cloth_tri_counts, c)
        if use_triangles and tris is not None and tris.numel() > 0:
            candidates.append(
                triangle_surface_contact(
                    target_pos,
                    pts,
                    tris,
                    dlt,
                    friction=friction,
                    log_e=log_e,
                    source_type=CONTACT_SOURCE_CLOTH,
                )
            )
        else:
            candidates.append(
                knn_surface_contact(
                    target_pos,
                    pts,
                    dlt,
                    friction=friction,
                    log_e=log_e,
                    k=knn_k,
                    source_type=CONTACT_SOURCE_CLOTH,
                )
            )

    best = _pick_best(candidates)
    return pack_contact_load(best, gap_scale=gap_scale)


def penetration_metrics(
    pred_pos: torch.Tensor,
    *,
    ground_top_y: float | torch.Tensor,
    threshold: float = 0.0,
) -> dict[str, float]:
    """Ground penetration statistics for eval (canonical Y)."""
    if isinstance(ground_top_y, torch.Tensor) and ground_top_y.numel() > 1:
        gy = ground_top_y.reshape(-1, 1, 1).to(device=pred_pos.device, dtype=pred_pos.dtype)
        gap = pred_pos[..., 1:2] - gy
    else:
        gy_val = float(ground_top_y.reshape(-1)[0].item()) if isinstance(ground_top_y, torch.Tensor) else float(ground_top_y)
        gap = pred_pos[..., 1] - gy_val
    pen = torch.relu(-gap)
    if pen.numel() == 0:
        return {
            "ground_penetration_rate": 0.0,
            "max_ground_penetration_depth": 0.0,
            "mean_ground_penetration_depth": 0.0,
        }
    violated = pen > threshold
    return {
        "ground_penetration_rate": float(violated.float().mean().item()),
        "max_ground_penetration_depth": float(pen.max().item()),
        "mean_ground_penetration_depth": float(pen.mean().item()),
    }


def project_state_to_ground(
    state: torch.Tensor,
    ground_top_y: float | torch.Tensor,
    *,
    zero_inward_velocity: bool = True,
) -> torch.Tensor:
    """
    Post-integration ground clamp for rollout / AR state advance.

    Clamps Y to ``ground_top_y`` and optionally zeros downward vertical velocity
    at contact so particles do not keep driving into the floor.
    """
    pos = state[..., :3]
    vel = state[..., 3:6]
    if isinstance(ground_top_y, torch.Tensor) and ground_top_y.numel() > 1:
        gy = ground_top_y.reshape(-1, 1, 1).to(device=pos.device, dtype=pos.dtype)
    else:
        gy_val = (
            float(ground_top_y.reshape(-1)[0].item())
            if isinstance(ground_top_y, torch.Tensor)
            else float(ground_top_y)
        )
        gy = pos.new_tensor(gy_val).reshape(1, 1, 1)
    gap = pos[..., 1:2] - gy
    new_y = torch.maximum(pos[..., 1:2], gy)
    new_pos = pos.clone()
    new_pos[..., 1:2] = new_y
    if not zero_inward_velocity:
        return torch.cat((new_pos, vel, state[..., 6:]), dim=-1) if state.shape[-1] > 6 else torch.cat((new_pos, vel), dim=-1)

    at_contact = gap <= 1e-6
    inward = vel[..., 1:2] < 0.0
    mask = at_contact & inward
    new_vel = vel.clone()
    new_vel[..., 1:2] = torch.where(mask, vel.new_zeros(()).expand_as(vel[..., 1:2]), vel[..., 1:2])
    tail = state[..., 6:] if state.shape[-1] > 6 else None
    out = torch.cat((new_pos, new_vel), dim=-1)
    if tail is not None and tail.numel() > 0:
        out = torch.cat((out, tail), dim=-1)
    return out


def _ground_y_tensor(
    ground_top_y: float | torch.Tensor,
    ref: torch.Tensor,
) -> torch.Tensor:
    """Return ground height broadcast-compatible with ``ref[..., 1:2]``."""
    y_ref = ref[..., 1:2]
    if isinstance(ground_top_y, torch.Tensor):
        gy = ground_top_y.to(device=ref.device, dtype=ref.dtype)
        if gy.numel() == 1:
            return y_ref.new_tensor(float(gy.reshape(-1)[0].item()))
        while gy.dim() < y_ref.dim():
            gy = gy.unsqueeze(-1)
        return gy.expand_as(y_ref)
    return y_ref.new_tensor(float(ground_top_y))


def penetration_loss(
    pred_pos: torch.Tensor,
    *,
    ground_top_y: float | torch.Tensor,
) -> torch.Tensor:
    """Mean squared penetration below ground (canonical Y)."""
    gy = _ground_y_tensor(ground_top_y, pred_pos)
    gap = pred_pos[..., 1:2] - gy
    pen = torch.relu(-gap)
    if pen.numel() == 0:
        return pred_pos.new_tensor(0.0)
    return pen.pow(2).mean()


def ground_ccd_loss(
    curr_pos: torch.Tensor,
    pred_pos: torch.Tensor,
    pred_acc: torch.Tensor,
    *,
    ground_top_y: float | torch.Tensor,
    pos_weight: float = 1.0,
    acc_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Differentiable ground CCD penalty (ClothTransformer-style, simplified plane sweep).

    Returns ``(total, pos_mse, acc_mse)`` where:
    - pos_mse penalizes segment minimum below ground (inter-frame tunneling)
    - acc_mse penalizes downward acceleration when near ground or tunneling
    """
    zero = pred_pos.new_tensor(0.0)
    if curr_pos.numel() == 0:
        return zero, zero, zero

    gy = _ground_y_tensor(ground_top_y, curr_pos)
    y0 = curr_pos[..., 1:2]
    y1 = pred_pos[..., 1:2]
    min_y = torch.minimum(y0, y1)
    seg_pen = torch.relu(gy - min_y)
    end_pen = torch.relu(gy - y1)
    pos_pen = torch.maximum(seg_pen, end_pen)
    loss_pos = pos_pen.pow(2).mean()

    gap0 = y0 - gy
    near_ground = gap0 < gap0.new_tensor(0.05)
    tunnel = seg_pen > 0
    acc_y = pred_acc[..., 1:2]
    downward = torch.relu(-acc_y)
    mask = (near_ground | tunnel).float()
    loss_acc = ((downward * mask) ** 2).mean()

    total = float(pos_weight) * loss_pos + float(acc_weight) * loss_acc
    return total, loss_pos, loss_acc


def ground_ccd_project_step(
    prev_state: torch.Tensor,
    next_state: torch.Tensor,
    ground_top_y: float | torch.Tensor,
    *,
    zero_inward_velocity: bool = True,
) -> torch.Tensor:
    """
    CCD inference post-process: clip motion segment to ground contact (Y-up plane).

    Falls back to ``project_state_to_ground`` when the segment does not cross the plane.
    """
    prev_pos = prev_state[..., :3]
    next_pos = next_state[..., :3]
    vel = next_state[..., 3:6]
    gy = _ground_y_tensor(ground_top_y, next_pos)

    y0 = prev_pos[..., 1:2]
    y1 = next_pos[..., 1:2]
    dy = y1 - y0
    crosses = (y0 >= gy - 1e-6) & (y1 < gy - 1e-6) & (dy < -1e-8)
    s = ((gy - y0) / dy.clamp(max=-1e-8)).clamp(0.0, 1.0)
    contact = prev_pos + s * (next_pos - prev_pos)
    contact_y = torch.maximum(contact[..., 1:2], gy)
    contact = torch.cat((contact[..., 0:1], contact_y, contact[..., 2:3]), dim=-1)

    new_pos = next_pos.clone()
    new_pos = torch.where(crosses, contact, new_pos)
    new_pos[..., 1:2] = torch.maximum(new_pos[..., 1:2], gy)

    if not zero_inward_velocity:
        tail = next_state[..., 6:] if next_state.shape[-1] > 6 else None
        out = torch.cat((new_pos, vel), dim=-1)
        if tail is not None and tail.numel() > 0:
            out = torch.cat((out, tail), dim=-1)
        return out

    at_contact = new_pos[..., 1:2] <= gy + 1e-6
    inward = vel[..., 1:2] < 0.0
    new_vel = vel.clone()
    new_vel[..., 1:2] = torch.where(
        at_contact & inward,
        vel.new_zeros(()).expand_as(vel[..., 1:2]),
        vel[..., 1:2],
    )
    tail = next_state[..., 6:] if next_state.shape[-1] > 6 else None
    out = torch.cat((new_pos, new_vel), dim=-1)
    if tail is not None and tail.numel() > 0:
        out = torch.cat((out, tail), dim=-1)
    return out
