#!/usr/bin/env python3
"""Train Transolver on GeoPT-style pseudo dense-field pretraining data (Unisoma parity)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.model_factory import get_model  # noqa: E402
from scripts.pretrain.cloth_physics_loss import edge_strain_loss, edges_from_index  # noqa: E402
from scripts.pretrain.loss_config import (  # noqa: E402
    LOSS_NAMES,
    format_loss_summary,
    is_loss_enabled,
    loss_weight,
    parse_loss_config,
)
from scripts.pretrain.dataset import build_datasets, collate_pretrain_batch  # noqa: E402
from scripts.pretrain.features import (  # noqa: E402
    FX_DIM,
    INPUT_DEFORMABLE_DIM,
    LOAD_DIM,
    MODEL_OUT_DIM,
    OUTPUT_DIM,
    deform_load_to_pos_fx,
)
from scripts.pretrain.checkpoint import (  # noqa: E402
    best_rollout_checkpoint_path,
    load_pretrain_into_transolver,
    version_checkpoint_dir,
)
from scripts.pretrain.multi_gpu import resolve_training_devices, wrap_data_parallel  # noqa: E402
from scripts.pretrain.training_runtime import TrainingContext, unwrap_module  # noqa: E402
from scripts.pretrain.ar_strategies import (  # noqa: E402
    ar_rollout_step_scale,
    ar_rollout_step_weights,
    dccl_alpha,
    dccl_blend_state,
    format_ar_strategy_log,
    parse_ar_strategy_config,
    resolve_pushforward_steps,
)
from scripts.pretrain.kinematics import (  # noqa: E402
    integrate_state,
    compute_pos_step_loss_parts,
    step_physics_metrics,
)
from scripts.pretrain.normalizers import Normalizer  # noqa: E402
from scripts.pretrain.precision_config import (  # noqa: E402
    PrecisionPolicy,
    format_precision_log,
)
from scripts.metric.config import parse_metric_config, primary_rollout_k  # noqa: E402
from scripts.metric.runner import run_rollout_metric_eval  # noqa: E402
from scripts.metric.report import format_metric_log_line  # noqa: E402

try:
    import toml
except ModuleNotFoundError:
    toml = None
    import tomllib


def _load_toml(path: Path) -> dict:
    if toml is not None:
        with path.open("r", encoding="utf-8") as f:
            return toml.load(f)
    with path.open("rb") as f:
        return tomllib.load(f)


def _make_criterion(name: str):
    if name.strip().lower() == "mse l2":
        return lambda pred, tgt: torch.nn.functional.mse_loss(pred, tgt)
    raise ValueError(f"unsupported criterion: {name}")


def _build_normalizers(device: torch.device) -> dict:
    """Same accumulator layout as Unisoma for comparable statistics."""
    normalizers = {"points": {}, "edges": {}}
    normalizers["points"]["current_deformable_0"] = Normalizer(
        size=INPUT_DEFORMABLE_DIM,
        name="current_deformable_0",
        device=str(device),
    )
    normalizers["points"]["load_0"] = Normalizer(
        size=LOAD_DIM,
        name="load_0",
        device=str(device),
    )
    normalizers["points"]["target_deformable_0"] = Normalizer(
        size=MODEL_OUT_DIM,
        name="target_deformable_0",
        device=str(device),
    )
    normalizers["edges"]["current_deformable_0"] = Normalizer(
        size=1,
        name="current_deformable_0_edges",
        device=str(device),
    )
    return normalizers


def _build_transolver_args(transolver_cfg: dict) -> Namespace:
    cfg = dict(transolver_cfg)
    cfg.setdefault("fun_dim", FX_DIM)
    cfg.setdefault("space_dim", 3)
    cfg.setdefault("out_dim", MODEL_OUT_DIM)
    cfg.setdefault("model", "Transolver")
    cfg.setdefault("unified_pos", False)
    cfg.setdefault("shapelist", None)
    if isinstance(cfg.get("checkpoint"), bool):
        cfg["checkpoint"] = int(cfg["checkpoint"])
    return Namespace(**cfg)


def _build_model(transolver_cfg: dict) -> torch.nn.Module:
    args = _build_transolver_args(transolver_cfg)
    return get_model(args)


def _normalize_pos_fx(
    pos: torch.Tensor,
    fx: torch.Tensor,
    normalizers: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Unisoma-equivalent per-stream normalization to GeoPT inputs."""
    deform_equiv = torch.cat((pos, fx[..., :10]), dim=-1)
    load_equiv = fx[..., 10:]
    n_deform = normalizers["points"]["current_deformable_0"](deform_equiv)
    n_load = normalizers["points"]["load_0"](load_equiv)
    n_pos = n_deform[..., :3]
    n_fx = torch.cat((n_deform[..., 3:], n_load), dim=-1)
    return n_pos, n_fx


def _edge_index_to_device(edge_index: torch.Tensor | list[torch.Tensor], device: torch.device):
    if isinstance(edge_index, list):
        return [ei.to(device) for ei in edge_index]
    return edge_index.to(device)


def _weighted_step_loss(
    loss_acc: torch.Tensor,
    loss_strain: torch.Tensor,
    loss_pos: torch.Tensor,
    loss_cfg: dict,
    *,
    include_strain: bool = True,
    loss_edge: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = loss_acc + loss_weight(loss_cfg, "pos") * loss_pos
    if include_strain and is_loss_enabled(loss_cfg, "strain"):
        loss = loss + loss_weight(loss_cfg, "strain") * loss_strain
    if loss_edge is not None and is_loss_enabled(loss_cfg, "edge"):
        loss = loss + loss_weight(loss_cfg, "edge") * loss_edge
    return loss


def _compute_edge_loss(
    pred_pos: torch.Tensor,
    gt_pos: torch.Tensor,
    edge_index: torch.Tensor | list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(edge_index, list) and edge_index.numel() == 0:
        return pred_pos.new_tensor(0.0)
    ei_dev = _edge_index_to_device(edge_index, device)
    if isinstance(ei_dev, list):
        terms = [
            edge_strain_loss(pred_pos[b : b + 1], gt_pos[b : b + 1], ei)
            for b, ei in enumerate(ei_dev)
            if ei.numel() > 0
        ]
        if not terms:
            return pred_pos.new_tensor(0.0)
        return torch.stack(terms).mean()
    return edge_strain_loss(pred_pos, gt_pos, ei_dev)


def _resolve_batch_load(
    batch: dict,
    k: int,
    state: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if "contact_ctx_seq" in batch and "contact_scene" in batch:
        from scripts.finetune.stage0.load_rebuild import rebuild_stage0_load_batch

        return rebuild_stage0_load_batch(batch, k, state[..., :3], device)
    return batch["load_seq"][k].to(device)


def _maybe_project_ground(
    state: torch.Tensor,
    batch: dict,
    *,
    prev_state: torch.Tensor | None = None,
) -> torch.Tensor:
    if not batch.get("project_ground") or batch.get("ground_top_y") is None:
        return state
    from scripts.finetune.stage0.contact_geom import ground_ccd_project_step, project_state_to_ground

    gy = batch["ground_top_y"]
    if prev_state is not None:
        return ground_ccd_project_step(prev_state, state, gy)
    return project_state_to_ground(state, gy)


def _accumulate_edge_normalizer(
    deform: torch.Tensor,
    edge_index: torch.Tensor | list[torch.Tensor],
    normalizers: dict,
    device: torch.device,
) -> None:
    if isinstance(edge_index, list):
        for b, ei in enumerate(edge_index):
            if ei.numel() == 0:
                continue
            edge_pack = edges_from_index(deform[b : b + 1, ..., :3], ei.to(device))
            normalizers["edges"]["current_deformable_0"](edge_pack[0], accumulate=True)
        return
    if edge_index.ndim == 3:
        for b in range(edge_index.shape[0]):
            ei = edge_index[b]
            if ei.numel() == 0:
                continue
            edge_pack = edges_from_index(deform[b : b + 1, ..., :3], ei.to(device))
            normalizers["edges"]["current_deformable_0"](edge_pack[0], accumulate=True)
        return
    if edge_index.numel() > 0:
        edge_pack = edges_from_index(deform[..., :3], edge_index.to(device))
        normalizers["edges"]["current_deformable_0"](edge_pack[0], accumulate=True)


def _maybe_noise_pos(pos: torch.Tensor, deform_tail: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return pos
    noisy = pos + torch.randn_like(pos) * sigma
    return noisy


def _update_state(state: torch.Tensor, pred_acc: torch.Tensor) -> torch.Tensor:
    return integrate_state(state, pred_acc)


def _forward_out(
    net: torch.nn.Module,
    deform: torch.Tensor,
    load: torch.Tensor,
    normalizers: dict,
    *,
    precision: PrecisionPolicy | None = None,
) -> torch.Tensor:
    """Apply Unisoma-equivalent per-stream normalization to GeoPT inputs."""
    pos, fx = deform_load_to_pos_fx(deform, load)
    n_pos, n_fx = _normalize_pos_fx(pos, fx, normalizers)
    ctx = precision.autocast() if precision is not None else nullcontext()
    with ctx:
        out = net(n_pos, n_fx)
    return normalizers["points"]["target_deformable_0"].inverse(out)


def _forward_pred_acc(
    net: torch.nn.Module,
    deform: torch.Tensor,
    load: torch.Tensor,
    normalizers: dict,
    *,
    noise_sigma: float,
    precision: PrecisionPolicy | None = None,
) -> torch.Tensor:
    """Forward-only acceleration prediction (Pushforward / NOG steps)."""
    pos = deform[..., :3]
    noisy_pos = _maybe_noise_pos(pos, deform[..., 6:], noise_sigma)
    noisy_deform = torch.cat((noisy_pos, deform[..., 3:]), dim=-1)
    pred_full = _forward_out(
        net, noisy_deform, load, normalizers, precision=precision
    )
    return pred_full[..., :OUTPUT_DIM]


def _gt_next_state(batch: dict, k: int, device: torch.device) -> torch.Tensor | None:
    seq = batch.get("deformable_seq") or []
    if k + 1 >= len(seq):
        return None
    return seq[k + 1].to(device)


def _advance_ar_state(
    state: torch.Tensor,
    pred_acc: torch.Tensor,
    batch: dict,
    k: int,
    device: torch.device,
    *,
    dccl_on: bool,
    alpha: float,
    scheduled_sampling: bool = False,
    tf_ratio: float = 0.0,
) -> torch.Tensor:
    """Integrate one step; optional scheduled sampling or DCCL GT blend, then detach (NOG)."""
    pred_state = _update_state(state, pred_acc)
    gt_next = _gt_next_state(batch, k, device)
    if scheduled_sampling and gt_next is not None and tf_ratio > 0.0:
        if tf_ratio >= 1.0 - 1e-8:
            next_state = gt_next
        elif tf_ratio <= 1e-8:
            next_state = pred_state
        else:
            mask = torch.rand(
                (state.shape[0], 1, 1),
                device=state.device,
                dtype=state.dtype,
            ) < tf_ratio
            next_state = pred_state.clone()
            next_state[..., :6] = torch.where(
                mask,
                gt_next[..., :6],
                pred_state[..., :6],
            )
            if gt_next.shape[-1] > 6:
                next_state[..., 6:] = gt_next[..., 6:]
    elif dccl_on and gt_next is not None and alpha > 0.0:
        next_state = dccl_blend_state(gt_next, pred_state, alpha)
    else:
        next_state = pred_state
    next_state = _maybe_project_ground(next_state, batch, prev_state=state)
    return next_state.detach()


def _step_loss(
    net: torch.nn.Module,
    deform: torch.Tensor,
    load: torch.Tensor,
    target_acc: torch.Tensor,
    target_strain: torch.Tensor,
    next_pos: torch.Tensor,
    next_vel: torch.Tensor,
    normalizers: dict,
    criterion,
    loss_cfg: dict,
    *,
    noise_sigma: float,
    edge_index: torch.Tensor | list[torch.Tensor] | None = None,
    device: torch.device | None = None,
    precision: PrecisionPolicy | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    pos = deform[..., :3]
    noisy_pos = _maybe_noise_pos(pos, deform[..., 6:], noise_sigma)
    noisy_deform = torch.cat((noisy_pos, deform[..., 3:]), dim=-1)

    pred_full = _forward_out(
        net, noisy_deform, load, normalizers, precision=precision
    )
    pred_acc = pred_full[..., :OUTPUT_DIM]
    target_full = torch.cat((target_acc, target_strain), dim=-1)

    tgt_norm = normalizers["points"]["target_deformable_0"](target_full)
    pred_norm = normalizers["points"]["target_deformable_0"](pred_full)
    loss_acc = criterion(pred_norm[..., :OUTPUT_DIM], tgt_norm[..., :OUTPUT_DIM])

    loss_strain = pred_acc.new_tensor(0.0)
    if is_loss_enabled(loss_cfg, "strain"):
        loss_strain = criterion(pred_norm[..., OUTPUT_DIM:], tgt_norm[..., OUTPUT_DIM:])

    pred_state = _update_state(deform, pred_acc)
    pred_pos = pred_state[..., :3]
    pred_vel = pred_state[..., 3:6]

    curr_pos = deform[..., :3]
    loss_pos = pred_acc.new_tensor(0.0)
    loss_pos_rel = pred_acc.new_tensor(0.0)
    loss_pos_abs = pred_acc.new_tensor(0.0)
    if is_loss_enabled(loss_cfg, "pos"):
        loss_pos, loss_pos_rel, loss_pos_abs = compute_pos_step_loss_parts(
            pred_pos, next_pos, curr_pos, next_pos, loss_cfg
        )

    loss_edge = pred_acc.new_tensor(0.0)
    if edge_index is not None and is_loss_enabled(loss_cfg, "edge"):
        dev = device if device is not None else pred_pos.device
        loss_edge = _compute_edge_loss(pred_pos, next_pos, edge_index, dev)

    phys = step_physics_metrics(pred_pos, next_pos, pred_vel, next_vel)
    phys["loss_pos_rel"] = float(loss_pos_rel.detach().cpu())
    phys["loss_pos_abs"] = float(loss_pos_abs.detach().cpu())

    return loss_acc, loss_strain, loss_pos, loss_edge, pred_acc, phys


def _scaled_step_loss(
    supervised_k: int,
    n_supervised: int,
    loss_acc: torch.Tensor,
    loss_strain: torch.Tensor,
    loss_pos: torch.Tensor,
    loss_cfg: dict,
    *,
    rollout_w: float,
    ar_decay_gamma: float = 1.0,
    ar_strain_k0_only: bool = False,
    loss_edge: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Per supervised AR step for truncated BPTT (first supervised step = main loss)."""
    include_strain = not ar_strain_k0_only or supervised_k == 0
    step = _weighted_step_loss(
        loss_acc,
        loss_strain,
        loss_pos,
        loss_cfg,
        include_strain=include_strain,
        loss_edge=loss_edge,
    )
    if supervised_k == 0:
        return step
    scale = ar_rollout_step_scale(
        supervised_k,
        n_supervised,
        rollout_w=rollout_w,
        gamma=ar_decay_gamma,
    )
    if scale <= 0.0:
        return None
    return scale * step


def _run_ar_batch(
    net: torch.nn.Module,
    batch: dict,
    normalizers: dict,
    criterion,
    loss_cfg: dict,
    hp: dict,
    ar_cfg: dict,
    *,
    rollout_steps: int,
    epoch: int,
    backward: bool,
    loss_scale: float = 1.0,
    precision: PrecisionPolicy | None = None,
) -> tuple[float, dict]:
    rollout_w = loss_weight(loss_cfg, "rollout")
    noise_sigma = float(hp.get("noise_sigma", 0.0))
    alpha = dccl_alpha(epoch, ar_cfg)
    dccl_on = bool(ar_cfg.get("dccl_enabled", True))
    pushforward_steps = resolve_pushforward_steps(rollout_steps, ar_cfg)
    ar_decay_gamma = float(ar_cfg.get("ar_decay_gamma", 1.0))
    ar_strain_k0_only = bool(ar_cfg.get("ar_strain_k0_only", False))
    scheduled_sampling = bool(ar_cfg.get("scheduled_sampling", False))
    tf_ratio = float(ar_cfg.get("teacher_forcing_ratio", 0.0)) if scheduled_sampling else 0.0
    n_supervised_total = max(1, min(rollout_steps, len(batch["deformable_seq"])) - pushforward_steps)
    ar_weights = ar_rollout_step_weights(n_supervised_total, ar_decay_gamma)

    state = batch["deformable_seq"][0]
    device = next(net.parameters()).device
    state = state.to(device)

    total_acc = 0.0
    total_strain = 0.0
    total_pos = 0.0
    total_pos_rel = 0.0
    total_pos_abs = 0.0
    total_edge = 0.0
    total_pen = 0.0
    total_ccd = 0.0
    total_ar = 0.0
    steps_used = 0
    n_supervised = 0

    edge_index = batch.get("edge_index")
    k_max = min(rollout_steps, len(batch["deformable_seq"]))
    for k in range(k_max):
        load_k = _resolve_batch_load(batch, k, state, device)

        if k < pushforward_steps:
            with torch.no_grad():
                pred_acc = _forward_pred_acc(
                    net,
                    state,
                    load_k,
                    normalizers,
                    noise_sigma=noise_sigma,
                    precision=precision,
                )
                state = _advance_ar_state(
                    state,
                    pred_acc,
                    batch,
                    k,
                    device,
                    dccl_on=dccl_on,
                    alpha=alpha,
                    scheduled_sampling=scheduled_sampling,
                    tf_ratio=tf_ratio,
                )
            steps_used += 1
            continue

        target_k = batch["target_acc_seq"][k].to(device)
        target_strain_k = batch["target_strain_seq"][k].to(device)
        next_pos_k = batch["next_pos_seq"][k].to(device)
        next_vel_k = batch["next_vel_seq"][k].to(device)
        loss_acc, loss_strain, loss_pos, loss_edge, pred_acc, step_phys = _step_loss(
            net,
            state,
            load_k,
            target_k,
            target_strain_k,
            next_pos_k,
            next_vel_k,
            normalizers,
            criterion,
            loss_cfg,
            noise_sigma=noise_sigma,
            edge_index=edge_index,
            device=device,
            precision=precision,
        )
        loss_pen = pred_acc.new_tensor(0.0)
        loss_ccd = pred_acc.new_tensor(0.0)
        gy = batch.get("ground_top_y")
        pred_state = _update_state(state, pred_acc)
        if gy is not None:
            if is_loss_enabled(loss_cfg, "penetration"):
                from scripts.finetune.stage0.contact_geom import penetration_loss

                loss_pen = penetration_loss(pred_state[..., :3], ground_top_y=gy)
            if is_loss_enabled(loss_cfg, "ccd"):
                from scripts.finetune.stage0.contact_geom import ground_ccd_loss

                ccd_cfg = loss_cfg.get("ccd") or {}
                loss_ccd, _, _ = ground_ccd_loss(
                    state[..., :3],
                    pred_state[..., :3],
                    pred_acc,
                    ground_top_y=gy,
                    pos_weight=float(ccd_cfg.get("pos_weight", 1.0)),
                    acc_weight=float(ccd_cfg.get("acc_weight", 1.0)),
                )
        supervised_k = k - pushforward_steps
        include_strain = not ar_strain_k0_only or supervised_k == 0
        step_loss = _weighted_step_loss(
            loss_acc,
            loss_strain,
            loss_pos,
            loss_cfg,
            include_strain=include_strain,
            loss_edge=loss_edge,
        )
        if is_loss_enabled(loss_cfg, "penetration"):
            step_loss = step_loss + loss_weight(loss_cfg, "penetration") * loss_pen
        if is_loss_enabled(loss_cfg, "ccd"):
            step_loss = step_loss + loss_weight(loss_cfg, "ccd") * loss_ccd
        if supervised_k == 0:
            total_acc = float(loss_acc.detach().cpu())
            total_strain = float(loss_strain.detach().cpu())
            total_pos = float(loss_pos.detach().cpu())
            total_pos_rel = float(step_phys.get("loss_pos_rel", total_pos))
            total_pos_abs = float(step_phys.get("loss_pos_abs", 0.0))
            total_edge = float(loss_edge.detach().cpu())
            total_pen = float(loss_pen.detach().cpu())
            total_ccd = float(loss_ccd.detach().cpu())
        else:
            w_norm = ar_weights[supervised_k - 1] if supervised_k - 1 < len(ar_weights) else 0.0
            total_ar += float(step_loss.detach().cpu()) * w_norm
        n_supervised += 1

        if backward:
            scaled = _scaled_step_loss(
                supervised_k,
                n_supervised_total,
                loss_acc,
                loss_strain,
                loss_pos,
                loss_cfg,
                rollout_w=rollout_w,
                ar_decay_gamma=ar_decay_gamma,
                ar_strain_k0_only=ar_strain_k0_only,
                loss_edge=loss_edge,
            )
            if scaled is not None:
                for term_name, term_loss in (
                    ("penetration", loss_pen),
                    ("ccd", loss_ccd),
                ):
                    if not is_loss_enabled(loss_cfg, term_name) or batch.get("ground_top_y") is None:
                        continue
                    if float(term_loss.detach()) <= 0.0:
                        continue
                    extra = loss_weight(loss_cfg, term_name) * term_loss
                    if supervised_k == 0:
                        scaled = scaled + extra
                    else:
                        extra_scale = ar_rollout_step_scale(
                            supervised_k,
                            n_supervised_total,
                            rollout_w=rollout_w,
                            gamma=ar_decay_gamma,
                        )
                        if extra_scale > 0.0:
                            scaled = scaled + extra_scale * extra
                loss_to_backprop = scaled * loss_scale
                if precision is not None:
                    precision.backward(loss_to_backprop)
                else:
                    loss_to_backprop.backward()

        state = _advance_ar_state(
            state,
            pred_acc,
            batch,
            k,
            device,
            dccl_on=dccl_on,
            alpha=alpha,
            scheduled_sampling=scheduled_sampling,
            tf_ratio=tf_ratio,
        )
        steps_used += 1

    n_supervised = max(1, n_supervised)
    total_loss = (
        total_acc
        + loss_weight(loss_cfg, "strain") * total_strain
        + loss_weight(loss_cfg, "pos") * total_pos
        + loss_weight(loss_cfg, "edge") * total_edge
        + loss_weight(loss_cfg, "penetration") * total_pen
        + loss_weight(loss_cfg, "ccd") * total_ccd
    )
    if n_supervised > 1 and rollout_w > 0.0:
        total_loss += rollout_w * total_ar

    metrics = {
        "loss_acc": total_acc,
        "loss_strain": total_strain,
        "loss_pos": total_pos,
        "loss_pos_rel": total_pos_rel,
        "loss_pos_abs": total_pos_abs,
        "loss_edge": total_edge,
        "loss_pen": total_pen,
        "loss_ccd": total_ccd,
        "loss_ar": total_ar,
        "steps": steps_used,
        "pushforward_steps": pushforward_steps,
        "dccl_alpha": alpha,
        "ar_decay_gamma": ar_decay_gamma,
        "ar_strain_k0_only": ar_strain_k0_only,
        "scheduled_sampling": scheduled_sampling,
        "teacher_forcing_ratio": tf_ratio,
    }
    return total_loss, metrics


_SUB_LOSS_KEYS = (
    "loss_acc",
    "loss_strain",
    "loss_pos",
    "loss_pos_rel",
    "loss_pos_abs",
    "loss_edge",
    "loss_pen",
    "loss_ccd",
    "loss_ar",
)
_POS_BREAKDOWN_SUFFIXES = ("acc", "strain", "pos", "pos_rel", "pos_abs", "edge", "pen", "ccd", "ar")
_BODY_KINDS = ("cloth", "volume")


def _compute_batch_loss(
    net: torch.nn.Module,
    batch: dict,
    normalizers: dict,
    criterion,
    loss_cfg: dict,
    hp: dict,
    ar_cfg: dict,
    *,
    rollout_steps: int,
    epoch: int,
    backward: bool = False,
    loss_scale: float = 1.0,
    precision: PrecisionPolicy | None = None,
) -> tuple[torch.Tensor, dict]:
    total_loss, metrics = _run_ar_batch(
        net,
        batch,
        normalizers,
        criterion,
        loss_cfg,
        hp,
        ar_cfg,
        rollout_steps=rollout_steps,
        epoch=epoch,
        backward=backward,
        loss_scale=loss_scale,
        precision=precision,
    )
    device = next(net.parameters()).device
    loss = torch.tensor(total_loss, device=device)
    return loss, metrics


def _accumulate_metrics(metrics_sum: dict[str, float], metrics: dict) -> None:
    for key in _SUB_LOSS_KEYS:
        metrics_sum[key] = metrics_sum.get(key, 0.0) + float(metrics.get(key, 0.0))
    body_kind = metrics.get("target_body_kind")
    if body_kind in _BODY_KINDS:
        count_key = f"n_{body_kind}"
        metrics_sum[count_key] = metrics_sum.get(count_key, 0.0) + 1.0
        for suffix in _POS_BREAKDOWN_SUFFIXES:
            body_key = f"loss_{body_kind}_{suffix}"
            metrics_sum[body_key] = metrics_sum.get(body_key, 0.0) + float(
                metrics.get(body_key, 0.0)
            )


def _format_body_breakdown(metrics_sum: dict[str, float]) -> str:
    parts: list[str] = []
    for kind in _BODY_KINDS:
        n = int(metrics_sum.get(f"n_{kind}", 0.0))
        if n <= 0:
            continue
        parts.append(
            f"{kind}(n={n}) "
            f"acc={metrics_sum.get(f'loss_{kind}_acc', 0.0) / n:.6f} "
            f"strain={metrics_sum.get(f'loss_{kind}_strain', 0.0) / n:.6f} "
            f"pos={metrics_sum.get(f'loss_{kind}_pos', 0.0) / n:.6f} "
            f"pos_rel={metrics_sum.get(f'loss_{kind}_pos_rel', 0.0) / n:.6f} "
            f"pos_abs={metrics_sum.get(f'loss_{kind}_pos_abs', 0.0) / n:.6g} "
            f"edge={metrics_sum.get(f'loss_{kind}_edge', 0.0) / n:.6f} "
            f"pen={metrics_sum.get(f'loss_{kind}_pen', 0.0) / n:.6f}"
        )
    return " ".join(parts)


def _format_sub_losses(metrics_sum: dict[str, float], n: int) -> str:
    n = max(1, n)
    line = (
        f"acc={metrics_sum.get('loss_acc', 0.0) / n:.6f} "
        f"strain={metrics_sum.get('loss_strain', 0.0) / n:.6f} "
        f"pos={metrics_sum.get('loss_pos', 0.0) / n:.6f} "
        f"pos_rel={metrics_sum.get('loss_pos_rel', 0.0) / n:.6f} "
        f"pos_abs={metrics_sum.get('loss_pos_abs', 0.0) / n:.6g} "
        f"edge={metrics_sum.get('loss_edge', 0.0) / n:.6f} "
        f"pen={metrics_sum.get('loss_pen', 0.0) / n:.6f} "
        f"ccd={metrics_sum.get('loss_ccd', 0.0) / n:.6f} "
        f"ar={metrics_sum.get('loss_ar', 0.0) / n:.6f}"
    )
    body = _format_body_breakdown(metrics_sum)
    if body:
        line = f"{line} | {body}"
    return line


def _backward_ar_batch(
    net: torch.nn.Module,
    batch: dict,
    normalizers: dict,
    criterion,
    loss_cfg: dict,
    hp: dict,
    ar_cfg: dict,
    *,
    rollout_steps: int,
    epoch: int,
    loss_scale: float = 1.0,
    precision: PrecisionPolicy | None = None,
) -> tuple[float, dict]:
    return _run_ar_batch(
        net,
        batch,
        normalizers,
        criterion,
        loss_cfg,
        hp,
        ar_cfg,
        rollout_steps=rollout_steps,
        epoch=epoch,
        backward=True,
        loss_scale=loss_scale,
        precision=precision,
    )


def _accumulate_normalizers(batch: dict, normalizers: dict, device: torch.device) -> None:
    deform = batch["deformable_seq"][0].to(device)
    load = batch["load_seq"][0].to(device)
    target_acc = batch["target_acc_seq"][0].to(device)
    target_strain = batch["target_strain_seq"][0].to(device)
    target_full = torch.cat((target_acc, target_strain), dim=-1)
    normalizers["points"]["current_deformable_0"](deform, accumulate=True)
    normalizers["points"]["load_0"](load, accumulate=True)
    normalizers["points"]["target_deformable_0"](target_full, accumulate=True)
    _accumulate_edge_normalizer(deform, batch["edge_index"], normalizers, device)


def _load_normalizers_from_disk(
    normalizers: dict,
    norm_dir: Path,
    model_name: str,
    version: str,
) -> None:
    for group, items in normalizers.items():
        for key, norm in items.items():
            path = norm_dir / f"{model_name}_pretrain_{group}_{key}_{version}.pth"
            if not path.exists():
                raise FileNotFoundError(f"missing normalizer checkpoint: {path}")
            norm.load_variable(path)


def _read_resume_best_val(ckpt_dir: Path, model_name: str, version: str) -> float:
    best_path = ckpt_dir / f"{model_name}_pretrain_best_{version}.pt"
    if not best_path.exists():
        return float("inf")
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    return float(payload.get("val_loss", float("inf")))


def _read_resume_best_rollout_score(
    ckpt_path: Path,
    *,
    criterion: str,
) -> float:
    if not ckpt_path.exists():
        return float("inf")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "rollout_score" in payload:
        return float(payload["rollout_score"])
    agg_key = "val_pos_rmse" if criterion == "pos_rmse" else "val_drift_ratio"
    val = payload.get(agg_key)
    return float(val) if val is not None else float("inf")


def _val_aggregate_for_k(
    val_aggregates: list[dict],
    rollout_k: int,
) -> dict | None:
    for agg in val_aggregates:
        if int(agg.get("rollout_steps", -1)) == int(rollout_k):
            return agg
    return None


def _rollout_checkpoint_score(agg: dict, criterion: str) -> float:
    key = "val_pos_rmse" if criterion == "pos_rmse" else "val_drift_ratio"
    val = agg.get(key)
    if val is None:
        return float("inf")
    return float(val)


def _save_checkpoint(
    path: Path,
    net: torch.nn.Module,
    config: dict,
    epoch: int,
    *,
    val_loss: float | None = None,
    train_loss: float | None = None,
    rollout_steps: int | None = None,
    rollout_metrics: dict | None = None,
) -> None:
    state = unwrap_module(net).state_dict() if hasattr(net, "module") else net.state_dict()
    payload = {
        "state_dict": state,
        "epoch": epoch,
        "config": config,
    }
    if val_loss is not None:
        payload["val_loss"] = val_loss
    if train_loss is not None:
        payload["train_loss"] = train_loss
    if rollout_steps is not None:
        payload["rollout_steps"] = rollout_steps
    if rollout_metrics:
        payload.update(rollout_metrics)
    torch.save(payload, path)


def train_loop(
    config: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    net: torch.nn.Module,
    normalizers: dict,
    criterion,
    *,
    resume_path: Path | None = None,
    training_ctx: TrainingContext | None = None,
    train_sampler=None,
) -> None:
    hp = config["pretrain"]["hyperparameter"]
    loss_cfg = parse_loss_config(config["pretrain"])
    ar_cfg = parse_ar_strategy_config(config["pretrain"])
    metric_cfg = parse_metric_config(config["pretrain"])
    assets_root = Path(config["pretrain"]["assets_root"])
    version = config["pretrain"]["version"]
    model_name = config["pretrain"]["model_name"]
    ctx = training_ctx
    is_main = ctx.is_main if ctx is not None else True
    device = ctx.device if ctx is not None else next(net.parameters()).device
    grad_accum = max(1, int(hp.get("gradient_accumulation_steps", 1)))

    lr = float(hp["lr"])
    epochs = int(hp["epochs"])
    weight_decay = float(hp.get("weight_decay", 0.0))
    eval_per_epoch = int(hp.get("eval_per_epoch", 5))
    save_every_epochs = int(hp.get("save_every_epochs", 0))
    ar_warmup = int(hp.get("ar_warmup_epochs", 20))
    base_rollout_steps = int(hp.get("rollout_train_steps", 3))
    grad_clip = float(hp.get("grad_clip_max_norm", 0.0))
    precision = PrecisionPolicy.from_hyperparameter(hp, device)

    if is_main:
        ckpt_dir = version_checkpoint_dir(assets_root, version)
        norm_dir = assets_root / "normalizers"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        norm_dir.mkdir(parents=True, exist_ok=True)
    if ctx is not None:
        ctx.barrier()
    ckpt_dir = version_checkpoint_dir(assets_root, version)
    norm_dir = assets_root / "normalizers"

    start_epoch = 0
    best_val = float("inf")
    ckpt_k = primary_rollout_k(metric_cfg)
    ckpt_criterion = str(metric_cfg.get("checkpoint_criterion", "pos_rmse"))
    save_rollout_ckpt = bool(metric_cfg.get("save_rollout_checkpoint", True))
    best_rollout_path = best_rollout_checkpoint_path(assets_root, model_name, version, ckpt_k)
    best_rollout_score = float("inf")
    if resume_path is not None:
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        start_epoch = int(payload.get("epoch", -1)) + 1
        if start_epoch <= 0 or start_epoch >= epochs:
            raise ValueError(
                f"invalid resume epoch {start_epoch} from {resume_path} (epochs={epochs})"
            )
        load_pretrain_into_transolver(unwrap_module(net), str(resume_path), map_location=device)
        _load_normalizers_from_disk(normalizers, norm_dir, model_name, version)
        best_val = _read_resume_best_val(ckpt_dir, model_name, version)
        best_rollout_score = _read_resume_best_rollout_score(
            best_rollout_path,
            criterion=ckpt_criterion,
        )
        if is_main:
            print(
                f"Resumed weights from {resume_path.name}; next epoch {start_epoch + 1}/{epochs}",
                flush=True,
            )
            print(f"Loaded normalizers from {norm_dir}", flush=True)
            print(f"Best val so far (from best ckpt): {best_val:.6f}", flush=True)
            if save_rollout_ckpt and best_rollout_score < float("inf"):
                print(
                    f"Best rollout@{ckpt_k} ({ckpt_criterion}) so far: {best_rollout_score:.6f}",
                    flush=True,
                )
    else:
        if save_rollout_ckpt and best_rollout_path.is_file():
            best_rollout_score = _read_resume_best_rollout_score(
                best_rollout_path,
                criterion=ckpt_criterion,
            )
        if is_main:
            norm_batches = int(hp.get("normalizer_batches", 300))
            print(f"Fitting normalizers on {norm_batches} batches...", flush=True)
            seen = 0
            for batch in train_loader:
                _accumulate_normalizers(batch, normalizers, device)
                seen += 1
                if seen >= norm_batches:
                    break
            for group, items in normalizers.items():
                for key, norm in items.items():
                    norm.save_variable(norm_dir / f"{model_name}_pretrain_{group}_{key}_{version}.pth")
            print("Normalizers saved.", flush=True)
        if ctx is not None:
            ctx.barrier()
            if not is_main:
                _load_normalizers_from_disk(normalizers, norm_dir, model_name, version)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", lr)
    opt_steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    steps_per_epoch = opt_steps_per_epoch
    scheduler_last = max(-1, start_epoch * steps_per_epoch - 1)
    scheduler = CosineAnnealingLR(
        optimizer,
        epochs * steps_per_epoch,
        eta_min=lr / float(hp["lr_decay"]),
        last_epoch=scheduler_last,
    )
    if resume_path is not None and is_main:
        print(f"LR scheduler resumed at step {scheduler_last + 1}", flush=True)

    if is_main:
        print(format_precision_log(precision), flush=True)
        print(format_ar_strategy_log(0, base_rollout_steps, ar_cfg), flush=True)
        if grad_accum > 1:
            print(f"gradient_accumulation_steps={grad_accum} (optimizer steps/epoch={opt_steps_per_epoch})", flush=True)

    for epoch in range(start_epoch, epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        rollout_steps = 1 if epoch < ar_warmup else base_rollout_steps
        ar_log = format_ar_strategy_log(epoch, rollout_steps, ar_cfg)
        net.train()
        train_loss = 0.0
        train_metrics: dict[str, float] = {}
        n_train = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader):
            loss_scale = 1.0 / float(grad_accum)
            loss, metrics = _compute_batch_loss(
                net,
                batch,
                normalizers,
                criterion,
                loss_cfg,
                hp,
                ar_cfg,
                rollout_steps=rollout_steps,
                epoch=epoch,
                backward=True,
                loss_scale=loss_scale,
                precision=precision,
            )
            batch_loss = float(loss.item())
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                precision.optimizer_step(optimizer, net, grad_clip=grad_clip)
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            train_loss += batch_loss
            _accumulate_metrics(train_metrics, metrics)
            n_train += 1

        mean_train = train_loss / max(1, n_train)
        if ctx is not None and ctx.distributed:
            loss_t = torch.tensor([mean_train], device=device, dtype=torch.float64)
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            mean_train = float(loss_t.item() / ctx.world_size)
        if is_main:
            print(
                f"epoch {epoch + 1}/{epochs} train_loss={mean_train:.6f} ar_steps={rollout_steps} "
                f"{ar_log} {_format_sub_losses(train_metrics, n_train)}",
                flush=True,
            )

        if (epoch + 1) % eval_per_epoch != 0 and epoch + 1 != epochs:
            continue

        if not is_main:
            if ctx is not None:
                ctx.barrier()
            continue

        net.eval()
        val_loss = 0.0
        val_metrics: dict[str, float] = {}
        n_val = 0
        eval_cap = int(hp.get("eval_batches", 100))
        with torch.no_grad():
            for batch in val_loader:
                loss, metrics = _compute_batch_loss(
                    net,
                    batch,
                    normalizers,
                    criterion,
                    loss_cfg,
                    hp,
                    ar_cfg,
                    rollout_steps=rollout_steps,
                    epoch=epoch,
                    backward=False,
                    precision=precision,
                )
                val_loss += float(loss)
                _accumulate_metrics(val_metrics, metrics)
                n_val += 1
                if n_val >= eval_cap:
                    break
        mean_val = val_loss / max(1, n_val)
        print(
            f"  val_loss={mean_val:.6f} ar_steps={rollout_steps} "
            f"{ar_log} {_format_sub_losses(val_metrics, n_val)}",
            flush=True,
        )
        if mean_val < best_val:
            best_val = mean_val
            _save_checkpoint(
                ckpt_dir / f"{model_name}_pretrain_best_{version}.pt",
                net,
                config,
                epoch,
                val_loss=mean_val,
                train_loss=mean_train,
                rollout_steps=rollout_steps,
            )
            print(f"  saved best checkpoint (val={best_val:.6f})", flush=True)
        if save_every_epochs > 0 and (epoch + 1) % save_every_epochs == 0:
            periodic_path = ckpt_dir / f"{model_name}_pretrain_epoch_{epoch + 1:04d}_{version}.pt"
            _save_checkpoint(
                periodic_path,
                net,
                config,
                epoch,
                val_loss=mean_val,
                train_loss=mean_train,
                rollout_steps=rollout_steps,
            )
            print(f"  saved periodic checkpoint {periodic_path.name}", flush=True)

        if metric_cfg.get("enabled") and (epoch + 1) % eval_per_epoch == 0:
            t0 = time.perf_counter()
            try:
                metric_out = run_rollout_metric_eval(
                    net,
                    normalizers,
                    device,
                    config,
                    epoch=epoch,
                    checkpoint_path=None,
                )
                if metric_out.get("enabled"):
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  rollout_metric_eval took {elapsed:.1f}s "
                        f"({len(metric_out.get('per_obj', []))} rollout rows)",
                        flush=True,
                    )
                    print(format_metric_log_line(metric_out["val_aggregate"]), flush=True)
                    print(f"  metrics_tsv={metric_out['tsv_path']}", flush=True)

                    if save_rollout_ckpt:
                        agg = _val_aggregate_for_k(metric_out["val_aggregate"], ckpt_k)
                        if agg is None:
                            print(
                                f"  WARN: no val aggregate @K={ckpt_k} for rollout checkpoint",
                                flush=True,
                            )
                        else:
                            score = _rollout_checkpoint_score(agg, ckpt_criterion)
                            if score < best_rollout_score:
                                best_rollout_score = score
                                rollout_meta = {
                                    "rollout_k": ckpt_k,
                                    "checkpoint_criterion": ckpt_criterion,
                                    "rollout_score": score,
                                    "val_pos_rmse": agg.get("val_pos_rmse"),
                                    "val_vel_rmse": agg.get("val_vel_rmse"),
                                    "val_strain_rmse": agg.get("val_strain_rmse"),
                                    "val_drift_ratio": agg.get("val_drift_ratio"),
                                    "val_loss": mean_val,
                                    "train_loss": mean_train,
                                }
                                _save_checkpoint(
                                    best_rollout_path,
                                    net,
                                    config,
                                    epoch,
                                    rollout_steps=rollout_steps,
                                    rollout_metrics=rollout_meta,
                                )
                                print(
                                    f"  saved best rollout@{ckpt_k} checkpoint "
                                    f"({ckpt_criterion}={score:.6f})",
                                    flush=True,
                                )
            except Exception as exc:
                print(f"  WARN: rollout metric eval failed: {exc}", flush=True)

        if ctx is not None:
            ctx.barrier()


def main() -> None:
    global device
    parser = argparse.ArgumentParser(description="GeoPT pseudo-pretrain")
    parser.add_argument(
        "--resume",
        type=str,
        default=os.environ.get("RESUME_CHECKPOINT", ""),
        help="Periodic/best checkpoint to resume (env: RESUME_CHECKPOINT)",
    )
    args = parser.parse_args()

    config_path = Path(
        os.environ.get(
            "GEOPT_PRETRAIN_CONFIG",
            REPO_ROOT / "scripts/pretrain/configs/pseudo_pretrain_dense_field.toml",
        )
    )
    config = _load_toml(config_path)
    config.setdefault("pretrain", {})
    config["pretrain"].setdefault("model_name", config.get("model_name", "Transolver"))
    config["pretrain"].setdefault("version", config.get("version", "pretrain_v1"))
    config["pretrain"].setdefault("assets_root", "./results/pseudo_pretrain_dense_field/assets")

    assets_root = Path(config["pretrain"]["assets_root"])
    if not assets_root.is_absolute():
        assets_root = REPO_ROOT / assets_root
    config["pretrain"]["assets_root"] = str(assets_root)
    geopt_root = (
        config_path.resolve().parents[3]
        if config_path.resolve().parent.name == "configs"
        else REPO_ROOT
    )
    config["pretrain"].setdefault("data", {})["_config_anchor"] = str(geopt_root)
    (assets_root / "logs").mkdir(parents=True, exist_ok=True)

    hp = dict(config["pretrain"]["hyperparameter"])
    data_cfg = config["pretrain"]["data"]
    transolver_cfg = config["pretrain"]["transolver"]

    torch.manual_seed(int(hp.get("seed", 42)))
    np.random.seed(int(hp.get("seed", 42)))

    device_str, dp_device_ids, use_data_parallel, physical_ids = resolve_training_devices(hp)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if use_data_parallel:
        print(
            f"Multi-GPU DataParallel logical_ids={dp_device_ids} "
            f"physical gpu_ids={physical_ids} (visible={torch.cuda.device_count()})",
            flush=True,
        )
    else:
        print(f"device={device} (physical gpu_ids={physical_ids})", flush=True)

    grad_clip = float(hp.get("grad_clip_max_norm", 0.0))
    if grad_clip > 0.0:
        print(f"grad_clip_max_norm={grad_clip}", flush=True)
    print(format_precision_log(PrecisionPolicy.from_hyperparameter(hp, device)), flush=True)

    batch_size = int(hp.get("batch_size", 1))
    if use_data_parallel and batch_size < len(dp_device_ids or []):
        print(
            f"Warning: batch_size={batch_size} < num GPUs={len(dp_device_ids or [])}; "
            "set batch_size >= GPU count to use every card.",
            flush=True,
        )

    train_ds, val_ds, split_summary = build_datasets(
        data_cfg,
        point_sample_num=data_cfg.get("point_sample_num", 512),
        max_ar_steps=int(hp.get("rollout_train_steps", 3)),
        max_train_meshes=data_cfg.get("max_train_meshes"),
        max_train_rollouts=data_cfg.get("max_train_rollouts"),
        max_val_rollouts=data_cfg.get("max_val_rollouts"),
        seed=int(hp.get("seed", 42)),
    )
    print(
        f"split_mode={split_summary.split_mode} "
        f"families={split_summary.families or 'all'} "
        f"geometry_ids={split_summary.geometry_ids or 'all'}",
        flush=True,
    )
    print(
        f"train meshes={split_summary.train_meshes} rollouts={len(train_ds)} "
        f"from {split_summary.train_root}",
        flush=True,
    )
    val_root_msg = split_summary.val_root or "(random_mesh holdout)"
    print(
        f"val meshes={split_summary.val_meshes} rollouts={len(val_ds)} from {val_root_msg}",
        flush=True,
    )

    edge_knn_k = int(data_cfg.get("edge_knn_k", 0))
    edge_mode = f"KNN k={edge_knn_k} on x_rest" if edge_knn_k > 0 else "static mesh edges only"
    sample_edges = train_ds[0]["edge_index"]
    num_edges = int(sample_edges.shape[0]) if sample_edges.ndim == 2 else 0
    loss_cfg = parse_loss_config(config["pretrain"])
    ar_cfg = parse_ar_strategy_config(config["pretrain"])
    print(format_loss_summary(loss_cfg), flush=True)
    print(format_ar_strategy_log(0, int(hp.get("rollout_train_steps", 3)), ar_cfg), flush=True)
    edge_loss_note = (
        f"edge_loss weight={loss_weight(loss_cfg, 'edge'):g}"
        if is_loss_enabled(loss_cfg, "edge")
        else "edge loss disabled"
    )
    print(
        f"edge connectivity: mode={edge_mode} sample_edges={num_edges} ({edge_loss_note})",
        flush=True,
    )

    dl_workers = int(hp.get("dataloader_workers", 4))
    pin_memory = bool(hp.get("pin_memory", torch.cuda.is_available()))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=dl_workers,
        pin_memory=pin_memory,
        collate_fn=collate_pretrain_batch,
        persistent_workers=dl_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=dl_workers,
        pin_memory=pin_memory,
        collate_fn=collate_pretrain_batch,
        persistent_workers=dl_workers > 0,
    )

    net = _build_model(transolver_cfg)
    if use_data_parallel and dp_device_ids:
        net = wrap_data_parallel(net, dp_device_ids)
    else:
        net = net.to(device)
    normalizers = _build_normalizers(device)
    criterion = _make_criterion(hp.get("criterion", "mse l2"))

    resume_path = Path(args.resume).expanduser() if args.resume else None
    if resume_path is not None and not resume_path.is_absolute():
        resume_path = REPO_ROOT / resume_path
    if resume_path is not None and not resume_path.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")

    train_loop(
        config,
        train_loader,
        val_loader,
        net,
        normalizers,
        criterion,
        resume_path=resume_path,
    )
    print("Pretrain finished.", flush=True)


if __name__ == "__main__":
    main()
