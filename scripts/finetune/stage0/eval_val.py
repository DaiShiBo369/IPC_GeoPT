#!/usr/bin/env python3
"""Evaluate stage0 finetune checkpoint on held-out IPC test scenes."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finetune.stage0.dataset import build_datasets, collate_pretrain_batch  # noqa: E402
from scripts.finetune.stage0.eval_config import (  # noqa: E402
    default_test_rollout_steps_for_variant,
    default_train_style_rollout_steps,
    load_stage0_eval_config,
)
from scripts.finetune.stage0.contact_geom import penetration_metrics  # noqa: E402
from scripts.finetune.stage0.dynamic_body import (  # noqa: E402
    BodyKind,
    DynamicBodyRef,
    list_dynamic_bodies,
    rollout_ref_dict,
)
from scripts.finetune.stage0.objects import resolve_dynamic_sample_num  # noqa: E402
from scripts.finetune.stage0.rollout import (  # noqa: E402
    autoregressive_stage0_trajectory,
    load_finetune_model_bundle,
    load_scene_arrays,
    parse_rollout_context_mode,
    prepare_stage0_target_pack,
)
from scripts.finetune.stage0.scene_state import build_scene_dynamic_tracks  # noqa: E402
from scripts.finetune.stage0.target_config import parse_target_mode, TARGET_MODE_CLOTH_ONLY  # noqa: E402
from scripts.finetune.stage0.train_loss import compute_stage0_batch_loss  # noqa: E402
from scripts.metric.compute import compute_rollout_metrics, labeled_metrics  # noqa: E402
from scripts.metric.config import parse_metric_config  # noqa: E402
from scripts.metric.report import aggregate_split_metrics, write_metrics_table  # noqa: E402
from scripts.pretrain.ar_strategies import parse_ar_strategy_config  # noqa: E402
from scripts.pretrain.eval_paths import results_group_dir, variant_metrics_json  # noqa: E402
from scripts.pretrain.kinematics import trajectory_metrics  # noqa: E402
from scripts.pretrain.loss_config import parse_loss_config  # noqa: E402
from scripts.pretrain.multi_gpu import resolve_training_devices  # noqa: E402
from scripts.pretrain.train import _make_criterion  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GeoPT stage0 finetune test eval")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--variant", type=str, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--rollout-steps", type=int, default=None)
    return p.parse_args()


def _position_metrics(pred_x: torch.Tensor, gt_x: torch.Tensor) -> dict[str, float]:
    err = torch.linalg.norm(pred_x - gt_x, dim=-1)
    per_frame = err.mean(dim=-1)
    return {
        "pos_rmse_mean": float(torch.sqrt((err**2).mean()).item()),
        "pos_l2_mean": float(err.mean().item()),
        "pos_l2_max": float(err.max().item()),
        "pos_l2_per_frame_mean": float(per_frame.mean().item()),
        "pos_l2_per_frame_max": float(per_frame.max().item()),
        "num_frames": int(pred_x.shape[0]),
        "num_vertices": int(pred_x.shape[1]),
    }


def _train_style_eval(
    net: torch.nn.Module,
    normalizers: dict,
    criterion,
    loss_cfg: dict,
    hp: dict,
    ar_cfg: dict,
    data_cfg: dict,
    *,
    train_rollout_steps: int,
    seed: int,
    epoch: int,
) -> dict[str, Any]:
    _, val_ds, split_summary = build_datasets(
        data_cfg,
        max_ar_steps=train_rollout_steps,
        seed=seed,
        loss_cfg=loss_cfg,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_pretrain_batch,
    )
    train_style_losses = []
    loss_acc = []
    loss_strain = []
    loss_pos = []
    loss_pos_rollout = []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="train-style test", unit="batch", dynamic_ncols=True):
            loss, metrics = compute_stage0_batch_loss(
                net,
                batch,
                normalizers,
                criterion,
                loss_cfg,
                hp,
                ar_cfg,
                rollout_steps=train_rollout_steps,
                epoch=epoch,
                data_cfg=data_cfg,
                backward=False,
            )
            train_style_losses.append(float(loss))
            loss_acc.append(metrics["loss_acc"])
            loss_strain.append(metrics["loss_strain"])
            loss_pos.append(metrics["loss_pos"])
            loss_pos_rollout.append(metrics.get("loss_pos_rollout", 0.0))
    n = max(1, len(train_style_losses))
    return {
        "split_summary": split_summary,
        "rollout_steps": train_rollout_steps,
        "num_batches": len(train_style_losses),
        "mean_loss": sum(train_style_losses) / n,
        "mean_loss_acc": sum(loss_acc) / n,
        "mean_loss_strain": sum(loss_strain) / n,
        "mean_loss_pos": sum(loss_pos) / n,
        "mean_loss_pos_rollout": sum(loss_pos_rollout) / n,
        "mean_loss_ar": sum(loss_pos_rollout) / n,
        "per_batch_loss": train_style_losses,
    }


def list_scene_rollout_refs(
    scene_variant: dict[str, Any],
    *,
    data_cfg: dict | None = None,
) -> list[dict[str, Any]]:
    """One ref per dynamic target body (Plan-B body units or legacy scene.npz)."""
    from scripts.finetune.stage0.manifest import _scan_scene_dir_body_units
    from scripts.finetune.stage0.scene_state import resolve_scene_dir

    data_cfg = data_cfg or {}
    target_mode = parse_target_mode(data_cfg)
    scene_dir = resolve_scene_dir(scene_variant["scene_path"])
    scene_id = scene_variant.get("scene_id") or scene_variant["name"]
    mesh_prefix = scene_variant["name"]

    units = _scan_scene_dir_body_units(scene_dir)
    if units:
        if target_mode == TARGET_MODE_CLOTH_ONLY:
            units = [u for u in units if u.target.kind == BodyKind.CLOTH]
        explicit_slots = scene_variant.get("target_bodies")
        if explicit_slots is not None:
            allowed = {(str(e["kind"]), int(e["slot"])) for e in explicit_slots}
            units = [u for u in units if (u.target.body_kind, u.target.slot) in allowed]
        elif scene_variant.get("cloth_slots") is not None:
            slots = {int(s) for s in scene_variant["cloth_slots"]}
            units = [
                u
                for u in units
                if u.target.kind == BodyKind.CLOTH and u.target.slot in slots
            ]
        return [
            rollout_ref_dict(
                scene_id,
                f"{mesh_prefix}/{unit.target.dir_name()}",
                scene_dir,
                unit.target,
                body_path=unit.body_path,
            )
            for unit in units
        ]

    data = load_scene_arrays(scene_dir)
    scene = build_scene_dynamic_tracks(data)
    bodies = list_dynamic_bodies(scene)
    if target_mode == TARGET_MODE_CLOTH_ONLY:
        bodies = [b for b in bodies if b.kind == BodyKind.CLOTH]

    explicit_slots = scene_variant.get("target_bodies")
    if explicit_slots is not None:
        bodies = [
            DynamicBodyRef(BodyKind(str(e["kind"])), int(e["slot"]))
            for e in explicit_slots
        ]
    elif scene_variant.get("cloth_slots") is not None:
        bodies = [
            DynamicBodyRef(BodyKind.CLOTH, int(s)) for s in scene_variant["cloth_slots"]
        ]

    return [
        rollout_ref_dict(scene_id, mesh_prefix, scene_dir, target)
        for target in bodies
    ]


def evaluate_scene_variant(
    config: dict,
    scene_variant: dict[str, Any],
    *,
    net: torch.nn.Module,
    normalizers: dict,
    hp: dict,
    ckpt_path: Path,
    payload: dict,
    device: torch.device,
    test_rollout_steps: int,
    full_mesh: bool,
    run_train_style: bool = True,
) -> dict[str, Any]:
    data_cfg = config["pretrain"]["data"]
    version = config["pretrain"]["version"]
    seed = int(hp.get("seed", 42))
    train_rollout_steps = default_train_style_rollout_steps(config)
    criterion = _make_criterion(hp.get("criterion", "mse l2"))
    loss_cfg = parse_loss_config(config["pretrain"])
    ar_cfg = parse_ar_strategy_config(config["pretrain"])
    ckpt_epoch = int(payload.get("epoch", 0))
    metric_cfg = parse_metric_config(config["pretrain"])
    drift_early = metric_cfg["drift_early_frame"]
    metric_steps = sorted({int(test_rollout_steps), *[int(k) for k in metric_cfg["rollout_steps"]]})
    max_ar_steps = max(metric_steps)

    sample_num = None if full_mesh else resolve_dynamic_sample_num(data_cfg)
    use_static_edges = bool(data_cfg.get("use_static_edges", True))
    use_contact_load = bool(data_cfg.get("use_contact_load", False))
    use_triangle_contact = bool(data_cfg.get("use_triangle_contact", True))
    project_ground = bool(data_cfg.get("project_ground", False))
    rollout_context_mode = parse_rollout_context_mode(data_cfg)
    target_mode = parse_target_mode(data_cfg)
    ground_y = None

    train_style = None
    split_info = None
    if run_train_style and scene_variant.get("split", "test") == "test":
        ts = _train_style_eval(
            net,
            normalizers,
            criterion,
            loss_cfg,
            hp,
            ar_cfg,
            data_cfg,
            train_rollout_steps=train_rollout_steps,
            seed=seed,
            epoch=ckpt_epoch,
        )
        split_info = {
            "test_scenes": ts["split_summary"].test_scenes,
            "test_scene_ids": list(ts["split_summary"].test_scene_ids),
        }
        train_style = {k: v for k, v in ts.items() if k != "split_summary"}

    refs = list_scene_rollout_refs(scene_variant, data_cfg=data_cfg)
    if target_mode != TARGET_MODE_CLOTH_ONLY:
        volume_refs = [r for r in refs if r.get("body_kind") == "volume"]
        if not volume_refs and int(load_scene_arrays(Path(scene_variant["scene_path"]))["n_volume"]) > 0:
            raise RuntimeError(
                f"{scene_variant['name']}: target_mode=dynamic_body but no volume targets enumerated"
            )

    rollout_records = []
    for idx, ref in enumerate(refs):
        target = DynamicBodyRef(BodyKind(str(ref["body_kind"])), int(ref["target_slot"]))
        pack = prepare_stage0_target_pack(
            ref["scene_path"],
            target,
            sample_num=sample_num,
            seed=seed,
            index=idx,
            use_static_edges=use_static_edges,
            use_contact_load=use_contact_load,
            use_triangle_contact=use_triangle_contact,
            project_ground=project_ground,
            rollout_context_mode=rollout_context_mode,
            body_path=ref.get("body_path"),
        )
        if ground_y is None:
            ground_y = float(pack["scene"]["ground_top_y"])

        t_end = int(pack["x"].shape[0]) - 1
        short_steps = min(max_ar_steps, t_end)
        full_steps = t_end
        ar_pbar = tqdm(
            total=short_steps + full_steps,
            desc=f"AR {scene_variant['name']}",
            unit="frame",
            dynamic_ncols=True,
            mininterval=0.5,
        )
        ar_pbar.set_postfix_str(target.dir_name(), refresh=False)

        pred_short, gt_short, pred_v_short, gt_v_short = autoregressive_stage0_trajectory(
            net,
            pack,
            normalizers,
            start_t=0,
            num_steps=max_ar_steps,
            device=device,
            pbar=ar_pbar,
        )
        pred_full, gt_full, pred_v_full, gt_v_full = autoregressive_stage0_trajectory(
            net,
            pack,
            normalizers,
            start_t=0,
            device=device,
            pbar=ar_pbar,
        )
        ar_pbar.close()
        metrics_by_k = {}
        for k in metric_steps:
            standard = compute_rollout_metrics(
                pred_short,
                gt_short,
                pred_v_short,
                gt_v_short,
                pack["x_rest"],
                pack["edge_index"],
                rollout_steps=k,
                drift_early_frame=drift_early,
            )
            metrics_by_k[str(k)] = standard

        standard = metrics_by_k[str(test_rollout_steps)]
        short_slice = slice(0, min(test_rollout_steps + 1, pred_short.shape[0]))
        pen_short = penetration_metrics(pred_short[short_slice], ground_top_y=ground_y)
        short_metrics = {
            **_position_metrics(pred_short[short_slice], gt_short[short_slice]),
            **trajectory_metrics(
                pred_short[short_slice],
                gt_short[short_slice],
                pred_v_short[short_slice],
                gt_v_short[short_slice],
            ),
            **pen_short,
            "standard_metrics": standard,
            **labeled_metrics(standard),
            "metrics_by_k": metrics_by_k,
            "drift_early_frame": drift_early,
        }
        full_metrics = {
            **_position_metrics(pred_full, gt_full),
            **trajectory_metrics(pred_full, gt_full, pred_v_full, gt_v_full),
            **penetration_metrics(pred_full, ground_top_y=ground_y),
        }
        rollout_records.append(
            {
                "mesh_key": ref["mesh_key"],
                "mesh_id": ref["mesh_id"],
                "rollout_id": ref["rollout_id"],
                "body_kind": ref["body_kind"],
                "target_kind": ref["body_kind"],
                "target_slot": ref["target_slot"],
                "cloth_slot": ref.get("cloth_slot"),
                "volume_slot": ref.get("volume_slot"),
                "scene_path": str(ref["scene_path"]),
                "short_ar_steps": test_rollout_steps,
                "short_ar": short_metrics,
                "full_ar": full_metrics,
            }
        )

    def _agg_for_kind(kind: str | None) -> dict | None:
        subset = rollout_records if kind is None else [r for r in rollout_records if r["body_kind"] == kind]
        if not subset:
            return None
        per_obj = [
            {
                "split": "test",
                "obj_name": scene_variant["name"],
                "mesh_id": r["mesh_id"],
                "rollout_id": r["rollout_id"],
                "body_kind": r["body_kind"],
                "rollout_steps": test_rollout_steps,
                "pos_rmse": r["short_ar"]["standard_metrics"]["pos_rmse"],
                "vel_rmse": r["short_ar"]["standard_metrics"]["vel_rmse"],
                "strain_rmse": r["short_ar"]["standard_metrics"]["strain_rmse"],
                "drift_ratio": r["short_ar"]["standard_metrics"]["drift_ratio"],
            }
            for r in subset
        ]
        return aggregate_split_metrics(per_obj, split="test", rollout_steps=test_rollout_steps)

    test_agg = _agg_for_kind(None) if scene_variant.get("split", "test") == "test" else None
    cloth_agg = _agg_for_kind("cloth")
    volume_agg = _agg_for_kind("volume")

    return {
        "mesh_group": {
            "name": scene_variant["name"],
            "label": scene_variant["label"],
            "split": scene_variant.get("split", "test"),
            "scene_id": scene_variant.get("scene_id"),
            "scene_path": scene_variant.get("scene_path"),
            "num_rollouts": len(refs),
            "target_mode": target_mode,
        },
        "variant": scene_variant["name"],
        "label": scene_variant["label"],
        "model": config["pretrain"]["model_name"],
        "version": version,
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": int(payload.get("epoch", -1)) + 1,
        "checkpoint_val_loss": float(payload.get("val_loss", float("nan"))),
        "device": str(device),
        "split": split_info,
        "train_style_eval": train_style,
        "ar_rollout": {
            "target_mode": target_mode,
            "dynamic_sample_num": sample_num,
            "short_ar_steps": test_rollout_steps,
            "max_ar_steps": max_ar_steps,
            "metric_steps": metric_steps,
            "train_rollout_steps": train_rollout_steps,
            "per_rollout": rollout_records,
            "short_ar_pos_rmse_mean": sum(r["short_ar"]["pos_rmse_mean"] for r in rollout_records)
            / max(1, len(rollout_records)),
            "short_ar_pos_l2_mean": sum(r["short_ar"]["pos_l2_mean"] for r in rollout_records)
            / max(1, len(rollout_records)),
            "short_ar_vel_rmse_mean": sum(r["short_ar"]["vel_rmse_mean"] for r in rollout_records)
            / max(1, len(rollout_records)),
            "full_ar_pos_rmse_mean": sum(r["full_ar"]["pos_rmse_mean"] for r in rollout_records)
            / max(1, len(rollout_records)),
            "full_ar_pos_l2_mean": sum(r["full_ar"]["pos_l2_mean"] for r in rollout_records)
            / max(1, len(rollout_records)),
            "full_ar_vel_rmse_mean": sum(r["full_ar"]["vel_rmse_mean"] for r in rollout_records)
            / max(1, len(rollout_records)),
            "standard_metrics": test_agg,
            "cloth_metrics": cloth_agg,
            "volume_metrics": volume_agg,
            "drift_early_frame": drift_early,
        },
    }


def _print_summary(summary: dict[str, Any]) -> None:
    mg = summary["mesh_group"]
    print(
        f"scene={mg['name']} split={mg['split']} checkpoint={summary['checkpoint']}",
        flush=True,
    )
    if summary.get("train_style_eval"):
        ts = summary["train_style_eval"]
        print(
            f"train_style test_loss={ts['mean_loss']:.6f} "
            f"acc={ts['mean_loss_acc']:.6f} strain={ts['mean_loss_strain']:.6f} "
            f"pos={ts['mean_loss_pos']:.6f} [train K={ts['rollout_steps']}]",
            flush=True,
        )
    ar = summary["ar_rollout"]
    print(
        f"short AR ({ar['short_ar_steps']} steps) "
        f"pos_rmse={ar['short_ar_pos_rmse_mean']:.6f} "
        f"vel_rmse={ar.get('short_ar_vel_rmse_mean', float('nan')):.6f}",
        flush=True,
    )
    sm = ar.get("standard_metrics")
    if sm:
        k = sm["rollout_steps"]
        print(
            f"  TEST_MEAN@{k} pos={sm.get('test_pos_rmse', sm.get('val_pos_rmse')):.6f} "
            f"vel={sm.get('test_vel_rmse', sm.get('val_vel_rmse')):.6f} "
            f"strain={sm.get('test_strain_rmse', sm.get('val_strain_rmse')):.6f} "
            f"drift={sm.get('test_drift_ratio', sm.get('val_drift_ratio')):.4f}",
            flush=True,
        )
    for rec in ar["per_rollout"]:
        std = rec["short_ar"].get("standard_metrics") or {}
        slot_label = rec.get("target_kind", rec.get("body_kind", "?"))
        slot_id = rec.get("target_slot", rec.get("rollout_id"))
        print(
            f"  {rec['mesh_key']} {slot_label}={slot_id} "
            f"pos={std.get('pos_rmse', rec['short_ar']['pos_rmse_mean']):.6f} "
            f"vel={std.get('vel_rmse', float('nan')):.6f} "
            f"strain={std.get('strain_rmse', float('nan')):.6f} "
            f"drift={std.get('drift_ratio', float('nan')):.4f} "
            f"pen_rate={rec['short_ar'].get('ground_penetration_rate', float('nan')):.4f}",
            flush=True,
        )


def _resolve_out_json(
    *,
    args: argparse.Namespace,
    config: dict,
    scene_variant: dict[str, Any],
) -> Path:
    version = config["pretrain"]["version"]
    if args.out_dir:
        variant_dir = results_group_dir(Path(args.out_dir), scene_variant)
        return variant_metrics_json(variant_dir, version)
    assets_root = Path(config["pretrain"]["assets_root"])
    return assets_root / "eval" / f"test_metrics_{scene_variant['name']}_{version}.json"


def main() -> int:
    args = parse_args()
    config, scene_variants = load_stage0_eval_config(args.config, variant_name=args.variant)
    hp = dict(config["pretrain"]["hyperparameter"])

    device_str, _, _, physical_ids = resolve_training_devices(hp, override=args.device)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"eval device={device} (physical gpu_ids={physical_ids})", flush=True)

    version = config["pretrain"]["version"]
    net, normalizers, hp, ckpt_path = load_finetune_model_bundle(
        config, checkpoint_path=args.checkpoint, device=device
    )
    if args.checkpoint:
        print(f"version={version} checkpoint={ckpt_path} (CHECKPOINT override)", flush=True)
    else:
        print(f"version={version} checkpoint={ckpt_path}", flush=True)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    full_mesh = parse_metric_config(config["pretrain"])["full_mesh"]
    dynamic_sample = resolve_dynamic_sample_num(config["pretrain"]["data"])
    print(
        f"full_mesh={full_mesh} "
        f"({'all vertices' if full_mesh else f'dynamic_sample_num={dynamic_sample}'})",
        flush=True,
    )

    first_test_name = next((v["name"] for v in scene_variants if v.get("split") == "test"), None)

    wrote = 0
    for scene_variant in tqdm(scene_variants, desc="test scenes", unit="scene", dynamic_ncols=True):
        test_k = default_test_rollout_steps_for_variant(scene_variant, config, args.rollout_steps)
        run_train_style = (
            scene_variant.get("split") == "test" and scene_variant["name"] == first_test_name
        )
        summary = evaluate_scene_variant(
            config,
            scene_variant,
            net=net,
            normalizers=normalizers,
            hp=hp,
            ckpt_path=ckpt_path,
            payload=payload,
            device=device,
            test_rollout_steps=test_k,
            full_mesh=full_mesh,
            run_train_style=run_train_style,
        )
        if args.out_json and len(scene_variants) == 1:
            out_json = Path(args.out_json)
        else:
            out_json = _resolve_out_json(args=args, config=config, scene_variant=scene_variant)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _print_summary(summary)
        print(f"wrote {out_json}", flush=True)
        wrote += 1

    return 0 if wrote > 0 else 1


def _list_val_rollout_refs(data_cfg: dict) -> list[dict[str, Any]]:
    from scripts.finetune.stage0.manifest import discover_body_units

    ready_root = Path(data_cfg["ready_root"])
    test_ids = set(data_cfg.get("test_scene_ids") or [])
    target_mode = parse_target_mode(data_cfg)
    refs: list[dict[str, Any]] = []
    for unit in discover_body_units(ready_root):
        if test_ids and unit.scene_id not in test_ids:
            continue
        if target_mode == TARGET_MODE_CLOTH_ONLY and unit.target.kind != BodyKind.CLOTH:
            continue
        refs.append(
            rollout_ref_dict(
                unit.scene_id,
                unit.mesh_key,
                unit.scene_dir,
                unit.target,
                body_path=unit.body_path,
            )
        )
    if not refs:
        raise RuntimeError(f"no val rollout refs under {ready_root}")
    return refs


def run_stage0_rollout_metric_eval(
    net: torch.nn.Module,
    normalizers: dict,
    device: torch.device,
    train_config: dict[str, Any],
    *,
    epoch: int | None = None,
    checkpoint_path: Path | str | None = None,
) -> dict[str, Any]:
    """Full-trajectory rollout on held-out IPC scenes (for train_loop metric checkpoint)."""
    pretrain = train_config["pretrain"]
    metric_cfg = parse_metric_config(pretrain)
    if not metric_cfg["enabled"]:
        return {"enabled": False}

    data_cfg = pretrain["data"]
    hp = pretrain.get("hyperparameter") or {}
    seed = int(hp.get("seed", 42))
    steps = [int(s) for s in metric_cfg["rollout_steps"]]
    drift_early = int(metric_cfg["drift_early_frame"])
    full_mesh = bool(metric_cfg["full_mesh"])
    sample_num = None if full_mesh else resolve_dynamic_sample_num(data_cfg)
    context_mode = parse_rollout_context_mode(data_cfg)
    use_static_edges = bool(data_cfg.get("use_static_edges", True))
    use_contact_load = bool(data_cfg.get("use_contact_load", False))
    use_triangle_contact = bool(data_cfg.get("use_triangle_contact", True))
    project_ground = bool(data_cfg.get("project_ground", False))

    version = pretrain["version"]
    model = pretrain["model_name"]
    assets_root = Path(pretrain["assets_root"])

    refs = _list_val_rollout_refs(data_cfg)
    per_obj_rows: list[dict[str, Any]] = []
    val_aggregates: list[dict[str, Any]] = []

    net.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for idx, ref in enumerate(refs):
            target = DynamicBodyRef(BodyKind(str(ref["body_kind"])), int(ref["target_slot"]))
            pack = prepare_stage0_target_pack(
                ref["scene_path"],
                target,
                sample_num=sample_num,
                seed=seed,
                index=idx,
                use_static_edges=use_static_edges,
                use_contact_load=use_contact_load,
                use_triangle_contact=use_triangle_contact,
                project_ground=project_ground,
                rollout_context_mode=context_mode,
                body_path=ref.get("body_path"),
            )
            t_end = int(pack["x"].shape[0]) - 1
            for k in steps:
                num_steps = min(int(k), t_end)
                pred_x, gt_x, pred_v, gt_v = autoregressive_stage0_trajectory(
                    net,
                    pack,
                    normalizers,
                    start_t=0,
                    num_steps=num_steps,
                    device=device,
                )
                sm = compute_rollout_metrics(
                    pred_x,
                    gt_x,
                    pred_v,
                    gt_v,
                    pack["x_rest"],
                    pack["edge_index"],
                    rollout_steps=num_steps,
                    drift_early_frame=drift_early,
                )
                per_obj_rows.append(
                    {
                        "split": "val",
                        "obj_name": ref["scene_id"],
                        "mesh_id": ref["mesh_id"],
                        "rollout_id": ref["rollout_id"],
                        "body_kind": ref["body_kind"],
                        "rollout_steps": num_steps,
                        "pos_rmse": sm["pos_rmse"],
                        "vel_rmse": sm["vel_rmse"],
                        "strain_rmse": sm["strain_rmse"],
                        "drift_ratio": sm["drift_ratio"],
                        "labeled": labeled_metrics(sm),
                    }
                )

    for k in steps:
        val_aggregates.append(
            aggregate_split_metrics(per_obj_rows, split="val", rollout_steps=k)
        )

    metrics_dir = assets_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = Path(checkpoint_path).name if checkpoint_path else ""
    epoch_tag = f"epoch_{epoch + 1:04d}" if epoch is not None else "eval"
    tsv_path = metrics_dir / f"metrics_table_{version}_{epoch_tag}.tsv"
    json_path = metrics_dir / f"metrics_{version}_{epoch_tag}.json"
    write_metrics_table(
        tsv_path,
        version=version,
        model=model,
        per_obj_rows=per_obj_rows,
        val_aggregates=val_aggregates,
        epoch=(epoch + 1) if epoch is not None else None,
        checkpoint=ckpt_name,
        also_json=json_path,
    )
    latest_tsv = metrics_dir / f"metrics_table_{version}_latest.tsv"
    latest_json = metrics_dir / f"metrics_{version}_latest.json"
    write_metrics_table(
        latest_tsv,
        version=version,
        model=model,
        per_obj_rows=per_obj_rows,
        val_aggregates=val_aggregates,
        epoch=(epoch + 1) if epoch is not None else None,
        checkpoint=ckpt_name,
        also_json=latest_json,
    )
    return {
        "enabled": True,
        "epoch": epoch,
        "elapsed_s": time.perf_counter() - t0,
        "per_obj": per_obj_rows,
        "val_aggregate": val_aggregates,
        "tsv_path": str(tsv_path),
        "json_path": str(json_path),
        "rollout_context_mode": context_mode,
    }


if __name__ == "__main__":
    raise SystemExit(main())
