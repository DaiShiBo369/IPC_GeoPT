#!/usr/bin/env python3
"""Evaluate best pseudo-pretrain checkpoint on mesh eval groups (val / train seqs)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pretrain.compare_config import (  # noqa: E402
    default_test_rollout_steps_for_variant,
    default_train_style_rollout_steps,
    load_mesh_variants,
)
from scripts.pretrain.dataset import build_datasets, collate_pretrain_batch  # noqa: E402
from scripts.pretrain.manifest import resolve_mesh_geometry_ids  # noqa: E402
from scripts.pretrain.checkpoint import resolve_pretrain_checkpoint  # noqa: E402
from scripts.pretrain.eval_paths import results_group_dir, variant_metrics_json  # noqa: E402
from scripts.pretrain.multi_gpu import resolve_training_devices  # noqa: E402
from scripts.pretrain.rollout import (  # noqa: E402
    autoregressive_positions,
    autoregressive_trajectory,
    list_val_rollout_refs,
    load_model_bundle,
    load_rollout_pt,
    prepare_rollout_tensors,
)
from scripts.metric.compute import compute_rollout_metrics, labeled_metrics  # noqa: E402
from scripts.metric.config import parse_metric_config  # noqa: E402
from scripts.metric.report import aggregate_split_metrics  # noqa: E402
from scripts.pretrain.kinematics import trajectory_metrics  # noqa: E402
from scripts.pretrain.train import _compute_batch_loss, _make_criterion  # noqa: E402
from scripts.pretrain.loss_config import parse_loss_config  # noqa: E402
from scripts.pretrain.ar_strategies import parse_ar_strategy_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GeoPT pseudo-pretrain val evaluation")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--variant", type=str, default=None, help="One mesh group from [[variants]]")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=None, help="Base dir for per-variant metrics JSON")
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Metrics JSON (single variant; default: assets/eval/val_metrics_{version}.json)",
    )
    p.add_argument(
        "--rollout-steps",
        type=int,
        default=None,
        help="Short-AR test horizon K (default: [eval].rollout_steps)",
    )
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
        point_sample_num=data_cfg.get("point_sample_num", 512),
        max_ar_steps=train_rollout_steps,
        seed=seed,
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
    loss_ar = []
    with torch.no_grad():
        for batch in tqdm(
            val_loader,
            desc="train-style val",
            unit="batch",
            dynamic_ncols=True,
        ):
            loss, metrics = _compute_batch_loss(
                net,
                batch,
                normalizers,
                criterion,
                loss_cfg,
                hp,
                ar_cfg,
                rollout_steps=train_rollout_steps,
                epoch=epoch,
            )
            train_style_losses.append(float(loss.cpu()))
            loss_acc.append(metrics["loss_acc"])
            loss_strain.append(metrics["loss_strain"])
            loss_pos.append(metrics["loss_pos"])
            loss_ar.append(metrics["loss_ar"])
    n = max(1, len(train_style_losses))
    return {
        "split_summary": split_summary,
        "rollout_steps": train_rollout_steps,
        "num_batches": len(train_style_losses),
        "mean_loss": sum(train_style_losses) / n,
        "mean_loss_acc": sum(loss_acc) / n,
        "mean_loss_strain": sum(loss_strain) / n,
        "mean_loss_pos": sum(loss_pos) / n,
        "mean_loss_ar": sum(loss_ar) / n,
        "per_batch_loss": train_style_losses,
    }


def evaluate_mesh_variant(
    config: dict,
    mesh_variant: dict[str, Any],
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

    geo_ids = resolve_mesh_geometry_ids(
        mesh_variant,
        data_cfg,
        anchor=Path(data_cfg.get("_config_anchor", REPO_ROOT)),
    )
    refs = list_val_rollout_refs(config, variant=mesh_variant)
    sample_num = None if full_mesh else data_cfg.get("point_sample_num", 512)

    train_style = None
    split_info = None
    if run_train_style and mesh_variant.get("split", "val") == "val":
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
            "val_meshes": ts["split_summary"].val_meshes,
            "val_rollouts": ts["split_summary"].val_rollouts,
            "families": ts["split_summary"].families,
        }
        train_style = {k: v for k, v in ts.items() if k != "split_summary"}

    rollout_records = []
    ref_iter = tqdm(
        enumerate(refs),
        total=len(refs),
        desc=f"AR rollout {mesh_variant['name']}",
        unit="rollout",
        dynamic_ncols=True,
    )
    for idx, ref in ref_iter:
        ref_iter.set_postfix_str(f"{ref.mesh_key}/r{ref.rollout_id:03d}", refresh=False)
        data = load_rollout_pt(ref.pt_path)
        pack = prepare_rollout_tensors(
            data,
            point_sample_num=sample_num,
            seed=seed,
            index=idx,
            rollout_id=ref.rollout_id,
            edge_knn_k=int(data_cfg.get("edge_knn_k", 0)),
        )
        pred_short, gt_short, pred_v_short, gt_v_short = autoregressive_trajectory(
            net,
            pack,
            normalizers,
            start_t=0,
            num_steps=max_ar_steps,
            device=device,
        )
        pred_full, gt_full, pred_v_full, gt_v_full = autoregressive_trajectory(
            net,
            pack,
            normalizers,
            start_t=0,
            device=device,
        )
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
        short_metrics = {
            **_position_metrics(pred_short[short_slice], gt_short[short_slice]),
            **trajectory_metrics(
                pred_short[short_slice],
                gt_short[short_slice],
                pred_v_short[short_slice],
                gt_v_short[short_slice],
            ),
            "standard_metrics": standard,
            **labeled_metrics(standard),
            "metrics_by_k": metrics_by_k,
            "drift_early_frame": drift_early,
        }
        full_metrics = {
            **_position_metrics(pred_full, gt_full),
            **trajectory_metrics(pred_full, gt_full, pred_v_full, gt_v_full),
        }
        rollout_records.append(
            {
                "mesh_key": ref.mesh_key,
                "mesh_id": ref.mesh_id,
                "rollout_id": ref.rollout_id,
                "pt_path": str(ref.pt_path),
                "short_ar_steps": test_rollout_steps,
                "short_ar": short_metrics,
                "full_ar": full_metrics,
            }
        )

    val_agg = None
    if mesh_variant.get("split", "val") == "val":
        per_obj = [
            {
                "split": "val",
                "obj_name": mesh_variant["name"],
                "mesh_id": r["mesh_id"],
                "rollout_id": r["rollout_id"],
                "rollout_steps": test_rollout_steps,
                "pos_rmse": r["short_ar"]["standard_metrics"]["pos_rmse"],
                "vel_rmse": r["short_ar"]["standard_metrics"]["vel_rmse"],
                "strain_rmse": r["short_ar"]["standard_metrics"]["strain_rmse"],
                "drift_ratio": r["short_ar"]["standard_metrics"]["drift_ratio"],
            }
            for r in rollout_records
        ]
        val_agg = aggregate_split_metrics(per_obj, split="val", rollout_steps=test_rollout_steps)

    return {
        "mesh_group": {
            "name": mesh_variant["name"],
            "label": mesh_variant["label"],
            "split": mesh_variant.get("split", "val"),
            "family": mesh_variant.get("family"),
            "sequence_ids": mesh_variant.get("sequence_ids"),
            "geometry_ids": list(geo_ids),
            "rollout_id": mesh_variant.get("rollout_id"),
            "rollout_ids": mesh_variant.get("rollout_ids"),
            "num_rollouts": len(refs),
        },
        "variant": mesh_variant["name"],
        "label": mesh_variant["label"],
        "model": config["pretrain"]["model_name"],
        "version": version,
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": int(payload.get("epoch", -1)) + 1,
        "checkpoint_val_loss": float(payload.get("val_loss", float("nan"))),
        "device": str(device),
        "split": split_info,
        "train_style_eval": train_style,
        "ar_rollout": {
            "point_sample_num": sample_num,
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
            "standard_metrics": val_agg,
            "drift_early_frame": drift_early,
        },
    }


def _print_summary(summary: dict[str, Any]) -> None:
    mg = summary["mesh_group"]
    print(
        f"mesh_group={mg['name']} split={mg['split']} ids={mg['geometry_ids']} "
        f"checkpoint={summary['checkpoint']}",
        flush=True,
    )
    if summary.get("train_style_eval"):
        ts = summary["train_style_eval"]
        print(
            f"train_style val_loss={ts['mean_loss']:.6f} "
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
            f"  VAL_MEAN@{k} pos={sm.get('val_pos_rmse'):.6f} "
            f"vel={sm.get('val_vel_rmse'):.6f} strain={sm.get('val_strain_rmse'):.6f} "
            f"drift={sm.get('val_drift_ratio'):.4f}",
            flush=True,
        )
    for rec in ar["per_rollout"]:
        std = rec["short_ar"].get("standard_metrics") or {}
        print(
            f"  {rec['mesh_key']} rollout={rec['rollout_id']:03d} "
            f"pos={std.get('pos_rmse', rec['short_ar']['pos_rmse_mean']):.6f} "
            f"vel={std.get('vel_rmse', float('nan')):.6f} "
            f"strain={std.get('strain_rmse', float('nan')):.6f} "
            f"drift={std.get('drift_ratio', float('nan')):.4f}",
            flush=True,
        )


def _resolve_out_json(
    *,
    args: argparse.Namespace,
    config: dict,
    mesh_variant: dict[str, Any],
) -> Path:
    version = config["pretrain"]["version"]
    if args.out_dir:
        variant_dir = results_group_dir(Path(args.out_dir), mesh_variant)
        return variant_metrics_json(variant_dir, version)
    assets_root = Path(config["pretrain"]["assets_root"])
    return assets_root / "eval" / f"val_metrics_{mesh_variant['name']}_{version}.json"


def main() -> int:
    args = parse_args()
    config, mesh_variants = load_mesh_variants(args.config, variant_name=args.variant)
    hp = dict(config["pretrain"]["hyperparameter"])

    device_str, _, _, physical_ids = resolve_training_devices(hp, override=args.device)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"eval device={device} (physical gpu_ids={physical_ids})", flush=True)

    version = config["pretrain"]["version"]
    ckpt_path = resolve_pretrain_checkpoint(config, checkpoint_path=args.checkpoint)
    if args.checkpoint:
        print(f"version={version} checkpoint={ckpt_path} (CHECKPOINT override)", flush=True)
    else:
        print(f"version={version} checkpoint={ckpt_path}", flush=True)

    net, normalizers, hp, ckpt_path = load_model_bundle(
        config, checkpoint_path=ckpt_path, device=device
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    full_mesh = parse_metric_config(config["pretrain"])["full_mesh"]
    point_sample = config["pretrain"]["data"].get("point_sample_num", 512)
    print(
        f"full_mesh={full_mesh} "
        f"({'all vertices' if full_mesh else f'point_sample_num={point_sample}'})",
        flush=True,
    )

    first_val_name = next((v["name"] for v in mesh_variants if v.get("split") == "val"), None)

    wrote = 0
    for mesh_variant in tqdm(
        mesh_variants,
        desc="mesh groups",
        unit="group",
        dynamic_ncols=True,
    ):
        test_k = default_test_rollout_steps_for_variant(mesh_variant, config, args.rollout_steps)
        run_train_style = (
            mesh_variant.get("split") == "val" and mesh_variant["name"] == first_val_name
        )
        summary = evaluate_mesh_variant(
            config,
            mesh_variant,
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
        if args.out_json and len(mesh_variants) == 1:
            out_json = Path(args.out_json)
        else:
            out_json = _resolve_out_json(args=args, config=config, mesh_variant=mesh_variant)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _print_summary(summary)
        print(f"wrote {out_json}", flush=True)
        wrote += 1

    return 0 if wrote > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
