#!/usr/bin/env python3
"""Merge per-scene stage0 finetune metrics into compare summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finetune.stage0.eval_config import (  # noqa: E402
    default_test_rollout_steps_for_variant,
    gif_val_rollout_dir,
    load_stage0_eval_config,
)
from scripts.metric.report import (  # noqa: E402
    aggregate_split_metrics,
    log_metrics_report,
    merge_eval_summaries_to_table,
    summary_path_for_table,
    write_metrics_table,
)
from scripts.pretrain.eval_paths import (  # noqa: E402
    results_dir,
    results_group_dir,
    results_overall_dir,
    variant_metrics_json,
)


def _merge_summaries(
    val_summaries: list[dict[str, Any]],
    *,
    rollout_steps: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_obj, _ = merge_eval_summaries_to_table(val_summaries, rollout_steps=rollout_steps)
    if not per_obj:
        return [], []
    split = str(per_obj[0].get("split", "test"))
    agg = aggregate_split_metrics(per_obj, split=split, rollout_steps=rollout_steps)
    return per_obj, [agg]


def _compact_test_metrics(metrics_path: Path) -> dict | None:
    if not metrics_path.is_file():
        return None
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    mg = data.get("mesh_group", {})
    ar = data["ar_rollout"]
    row = {
        "metrics_json": str(metrics_path),
        "split": mg.get("split"),
        "scene_id": mg.get("scene_id"),
        "short_ar_steps": ar["short_ar_steps"],
        "short_ar_pos_rmse_mean": ar["short_ar_pos_rmse_mean"],
        "short_ar_pos_l2_mean": ar["short_ar_pos_l2_mean"],
        "short_ar_vel_rmse_mean": ar.get("short_ar_vel_rmse_mean"),
        "full_ar_pos_rmse_mean": ar["full_ar_pos_rmse_mean"],
        "full_ar_vel_rmse_mean": ar.get("full_ar_vel_rmse_mean"),
        "standard_metrics": ar.get("standard_metrics"),
        "per_mesh": [
            {
                "mesh_id": r["mesh_id"],
                "rollout_id": r.get("rollout_id"),
                "cloth_slot": r.get("cloth_slot"),
                "short_rmse": r["short_ar"]["pos_rmse_mean"],
                "standard_metrics": r["short_ar"].get("standard_metrics"),
            }
            for r in ar["per_rollout"]
        ],
    }
    if data.get("train_style_eval"):
        row["train_style_mean_loss"] = data["train_style_eval"]["mean_loss"]
    return row


def _metrics_path(out_dir: Path, scene_variant: dict[str, Any], version: str) -> Path:
    return variant_metrics_json(results_group_dir(out_dir, scene_variant), version)


def _build_summary_dict(
    *,
    config: dict,
    version: str,
    test_k: int,
    out_dir: Path,
    results_root: Path,
    mesh_groups: list[dict[str, Any]],
    val_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    per_obj, val_agg = _merge_summaries(val_summaries, rollout_steps=test_k)
    return {
        "model": config["pretrain"]["model_name"],
        "version": version,
        "test_rollout_steps": test_k,
        "rollout_dir": gif_val_rollout_dir(test_k, version),
        "out_dir": str(out_dir),
        "results_dir": str(results_root),
        "mesh_groups": mesh_groups,
        "test_aggregate": val_agg[0] if val_agg else None,
        "standard_metrics_table": {
            f"test_pos_rmse@{test_k}": val_agg[0].get("val_pos_rmse") if val_agg else None,
            f"test_vel_rmse@{test_k}": val_agg[0].get("val_vel_rmse") if val_agg else None,
            f"test_strain_rmse@{test_k}": val_agg[0].get("val_strain_rmse") if val_agg else None,
            f"drift_ratio@{test_k}": val_agg[0].get("val_drift_ratio") if val_agg else None,
        },
        "_per_obj_rows": per_obj,
        "_val_agg": val_agg,
    }


def _write_bundle_artifacts(
    dest_dir: Path,
    *,
    summary: dict[str, Any],
    val_summaries: list[dict],
    version: str,
    model: str,
    test_k: int,
    compare_json: Path | None = None,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    per_obj = summary.pop("_per_obj_rows", [])
    val_agg = summary.pop("_val_agg", [])
    if not per_obj and val_summaries:
        per_obj, val_agg = _merge_summaries(val_summaries, rollout_steps=test_k)

    out_json = compare_json or (dest_dir / "compare_summary.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out_json}", flush=True)

    tsv_path = dest_dir / f"metrics_summary_{version}@K{test_k}.tsv"
    ckpt = val_summaries[0].get("checkpoint") if val_summaries else None
    epoch = val_summaries[0].get("checkpoint_epoch") if val_summaries else None
    write_metrics_table(
        tsv_path,
        version=version,
        model=model,
        per_obj_rows=per_obj,
        val_aggregates=val_agg,
        epoch=epoch,
        checkpoint=ckpt,
        also_json=tsv_path.with_suffix(".json"),
    )
    print(f"wrote {tsv_path}", flush=True)
    print(f"wrote {summary_path_for_table(tsv_path)}", flush=True)

    log_metrics_report(
        per_obj_rows=per_obj,
        val_aggregates=val_agg,
        version=version,
        model=model,
        rollout_steps=test_k,
        epoch=epoch,
        checkpoint=ckpt,
        out_dir=dest_dir,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Build compare_summary.json for stage0 finetune eval.")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--rollout-steps", type=int, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    config, scene_variants = load_stage0_eval_config(args.config)
    version = config["pretrain"]["version"]
    model = config["pretrain"]["model_name"]
    out_dir = Path(args.out_dir)
    results_root = results_dir(out_dir)
    test_k = default_test_rollout_steps_for_variant(scene_variants[0], config, args.rollout_steps)

    rows: list[dict[str, Any]] = []
    val_summaries: list[dict[str, Any]] = []
    for mv in scene_variants:
        metrics_path = _metrics_path(out_dir, mv, version)
        rows.append(
            {
                "name": mv["name"],
                "label": mv["label"],
                "split": mv.get("split"),
                "scene_id": mv.get("scene_id"),
                "test": _compact_test_metrics(metrics_path),
            }
        )
        if metrics_path.is_file():
            val_summaries.append(json.loads(metrics_path.read_text(encoding="utf-8")))

    full_summary = _build_summary_dict(
        config=config,
        version=version,
        test_k=test_k,
        out_dir=out_dir,
        results_root=results_root,
        mesh_groups=rows,
        val_summaries=val_summaries,
    )

    for mv in scene_variants:
        metrics_path = _metrics_path(out_dir, mv, version)
        if not metrics_path.is_file():
            continue
        group_rows = [r for r in rows if r["name"] == mv["name"]]
        group_summaries = [json.loads(metrics_path.read_text(encoding="utf-8"))]
        group_summary = _build_summary_dict(
            config=config,
            version=version,
            test_k=test_k,
            out_dir=out_dir,
            results_root=results_group_dir(out_dir, mv),
            mesh_groups=group_rows,
            val_summaries=group_summaries,
        )
        _write_bundle_artifacts(
            results_group_dir(out_dir, mv),
            summary=group_summary,
            val_summaries=group_summaries,
            version=version,
            model=model,
            test_k=test_k,
        )

    if len(val_summaries) >= 2:
        overall_dir = results_overall_dir(out_dir)
        _write_bundle_artifacts(
            overall_dir,
            summary=full_summary,
            val_summaries=val_summaries,
            version=version,
            model=model,
            test_k=test_k,
            compare_json=args.out_json or (overall_dir / "compare_summary.json"),
        )
    elif len(val_summaries) == 1 and args.out_json:
        _write_bundle_artifacts(
            results_group_dir(out_dir, scene_variants[0]),
            summary=full_summary,
            val_summaries=val_summaries,
            version=version,
            model=model,
            test_k=test_k,
            compare_json=args.out_json,
        )

    for row in rows:
        test = row.get("test") or {}
        print(
            f"{row['label']}: split={row['split']} short_rmse={test.get('short_ar_pos_rmse_mean')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
