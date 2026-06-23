#!/usr/bin/env python3
"""Build Excel-friendly metrics TSV from eval_val compare_summary or metric JSONs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.metric.report import (  # noqa: E402
    log_metrics_report,
    merge_eval_summaries_to_table,
    summary_path_for_table,
    write_metrics_table,
)
from scripts.pretrain.compare_config import (  # noqa: E402
    default_test_rollout_steps_for_variant,
    load_mesh_variants,
)
from scripts.pretrain.eval_paths import (  # noqa: E402
    results_group_dir,
    results_overall_dir,
    variant_metrics_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export metrics_table.tsv for Excel")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--rollout-steps", type=int, default=None)
    p.add_argument("--out-tsv", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    config, mesh_variants = load_mesh_variants(args.config)
    version = config["pretrain"]["version"]
    model = config["pretrain"]["model_name"]
    out_dir = Path(args.out_dir)

    k = int(
        args.rollout_steps
        or default_test_rollout_steps_for_variant(mesh_variants[0], config, None)
    )

    summaries = []
    for mv in mesh_variants:
        path = variant_metrics_json(results_group_dir(out_dir, mv), version)
        if path.is_file():
            summaries.append(json.loads(path.read_text(encoding="utf-8")))

    if not summaries:
        print("no val_metrics JSON found; skip export_table", flush=True)
        return 0

    per_obj, val_agg = merge_eval_summaries_to_table(summaries, rollout_steps=k)
    if args.out_tsv:
        dest_dir = args.out_tsv.parent
    elif len(summaries) >= 2:
        dest_dir = results_overall_dir(out_dir)
    else:
        dest_dir = results_group_dir(out_dir, mesh_variants[0])

    out_tsv = args.out_tsv or (dest_dir / f"metrics_table_{version}@K{k}.tsv")
    ckpt = summaries[0].get("checkpoint") if summaries else None
    epoch = summaries[0].get("checkpoint_epoch") if summaries else None
    write_metrics_table(
        out_tsv,
        version=version,
        model=model,
        per_obj_rows=per_obj,
        val_aggregates=val_agg,
        epoch=epoch,
        checkpoint=ckpt,
        also_json=out_tsv.with_suffix(".json"),
    )
    print(f"wrote {out_tsv}", flush=True)
    print(f"wrote {summary_path_for_table(out_tsv)}", flush=True)

    log_metrics_report(
        per_obj_rows=per_obj,
        val_aggregates=val_agg,
        version=version,
        model=model,
        rollout_steps=k,
        epoch=epoch,
        checkpoint=ckpt,
        out_dir=dest_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
