"""Aggregate rollout metrics and export Excel-friendly tables."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


def _mean(values: list[float]) -> float | None:
    nums = [v for v in values if v is not None and v == v]
    if not nums:
        return None
    return sum(nums) / len(nums)


def aggregate_split_metrics(
    per_obj_rows: list[dict[str, Any]],
    *,
    split: str,
    rollout_steps: int,
) -> dict[str, Any]:
    rows = [
        r
        for r in per_obj_rows
        if r.get("split") == split and int(r.get("rollout_steps", -1)) == int(rollout_steps)
    ]
    return {
        "split": split,
        "rollout_steps": int(rollout_steps),
        "count": len(rows),
        "val_pos_rmse": _mean([r["pos_rmse"] for r in rows]),
        "val_vel_rmse": _mean([r["vel_rmse"] for r in rows]),
        "val_strain_rmse": _mean([r["strain_rmse"] for r in rows]),
        "val_drift_ratio": _mean([r["drift_ratio"] for r in rows]),
    }


def build_excel_table(
    *,
    version: str,
    model: str,
    per_obj_rows: list[dict[str, Any]],
    val_aggregates: list[dict[str, Any]],
    epoch: int | None = None,
    checkpoint: str | None = None,
) -> tuple[list[str], list[list[Any]]]:
    """Return header + rows for TSV/CSV (paste into Excel)."""
    header = [
        "version",
        "model",
        "epoch",
        "rollout_steps",
        "split",
        "obj_name",
        "mesh_id",
        "rollout_id",
        "pos_rmse",
        "vel_rmse",
        "strain_rmse",
        "drift_ratio",
        "checkpoint",
    ]
    rows: list[list[Any]] = []
    for r in per_obj_rows:
        rows.append(
            [
                version,
                model,
                epoch if epoch is not None else "",
                r.get("rollout_steps"),
                r.get("split"),
                r.get("obj_name"),
                r.get("mesh_id"),
                r.get("rollout_id"),
                r.get("pos_rmse"),
                r.get("vel_rmse"),
                r.get("strain_rmse"),
                r.get("drift_ratio"),
                checkpoint or "",
            ]
        )

    for agg in val_aggregates:
        k = agg["rollout_steps"]
        rows.append(
            [
                version,
                model,
                epoch if epoch is not None else "",
                k,
                f"VAL_MEAN@{k}",
                "",
                "",
                "",
                agg.get("val_pos_rmse"),
                agg.get("val_vel_rmse"),
                agg.get("val_strain_rmse"),
                agg.get("val_drift_ratio"),
                checkpoint or "",
            ]
        )
    return header, rows


def build_summary_table(
    *,
    version: str,
    model: str,
    val_aggregates: list[dict[str, Any]],
    epoch: int | None = None,
    checkpoint: str | None = None,
) -> tuple[list[str], list[list[Any]]]:
    """Return header + rows for overall-only summary TSV (one row per K)."""
    header = [
        "version",
        "model",
        "epoch",
        "rollout_steps",
        "split",
        "count",
        "val_pos_rmse",
        "val_vel_rmse",
        "val_strain_rmse",
        "val_drift_ratio",
        "checkpoint",
    ]
    rows: list[list[Any]] = []
    for agg in val_aggregates:
        k = agg["rollout_steps"]
        rows.append(
            [
                version,
                model,
                epoch if epoch is not None else "",
                k,
                f"VAL_MEAN@{k}",
                agg.get("count"),
                agg.get("val_pos_rmse"),
                agg.get("val_vel_rmse"),
                agg.get("val_strain_rmse"),
                agg.get("val_drift_ratio"),
                checkpoint or "",
            ]
        )
    return header, rows


def summary_path_for_table(path: Path) -> Path:
    """metrics_table_* -> metrics_summary_* in the same directory."""
    name = path.name
    if name.startswith("metrics_table_"):
        return path.with_name("metrics_summary_" + name[len("metrics_table_") :])
    return path.with_name(f"metrics_summary_{name}")


def rollout_steps_from_summary_path(path: Path) -> int | None:
    m = re.search(r"@K(\d+)", path.name)
    return int(m.group(1)) if m else None


def write_metrics_summary(
    path: Path,
    *,
    version: str,
    model: str,
    val_aggregates: list[dict[str, Any]],
    epoch: int | None = None,
    checkpoint: str | None = None,
    rollout_steps: int | None = None,
    also_json: bool = True,
) -> None:
    """Write overall-only summary TSV (and optional JSON)."""
    k = rollout_steps if rollout_steps is not None else rollout_steps_from_summary_path(path)
    aggs = val_aggregates
    if k is not None:
        aggs = [a for a in val_aggregates if int(a.get("rollout_steps", -1)) == int(k)]
    if not aggs:
        return

    header, rows = build_summary_table(
        version=version,
        model=model,
        val_aggregates=aggs,
        epoch=epoch,
        checkpoint=checkpoint,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)

    if also_json:
        json_path = path.with_suffix(".json")
        payload = {
            "version": version,
            "model": model,
            "epoch": epoch,
            "checkpoint": checkpoint,
            "val_aggregate": aggs[0] if len(aggs) == 1 else aggs,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_metrics_table(
    path: Path,
    *,
    version: str,
    model: str,
    per_obj_rows: list[dict[str, Any]],
    val_aggregates: list[dict[str, Any]],
    epoch: int | None = None,
    checkpoint: str | None = None,
    also_json: Path | None = None,
) -> None:
    header, rows = build_excel_table(
        version=version,
        model=model,
        per_obj_rows=per_obj_rows,
        val_aggregates=val_aggregates,
        epoch=epoch,
        checkpoint=checkpoint,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)

    if also_json is not None:
        payload = {
            "version": version,
            "model": model,
            "epoch": epoch,
            "checkpoint": checkpoint,
            "per_obj": per_obj_rows,
            "val_aggregate": val_aggregates,
        }
        also_json.parent.mkdir(parents=True, exist_ok=True)
        also_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    write_metrics_summary(
        summary_path_for_table(path),
        version=version,
        model=model,
        val_aggregates=val_aggregates,
        epoch=epoch,
        checkpoint=checkpoint,
    )


def format_metric_log_line(val_aggregates: list[dict[str, Any]]) -> str:
    parts = []
    for agg in val_aggregates:
        k = agg["rollout_steps"]
        parts.append(
            f"@K={k} pos={agg.get('val_pos_rmse'):.6f} "
            f"vel={agg.get('val_vel_rmse'):.6f} "
            f"strain={agg.get('val_strain_rmse'):.6f} "
            f"drift={agg.get('val_drift_ratio'):.4f}"
        )
    return "  rollout_metrics " + " | ".join(parts)


def merge_eval_summaries_to_table(
    summaries: list[dict[str, Any]],
    *,
    rollout_steps: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build per-obj + val aggregate rows from eval_val JSON summaries."""
    per_obj: list[dict[str, Any]] = []
    for summary in summaries:
        mg = summary.get("mesh_group") or {}
        split = mg.get("split", "val")
        obj_name = mg.get("name") or summary.get("variant")
        ar = summary.get("ar_rollout") or {}
        for rec in ar.get("per_rollout") or []:
            sm = (rec.get("short_ar") or {}).get("metrics_by_k", {}).get(str(rollout_steps))
            if sm is None:
                sm = (rec.get("short_ar") or {}).get("standard_metrics")
            if not sm:
                continue
            per_obj.append(
                {
                    "split": split,
                    "obj_name": obj_name,
                    "mesh_id": rec.get("mesh_id"),
                    "rollout_id": rec.get("rollout_id"),
                    "rollout_steps": int(rollout_steps),
                    "pos_rmse": sm["pos_rmse"],
                    "vel_rmse": sm["vel_rmse"],
                    "strain_rmse": sm["strain_rmse"],
                    "drift_ratio": sm["drift_ratio"],
                }
            )
    per_obj.sort(key=lambda r: (str(r.get("mesh_id", "")), int(r.get("rollout_id", 0))))
    val_agg = aggregate_split_metrics(per_obj, split="val", rollout_steps=rollout_steps)
    return per_obj, [val_agg]


def _fmt_num(value: Any, *, decimals: int = 6) -> str:
    if value is None or value != value:
        return ""
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def format_metrics_table_text(
    per_obj_rows: list[dict[str, Any]],
    val_aggregates: list[dict[str, Any]],
    *,
    version: str,
    model: str,
    rollout_steps: int,
    epoch: int | None = None,
) -> str:
    """Human-readable fixed-width table for terminal / log files."""
    header = [
        "mesh_id",
        "rollout_id",
        "pos_rmse",
        "vel_rmse",
        "strain_rmse",
        "drift_ratio",
    ]
    body: list[list[str]] = []
    for r in per_obj_rows:
        if int(r.get("rollout_steps", rollout_steps)) != int(rollout_steps):
            continue
        body.append(
            [
                str(r.get("mesh_id", "")),
                str(r.get("rollout_id", "")),
                _fmt_num(r.get("pos_rmse")),
                _fmt_num(r.get("vel_rmse")),
                _fmt_num(r.get("strain_rmse")),
                _fmt_num(r.get("drift_ratio"), decimals=4),
            ]
        )
    for agg in val_aggregates:
        if int(agg.get("rollout_steps", rollout_steps)) != int(rollout_steps):
            continue
        body.append(
            [
                f"VAL_MEAN@{rollout_steps}",
                f"n={agg.get('count', 0)}",
                _fmt_num(agg.get("val_pos_rmse")),
                _fmt_num(agg.get("val_vel_rmse")),
                _fmt_num(agg.get("val_strain_rmse")),
                _fmt_num(agg.get("val_drift_ratio"), decimals=4),
            ]
        )

    widths = [
        max(len(header[i]), max((len(row[i]) for row in body), default=0))
        for i in range(len(header))
    ]
    lines = [
        f"version={version} model={model} K={rollout_steps}"
        + (f" epoch={epoch}" if epoch is not None else ""),
        " | ".join(h.ljust(widths[i]) for i, h in enumerate(header)),
        "-+-".join("-" * w for w in widths),
    ]
    for row in body:
        lines.append(" | ".join(row[i].ljust(widths[i]) for i in range(len(header))))
    return "\n".join(lines)


def format_metrics_list_payload(
    per_obj_rows: list[dict[str, Any]],
    val_aggregates: list[dict[str, Any]],
    *,
    version: str,
    model: str,
    rollout_steps: int,
    epoch: int | None = None,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    """Structured payload for scripts / JSON logs."""
    rows = [
        r
        for r in per_obj_rows
        if int(r.get("rollout_steps", rollout_steps)) == int(rollout_steps)
    ]
    aggs = [
        a
        for a in val_aggregates
        if int(a.get("rollout_steps", rollout_steps)) == int(rollout_steps)
    ]
    return {
        "version": version,
        "model": model,
        "rollout_steps": int(rollout_steps),
        "epoch": epoch,
        "checkpoint": checkpoint,
        "per_obj": rows,
        "val_aggregate": aggs[0] if aggs else None,
    }


def log_metrics_report(
    *,
    per_obj_rows: list[dict[str, Any]],
    val_aggregates: list[dict[str, Any]],
    version: str,
    model: str,
    rollout_steps: int,
    epoch: int | None = None,
    checkpoint: str | None = None,
    out_dir: Path | None = None,
) -> None:
    """Print table + list JSON to stdout; optionally mirror to out_dir log files."""
    table_text = format_metrics_table_text(
        per_obj_rows,
        val_aggregates,
        version=version,
        model=model,
        rollout_steps=rollout_steps,
        epoch=epoch,
    )
    list_payload = format_metrics_list_payload(
        per_obj_rows,
        val_aggregates,
        version=version,
        model=model,
        rollout_steps=rollout_steps,
        epoch=epoch,
        checkpoint=checkpoint,
    )
    list_json = json.dumps(list_payload, indent=2)

    print(f"\n=== METRICS TABLE @K={rollout_steps} ===", flush=True)
    print(table_text, flush=True)
    print(f"\n=== METRICS LIST JSON @K={rollout_steps} ===", flush=True)
    print(list_json, flush=True)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        table_path = out_dir / f"metrics_report_{version}@K{rollout_steps}_table.txt"
        list_path = out_dir / f"metrics_report_{version}@K{rollout_steps}_list.json"
        table_path.write_text(table_text + "\n", encoding="utf-8")
        list_path.write_text(list_json + "\n", encoding="utf-8")
        print(f"wrote {table_path}", flush=True)
        print(f"wrote {list_path}", flush=True)
