#!/usr/bin/env python3
"""Plot train/val loss curves from pseudo-pretrain logs."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pretrain.compare_config import infer_repo_root, load_toml  # noqa: E402

EPOCH_RE = re.compile(r"^epoch\s+(\d+)/(\d+)\s+train_loss=([0-9.eE+-]+)")
VAL_RE = re.compile(r"^\s+val_loss=([0-9.eE+-]+)")

DEFAULT_LOGS_CONFIG = REPO_ROOT / "scripts/pretrain/configs/plot_loss_logs.toml"

COLORS = [
    ("#4C72B0", "#DD8452"),
    ("#55A868", "#C44E52"),
    ("#8172B2", "#CCB974"),
    ("#64B5CD", "#E377C2"),
    ("#8C8C8C", "#BCBD22"),
    ("#DA8BC3", "#FF7F0E"),
    ("#2CA02C", "#9467BD"),
]


def parse_pretrain_log(path: Path) -> dict[str, Any]:
    train_epochs: list[int] = []
    train_losses: list[float] = []
    val_epochs: list[int] = []
    val_losses: list[float] = []
    last_epoch: int | None = None

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m_epoch = EPOCH_RE.match(line)
        if m_epoch:
            ep = int(m_epoch.group(1))
            train_epochs.append(ep)
            train_losses.append(float(m_epoch.group(3)))
            last_epoch = ep
            continue
        m_val = VAL_RE.match(line)
        if m_val and last_epoch is not None:
            val_epochs.append(last_epoch)
            val_losses.append(float(m_val.group(1)))

    best_val = min(val_losses) if val_losses else None
    best_epoch = val_epochs[val_losses.index(best_val)] if best_val is not None else None
    return {
        "path": str(path),
        "train_epochs": train_epochs,
        "train_losses": train_losses,
        "val_epochs": val_epochs,
        "val_losses": val_losses,
        "best_val": best_val,
        "best_epoch": best_epoch,
        "final_train": train_losses[-1] if train_losses else None,
        "final_val": val_losses[-1] if val_losses else None,
    }


def normalize_loss_scale(scale: str | None) -> str:
    """``linear`` or ``log10`` (y = log10(loss), i.e. visualize on 10^n axis)."""
    if scale is None or scale in ("", "linear", "lin"):
        return "linear"
    if scale in ("log10", "log", "10^n", "pow10", "power10"):
        return "log10"
    raise ValueError(f"unknown loss scale={scale!r}; use linear or log10")


def _plot_y_values(values: list[float], *, scale: str) -> list[float]:
    if scale == "log10":
        return [math.log10(max(float(v), 1e-12)) for v in values]
    return [float(v) for v in values]


def _loss_ylabel(kind: str, *, scale: str) -> str:
    return kind


def _power10_tick_label(y_log10: float, _pos: float) -> str:
    """Map log10-space tick position to labels like 10^3, 10^-1."""
    exp = int(round(y_log10))
    if abs(float(y_log10) - exp) > 1e-5:
        return ""
    return f"10^{exp}"


def _apply_log10_yaxis(ax: Any) -> None:
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(FuncFormatter(_power10_tick_label))


def plot_losses(
    series: list[tuple[str, dict[str, Any], str, str]],
    out_path: Path,
    *,
    title: str,
    scale: str = "linear",
) -> None:
    scale = normalize_loss_scale(scale)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_train, ax_val = axes
    for label, parsed, train_color, val_color in series:
        train_y = _plot_y_values(parsed["train_losses"], scale=scale)
        val_y = _plot_y_values(parsed["val_losses"], scale=scale)
        ax_train.plot(
            parsed["train_epochs"],
            train_y,
            label=label,
            color=train_color,
            linewidth=1.5,
        )
        ax_val.plot(
            parsed["val_epochs"],
            val_y,
            label=label,
            color=val_color,
            linewidth=1.5,
            marker="o",
            markersize=3,
        )
        if parsed["best_val"] is not None:
            best_y = _plot_y_values([parsed["best_val"]], scale=scale)[0]
            ax_val.scatter(
                [parsed["best_epoch"]],
                [best_y],
                color=val_color,
                s=36,
                zorder=5,
                edgecolors="k",
                linewidths=0.4,
            )

    ax_train.set_xlabel("epoch")
    ax_train.set_ylabel(_loss_ylabel("train_loss", scale=scale))
    ax_train.set_title("Training loss")
    ax_train.grid(True, alpha=0.3)
    ax_train.legend()

    ax_val.set_xlabel("epoch")
    ax_val.set_ylabel(_loss_ylabel("val_loss", scale=scale))
    ax_val.set_title("Validation loss")
    ax_val.grid(True, alpha=0.3)
    ax_val.legend()

    if scale == "log10":
        _apply_log10_yaxis(ax_train)
        _apply_log10_yaxis(ax_val)
        title = f"{title} (10^n scale)"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _resolve_repo_path(raw: str, repo_root: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else repo_root / path


def compare_subdir(labels: list[str]) -> str:
    """Subfolder name under assets/eval/, e.g. v1-3_v1-4_v1-5_v5."""
    return "_".join(labels)


def default_compare_outputs(out_dir: Path, labels: list[str]) -> tuple[Path, Path]:
    dest = out_dir / compare_subdir(labels)
    return dest / "loss_curve_compare.png", dest / "loss_curve_compare.json"


def load_logs_registry(
    config_path: Path,
    *,
    repo_root: Path | None = None,
    labels: list[str] | None = None,
    enabled_only: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = repo_root or infer_repo_root(config_path)
    cfg = load_toml(config_path)
    wanted = {s.strip() for s in labels} if labels else None
    entries: list[dict[str, Any]] = []
    for row in cfg.get("series") or []:
        label = str(row.get("label") or "").strip()
        if not label:
            continue
        if wanted is not None and label not in wanted:
            continue
        if enabled_only and wanted is None and not bool(row.get("enabled", True)):
            continue
        path = _resolve_repo_path(str(row["path"]), root)
        entries.append(
            {
                "label": label,
                "path": path,
                "enabled": bool(row.get("enabled", True)),
            }
        )
    meta = {
        "title": cfg.get("title") or "Pseudo-pretrain loss compare",
        "default_out_dir": _resolve_repo_path(
            cfg.get("default_out_dir") or "./results/pseudo_pretrain_dense_field/assets/eval",
            root,
        ),
    }
    return entries, meta


def series_from_entries(entries: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], str, str]]:
    out: list[tuple[str, dict[str, Any], str, str]] = []
    for idx, entry in enumerate(entries):
        path = Path(entry["path"])
        if not path.is_file():
            print(f"WARN: skip missing log [{entry['label']}]: {path}", flush=True)
            continue
        train_color, val_color = COLORS[idx % len(COLORS)]
        parsed = parse_pretrain_log(path)
        out.append((entry["label"], parsed, train_color, val_color))
    return out


def list_logs_registry(config_path: Path) -> int:
    entries, meta = load_logs_registry(config_path, enabled_only=False)
    out_dir = Path(meta["default_out_dir"])
    print(f"registry: {config_path}", flush=True)
    print(f"default_out_dir: {out_dir}", flush=True)
    print(f"compare example: {out_dir / compare_subdir([e['label'] for e in entries if e.get('enabled')])}", flush=True)
    for row in entries:
        path = Path(row["path"])
        status = "ok" if path.is_file() else "MISSING"
        flag = "enabled" if row.get("enabled", True) else "disabled"
        print(f"  [{row['label']}] {flag} {status}  {path}", flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot pseudo-pretrain train/val loss curves.")
    p.add_argument(
        "--logs-config",
        type=Path,
        default=DEFAULT_LOGS_CONFIG,
        help="TOML registry with [[series]] label + path (default: configs/plot_loss_logs.toml)",
    )
    p.add_argument(
        "--labels",
        type=str,
        default="",
        help="Comma-separated subset of registry labels (default: all enabled)",
    )
    p.add_argument(
        "--self-log",
        type=Path,
        default=None,
        help="Plot a single log (used by run_eval_vis.sh)",
    )
    p.add_argument(
        "--label",
        type=str,
        default="",
        help="Legend label for --self-log (default: log stem)",
    )
    p.add_argument("--out-png", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--title", type=str, default="")
    p.add_argument(
        "--scale",
        type=str,
        default="linear",
        help="Y-axis scale: linear (default) or log10 (plot log10(loss), 10^n view)",
    )
    p.add_argument("--list", action="store_true", help="Print registry and exit")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.list:
        return list_logs_registry(args.logs_config)

    label_filter = [s.strip() for s in args.labels.split(",") if s.strip()] or None
    _, registry_meta = load_logs_registry(args.logs_config, enabled_only=False)
    out_dir = Path(registry_meta["default_out_dir"])

    if args.self_log is not None:
        log_path = Path(args.self_log)
        if not log_path.is_file():
            print(f"no train log found: {log_path}", flush=True)
            return 1
        legend = args.label or log_path.stem.removeprefix("pretrain_")
        entries = [{"label": legend, "path": log_path}]
        title = args.title or f"Pseudo-pretrain loss ({legend})"
    else:
        entries, meta = load_logs_registry(args.logs_config, labels=label_filter)
        if not entries:
            print(f"no matching series in {args.logs_config}", flush=True)
            return 1
        title = args.title or str(meta["title"])
        out_dir = Path(meta["default_out_dir"])

    series = series_from_entries(entries)
    if not series:
        print("no train logs found; skip plot", flush=True)
        return 1

    plotted_labels = [label for label, _, _, _ in series]
    if args.out_png is None:
        out_png, out_json = default_compare_outputs(out_dir, plotted_labels)
    else:
        out_png = args.out_png
        out_json = args.out_json or out_png.with_suffix(".json")

    scale = normalize_loss_scale(args.scale)
    plot_losses(series, out_png, title=title, scale=scale)

    summary = {label: parsed for label, parsed, _, _ in series}
    compact = {
        name: {
            "best_val": parsed["best_val"],
            "best_epoch": parsed["best_epoch"],
            "final_train": parsed["final_train"],
            "final_val": parsed["final_val"],
            "path": parsed["path"],
        }
        for name, parsed in summary.items()
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"scale": scale, "series": compact}, indent=2),
        encoding="utf-8",
    )

    print(f"wrote {out_png}", flush=True)
    print(f"wrote {out_json}", flush=True)
    for name, stats in compact.items():
        print(
            f"{name}: best_val={stats['best_val']:.6f} @ epoch {stats['best_epoch']} "
            f"final_train={stats['final_train']:.6f} final_val={stats['final_val']:.6f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
