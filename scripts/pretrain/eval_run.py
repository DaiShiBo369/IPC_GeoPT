"""Bootstrap and load frozen eval-run config for run_eval_vis.sh."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pretrain.compare_config import (  # noqa: E402
    default_test_rollout_steps,
    eval_export_gif,
    gif_val_rollout_dir,
    load_mesh_variants,
    loss_compare_log_paths,
)
from scripts.metric.config import parse_metric_config, primary_rollout_k  # noqa: E402
from scripts.pretrain.checkpoint import checkpoint_resolution_candidates  # noqa: E402

EVAL_RUN_SNAPSHOT = ".eval_run.json"


def _parse_metric_settings(pretrain_cfg: dict) -> dict[str, Any]:
    mc = dict(pretrain_cfg.get("metric") or {})
    steps = mc.get("rollout_steps", mc.get("rollout_step", 80))
    if isinstance(steps, int):
        steps = [steps]
    rollout_steps = [int(s) for s in steps]
    return {
        "full_mesh": bool(mc.get("full_mesh", True)),
        "rollout_steps": rollout_steps or [80],
    }


def is_eval_run_snapshot(path: Path | str) -> bool:
    name = Path(path).name
    return name == EVAL_RUN_SNAPSHOT or name.startswith(".eval_run") and name.endswith(".json")


def load_eval_run_snapshot(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    required = ("config", "checkpoint", "out_dir", "version")
    missing = [k for k in required if k not in data]
    if missing:
        raise KeyError(f"invalid eval run snapshot {path}: missing {missing}")
    return data


def _resolve_checkpoint_path(
    assets_root: Path | str,
    model_name: str,
    version: str,
    checkpoint_path: Path | None = None,
    *,
    rollout_k: int | None = None,
    prefer_rollout: bool = False,
) -> Path:
    """Resolve checkpoint without importing torch (bootstrap-only helper)."""
    assets_root = Path(assets_root)
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if path.is_file():
            return path
        name = path.name
        if name.endswith(f"_{version}.pt"):
            alt = assets_root / "checkpoints" / version / name
            if alt.is_file():
                return alt
        raise FileNotFoundError(f"checkpoint not found: {path}")

    tried: list[Path] = []
    for candidate in checkpoint_resolution_candidates(
        assets_root,
        model_name,
        version,
        rollout_k=rollout_k,
        prefer_rollout=prefer_rollout,
    ):
        tried.append(candidate)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"checkpoint not found for {version}: tried " + ", ".join(str(p) for p in tried)
    )


def build_eval_run_manifest(
    config_path: Path,
    repo_root: Path,
    *,
    variant_name: str | None = None,
    rollout_steps: int | None = None,
    checkpoint_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Read source TOML once; resolve version, checkpoint, and output paths."""
    cfg, variants = load_mesh_variants(
        config_path,
        repo_root=repo_root,
        variant_name=variant_name,
    )
    test_k = int(rollout_steps or default_test_rollout_steps(cfg, None))
    version = cfg["pretrain"]["version"]
    assets = Path(cfg["pretrain"]["assets_root"])
    step_dir = gif_val_rollout_dir(test_k, version)
    resolved_out = Path(out_dir) if out_dir else assets / "gif_val" / step_dir
    metric_cfg = parse_metric_config(cfg["pretrain"])
    ckpt = _resolve_checkpoint_path(
        assets,
        cfg["pretrain"]["model_name"],
        version,
        checkpoint_path=checkpoint_path,
        rollout_k=primary_rollout_k(metric_cfg),
        prefer_rollout=bool(metric_cfg.get("checkpoint_prefer_rollout", False)),
    )
    geopt_log, unisoma_log = loss_compare_log_paths(version)

    cfg = json.loads(json.dumps(cfg))
    cfg.setdefault("eval", {})["run"] = {
        "source_config": str(config_path.resolve()),
        "checkpoint": str(ckpt.resolve()),
        "out_dir": str(resolved_out.resolve()),
        "rollout_steps": test_k,
        "version": version,
    }

    return {
        "source_config": str(config_path.resolve()),
        "checkpoint": str(ckpt.resolve()),
        "out_dir": str(resolved_out.resolve()),
        "rollout_steps": test_k,
        "version": version,
        "step_dir": step_dir,
        "assets_root": str(assets),
        "geopt_log": str(geopt_log),
        "unisoma_log": str(unisoma_log),
        "full_mesh": bool(metric_cfg["full_mesh"]),
        "export_gif": bool(eval_export_gif(cfg)),
        "metric_rollout_steps": [int(k) for k in metric_cfg["rollout_steps"]],
        "variant_names": [v["name"] for v in variants],
        "config": cfg,
    }


def write_eval_run_snapshot(manifest: dict[str, Any], out_dir: Path) -> Path:
    path = Path(out_dir) / EVAL_RUN_SNAPSHOT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def bootstrap_print_line(manifest: dict[str, Any], snapshot_path: Path) -> str:
    """Tab-separated fields consumed by run_eval_vis.sh."""
    return "\t".join(
        [
            manifest["assets_root"],
            str(manifest["rollout_steps"]),
            manifest["step_dir"],
            manifest["version"],
            manifest["geopt_log"],
            manifest["unisoma_log"],
            str(int(manifest["full_mesh"])),
            str(int(manifest["export_gif"])),
            manifest["checkpoint"],
            ",".join(manifest["variant_names"]),
            str(snapshot_path),
            " ".join(str(k) for k in manifest["metric_rollout_steps"]),
        ]
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bootstrap frozen eval run snapshot")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p.add_argument("--variant", type=str, default=None)
    p.add_argument("--rollout-steps", type=int, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_eval_run_manifest(
        args.config,
        args.repo_root,
        variant_name=args.variant,
        rollout_steps=args.rollout_steps,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
    )
    out_dir = Path(manifest["out_dir"])
    snapshot = write_eval_run_snapshot(manifest, out_dir)
    print(bootstrap_print_line(manifest, snapshot), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
