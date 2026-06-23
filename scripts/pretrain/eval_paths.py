"""Output directory layout for pseudo-pretrain eval / GIF export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

RESULTS_DIR_NAME = "results"
OVERALL_DIR_NAME = "overall"


def eval_bundle_root(out_dir: Path) -> Path:
    """Top-level rollout dir, e.g. gif_val/rollout_steps_80_v6."""
    return Path(out_dir)


def results_dir(bundle_root: Path) -> Path:
    """Metrics / JSON / TSV live here."""
    return eval_bundle_root(bundle_root) / RESULTS_DIR_NAME


def vis_variant_dir(bundle_root: Path, variant_name: str) -> Path:
    """GIF export root for one [[variants]] entry (not under results/)."""
    return eval_bundle_root(bundle_root) / variant_name


def results_group_key(mesh_variant: dict[str, Any]) -> str:
    """Subfolder name under results/ (family name when set, else variant name)."""
    family = mesh_variant.get("family")
    if family:
        return str(family)
    return str(mesh_variant["name"])


def results_group_dir(bundle_root: Path, mesh_variant: dict[str, Any]) -> Path:
    """Per-family (or per-variant) metrics directory under results/."""
    return results_dir(bundle_root) / results_group_key(mesh_variant)


def results_overall_dir(bundle_root: Path) -> Path:
    """Aggregate metrics across all val families."""
    return results_dir(bundle_root) / OVERALL_DIR_NAME


def results_variant_dir(bundle_root: Path, variant_name: str) -> Path:
    """Per-variant metrics JSON under results/ (legacy name-based layout)."""
    return results_dir(bundle_root) / variant_name


def mesh_subdir_name(mesh_id: str) -> str:
    """Human-readable mesh folder (e.g. prism_n17 → test_n17)."""
    if mesh_id.startswith("prism_n"):
        return f"test_n{mesh_id.split('_n', 1)[1]}"
    if mesh_id.startswith("antiprism_n"):
        return f"test_antiprism_n{mesh_id.split('_n', 1)[1]}"
    return mesh_id


def variant_output_dir(base_out: Path, variant_name: str) -> Path:
    """Alias for vis variant dir (GIFs)."""
    return vis_variant_dir(base_out, variant_name)


def rollout_output_dir(
    variant_dir: Path,
    mesh_id: str,
    rollout_id: int,
    *,
    multi_mesh: bool,
) -> Path:
    """
    Per-rollout GIF directory.

    Single mesh:  {variant}/var000/     (e.g. test_n17/var000)
    Multi mesh:   {variant}/test_n17/var000/
    """
    var_dir = f"var{int(rollout_id):03d}"
    if multi_mesh:
        return variant_dir / mesh_subdir_name(mesh_id) / var_dir
    return variant_dir / var_dir


def variant_metrics_json(variant_dir: Path, version: str) -> Path:
    return variant_dir / f"val_metrics_{version}.json"
