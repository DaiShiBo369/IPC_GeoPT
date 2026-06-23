"""Mesh eval groups for pseudo-pretrain compare (val vs train sequences)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

from scripts.pretrain.manifest import (  # noqa: E402
    group_geometry_ids_by_family,
    infer_mesh_family,
    normalize_families,
    resolve_effective_val_geometry_ids,
    resolve_val_rules_path,
)

try:
    import toml
except ModuleNotFoundError:
    toml = None
    import tomllib

DEFAULT_VAL_SEQS = (17, 35, 51)


def short_version_label(version: str) -> str:
    """Map pretrain_v2 → v2 for gif_val subdirectory names."""
    if version.startswith("pretrain_"):
        return version[len("pretrain_") :]
    return version


def gif_val_rollout_dir(rollout_steps: int, version: str) -> str:
    """e.g. rollout_steps_3_v2 for K=3 and version=pretrain_v2."""
    return f"rollout_steps_{int(rollout_steps)}_{short_version_label(version)}"


def pretrain_log_path(cfg: dict) -> Path:
    """Training log for the eval config version, e.g. assets/logs/pretrain_pretrain_v3.log."""
    assets = Path(cfg["pretrain"]["assets_root"])
    version = cfg["pretrain"]["version"]
    return assets / "logs" / f"pretrain_{version}.log"


# Fixed cross-repo paths for GeoPT vs Unisoma loss comparison.
GEOPT_ASSETS_ROOT = Path("/essfs10/qianrui/code/GeoPT/results/pseudo_pretrain_dense_field/assets")
UNISOMA_ASSETS_ROOT = Path(
    "/essfs10/qianrui/code/Unisoma/root_folder/pseudo_pretrain_dense_field/assets"
)


def loss_compare_log_paths(version: str) -> tuple[Path, Path]:
    return (
        GEOPT_ASSETS_ROOT / "logs" / f"pretrain_{version}.log",
        UNISOMA_ASSETS_ROOT / "logs" / f"pretrain_{version}.log",
    )


def _default_val_variants() -> list[dict[str, Any]]:
    return [
        {
            "name": f"test_n{seq}",
            "label": f"val prism n{seq}",
            "split": "val",
            "family": "prism",
            "sequence_ids": [seq],
        }
        for seq in DEFAULT_VAL_SEQS
    ]


def load_toml(path: Path) -> dict:
    if toml is not None:
        with path.open("r", encoding="utf-8") as f:
            return toml.load(f)
    with path.open("rb") as f:
        return tomllib.load(f)


def resolve_config_path(config_path: Path | None, *, env_key: str, default: Path) -> Path:
    return Path(config_path or os.environ.get(env_key, default))


def infer_repo_root(config_path: Path) -> Path:
    resolved = config_path.resolve()
    if (
        resolved.parent.name == "configs"
        and resolved.parent.parent.name == "pretrain"
        and resolved.parent.parent.parent.name == "scripts"
    ):
        return resolved.parents[3]
    return REPO_ROOT


def apply_version_env(pre: dict) -> None:
    """Override ``pretrain.version`` from VERSION or PRETRAIN_VERSION env (e.g. pretrain_v4 or v4)."""
    raw = os.environ.get("VERSION") or os.environ.get("PRETRAIN_VERSION")
    if not raw:
        return
    raw = str(raw).strip()
    pre["version"] = raw if raw.startswith("pretrain_") else f"pretrain_{raw}"


def merge_hyperparameter_from_checkpoint(hp: dict, checkpoint_path: Path) -> dict:
    """Fill loss weights / criterion from the saved training config in the checkpoint."""
    import torch

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_hp = payload.get("config", {}).get("pretrain", {}).get("hyperparameter", {})
    merged = dict(hp)
    merged.update(ckpt_hp)
    return merged


def normalize_pretrain_config(cfg: dict, repo_root: Path | None = None) -> dict:
    root = repo_root or REPO_ROOT
    out = copy.deepcopy(cfg)
    pre = out.setdefault("pretrain", {})
    raw_assets = pre.get("assets_root") or out.get("assets_root", "./results/pseudo_pretrain_dense_field/assets")
    assets = Path(raw_assets)
    if not assets.is_absolute():
        assets = root / assets
    pre["assets_root"] = str(assets)
    out["assets_root"] = str(assets)
    pre.setdefault("model_name", out.get("model_name", "Transolver"))
    pre.setdefault("version", out.get("version", "pretrain_v1"))
    pre.setdefault("data", {})["_config_anchor"] = str(root)
    apply_version_env(pre)
    out["version"] = pre["version"]
    return out


def get_eval_settings(cfg: dict) -> dict[str, Any]:
    return dict(cfg.get("eval", {}))


def eval_export_gif(cfg: dict) -> bool:
    """Whether run_eval_vis.sh should export val GIFs ([eval].export_gif; EXPORT_GIF env override)."""
    raw = os.environ.get("EXPORT_GIF")
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() not in ("0", "false", "no", "off")
    return bool(get_eval_settings(cfg).get("export_gif", True))


def default_test_rollout_steps(cfg: dict, cli_override: int | None = None) -> int:
    if cli_override is not None:
        return cli_override
    eval_cfg = get_eval_settings(cfg)
    if "rollout_steps" in eval_cfg:
        return int(eval_cfg["rollout_steps"])
    return 3


def default_train_style_rollout_steps(cfg: dict) -> int:
    eval_cfg = get_eval_settings(cfg)
    if "train_style_rollout_steps" in eval_cfg:
        return int(eval_cfg["train_style_rollout_steps"])
    return default_test_rollout_steps(cfg, None)


def _variant_needs_val_rules_auto(entry: dict[str, Any], data_cfg: dict[str, Any]) -> bool:
    if str(entry.get("split", "val")).strip().lower() != "val":
        return False
    if entry.get("auto"):
        return True
    if entry.get("geometry_ids") or entry.get("sequence_ids"):
        return False
    anchor = Path(data_cfg.get("_config_anchor", REPO_ROOT))
    return resolve_val_rules_path(data_cfg, anchor) is not None


def _should_expand_all_families(entry: dict[str, Any], data_cfg: dict[str, Any]) -> bool:
    """Full val eval: one variant per family instead of a single merged val bucket."""
    if not _variant_needs_val_rules_auto(entry, data_cfg):
        return False
    if entry.get("family") or entry.get("geometry_ids") or entry.get("sequence_ids"):
        return False
    families_filter = normalize_families(data_cfg.get("families"))
    return not families_filter


def _build_auto_val_variants(
    cfg: dict,
    eval_settings: dict[str, Any],
    *,
    repo_root: Path,
) -> list[dict[str, Any]]:
    data_cfg = cfg["pretrain"]["data"]
    val_ids = resolve_effective_val_geometry_ids(data_cfg, anchor=repo_root)
    by_family = group_geometry_ids_by_family(val_ids)
    out: list[dict[str, Any]] = []
    for family, geo_ids in by_family.items():
        out.append(
            {
                "name": f"val_{family}",
                "label": f"val {family} ({len(geo_ids)} meshes)",
                "split": "val",
                "family": family,
                "geometry_ids": list(geo_ids),
                "auto": True,
                "eval": dict(eval_settings),
            }
        )
    return out


def _normalize_variant_entry(
    entry: dict[str, Any],
    eval_settings: dict[str, Any],
    data_cfg: dict[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    split = str(entry.get("split", "val")).strip().lower()
    geometry_ids = entry.get("geometry_ids")
    if _variant_needs_val_rules_auto(entry, data_cfg):
        val_ids = resolve_effective_val_geometry_ids(data_cfg, anchor=repo_root)
        family = str(entry.get("family") or "").strip().lower()
        if family:
            geometry_ids = [g for g in val_ids if infer_mesh_family(g) == family]
        else:
            geometry_ids = list(val_ids)
        if not geometry_ids:
            raise RuntimeError(
                f"variant '{entry.get('name', '?')}' auto val list empty for family={family!r}"
            )
        fams = {infer_mesh_family(g) for g in geometry_ids}
        if len(fams) == 1:
            family = next(iter(fams))
        name = entry.get("name") or (f"val_{family}" if family else "val")
        label = entry.get("label") or f"val {family or 'all'} ({len(geometry_ids)} meshes)"
    else:
        name = entry["name"]
        label = entry.get("label", name)

    if geometry_ids and split == "val" and not entry.get("family"):
        fams = {infer_mesh_family(str(g)) for g in geometry_ids}
        family = next(iter(fams)) if len(fams) == 1 else entry.get("family")
    else:
        family = entry.get("family")

    return {
        "name": name,
        "label": label,
        "split": split,
        "family": family,
        "sequence_ids": entry.get("sequence_ids"),
        "geometry_ids": geometry_ids,
        "auto": bool(entry.get("auto") or _variant_needs_val_rules_auto(entry, data_cfg)),
        "rollout_id": entry.get("rollout_id"),
        "rollout_ids": entry.get("rollout_ids"),
        "eval": {**eval_settings, **copy.deepcopy(entry.get("eval", {}))},
    }


def list_mesh_variants(cfg: dict, *, repo_root: Path | None = None) -> list[dict[str, Any]]:
    """
    Mesh eval groups under [[variants]].

    Val variants with ``auto = true`` (or no geometry_ids / sequence_ids when
    ``pretrain.data.val_rules_path`` is set) resolve geometry_ids from the official
    val list, filtered by ``pretrain.data.families``.
    """
    root = repo_root or Path(cfg["pretrain"]["data"].get("_config_anchor", REPO_ROOT))
    eval_settings = get_eval_settings(cfg)
    data_cfg = cfg["pretrain"]["data"]
    raw = cfg.get("variants")

    if not raw:
        if resolve_val_rules_path(data_cfg, root):
            return _build_auto_val_variants(cfg, eval_settings, repo_root=root)
        raw = _default_val_variants()

    out: list[dict[str, Any]] = []
    for entry in raw:
        if _should_expand_all_families(entry, data_cfg):
            expanded = _build_auto_val_variants(cfg, eval_settings, repo_root=root)
            entry_eval = copy.deepcopy(entry.get("eval", {}))
            for variant in expanded:
                variant["eval"] = {**variant["eval"], **entry_eval}
            out.extend(expanded)
        else:
            out.append(_normalize_variant_entry(entry, eval_settings, data_cfg, repo_root=root))
    return out


def load_mesh_variants(
    config_path: Path | None = None,
    *,
    env_key: str = "GEOPT_PRETRAIN_CONFIG",
    default_config: Path | None = None,
    repo_root: Path | None = None,
    variant_name: str | None = None,
) -> tuple[dict, list[dict[str, Any]]]:
    default = default_config or (REPO_ROOT / "scripts/pretrain/configs/pseudo_pretrain_eval.toml")
    path = resolve_config_path(config_path, env_key=env_key, default=default)
    root = repo_root or infer_repo_root(path)
    cfg = normalize_pretrain_config(load_toml(path), root)
    variants = list_mesh_variants(cfg, repo_root=root)
    if variant_name:
        matches = [v for v in variants if v["name"] == variant_name]
        if not matches:
            names = ", ".join(v["name"] for v in variants)
            raise KeyError(f"Unknown variant '{variant_name}'. Available: {names}")
        variants = matches
    return cfg, variants


# Back-compat alias used by older scripts
def load_variants(
    config_path: Path | None = None,
    *,
    env_key: str = "GEOPT_PRETRAIN_CONFIG",
    default_config: Path | None = None,
    repo_root: Path | None = None,
    variant_name: str | None = None,
) -> list[dict[str, Any]]:
    cfg, variants = load_mesh_variants(
        config_path,
        env_key=env_key,
        default_config=default_config,
        repo_root=repo_root,
        variant_name=variant_name,
    )
    return [{"name": v["name"], "label": v["label"], "config": cfg, "eval": v["eval"], **v} for v in variants]


def default_test_rollout_steps_for_variant(
    variant: dict[str, Any],
    cfg: dict,
    cli_override: int | None = None,
) -> int:
    if cli_override is not None:
        return cli_override
    if "rollout_steps" in variant.get("eval", {}):
        return int(variant["eval"]["rollout_steps"])
    return default_test_rollout_steps(cfg, None)
