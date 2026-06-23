"""Stage0 finetune eval config and scene variants."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]

from scripts.finetune.stage0.checkpoint import best_checkpoint_path, legacy_finetune_best_path  # noqa: E402
from scripts.finetune.stage0.engine import section_to_pretrain_config  # noqa: E402
from scripts.finetune.stage0.manifest import discover_ready_scenes  # noqa: E402
from scripts.pretrain.compare_config import load_toml, resolve_config_path  # noqa: E402

_VERSION_SUFFIX_RE = re.compile(
    r"_(?:pretrain_best|finetune_best|finetune_epoch_\d+)_(.+)$",
)


def short_finetune_version_label(version: str) -> str:
    for prefix in ("finetune_", "from_scratch_"):
        if version.startswith(prefix):
            return version[len(prefix) :]
    return version


def gif_val_rollout_dir(
    rollout_steps: int,
    version: str,
    viz_mode: str | None = None,
) -> str:
    from scripts.finetune.stage0.viz_context import normalize_viz_mode

    base = f"rollout_steps_{int(rollout_steps)}_{short_finetune_version_label(version)}"
    if normalize_viz_mode(viz_mode) == "target":
        return f"{base}_target"
    return base


def training_log_path(cfg: dict) -> Path:
    """Training log for finetune or from-scratch runs (version-agnostic)."""
    assets = Path(cfg["pretrain"]["assets_root"])
    version = cfg["pretrain"]["version"]
    if version.startswith("from_scratch_"):
        return assets / "logs" / f"from_scratch_{version}.log"
    return assets / "logs" / f"finetune_{version}.log"


def finetune_log_path(cfg: dict) -> Path:
    return training_log_path(cfg)


def _eval_root(cfg: dict) -> dict[str, Any]:
    return cfg.get("eval") or {}


def _eval_sub(cfg: dict, name: str) -> dict[str, Any]:
    block = _eval_root(cfg).get(name)
    return block if isinstance(block, dict) else {}


def _eval_lookup(
    cfg: dict,
    key: str,
    *,
    subsection: str | None = None,
    default: Any = None,
) -> Any:
    """Read eval key from [eval.<subsection>] first, then flat [eval]."""
    if subsection:
        sub = _eval_sub(cfg, subsection)
        if key in sub:
            return sub[key]
    root = _eval_root(cfg)
    if key in root:
        return root[key]
    return default


def eval_export_gif(cfg: dict) -> bool:
    return bool(_eval_lookup(cfg, "export_gif", default=False))


def eval_loss_curve_enabled(cfg: dict) -> bool:
    return bool(_eval_lookup(cfg, "enabled", subsection="loss_curve", default=True))


def eval_loss_curve_scale(cfg: dict) -> str:
    from scripts.pretrain.plot_loss import normalize_loss_scale

    raw = _eval_lookup(cfg, "scale", subsection="loss_curve", default="log10")
    return normalize_loss_scale(str(raw))


def eval_viz_margin(cfg: dict) -> float:
    return float(_eval_lookup(cfg, "margin", subsection="viz", default=_eval_lookup(cfg, "viz_margin", default=0.12)))


def eval_viz_point_size(cfg: dict) -> float:
    from scripts.finetune.stage0.mpl_ground_viz import DEFAULT_POINT_SIZE

    raw = _eval_lookup(cfg, "point_size", subsection="viz", default=_eval_lookup(cfg, "point_size"))
    if raw is None:
        return DEFAULT_POINT_SIZE
    return float(raw)


def eval_viz_context_point_size(cfg: dict) -> float:
    from scripts.finetune.stage0.mpl_ground_viz import DEFAULT_CONTEXT_POINT_SIZE

    raw = _eval_lookup(
        cfg,
        "context_point_size",
        subsection="viz",
        default=_eval_lookup(cfg, "context_point_size"),
    )
    if raw is None:
        return DEFAULT_CONTEXT_POINT_SIZE
    return float(raw)


def eval_viz_mode(cfg: dict) -> str:
    from scripts.finetune.stage0.viz_context import normalize_viz_mode

    raw = _eval_lookup(cfg, "mode", subsection="viz", default=_eval_lookup(cfg, "viz_mode", default="scene"))
    return normalize_viz_mode(raw)


def eval_viz_track_camera(cfg: dict) -> str:
    return str(_eval_lookup(cfg, "track_camera", subsection="viz", default=_eval_lookup(cfg, "track_camera", default="scene")))


def default_test_rollout_steps(cfg: dict, cli_override: int | None = None) -> int:
    if cli_override is not None:
        return int(cli_override)
    if "rollout_steps" in (cfg.get("eval") or {}):
        return int(cfg["eval"]["rollout_steps"])
    metric = (cfg["pretrain"].get("metric") or {})
    steps = metric.get("rollout_steps") or [80]
    return int(steps[0])


def default_train_style_rollout_steps(cfg: dict) -> int:
    ev = cfg.get("eval") or {}
    if "train_style_rollout_steps" in ev:
        return int(ev["train_style_rollout_steps"])
    return int(cfg["pretrain"]["hyperparameter"].get("rollout_train_steps", 1))


def _set_version(raw: dict, version: str) -> None:
    raw["version"] = version
    for section in ("finetune", "from_scratch"):
        if section in raw and isinstance(raw[section], dict):
            raw[section]["version"] = version


def _normalize_version_string(raw_v: str) -> str:
    raw_v = str(raw_v).strip()
    if raw_v.startswith(("finetune_", "from_scratch_")):
        return raw_v
    return f"finetune_{raw_v}"


def version_from_checkpoint_path(path: Path | str) -> str | None:
    """Infer training version from checkpoint file or its parent directory."""
    path = Path(path).expanduser()
    if path.is_file():
        match = _VERSION_SUFFIX_RE.search(path.stem)
        if match:
            return match.group(1)
    parent = path.parent if path.is_file() else path
    name = parent.name
    if name.startswith(("finetune_", "from_scratch_")):
        return name
    return None


def discover_latest_checkpoint_version(assets_root: Path, model_name: str) -> str | None:
    ckpt_root = assets_root / "checkpoints"
    if not ckpt_root.is_dir():
        return None
    candidates: list[tuple[float, str]] = []
    for version_dir in ckpt_root.iterdir():
        if not version_dir.is_dir():
            continue
        version = version_dir.name
        for resolver in (best_checkpoint_path, legacy_finetune_best_path):
            ckpt = resolver(assets_root, model_name, version)
            if ckpt.is_file():
                candidates.append((ckpt.stat().st_mtime, version))
                break
    if not candidates:
        return None
    return max(candidates)[1]


def _resolve_assets_root(raw: dict, repo_root: Path) -> Path | None:
    assets = raw.get("assets_root")
    if assets is None:
        for section in ("finetune", "from_scratch"):
            block = raw.get(section)
            if isinstance(block, dict) and block.get("assets_root"):
                assets = block["assets_root"]
                break
    if assets is None:
        return None
    path = Path(str(assets)).expanduser()
    if not path.is_absolute():
        path = repo_root / path
    return path


def _resolve_model_name(raw: dict) -> str:
    if raw.get("model_name"):
        return str(raw["model_name"])
    for section in ("finetune", "from_scratch"):
        block = raw.get(section)
        if isinstance(block, dict) and block.get("model_name"):
            return str(block["model_name"])
    return "Transolver"


def resolve_eval_version(raw: dict, repo_root: Path) -> str:
    """
    Resolve checkpoint version for eval (any finetune / from-scratch run).

    Priority: VERSION env → CHECKPOINT env → toml ``version`` → newest checkpoint under assets_root.
    """
    env = os.environ.get("VERSION") or os.environ.get("FINETUNE_VERSION") or os.environ.get(
        "FROM_SCRATCH_VERSION"
    )
    if env:
        return _normalize_version_string(env)

    ckpt_env = os.environ.get("CHECKPOINT")
    if ckpt_env:
        inferred = version_from_checkpoint_path(ckpt_env)
        if inferred:
            return inferred

    if raw.get("version"):
        return str(raw["version"])

    assets_root = _resolve_assets_root(raw, repo_root)
    model_name = _resolve_model_name(raw)
    if assets_root is not None:
        latest = discover_latest_checkpoint_version(assets_root, model_name)
        if latest:
            return latest

    raise RuntimeError(
        "eval version not set: export VERSION=finetune_stage0_v0-1 (or from_scratch_...), "
        "or CHECKPOINT=/path/to/Transolver_pretrain_best_<version>.pt, "
        "or train a checkpoint under assets_root/checkpoints/"
    )


def _apply_version_env(raw: dict, repo_root: Path) -> None:
    version = resolve_eval_version(raw, repo_root)
    _set_version(raw, version)


def normalize_stage0_eval_config(raw: dict, repo_root: Path) -> dict:
    _apply_version_env(raw, repo_root)
    section = "finetune"
    if section not in raw and "from_scratch" in raw:
        section = "from_scratch"
    cfg = section_to_pretrain_config(raw, repo_root, section)
    cfg["eval"] = dict(raw.get("eval") or {})
    return cfg


def _normalize_variant(entry: dict[str, Any], data_cfg: dict) -> dict[str, Any]:
    out = copy.deepcopy(entry)
    out.setdefault("split", "test")
    if "scene_id" in out:
        out["name"] = out.get("name") or str(out["scene_id"])
        out["label"] = out.get("label") or f"test {out['scene_id']}"
    return out


def _auto_test_variants(data_cfg: dict) -> list[dict[str, Any]]:
    ready_root = Path(data_cfg["ready_root"])
    test_ids = set(data_cfg.get("test_scene_ids") or [])
    refs = discover_ready_scenes(ready_root)
    if test_ids:
        refs = [r for r in refs if r.scene_id in test_ids]
    if not refs:
        raise RuntimeError("no test scenes for eval variants")
    return [
        {
            "name": ref.scene_id,
            "label": f"test {ref.scene_id}",
            "split": "test",
            "scene_id": ref.scene_id,
            "scene_path": str(ref.scene_path),
        }
        for ref in sorted(refs, key=lambda r: r.scene_id)
    ]


def list_scene_variants(cfg: dict) -> list[dict[str, Any]]:
    data_cfg = cfg["pretrain"]["data"]
    entries = cfg.get("variants")
    if not entries:
        return _auto_test_variants(data_cfg)

    out: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("auto"):
            expanded = _auto_test_variants(data_cfg)
            entry_eval = copy.deepcopy(entry.get("eval", {}))
            for variant in expanded:
                variant["eval"] = {**variant.get("eval", {}), **entry_eval}
            out.extend(expanded)
        else:
            variant = _normalize_variant(entry, data_cfg)
            if "scene_path" not in variant:
                scene_id = variant.get("scene_id") or variant["name"]
                variant["scene_path"] = str(Path(data_cfg["ready_root"]) / scene_id)
            variant["eval"] = {**variant.get("eval", {}), **copy.deepcopy(entry.get("eval", {}))}
            out.append(variant)
    return out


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


def load_stage0_eval_config(
    config_path: Path | None = None,
    *,
    env_key: str = "GEOPT_FINETUNE_EVAL_CONFIG",
    default_config: Path | None = None,
    repo_root: Path | None = None,
    variant_name: str | None = None,
) -> tuple[dict, list[dict[str, Any]]]:
    default = default_config or (
        REPO_ROOT / "scripts/finetune/stage0/configs/stage0_meshground_eval.toml"
    )
    path = resolve_config_path(config_path, env_key=env_key, default=default)
    root = repo_root or REPO_ROOT
    cfg = normalize_stage0_eval_config(load_toml(path), root)
    variants = list_scene_variants(cfg)
    if variant_name:
        matches = [v for v in variants if v["name"] == variant_name]
        if not matches:
            names = ", ".join(v["name"] for v in variants)
            raise KeyError(f"Unknown variant '{variant_name}'. Available: {names}")
        variants = matches
    return cfg, variants
