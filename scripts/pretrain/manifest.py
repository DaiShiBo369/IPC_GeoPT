"""Index pseudo-pretrain rollout files and factory train/val splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:
    yaml = None  # type: ignore[assignment]


@dataclass(frozen=True)
class RolloutRef:
    pt_path: Path
    mesh_key: str
    group: str
    mesh_id: str
    rollout_id: int


@dataclass(frozen=True)
class SplitSummary:
    split_mode: str
    train_root: str
    val_root: str | None
    families: tuple[str, ...] | None
    geometry_ids: tuple[str, ...] | None
    train_meshes: int
    val_meshes: int
    train_rollouts: int
    val_rollouts: int


def normalize_families(families: list[str] | str | None) -> tuple[str, ...] | None:
    if families is None:
        return None
    if isinstance(families, str):
        families = [families]
    out = tuple(sorted({str(f).strip().lower() for f in families if str(f).strip()}))
    return out or None


def infer_mesh_family(mesh_id: str) -> str:
    """Map geometry id prefix to pseudo-output family (directory name)."""
    if mesh_id.startswith("antiprism_"):
        return "antiprism"
    if mesh_id.startswith("prism_"):
        return "prism"
    if mesh_id.startswith("faceted_"):
        return "faceted"
    if mesh_id.startswith("geodesic_"):
        return "geodesic"
    if mesh_id.startswith("shell_"):
        return "thin_shell"
    raise ValueError(f"cannot infer family for geometry id: {mesh_id}")


def _resolve_config_path(path: str | Path, anchor: Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (anchor / p).resolve()
    return p


def load_val_geometry_ids(rules_path: str | Path, *, anchor: Path | None = None) -> frozenset[str]:
    """Load official OOD val geometry_ids from geometry_dataset_factory val_small_rules.yaml."""
    if yaml is None:
        raise ModuleNotFoundError("PyYAML required to load val_rules_path")
    root = anchor or Path.cwd()
    path = _resolve_config_path(rules_path, root)
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    ids = doc.get("geometry_ids") or []
    out = frozenset(str(g).strip() for g in ids if str(g).strip())
    if not out:
        raise ValueError(f"no geometry_ids in val rules: {path}")
    return out


def resolve_val_rules_path(data_cfg: dict[str, Any], anchor: Path) -> Path | None:
    raw = data_cfg.get("val_rules_path")
    if not raw:
        return None
    path = _resolve_config_path(raw, anchor)
    if not path.is_file():
        raise FileNotFoundError(f"val_rules_path not found: {path}")
    return path


def filter_geometry_ids_by_families(
    geometry_ids: frozenset[str] | tuple[str, ...] | list[str],
    families: tuple[str, ...] | None,
) -> tuple[str, ...]:
    ids = sorted(set(geometry_ids))
    if not families:
        return tuple(ids)
    fam = set(families)
    return tuple(g for g in ids if infer_mesh_family(g) in fam)


def resolve_effective_val_geometry_ids(
    data_cfg: dict[str, Any],
    *,
    anchor: Path,
) -> tuple[str, ...] | None:
    """
    Official val geometry_ids from val_rules_path, filtered by pretrain.data.families
    and optional explicit pretrain.data.geometry_ids (intersection).
    """
    rules_path = resolve_val_rules_path(data_cfg, anchor)
    if rules_path is None:
        return normalize_geometry_ids(data_cfg.get("geometry_ids"))

    val_ids = load_val_geometry_ids(rules_path, anchor=anchor)
    families = normalize_families(data_cfg.get("families"))
    filtered = filter_geometry_ids_by_families(val_ids, families)
    explicit = normalize_geometry_ids(data_cfg.get("geometry_ids"))
    if explicit:
        keep = set(explicit)
        filtered = tuple(g for g in filtered if g in keep)
    if not filtered:
        raise RuntimeError(
            "no val geometry_ids after val_rules + families filter; "
            f"val_rules={rules_path} families={families}"
        )
    return filtered


def group_geometry_ids_by_family(geometry_ids: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    buckets: dict[str, list[str]] = {}
    for gid in geometry_ids:
        fam = infer_mesh_family(gid)
        buckets.setdefault(fam, []).append(gid)
    return {fam: tuple(sorted(ids)) for fam, ids in sorted(buckets.items())}


def normalize_geometry_ids(geometry_ids: list[str] | str | None) -> tuple[str, ...] | None:
    if geometry_ids is None:
        return None
    if isinstance(geometry_ids, str):
        geometry_ids = [geometry_ids]
    out = tuple(sorted({str(g).strip() for g in geometry_ids if str(g).strip()}))
    return out or None


def discover_rollouts(data_root: str | Path) -> list[RolloutRef]:
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"pretrain data root not found: {root}")

    refs: list[RolloutRef] = []
    for pt_path in sorted(root.rglob("rollout_*.pt")):
        parts = pt_path.relative_to(root).parts
        if len(parts) < 4:
            continue
        group = parts[0]
        mesh_id = parts[1]
        try:
            rollout_id = int(pt_path.stem.split("_")[-1])
        except ValueError:
            continue
        mesh_key = f"{group}/{mesh_id}"
        refs.append(
            RolloutRef(
                pt_path=pt_path,
                mesh_key=mesh_key,
                group=group,
                mesh_id=mesh_id,
                rollout_id=rollout_id,
            )
        )
    if not refs:
        raise RuntimeError(f"no rollout_*.pt found under {root}")
    return refs


def filter_refs(
    refs: list[RolloutRef],
    *,
    families: tuple[str, ...] | None = None,
    geometry_ids: tuple[str, ...] | None = None,
) -> list[RolloutRef]:
    out = list(refs)
    if families:
        fam = set(families)
        out = [r for r in out if r.group in fam]
    if geometry_ids:
        ids = set(geometry_ids)
        out = [r for r in out if r.mesh_id in ids]
    return out


def split_by_mesh(
    refs: list[RolloutRef],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[RolloutRef], list[RolloutRef]]:
    mesh_keys = sorted({r.mesh_key for r in refs})
    rng = __import__("random").Random(seed)
    rng.shuffle(mesh_keys)
    n_val = max(1, int(round(len(mesh_keys) * val_fraction)))
    val_meshes = set(mesh_keys[:n_val])
    train = [r for r in refs if r.mesh_key not in val_meshes]
    val = [r for r in refs if r.mesh_key in val_meshes]
    return train, val


def limit_refs(
    refs: list[RolloutRef],
    *,
    max_meshes: int | None = None,
    max_rollouts: int | None = None,
    seed: int = 0,
) -> list[RolloutRef]:
    out = list(refs)
    if max_meshes is not None:
        mesh_keys = sorted({r.mesh_key for r in out})
        rng = __import__("random").Random(seed)
        rng.shuffle(mesh_keys)
        keep = set(mesh_keys[: max_meshes])
        out = [r for r in out if r.mesh_key in keep]
    if max_rollouts is not None and len(out) > max_rollouts:
        rng = __import__("random").Random(seed + 1)
        out = sorted(out, key=lambda r: str(r.pt_path))
        rng.shuffle(out)
        out = out[:max_rollouts]
    return out


def resolve_factory_roots(data_cfg: dict[str, Any]) -> tuple[Path, Path]:
    output_root = Path(data_cfg["output_root"])
    train_subdir = data_cfg.get("train_subdir", "pseudo_pretrain_dense_field")
    val_subdir = data_cfg.get("val_subdir", "pseudo_pretrain_val_dense_field")
    train_root = output_root / train_subdir
    val_root = output_root / val_subdir
    if not train_root.is_dir():
        raise FileNotFoundError(f"factory train root not found: {train_root}")
    if not val_root.is_dir():
        raise FileNotFoundError(f"factory val root not found: {val_root}")
    return train_root, val_root


def resolve_mesh_geometry_ids(
    variant: dict[str, Any],
    data_cfg: dict[str, Any],
    *,
    anchor: Path | None = None,
) -> tuple[str, ...]:
    """Map variant to geometry_ids (explicit, val_rules auto, or sequence_ids)."""
    if variant.get("geometry_ids"):
        ids = normalize_geometry_ids(variant["geometry_ids"])
        if ids:
            return ids

    split = str(variant.get("split", "val")).strip().lower()
    if split == "val" and (
        variant.get("auto")
        or (not variant.get("sequence_ids") and resolve_val_rules_path(data_cfg, anchor or Path.cwd()))
    ):
        all_ids = resolve_effective_val_geometry_ids(data_cfg, anchor=anchor or Path.cwd())
        family = str(variant.get("family") or "").strip().lower()
        if family:
            return tuple(g for g in all_ids if infer_mesh_family(g) == family)
        return all_ids

    family = str(variant.get("family") or "").strip().lower()
    if not family:
        families = normalize_families(data_cfg.get("families"))
        family = families[0] if families else "prism"
    seqs = variant.get("sequence_ids")
    if not seqs:
        raise ValueError(
            f"variant '{variant.get('name')}' needs sequence_ids, geometry_ids, "
            "val_rules auto, or auto=true"
        )
    return tuple(f"{family}_n{int(s)}" for s in seqs)


def resolve_variant_rollout_ids(variant: dict[str, Any]) -> set[int] | None:
    """
    Rollout indices to evaluate for AR/GIF.

    ``rollout_ids=[]`` or omitted → all rollouts per mesh.
    Legacy ``rollout_id`` → single index.
    """
    if "rollout_ids" in variant:
        raw = variant["rollout_ids"]
        if raw is None:
            return None
        ids = [int(x) for x in raw]
        return None if len(ids) == 0 else set(ids)
    if "rollout_id" in variant:
        return {int(variant["rollout_id"])}
    return None


def list_mesh_variant_refs(
    data_cfg: dict[str, Any],
    variant: dict[str, Any],
    *,
    anchor: Path | None = None,
) -> list[RolloutRef]:
    """Rollouts for one mesh eval group (val or train split + geometry filter)."""
    split = str(variant.get("split", "val")).strip().lower()
    geo_ids = resolve_mesh_geometry_ids(variant, data_cfg, anchor=anchor)
    families = normalize_families(data_cfg.get("families"))
    rollout_ids = resolve_variant_rollout_ids(variant)

    if split == "val":
        _train_root, data_root = resolve_factory_roots(data_cfg)
    elif split == "train":
        data_root, _val_root = resolve_factory_roots(data_cfg)
    else:
        raise ValueError(f"unsupported variant split '{split}' (use val or train)")

    refs = discover_rollouts(data_root)
    refs = filter_refs(refs, families=families, geometry_ids=geo_ids)
    if rollout_ids is not None:
        refs = [r for r in refs if r.rollout_id in rollout_ids]
    if not refs:
        raise RuntimeError(
            f"no rollouts for variant '{variant.get('name')}' "
            f"split={split} geometry_ids={geo_ids} rollout_ids={rollout_ids or 'all'}"
        )
    return sorted(refs, key=lambda r: (r.mesh_id, r.rollout_id))


def resolve_train_val_refs(
    data_cfg: dict[str, Any], *, seed: int = 42
) -> tuple[list[RolloutRef], list[RolloutRef], SplitSummary]:
    split_mode = str(data_cfg.get("split_mode", "factory")).strip().lower()
    families = normalize_families(data_cfg.get("families"))
    anchor = Path(data_cfg.get("_config_anchor", Path.cwd()))
    geometry_ids = normalize_geometry_ids(data_cfg.get("geometry_ids"))
    val_geometry_ids = resolve_effective_val_geometry_ids(data_cfg, anchor=anchor)

    if split_mode == "factory":
        train_root, val_root = resolve_factory_roots(data_cfg)
        train_refs = discover_rollouts(train_root)
        val_refs = discover_rollouts(val_root)
        summary_train_root = str(train_root)
        summary_val_root = str(val_root)
    elif split_mode == "random_mesh":
        if "data_root" not in data_cfg:
            raise ValueError("random_mesh split_mode requires pretrain.data.data_root")
        data_root = Path(data_cfg["data_root"])
        refs = discover_rollouts(data_root)
        train_refs, val_refs = split_by_mesh(
            refs,
            val_fraction=float(data_cfg.get("val_fraction", 0.1)),
            seed=seed,
        )
        summary_train_root = str(data_root)
        summary_val_root = None
    else:
        raise ValueError(f"unsupported split_mode: {split_mode}")

    train_refs = filter_refs(train_refs, families=families, geometry_ids=geometry_ids)
    val_refs = filter_refs(
        val_refs,
        families=families,
        geometry_ids=val_geometry_ids if val_geometry_ids is not None else geometry_ids,
    )

    if not train_refs:
        raise RuntimeError(
            "no train rollouts after filters; check output paths, families, geometry_ids"
        )
    if not val_refs:
        raise RuntimeError(
            "no val rollouts after filters; check output paths, families, geometry_ids"
        )

    summary = SplitSummary(
        split_mode=split_mode,
        train_root=summary_train_root,
        val_root=summary_val_root,
        families=families,
        geometry_ids=geometry_ids,
        train_meshes=len({r.mesh_key for r in train_refs}),
        val_meshes=len({r.mesh_key for r in val_refs}),
        train_rollouts=len(train_refs),
        val_rollouts=len(val_refs),
    )
    return train_refs, val_refs, summary
