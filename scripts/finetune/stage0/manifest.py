"""Index stage0 ready_data body units and train/test splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from scripts.finetune.stage0.dynamic_body import DynamicBodyRef, parse_dynamic_body_ref
from scripts.finetune.stage0.plan_b_layout import CONTEXT_BASENAME, LAYOUT_PLAN_B, body_npz_path
from scripts.finetune.stage0.preprocess import METADATA_NAME


@dataclass(frozen=True)
class BodyUnitRef:
    scene_id: str
    scene_dir: Path
    body_path: Path
    target: DynamicBodyRef

    @property
    def mesh_key(self) -> str:
        return f"{self.scene_id}/{self.target.dir_name()}"

    @property
    def context_path(self) -> Path:
        return self.scene_dir / CONTEXT_BASENAME


@dataclass(frozen=True)
class SceneRef:
    """Legacy scene-level ref (Plan-B loaders resolve to scene_dir)."""

    scene_id: str
    scene_path: Path

    @property
    def scene_dir(self) -> Path:
        return self.scene_path if self.scene_path.is_dir() else self.scene_path.parent

    @property
    def mesh_key(self) -> str:
        return self.scene_id


@dataclass(frozen=True)
class SplitSummary:
    ready_root: str
    train_scenes: int
    test_scenes: int
    train_samples: int
    test_samples: int
    test_scene_ids: tuple[str, ...]


def _normalize_scene_ids(scene_ids: list[str] | str | None) -> tuple[str, ...]:
    if scene_ids is None:
        return ()
    if isinstance(scene_ids, str):
        scene_ids = [scene_ids]
    return tuple(sorted({str(s).strip() for s in scene_ids if str(s).strip()}))


def _body_unit_from_row(ready_root: Path, row: dict) -> BodyUnitRef:
    scene_id = str(row["scene_id"])
    kind = str(row["body_kind"])
    slot = int(row["slot"])
    scene_dir = ready_root / scene_id
    body_path = ready_root / str(row["path"])
    if not body_path.is_file():
        body_path = body_npz_path(scene_dir, kind, slot)
    return BodyUnitRef(
        scene_id=scene_id,
        scene_dir=scene_dir,
        body_path=body_path,
        target=parse_dynamic_body_ref(kind, slot),
    )


def discover_body_units(ready_root: str | Path) -> list[BodyUnitRef]:
    ready_root = Path(ready_root)
    meta_path = ready_root / METADATA_NAME
    refs: list[BodyUnitRef] = []

    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("layout") == LAYOUT_PLAN_B and meta.get("body_units"):
            for row in meta["body_units"]:
                refs.append(_body_unit_from_row(ready_root, row))
        else:
            scene_ids = [str(s) for s in meta.get("scene_ids", [])]
            for scene_id in scene_ids:
                scene_dir = ready_root / scene_id
                refs.extend(_scan_scene_dir_body_units(scene_dir))
    else:
        for scene_dir in sorted(p for p in ready_root.glob("stage0_*") if p.is_dir()):
            refs.extend(_scan_scene_dir_body_units(scene_dir))

    if not refs:
        raise RuntimeError(f"no Plan-B body units under {ready_root}")
    return refs


def _scan_scene_dir_body_units(scene_dir: Path) -> list[BodyUnitRef]:
    context_path = scene_dir / CONTEXT_BASENAME
    bodies_dir = scene_dir / "bodies"
    if not context_path.is_file() or not bodies_dir.is_dir():
        return []
    out: list[BodyUnitRef] = []
    for body_file in sorted(bodies_dir.glob("*.npz")):
        stem = body_file.stem
        if stem.startswith("cloth"):
            kind, slot = "cloth", int(stem[5:])
        elif stem.startswith("volume"):
            kind, slot = "volume", int(stem[6:])
        else:
            continue
        out.append(
            BodyUnitRef(
                scene_id=scene_dir.name,
                scene_dir=scene_dir,
                body_path=body_file,
                target=parse_dynamic_body_ref(kind, slot),
            )
        )
    return out


def resolve_train_test_body_refs(
    data_cfg: dict,
) -> tuple[list[BodyUnitRef], list[BodyUnitRef], SplitSummary]:
    ready_root = Path(data_cfg["ready_root"])
    if not ready_root.is_dir():
        raise FileNotFoundError(f"ready_root not found: {ready_root}")

    test_ids = set(_normalize_scene_ids(data_cfg.get("test_scene_ids")))
    all_refs = discover_body_units(ready_root)
    known = {r.scene_id for r in all_refs}
    missing = test_ids - known
    if missing:
        raise ValueError(f"test_scene_ids not found in ready_data: {sorted(missing)}")

    test_refs = [r for r in all_refs if r.scene_id in test_ids]
    train_refs = [r for r in all_refs if r.scene_id not in test_ids]
    if not train_refs:
        raise RuntimeError("no train body units after excluding test_scene_ids")
    if not test_refs:
        raise RuntimeError("no test body units; set test_scene_ids")

    summary = SplitSummary(
        ready_root=str(ready_root),
        train_scenes=len({r.scene_id for r in train_refs}),
        test_scenes=len({r.scene_id for r in test_refs}),
        train_samples=len(train_refs),
        test_samples=len(test_refs),
        test_scene_ids=tuple(sorted(test_ids)),
    )
    return train_refs, test_refs, summary


# Backward-compatible alias used by older imports.
def resolve_train_test_refs(data_cfg: dict):
    return resolve_train_test_body_refs(data_cfg)


def discover_ready_scenes(ready_root: str | Path) -> list[SceneRef]:
    ready_root = Path(ready_root)
    scene_ids = sorted({r.scene_id for r in discover_body_units(ready_root)})
    return [
        SceneRef(scene_id=sid, scene_path=ready_root / sid)
        for sid in scene_ids
    ]
