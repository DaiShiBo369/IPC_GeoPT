#!/usr/bin/env python3
"""Export K-step val rollout GIFs (GT, Pred, concat) + error maps."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTORY_ROOT = Path("/essfs10/qianrui/code/geometry_pretrain_factory")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(FACTORY_ROOT) not in sys.path:
    sys.path.insert(0, str(FACTORY_ROOT))

from scripts.pretrain.checkpoint import resolve_pretrain_checkpoint  # noqa: E402
from scripts.metric.config import parse_metric_config  # noqa: E402
from scripts.pretrain.multi_gpu import resolve_training_devices  # noqa: E402
from scripts.pretrain.compare_config import (  # noqa: E402
    default_test_rollout_steps,
    default_test_rollout_steps_for_variant,
    gif_val_rollout_dir,
    load_mesh_variants,
)
from scripts.pretrain.eval_paths import rollout_output_dir, variant_output_dir  # noqa: E402
from scripts.pretrain.mesh_faces import load_faces_for_meta  # noqa: E402
from scripts.pretrain.manifest import resolve_mesh_geometry_ids  # noqa: E402
from scripts.pretrain.rollout import (  # noqa: E402
    autoregressive_positions,
    list_val_rollout_refs,
    load_model_bundle,
    load_rollout_pt,
    prepare_rollout_tensors,
)
from scripts.pretrain.viz_export import (  # noqa: E402
    save_concat_preview_gif,
    save_error_preview,
    save_short_rollout_gif,
)


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float64)


def build_viz_payload(data: dict[str, Any], x: np.ndarray) -> dict[str, Any]:
    """Build dict compatible with rollout preview renderers."""
    payload: dict[str, Any] = {"x": _to_numpy(x)}
    for key in ("strain", "anchor_mask", "action_parts", "control_vertices"):
        if key in data:
            val = data[key]
            payload[key] = _to_numpy(val) if isinstance(val, torch.Tensor) else val
    if "action_parts" not in payload:
        payload["action_parts"] = data.get("action_parts") or []
    return payload


def export_rollout_pair(
    *,
    ref_pt: Path,
    out_dir: Path,
    net: torch.nn.Module,
    normalizers: dict,
    device: torch.device,
    faces: np.ndarray,
    rollout_steps: int,
    fps: float,
    dpi: int,
    width: float,
    height: float,
    deformation_exaggeration: float,
    point_sample_num: int | None,
    seed: int,
    index: int,
    rollout_id: int,
    quiet: bool = False,
) -> dict[str, Path]:
    data = load_rollout_pt(ref_pt)
    pack = prepare_rollout_tensors(
        data,
        point_sample_num=point_sample_num,
        seed=seed,
        index=index,
        rollout_id=rollout_id,
    )
    pred_x, gt_x = autoregressive_positions(
        net,
        pack,
        normalizers,
        start_t=0,
        num_steps=rollout_steps,
        device=device,
    )

    stem = ref_pt.parent.name
    mesh_key = "/".join(ref_pt.parts[-4:-2]) if len(ref_pt.parts) >= 4 else ref_pt.stem
    tag = mesh_key.replace("/", "_")
    prefix = f"{tag}_{stem}"

    gt_path = out_dir / f"{prefix}_gt.gif"
    pred_path = out_dir / f"{prefix}_pred.gif"
    concat_path = out_dir / f"{prefix}_concat.gif"
    error_dir = out_dir / "error_maps"
    error_gif = error_dir / f"{prefix}_error.gif"
    error_png = error_dir / f"{prefix}_error.png"

    gt_np = _to_numpy(gt_x)
    pred_np = _to_numpy(pred_x)
    gt_payload = build_viz_payload(data, gt_np)
    pred_payload = build_viz_payload(data, pred_np)

    viz_kw = dict(
        faces=faces,
        fps=fps,
        dpi=dpi,
        width=width,
        height=height,
        deformation_exaggeration=deformation_exaggeration,
        quiet=quiet,
    )
    save_short_rollout_gif(gt_payload, gt_path, **viz_kw)
    save_short_rollout_gif(pred_payload, pred_path, **viz_kw)
    save_concat_preview_gif(
        gt_payload,
        pred_payload,
        concat_path,
        faces=faces,
        fps=fps,
        dpi=dpi,
        panel_width=width,
        height=height,
        deformation_exaggeration=deformation_exaggeration,
        quiet=quiet,
    )
    save_error_preview(
        gt_np,
        pred_np,
        error_gif,
        error_png,
        faces=faces,
        fps=fps,
        dpi=dpi,
        width=width,
        height=height,
        quiet=quiet,
    )
    return {
        "gt": gt_path,
        "pred": pred_path,
        "concat": concat_path,
        "error_gif": error_gif,
        "error_png": error_png,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export K-step GT/Pred/concat GIFs and error maps for val rollouts."
    )
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--variant", type=str, default=None, help="One mesh group from [[variants]]")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dataset-root", type=Path, default=None, help="geometry_factory mesh root")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument(
        "--rollout-steps",
        type=int,
        default=None,
        help="AR horizon K (default: config rollout_train_steps)",
    )
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--dpi", type=int, default=90)
    p.add_argument("--width", type=float, default=5.0)
    p.add_argument("--height", type=float, default=4.5)
    p.add_argument(
        "--deformation-exaggeration",
        type=float,
        default=1.0,
        help="Preview-only deformation scale (factory default 1.0)",
    )
    return p


def export_variant_gifs(
    *,
    config: dict,
    mesh_variant: dict,
    out_dir: Path,
    net: torch.nn.Module,
    normalizers: dict,
    device: torch.device,
    args: argparse.Namespace,
    full_mesh: bool,
) -> int:
    hp = config["pretrain"]["hyperparameter"]
    data_cfg = config["pretrain"]["data"]
    rollout_steps = default_test_rollout_steps_for_variant(mesh_variant, config, args.rollout_steps)

    sample_num = None if full_mesh else data_cfg.get("point_sample_num", 512)
    seed = int(hp.get("seed", 42))
    anchor = Path(data_cfg.get("_config_anchor", REPO_ROOT))
    geo_ids = resolve_mesh_geometry_ids(mesh_variant, data_cfg, anchor=anchor)
    multi_mesh = len(geo_ids) > 1
    refs = list_val_rollout_refs(config, variant=mesh_variant)

    print(
        f"mesh_group={mesh_variant['name']} split={mesh_variant.get('split')} "
        f"out_dir={out_dir} rollouts={len(refs)} rollout_steps={rollout_steps} device={device}",
        flush=True,
    )

    ok = 0
    for idx, ref in enumerate(refs):
        ref_out = rollout_output_dir(
            out_dir, ref.mesh_id, ref.rollout_id, multi_mesh=multi_mesh
        )
        ref_out.mkdir(parents=True, exist_ok=True)
        data = load_rollout_pt(ref.pt_path)
        meta = dict(data.get("meta", {}))
        try:
            faces = load_faces_for_meta(meta, dataset_root=args.dataset_root)
        except Exception as exc:  # noqa: BLE001
            print(f"SKIP {ref.mesh_key}: cannot load faces: {exc}", flush=True)
            continue
        try:
            paths = export_rollout_pair(
                ref_pt=ref.pt_path,
                out_dir=ref_out,
                net=net,
                normalizers=normalizers,
                device=device,
                faces=faces,
                rollout_steps=rollout_steps,
                fps=args.fps,
                dpi=args.dpi,
                width=args.width,
                height=args.height,
                deformation_exaggeration=args.deformation_exaggeration,
                point_sample_num=sample_num,
                seed=seed,
                index=idx,
                rollout_id=ref.rollout_id,
            )
            ok += 1
            print(
                f"OK {ref.mesh_key} rollout={ref.rollout_id:03d} -> "
                f"{ref_out.relative_to(out_dir)}/{paths['concat'].name}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {ref.mesh_key}: {exc}", flush=True)

    log_path = out_dir / "export.log"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"\n--- {datetime.now(timezone.utc).isoformat()} mesh_group={mesh_variant['name']} "
            f"ok={ok}/{len(refs)} rollout_steps={rollout_steps} ---\n"
        )
    print(f"summary mesh_group={mesh_variant['name']}: ok={ok}/{len(refs)}", flush=True)
    return ok


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config, mesh_variants = load_mesh_variants(args.config, variant_name=args.variant)
    hp = config["pretrain"]["hyperparameter"]
    assets_root = Path(config["pretrain"]["assets_root"])
    if args.out_dir:
        base_out = Path(args.out_dir)
    else:
        test_k = default_test_rollout_steps(config, args.rollout_steps)
        version = config["pretrain"]["version"]
        base_out = assets_root / "gif_val" / gif_val_rollout_dir(test_k, version)

    device_str, _, _, physical_ids = resolve_training_devices(hp, override=args.device)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    version = config["pretrain"]["version"]
    ckpt_path = resolve_pretrain_checkpoint(config, checkpoint_path=args.checkpoint)
    if args.checkpoint:
        print(f"version={version} checkpoint={ckpt_path} (CHECKPOINT override)", flush=True)
    else:
        print(f"version={version} checkpoint={ckpt_path}", flush=True)

    net, normalizers, _, _ = load_model_bundle(config, checkpoint_path=ckpt_path, device=device)
    print(f"checkpoint loaded on {device} (physical gpu_ids={physical_ids})", flush=True)

    full_mesh = parse_metric_config(config["pretrain"])["full_mesh"]
    point_sample = config["pretrain"]["data"].get("point_sample_num", 512)
    print(
        f"full_mesh={full_mesh} "
        f"({'all vertices' if full_mesh else f'point_sample_num={point_sample}'})",
        flush=True,
    )

    total_ok = 0
    for mesh_variant in mesh_variants:
        variant_out = variant_output_dir(base_out, mesh_variant["name"])
        total_ok += export_variant_gifs(
            config=config,
            mesh_variant=mesh_variant,
            out_dir=variant_out,
            net=net,
            normalizers=normalizers,
            device=device,
            args=args,
            full_mesh=full_mesh,
        )
    return 0 if total_ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
