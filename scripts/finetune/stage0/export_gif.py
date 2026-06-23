#!/usr/bin/env python3
"""Export K-step stage0 test rollout GIFs (GT, Pred, concat) + error maps."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finetune.stage0.eval_config import (  # noqa: E402
    default_test_rollout_steps,
    default_test_rollout_steps_for_variant,
    eval_viz_context_point_size,
    eval_viz_margin,
    eval_viz_mode,
    eval_viz_point_size,
    eval_viz_track_camera,
    gif_val_rollout_dir,
    load_stage0_eval_config,
)
from scripts.finetune.stage0.viz_context import normalize_viz_mode  # noqa: E402
from scripts.finetune.stage0.eval_val import list_scene_rollout_refs  # noqa: E402
from scripts.finetune.stage0.mesh_faces import load_scene_cloth_faces  # noqa: E402
from scripts.finetune.stage0.dynamic_body import BodyKind, DynamicBodyRef  # noqa: E402
from scripts.finetune.stage0.objects import resolve_dynamic_sample_num  # noqa: E402
from scripts.finetune.stage0.rollout import (  # noqa: E402
    autoregressive_stage0_trajectory,
    load_finetune_model_bundle,
    load_scene_arrays,
    parse_rollout_context_mode,
    prepare_stage0_target_pack,
)
from scripts.finetune.stage0.viz_context import attach_unisoma_scene_context  # noqa: E402
from scripts.metric.config import parse_metric_config  # noqa: E402
from scripts.pretrain.eval_paths import variant_output_dir  # noqa: E402
from scripts.pretrain.multi_gpu import resolve_training_devices  # noqa: E402
from scripts.pretrain.viz_export import (  # noqa: E402
    save_concat_preview_gif,
    save_error_preview,
    save_short_rollout_gif,
)


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float64)


def _unlink_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


def _viz_margin(config: dict) -> float:
    return eval_viz_margin(config)


def export_target_rollout_gifs(
    *,
    scene_id: str,
    target: DynamicBodyRef,
    scene_loc: Path | str,
    out_dir: Path,
    net: torch.nn.Module,
    normalizers: dict,
    device: torch.device,
    faces: np.ndarray,
    rollout_steps: int,
    sample_num: int | None,
    seed: int,
    index: int,
    use_static_edges: bool,
    use_contact_load: bool,
    use_triangle_contact: bool,
    project_ground: bool = False,
    rollout_context_mode: str | None = None,
    body_path: Path | str | None = None,
    raw_root: Path,
    fps: float,
    dpi: int,
    width: float,
    height: float,
    deformation_exaggeration: float,
    track_camera: str,
    viz_margin: float,
    point_size: float,
    context_point_size: float,
    viz_mode: str,
    quiet: bool = False,
) -> dict[str, Path]:
    pack = prepare_stage0_target_pack(
        scene_loc,
        target,
        sample_num=sample_num,
        seed=seed,
        index=index,
        use_static_edges=use_static_edges,
        use_contact_load=use_contact_load,
        use_triangle_contact=use_triangle_contact,
        project_ground=project_ground,
        rollout_context_mode=rollout_context_mode,
        body_path=body_path,
    )
    pred_x, gt_x, _, _ = autoregressive_stage0_trajectory(
        net,
        pack,
        normalizers,
        start_t=0,
        num_steps=rollout_steps,
        device=device,
    )

    prefix = f"{scene_id}_{target.dir_name()}"
    gt_path = out_dir / f"{prefix}_gt.gif"
    pred_path = out_dir / f"{prefix}_pred.gif"
    concat_path = out_dir / f"{prefix}_concat.gif"
    error_dir = out_dir / "error_maps"
    error_gif = error_dir / f"{prefix}_error.gif"
    error_png = error_dir / f"{prefix}_error.png"

    gt_np = _to_numpy(gt_x)
    pred_np = _to_numpy(pred_x)
    scene = pack["scene"]
    gt_payload, pred_payload = attach_unisoma_scene_context(
        {"x": gt_np, "action_parts": []},
        {"x": pred_np, "action_parts": []},
        scene,
        target=target,
        raw_root=raw_root,
        scene_id=scene_id,
        margin=viz_margin,
        point_size=point_size,
        context_point_size=context_point_size,
        viz_mode=viz_mode,
    )

    viz_kw = dict(
        faces=faces,
        fps=fps,
        dpi=dpi,
        width=width,
        height=height,
        deformation_exaggeration=deformation_exaggeration,
        track_camera=track_camera,
        quiet=quiet,
    )
    for path in (gt_path, pred_path, concat_path, error_gif, error_png):
        _unlink_if_exists(path)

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
        track_camera=track_camera,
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
        track_camera=track_camera,
        static_camera=gt_payload.get("scene_view") or gt_payload.get("static_camera"),
        ground_mesh=None,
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
        description="Export K-step GT/Pred/concat GIFs for stage0 finetune test scenes."
    )
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--variant", type=str, default=None, help="One scene from [[variants]]")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="IPC raw_data root (default: finetune.data.raw_root)",
    )
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--rollout-steps", type=int, default=None, help="AR horizon K")
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--dpi", type=int, default=90)
    p.add_argument("--width", type=float, default=5.0)
    p.add_argument("--height", type=float, default=4.5)
    p.add_argument("--deformation-exaggeration", type=float, default=1.0)
    p.add_argument(
        "--track-camera",
        type=str,
        default=None,
        choices=["fixed", "global", "frame", "scene"],
        help="Camera: scene=GT range+floor (default); frame=per-step track",
    )
    p.add_argument(
        "--point-size",
        type=float,
        default=None,
        help="Scatter marker area (pt^2) for volume / point-cloud bodies (default: eval.point_size or 2.5)",
    )
    p.add_argument(
        "--context-point-size",
        type=float,
        default=None,
        help="Scatter marker area for GT context bodies (default: eval.context_point_size or 1.5)",
    )
    p.add_argument(
        "--viz-mode",
        type=str,
        default=None,
        choices=["scene", "target", "focus", "zoom"],
        help="scene=full scene+context (default); target=zoom on target body only",
    )
    return p


def export_scene_gifs(
    *,
    config: dict,
    scene_variant: dict,
    out_dir: Path,
    net: torch.nn.Module,
    normalizers: dict,
    device: torch.device,
    args: argparse.Namespace,
    full_mesh: bool,
    raw_root: Path,
) -> int:
    hp = config["pretrain"]["hyperparameter"]
    data_cfg = config["pretrain"]["data"]
    rollout_steps = default_test_rollout_steps_for_variant(scene_variant, config, args.rollout_steps)
    sample_num = None if full_mesh else resolve_dynamic_sample_num(data_cfg)
    seed = int(hp.get("seed", 42))
    use_static_edges = bool(data_cfg.get("use_static_edges", True))
    use_contact_load = bool(data_cfg.get("use_contact_load", False))
    use_triangle_contact = bool(data_cfg.get("use_triangle_contact", True))
    project_ground = bool(data_cfg.get("project_ground", False))
    context_mode = parse_rollout_context_mode(data_cfg)
    scene_id = scene_variant.get("scene_id") or scene_variant["name"]
    scene_path = Path(scene_variant["scene_path"])
    refs = list_scene_rollout_refs(scene_variant, data_cfg=data_cfg)
    track_camera = args.track_camera or eval_viz_track_camera(config)
    viz_margin = eval_viz_margin(config)
    point_size = (
        float(args.point_size)
        if args.point_size is not None
        else eval_viz_point_size(config)
    )
    context_point_size = (
        float(args.context_point_size)
        if args.context_point_size is not None
        else eval_viz_context_point_size(config)
    )
    viz_mode = normalize_viz_mode(
        args.viz_mode if args.viz_mode is not None else eval_viz_mode(config)
    )

    n_targets = len(refs)
    print(
        f"scene={scene_variant['name']} split={scene_variant.get('split')} "
        f"out_dir={out_dir} dynamic_targets={n_targets} "
        f"rollout_steps={rollout_steps} track_camera={track_camera} viz_mode={viz_mode} "
        f"point_size={point_size} context_point_size={context_point_size} device={device}",
        flush=True,
    )

    scene_data = load_scene_arrays(scene_path)
    ok = 0
    for idx, ref in enumerate(refs):
        target = DynamicBodyRef(BodyKind(str(ref["body_kind"])), int(ref["target_slot"]))
        slot_out = out_dir / target.dir_name()
        slot_out.mkdir(parents=True, exist_ok=True)
        pack_preview = prepare_stage0_target_pack(
            ref["scene_path"],
            target,
            sample_num=sample_num,
            seed=seed,
            index=idx,
            use_static_edges=use_static_edges,
            use_contact_load=use_contact_load,
            use_triangle_contact=use_triangle_contact,
            project_ground=project_ground,
            rollout_context_mode=context_mode,
            body_path=ref.get("body_path"),
        )
        faces = np.zeros((0, 3), dtype=np.int64)
        if target.kind == BodyKind.CLOTH:
            try:
                faces = load_scene_cloth_faces(
                    raw_root=raw_root,
                    scene_id=scene_id,
                    scene_data=scene_data,
                    cloth_slot=target.slot,
                    vert_idx=pack_preview.get("vert_idx"),
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"WARN {scene_id} {target.dir_name()}: face load failed ({exc}); using points",
                    flush=True,
                )

        try:
            paths = export_target_rollout_gifs(
                scene_id=scene_id,
                target=target,
                scene_loc=ref["scene_path"],
                out_dir=slot_out,
                net=net,
                normalizers=normalizers,
                device=device,
                faces=faces,
                rollout_steps=rollout_steps,
                sample_num=sample_num,
                seed=seed,
                index=idx,
                use_static_edges=use_static_edges,
                use_contact_load=use_contact_load,
                use_triangle_contact=use_triangle_contact,
                project_ground=project_ground,
                rollout_context_mode=context_mode,
                body_path=ref.get("body_path"),
                raw_root=raw_root,
                fps=args.fps,
                dpi=args.dpi,
                width=args.width,
                height=args.height,
                deformation_exaggeration=args.deformation_exaggeration,
                track_camera=track_camera,
                viz_margin=viz_margin,
                point_size=point_size,
                context_point_size=context_point_size,
                viz_mode=viz_mode,
            )
            ok += 1
            print(
                f"OK {scene_id} {target.dir_name()} -> "
                f"{slot_out.relative_to(out_dir)}/{paths['concat'].name}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {scene_id} {target.dir_name()}: {exc}", flush=True)
            if target.kind == BodyKind.VOLUME:
                raise

    log_path = out_dir / "export.log"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"\n--- {datetime.now(timezone.utc).isoformat()} scene={scene_variant['name']} "
            f"ok={ok}/{len(refs)} rollout_steps={rollout_steps} viz_mode={viz_mode} ---\n"
        )
    print(f"summary scene={scene_variant['name']}: ok={ok}/{len(refs)}", flush=True)
    return ok


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config, scene_variants = load_stage0_eval_config(args.config, variant_name=args.variant)
    hp = config["pretrain"]["hyperparameter"]
    data_cfg = config["pretrain"]["data"]
    assets_root = Path(config["pretrain"]["assets_root"])

    viz_mode = normalize_viz_mode(
        args.viz_mode if args.viz_mode is not None else eval_viz_mode(config)
    )

    if args.out_dir:
        base_out = Path(args.out_dir)
    else:
        test_k = default_test_rollout_steps(config, args.rollout_steps)
        version = config["pretrain"]["version"]
        base_out = assets_root / "gif_val" / gif_val_rollout_dir(test_k, version, viz_mode)

    raw_root = Path(args.raw_root or data_cfg["raw_root"])
    if not raw_root.is_dir():
        raise FileNotFoundError(f"raw_root not found: {raw_root}")

    device_str, _, _, physical_ids = resolve_training_devices(hp, override=args.device)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    version = config["pretrain"]["version"]
    net, normalizers, _, ckpt_path = load_finetune_model_bundle(
        config, checkpoint_path=args.checkpoint, device=device
    )
    print(f"version={version} checkpoint={ckpt_path} viz_mode={viz_mode}", flush=True)
    print(f"checkpoint loaded on {device} (physical gpu_ids={physical_ids})", flush=True)

    full_mesh = parse_metric_config(config["pretrain"])["full_mesh"]
    dynamic_sample = resolve_dynamic_sample_num(data_cfg)
    print(
        f"full_mesh={full_mesh} "
        f"({'all vertices' if full_mesh else f'dynamic_sample_num={dynamic_sample}'})",
        flush=True,
    )

    total_ok = 0
    for scene_variant in scene_variants:
        variant_out = variant_output_dir(base_out, scene_variant["name"])
        total_ok += export_scene_gifs(
            config=config,
            scene_variant=scene_variant,
            out_dir=variant_out,
            net=net,
            normalizers=normalizers,
            device=device,
            args=args,
            full_mesh=full_mesh,
            raw_root=raw_root,
        )
    return 0 if total_ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
