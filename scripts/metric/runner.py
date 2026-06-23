"""Run standard rollout metrics on mesh eval groups."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.metric.compute import compute_rollout_metrics, labeled_metrics  # noqa: E402
from scripts.metric.config import parse_metric_config, resolve_metric_eval_config_path  # noqa: E402
from scripts.metric.report import (  # noqa: E402
    aggregate_split_metrics,
    format_metric_log_line,
    write_metrics_table,
)
from scripts.pretrain.compare_config import load_mesh_variants  # noqa: E402
from scripts.pretrain.manifest import resolve_mesh_geometry_ids  # noqa: E402
from scripts.pretrain.rollout import (  # noqa: E402
    autoregressive_trajectory,
    list_val_rollout_refs,
    load_rollout_pt,
    prepare_rollout_tensors,
)

TrajectoryFn = Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]


def _default_trajectory_fn(
    net: torch.nn.Module,
    pack: dict[str, Any],
    normalizers: dict,
    *,
    start_t: int,
    num_steps: int,
    device: torch.device,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return autoregressive_trajectory(
        net,
        pack,
        normalizers,
        start_t=start_t,
        num_steps=num_steps,
        device=device,
    )


def _eval_one_rollout(
    net: torch.nn.Module,
    normalizers: dict,
    ref,
    *,
    data_cfg: dict[str, Any],
    seed: int,
    index: int,
    rollout_steps: int,
    drift_early_frame: int,
    full_mesh: bool,
    device: torch.device,
    trajectory_fn: TrajectoryFn,
    trajectory_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    data = load_rollout_pt(ref.pt_path)
    sample_num = None if full_mesh else data_cfg.get("point_sample_num", 512)
    pack = prepare_rollout_tensors(
        data,
        point_sample_num=sample_num,
        seed=seed,
        index=index,
        rollout_id=ref.rollout_id,
        edge_knn_k=int(data_cfg.get("edge_knn_k", 0)),
    )
    pred_x, gt_x, pred_v, gt_v = trajectory_fn(
        net,
        pack,
        normalizers,
        start_t=0,
        num_steps=rollout_steps,
        device=device,
        **(trajectory_kwargs or {}),
    )
    metrics = compute_rollout_metrics(
        pred_x,
        gt_x,
        pred_v,
        gt_v,
        pack["x_rest"].to(device, non_blocking=True),
        pack["edge_index"].to(device, non_blocking=True),
        rollout_steps=rollout_steps,
        drift_early_frame=drift_early_frame,
    )
    return {
        "mesh_key": ref.mesh_key,
        "mesh_id": ref.mesh_id,
        "rollout_id": ref.rollout_id,
        "pt_path": str(ref.pt_path),
        "standard_metrics": metrics,
        "labeled": labeled_metrics(metrics),
    }


def run_rollout_metric_eval(
    net: torch.nn.Module,
    normalizers: dict,
    device: torch.device,
    train_config: dict[str, Any],
    *,
    epoch: int | None = None,
    checkpoint_path: Path | str | None = None,
    eval_config_path: Path | None = None,
    rollout_steps_list: list[int] | None = None,
    trajectory_fn: TrajectoryFn | None = None,
    trajectory_kwargs: dict[str, Any] | None = None,
    variant_filter: str | None = None,
) -> dict[str, Any]:
    """
    Evaluate all mesh groups and write TSV + JSON under assets/metrics/.

    Returns payload with per_obj rows and val aggregates per rollout step K.
    """
    pretrain = train_config["pretrain"]
    metric_cfg = parse_metric_config(pretrain)
    if not metric_cfg["enabled"]:
        return {"enabled": False}

    steps = rollout_steps_list or metric_cfg["rollout_steps"]
    eval_path = eval_config_path or resolve_metric_eval_config_path(
        train_config, repo_root=REPO_ROOT
    )
    eval_config, mesh_variants = load_mesh_variants(eval_path, variant_name=variant_filter)
    if metric_cfg["val_only"]:
        mesh_variants = [v for v in mesh_variants if v.get("split", "val") == "val"]

    # Keep version/model from training config for the table row.
    version = pretrain["version"]
    model = pretrain["model_name"]
    assets_root = Path(pretrain["assets_root"])
    data_cfg = pretrain["data"]
    hp = pretrain.get("hyperparameter") or {}
    seed = int(hp.get("seed", 42))
    drift_early = metric_cfg["drift_early_frame"]
    full_mesh = metric_cfg["full_mesh"]
    traj_fn = trajectory_fn or _default_trajectory_fn
    if trajectory_kwargs is None:
        trajectory_kwargs = {}

    per_obj_rows: list[dict[str, Any]] = []
    val_aggregates: list[dict[str, Any]] = []

    net.eval()
    with torch.no_grad():
        for mv in mesh_variants:
            obj_name = mv["name"]
            split = mv.get("split", "val")
            refs = list_val_rollout_refs(eval_config, variant=mv)
            for idx, ref in enumerate(refs):
                for k in steps:
                    rec = _eval_one_rollout(
                        net,
                        normalizers,
                        ref,
                        data_cfg=data_cfg,
                        seed=seed,
                        index=idx,
                        rollout_steps=k,
                        drift_early_frame=drift_early,
                        full_mesh=full_mesh,
                        device=device,
                        trajectory_fn=traj_fn,
                        trajectory_kwargs=trajectory_kwargs,
                    )
                    sm = rec["standard_metrics"]
                    per_obj_rows.append(
                        {
                            "split": split,
                            "obj_name": obj_name,
                            "mesh_id": rec["mesh_id"],
                            "rollout_id": rec["rollout_id"],
                            "rollout_steps": k,
                            "pos_rmse": sm["pos_rmse"],
                            "vel_rmse": sm["vel_rmse"],
                            "strain_rmse": sm["strain_rmse"],
                            "drift_ratio": sm["drift_ratio"],
                        }
                    )

    for k in steps:
        val_aggregates.append(
            aggregate_split_metrics(per_obj_rows, split="val", rollout_steps=k)
        )

    metrics_dir = assets_root / "metrics"
    epoch_tag = f"epoch_{epoch + 1:04d}" if epoch is not None else "eval"
    tsv_path = metrics_dir / f"metrics_table_{version}_{epoch_tag}.tsv"
    json_path = metrics_dir / f"metrics_{version}_{epoch_tag}.json"
    write_metrics_table(
        tsv_path,
        version=version,
        model=model,
        per_obj_rows=per_obj_rows,
        val_aggregates=val_aggregates,
        epoch=(epoch + 1) if epoch is not None else None,
        checkpoint=str(checkpoint_path) if checkpoint_path else None,
        also_json=json_path,
    )

    latest_tsv = metrics_dir / f"metrics_table_{version}_latest.tsv"
    latest_json = metrics_dir / f"metrics_{version}_latest.json"
    write_metrics_table(
        latest_tsv,
        version=version,
        model=model,
        per_obj_rows=per_obj_rows,
        val_aggregates=val_aggregates,
        epoch=(epoch + 1) if epoch is not None else None,
        checkpoint=str(checkpoint_path) if checkpoint_path else None,
        also_json=latest_json,
    )

    return {
        "enabled": True,
        "version": version,
        "epoch": epoch,
        "rollout_steps": steps,
        "per_obj": per_obj_rows,
        "val_aggregate": val_aggregates,
        "tsv_path": str(tsv_path),
        "json_path": str(json_path),
    }


def attach_standard_metrics_to_rollout_record(
    record: dict[str, Any],
    *,
    rollout_steps: int,
    drift_early_frame: int,
) -> None:
    """Add standard_metrics into eval_val short_ar block."""
    sm = record.get("standard_metrics")
    if sm is None:
        return
    short = record.setdefault("short_ar", {})
    short["standard_metrics"] = sm
    short.update(labeled_metrics(sm))
    short["rollout_steps"] = int(rollout_steps)
    short["drift_early_frame"] = int(drift_early_frame)
