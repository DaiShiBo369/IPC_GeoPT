"""Shared stage0 meshground training entry (finetune + from-scratch)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finetune.stage0.checkpoint import load_init_weights, resolve_init_checkpoint  # noqa: E402
from scripts.finetune.stage0.config_loader import normalize_section_block  # noqa: E402
from scripts.finetune.stage0.dataset import build_datasets, collate_stage0_batch  # noqa: E402
from scripts.finetune.stage0.forward import (  # noqa: E402
    apply_stage0_forward_patches,
    build_stage0_normalizers,
)
from scripts.finetune.stage0.sdf_rest import parse_sdf_rest_cfg
from scripts.finetune.stage0.feature_schema import log_feature_schema  # noqa: E402
from scripts.finetune.stage0.target_config import (
    format_ar_training_log,
    format_sampling_log,
    parse_target_mode,
    parse_volume_strain_cfg,
)
from scripts.finetune.stage0.train_loss import compute_stage0_batch_loss, effective_rollout_steps  # noqa: E402
from scripts.pretrain.ar_strategies import format_ar_strategy_log, parse_ar_strategy_config  # noqa: E402
from scripts.pretrain.loss_config import format_loss_summary, parse_loss_config  # noqa: E402
from scripts.pretrain.training_runtime import (  # noqa: E402
    TrainingContext,
    build_eval_dataloader,
    build_train_dataloader,
    format_training_backend_log,
    launch_training,
    resolve_per_gpu_batch_size,
    wrap_model_for_training,
)
from scripts.pretrain.train import (  # noqa: E402
    _build_model,
    _make_criterion,
    _load_toml,
    train_loop,
)


def _resolve_path(path_str: str, repo_root: Path) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = repo_root / path
    return path


def section_to_pretrain_config(config: dict, repo_root: Path, section: str) -> dict:
    """Map ``[finetune]`` or ``[from_scratch]`` block to ``train_loop`` pretrain shape."""
    raw_block = dict(config.get(section, {}))
    raw_block.setdefault("model_name", config.get("model_name", "Transolver"))
    raw_block.setdefault("version", config.get("version", f"{section}_stage0_v1"))
    if config.get("init_checkpoint") and "init_checkpoint" not in raw_block:
        raw_block["init_checkpoint"] = config["init_checkpoint"]
    if config.get("description"):
        raw_block["description"] = config["description"]
    if config.get("assets_root") and "assets_root" not in raw_block:
        raw_block["assets_root"] = config["assets_root"]
    if "assets_root" not in raw_block:
        raise KeyError(f"{section} config requires assets_root")

    block = normalize_section_block(raw_block)
    block["assets_root"] = str(_resolve_path(block["assets_root"], repo_root))

    data_cfg = dict(block.get("data", {}))
    if "ready_root" in data_cfg:
        data_cfg["ready_root"] = str(_resolve_path(data_cfg["ready_root"], repo_root))
    if "raw_root" in data_cfg:
        data_cfg["raw_root"] = str(_resolve_path(data_cfg["raw_root"], repo_root))
    block["data"] = data_cfg

    return {
        "title": config.get("title", f"GeoPT stage0 {section}"),
        "model_name": block.get("model_name", "Transolver"),
        "version": block["version"],
        "pretrain": block,
    }


@dataclass(frozen=True)
class Stage0TrainingJob:
    """Picklable DDP entry for ``launch_training`` (``mp.spawn`` cannot pickle nested functions)."""

    config: dict
    raw_config: dict
    section: str
    load_init: bool
    resume_path: Path | None
    finished_message: str

    def __call__(self, ctx: TrainingContext) -> None:
        _run_stage0_training_main(
            config=self.config,
            raw_config=self.raw_config,
            section=self.section,
            load_init=self.load_init,
            resume_path=self.resume_path,
            finished_message=self.finished_message,
            ctx=ctx,
        )


def run_stage0_training(
    *,
    config_path: Path,
    section: str,
    load_init: bool,
    resume_path: Path | None,
    finished_message: str,
) -> None:
    raw_config = _load_toml(config_path)
    raw_config.setdefault(section, {})
    config = section_to_pretrain_config(raw_config, REPO_ROOT, section)
    hp = config["pretrain"]["hyperparameter"]

    job = Stage0TrainingJob(
        config=config,
        raw_config=raw_config,
        section=section,
        load_init=load_init,
        resume_path=resume_path,
        finished_message=finished_message,
    )
    launch_training(job, hp)


def _run_stage0_training_main(
    *,
    config: dict,
    raw_config: dict,
    section: str,
    load_init: bool,
    resume_path: Path | None,
    finished_message: str,
    ctx: TrainingContext,
) -> None:
    hp = config["pretrain"]["hyperparameter"]
    data_cfg = config["pretrain"]["data"]
    transolver_cfg = config["pretrain"]["transolver"]

    assets_root = Path(config["pretrain"]["assets_root"])
    if ctx.is_main:
        assets_root.mkdir(parents=True, exist_ok=True)
        (assets_root / "logs").mkdir(parents=True, exist_ok=True)
    ctx.barrier()

    seed = int(hp.get("seed", 42))
    torch.manual_seed(seed + ctx.rank)
    np.random.seed(seed + ctx.rank)

    if ctx.is_main:
        print(format_training_backend_log(ctx), flush=True)

    loss_cfg = parse_loss_config(config["pretrain"])
    ar_cfg = parse_ar_strategy_config(config["pretrain"])
    sdf_cfg = parse_sdf_rest_cfg(data_cfg)
    apply_stage0_forward_patches(enabled=bool(sdf_cfg["enabled"]))
    log_feature_schema("stage0_train")
    target_mode = parse_target_mode(data_cfg)
    vol_strain = parse_volume_strain_cfg(data_cfg, loss_cfg)
    max_ar_steps = effective_rollout_steps(hp, data_cfg, loss_cfg)
    print(f"target_mode={target_mode}", flush=True)
    print(
        f"volume_strain_masked={vol_strain['masked']} volume_strain_weight={vol_strain['weight']} "
        f"project_ground={bool(data_cfg.get('project_ground', False))}",
        flush=True,
    )

    train_ds, val_ds, split_summary = build_datasets(
        data_cfg,
        max_ar_steps=max_ar_steps,
        seed=int(hp.get("seed", 42)),
        loss_cfg=loss_cfg,
    )
    print(f"ready_root={split_summary.ready_root}", flush=True)
    print(
        f"train scenes={split_summary.train_scenes} test scenes={split_summary.test_scenes} "
        f"test_scene_ids={list(split_summary.test_scene_ids)}",
        flush=True,
    )
    print(
        f"train body units={split_summary.train_samples} "
        f"val body units={split_summary.test_samples}",
        flush=True,
    )
    if ctx.is_main:
        print(f"train samples={len(train_ds)} val samples={len(val_ds)}", flush=True)

    batch_size = resolve_per_gpu_batch_size(hp, ctx)
    dl_workers = int(hp.get("dataloader_workers", 4))
    prefetch_raw = hp.get("dataloader_prefetch_factor")
    prefetch_factor = int(prefetch_raw) if prefetch_raw is not None else 2
    pin_memory = bool(hp.get("pin_memory", torch.cuda.is_available()))
    if ctx.is_main:
        grad_accum = max(1, int(hp.get("gradient_accumulation_steps", 1)))
        global_batch = batch_size * ctx.world_size * grad_accum
        print(
            f"dataloader workers={dl_workers} prefetch_factor={prefetch_factor} "
            f"per_gpu_batch={batch_size} grad_accum={grad_accum} "
            f"global_batch={global_batch} pin_memory={pin_memory}",
            flush=True,
        )

    train_loader, train_sampler = build_train_dataloader(
        train_ds,
        batch_size=batch_size,
        collate_fn=collate_stage0_batch,
        ctx=ctx,
        num_workers=dl_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
    )
    val_loader = build_eval_dataloader(
        val_ds,
        collate_fn=collate_stage0_batch,
        ctx=ctx,
        num_workers=dl_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
    )

    net = _build_model(transolver_cfg)
    if load_init:
        init_ckpt = resolve_init_checkpoint(raw_config, REPO_ROOT)
        if init_ckpt is not None:
            missing, unexpected = load_init_weights(net, init_ckpt, map_location="cpu")
            print(
                f"Loaded init weights from {init_ckpt.name}: "
                f"missing={len(missing)} unexpected={len(unexpected)}",
                flush=True,
            )
        else:
            print("WARN: load_init=True but no init_checkpoint in config; random init.", flush=True)
    else:
        print("Training from random init (no pretrain checkpoint).", flush=True)

    net = wrap_model_for_training(net, ctx)

    normalizers = build_stage0_normalizers(ctx.device)
    criterion = _make_criterion(hp.get("criterion", "mse l2"))
    print(format_loss_summary(loss_cfg), flush=True)
    print(
        "contact_load=state-based rebuild during AR (contact_ctx_seq); "
        f"project_ground={bool(data_cfg.get('project_ground', False))}",
        flush=True,
    )
    print(format_ar_training_log(data_cfg, hp), flush=True)
    print(format_ar_strategy_log(0, int(hp.get("rollout_train_steps", 1)), ar_cfg), flush=True)
    print(format_sampling_log(data_cfg, hp, epoch=0), flush=True)

    import scripts.pretrain.train as pretrain_train

    data_cfg_ref = data_cfg

    def _stage0_batch_loss(
        net,
        batch,
        normalizers,
        criterion,
        loss_cfg,
        hp,
        ar_cfg,
        *,
        rollout_steps,
        epoch,
        backward=False,
        loss_scale=1.0,
        precision=None,
    ):
        return compute_stage0_batch_loss(
            net,
            batch,
            normalizers,
            criterion,
            loss_cfg,
            hp,
            ar_cfg,
            rollout_steps=rollout_steps,
            epoch=epoch,
            data_cfg=data_cfg_ref,
            backward=backward,
            loss_scale=loss_scale,
            precision=precision,
        )

    pretrain_train._compute_batch_loss = _stage0_batch_loss
    pretrain_train.device = ctx.device

    import scripts.metric.runner as metric_runner
    from scripts.finetune.stage0.eval_val import run_stage0_rollout_metric_eval

    metric_runner.run_rollout_metric_eval = run_stage0_rollout_metric_eval

    train_loop(
        config,
        train_loader,
        val_loader,
        net,
        normalizers,
        criterion,
        resume_path=resume_path,
        training_ctx=ctx,
        train_sampler=train_sampler,
    )
    if ctx.is_main:
        print(finished_message, flush=True)


def default_config_path(env_var: str, default_relative: str) -> Path:
    return Path(os.environ.get(env_var, REPO_ROOT / default_relative))
