"""Distributed training runtime: DDP launch, dataloaders, and model wrapping."""

from __future__ import annotations

import os
import socket
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler


def _warn_deprecated(hyperparameter: dict) -> None:
    if "device" in hyperparameter and "gpu_ids" not in hyperparameter:
        print(
            "Warning: hyperparameter.device is deprecated; use gpu_ids = [physical_id] instead.",
            flush=True,
        )
    if "multi_gpu" in hyperparameter:
        print(
            "Warning: hyperparameter.multi_gpu is deprecated; "
            "multi-GPU training uses DDP via training_runtime.launch_training.",
            flush=True,
        )


def parse_physical_gpu_ids(
    hyperparameter: dict,
    *,
    override: str | int | list[int] | None = None,
) -> list[int]:
    """Physical GPU indices from config or CLI override (e.g. DEVICE=cuda:3 → 3)."""
    if override is not None:
        if isinstance(override, str):
            s = override.strip()
            if s.startswith("cuda:"):
                return [int(s.split(":", 1)[1])]
            if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
                return [int(s)]
            raise ValueError(f"cannot parse GPU override: {override!r}")
        if isinstance(override, int):
            return [override]
        return [int(i) for i in override]

    if "gpu_ids" in hyperparameter:
        return [int(i) for i in hyperparameter["gpu_ids"]]

    device = hyperparameter.get("device", "cuda:0")
    if isinstance(device, str) and device.startswith("cuda:"):
        return [int(device.split(":", 1)[1])]
    return [0]


def apply_gpu_config(
    hyperparameter: dict,
    *,
    override: str | int | list[int] | None = None,
) -> list[int]:
    """
    Set ``CUDA_VISIBLE_DEVICES`` from physical ``gpu_ids`` (must run before first CUDA use).
    Returns the physical id list that was applied.
    """
    _warn_deprecated(hyperparameter)
    physical = parse_physical_gpu_ids(hyperparameter, override=override)
    if not physical:
        raise ValueError("gpu_ids must not be empty")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in physical)
    print(
        f"GPU config: physical gpu_ids={physical} → CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}",
        flush=True,
    )
    return physical


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def unwrap_module(net: nn.Module) -> nn.Module:
    """Return the underlying module from DDP / legacy DataParallel wrappers."""
    if isinstance(net, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
        return net.module
    return net


@dataclass(frozen=True)
class TrainingContext:
    """Process-local training context (single-GPU or one DDP rank)."""

    device: torch.device
    rank: int
    local_rank: int
    world_size: int
    physical_gpu_ids: tuple[int, ...]
    distributed: bool

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @classmethod
    def single(cls, physical_gpu_ids: list[int]) -> TrainingContext:
        if torch.cuda.is_available() and physical_gpu_ids:
            return cls(
                device=torch.device("cuda:0"),
                rank=0,
                local_rank=0,
                world_size=1,
                physical_gpu_ids=tuple(physical_gpu_ids),
                distributed=False,
            )
        return cls(
            device=torch.device("cpu"),
            rank=0,
            local_rank=0,
            world_size=1,
            physical_gpu_ids=tuple(physical_gpu_ids),
            distributed=False,
        )

    def barrier(self) -> None:
        if self.distributed and dist.is_initialized():
            dist.barrier()

    def print_main(self, message: str) -> None:
        if self.is_main:
            print(message, flush=True)


def launch_training(main_fn: Callable[[TrainingContext], None], hyperparameter: dict) -> None:
    """
    Run ``main_fn(ctx)`` on one or more GPUs.

    - 0–1 visible GPUs: single process
    - 2+ visible GPUs: ``torch.multiprocessing.spawn`` + NCCL DDP
    """
    physical = apply_gpu_config(hyperparameter)
    n_gpus = len(physical) if torch.cuda.is_available() else 0

    if n_gpus <= 1:
        main_fn(TrainingContext.single(physical))
        return

    if dist.is_initialized():
        main_fn(_context_from_env(physical))
        return

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_find_free_port()))

    import torch.multiprocessing as mp

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    mp.spawn(
        _distributed_worker,
        args=(main_fn, physical),
        nprocs=n_gpus,
        join=True,
    )


def _context_from_env(physical: list[int]) -> TrainingContext:
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    return TrainingContext(
        device=torch.device(f"cuda:{local_rank}"),
        rank=rank,
        local_rank=local_rank,
        world_size=dist.get_world_size(),
        physical_gpu_ids=tuple(physical),
        distributed=True,
    )


def _distributed_worker(local_rank: int, main_fn: Callable[[TrainingContext], None], physical: list[int]) -> None:
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=local_rank,
        world_size=len(physical),
    )
    ctx = TrainingContext(
        device=torch.device(f"cuda:{local_rank}"),
        rank=local_rank,
        local_rank=local_rank,
        world_size=len(physical),
        physical_gpu_ids=tuple(physical),
        distributed=True,
    )
    try:
        main_fn(ctx)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def resolve_per_gpu_batch_size(hyperparameter: dict, ctx: TrainingContext) -> int:
    """``batch_size`` in TOML is per-GPU under DDP."""
    batch_size = max(1, int(hyperparameter.get("batch_size", 1)))
    if ctx.distributed and batch_size < ctx.world_size:
        ctx.print_main(
            f"Warning: batch_size={batch_size} is per-GPU; "
            f"global batch={batch_size * ctx.world_size}."
        )
    return batch_size


def build_train_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    collate_fn: Callable,
    ctx: TrainingContext,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int | None = 2,
) -> tuple[DataLoader, DistributedSampler | None]:
    sampler: DistributedSampler | None = None
    shuffle = True
    if ctx.distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=ctx.world_size,
            rank=ctx.rank,
            shuffle=True,
            drop_last=False,
        )
        shuffle = False

    loader_kwargs: dict[str, Any] = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
    )
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)

    return DataLoader(**loader_kwargs), sampler


def build_eval_dataloader(
    dataset: Dataset,
    *,
    collate_fn: Callable,
    ctx: TrainingContext,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int | None = 2,
) -> DataLoader:
    sampler: DistributedSampler | None = None
    if ctx.distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=ctx.world_size,
            rank=ctx.rank,
            shuffle=False,
            drop_last=False,
        )

    loader_kwargs: dict[str, Any] = dict(
        dataset=dataset,
        batch_size=1,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
    )
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)

    return DataLoader(**loader_kwargs)


def wrap_model_for_training(net: nn.Module, ctx: TrainingContext) -> nn.Module:
    net = net.to(ctx.device)
    if not ctx.distributed:
        return net
    return nn.parallel.DistributedDataParallel(
        net,
        device_ids=[ctx.local_rank],
        output_device=ctx.local_rank,
        find_unused_parameters=False,
    )


def maybe_compile_model(net: nn.Module, hyperparameter: dict) -> nn.Module:
    if not bool(hyperparameter.get("torch_compile", False)):
        return net
    if not hasattr(torch, "compile"):
        print("Warning: torch.compile unavailable in this PyTorch build.", flush=True)
        return net
    print("torch.compile enabled.", flush=True)
    return torch.compile(net)  # type: ignore[return-value]


def format_training_backend_log(ctx: TrainingContext) -> str:
    if ctx.distributed:
        return (
            f"DDP world_size={ctx.world_size} rank={ctx.rank} "
            f"physical_gpu_ids={list(ctx.physical_gpu_ids)}"
        )
    return f"single device={ctx.device} physical_gpu_ids={list(ctx.physical_gpu_ids)}"


def resolve_eval_devices(hyperparameter: dict, *, override: str | int | list[int] | None = None) -> tuple[str, list[int]]:
    """Single-process eval/export: set visible GPUs without spawning DDP."""
    physical = apply_gpu_config(hyperparameter, override=override)
    if torch.cuda.is_available():
        return "cuda:0", physical
    return "cpu", physical
