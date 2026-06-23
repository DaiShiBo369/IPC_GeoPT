"""Shared checkpoint loading and autoregressive rollout for pseudo-pretrain eval/vis."""

from __future__ import annotations

import os
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.model_factory import get_model  # noqa: E402
from scripts.pretrain.checkpoint import (  # noqa: E402
    load_pretrain_into_transolver,
    resolve_checkpoint_path,
)
from scripts.pretrain.compare_config import merge_hyperparameter_from_checkpoint  # noqa: E402
from scripts.pretrain.features import (  # noqa: E402
    FX_DIM,
    INPUT_DEFORMABLE_DIM,
    LOAD_DIM,
    MODEL_OUT_DIM,
    OUTPUT_DIM,
    build_deformable_features,
    build_load_features,
    canonicalize_rollout,
    deform_load_to_pos_fx,
    extract_material_logs,
)
from scripts.pretrain.manifest import (  # noqa: E402
    RolloutRef,
    list_mesh_variant_refs,
    resolve_train_val_refs,
)
from scripts.pretrain.normalizers import Normalizer  # noqa: E402
from scripts.pretrain.static_edges import resolve_edge_index, subsample_edge_index, to_edge_index_e2  # noqa: E402

try:
    import toml
except ModuleNotFoundError:
    toml = None
    import tomllib


def load_toml(path: Path) -> dict:
    if toml is not None:
        with path.open("r", encoding="utf-8") as f:
            return toml.load(f)
    with path.open("rb") as f:
        return tomllib.load(f)


def resolve_config(config_path: Path | None = None) -> dict:
    path = Path(
        config_path
        or os.environ.get(
            "GEOPT_PRETRAIN_CONFIG",
            REPO_ROOT / "scripts/pretrain/configs/pseudo_pretrain_dense_field.toml",
        )
    )
    config = load_toml(path)
    config.setdefault("pretrain", {})
    config["pretrain"].setdefault("model_name", config.get("model_name", "Transolver"))
    config["pretrain"].setdefault("version", config.get("version", "pretrain_v1"))
    config["pretrain"].setdefault("assets_root", "./results/pseudo_pretrain_dense_field/assets")
    assets_root = Path(config["pretrain"]["assets_root"])
    if not assets_root.is_absolute():
        assets_root = REPO_ROOT / assets_root
    config["pretrain"]["assets_root"] = str(assets_root)
    return config


def build_transolver_args(transolver_cfg: dict) -> Namespace:
    cfg = dict(transolver_cfg)
    cfg.setdefault("fun_dim", FX_DIM)
    cfg.setdefault("space_dim", 3)
    cfg.setdefault("out_dim", MODEL_OUT_DIM)
    cfg.setdefault("model", "Transolver")
    cfg.setdefault("unified_pos", False)
    cfg.setdefault("shapelist", None)
    if isinstance(cfg.get("checkpoint"), bool):
        cfg["checkpoint"] = int(cfg["checkpoint"])
    return Namespace(**cfg)


def build_normalizers(device: torch.device) -> dict:
    normalizers = {"points": {}, "edges": {}}
    normalizers["points"]["current_deformable_0"] = Normalizer(
        size=INPUT_DEFORMABLE_DIM,
        name="current_deformable_0",
        device=str(device),
    )
    normalizers["points"]["load_0"] = Normalizer(
        size=LOAD_DIM,
        name="load_0",
        device=str(device),
    )
    normalizers["points"]["target_deformable_0"] = Normalizer(
        size=MODEL_OUT_DIM,
        name="target_deformable_0",
        device=str(device),
    )
    normalizers["edges"]["current_deformable_0"] = Normalizer(
        size=1,
        name="current_deformable_0_edges",
        device=str(device),
    )
    return normalizers


def load_saved_normalizers(
    assets_root: Path,
    model_name: str,
    version: str,
    device: torch.device,
) -> dict:
    normalizers = build_normalizers(device)
    norm_dir = assets_root / "normalizers"
    for group, items in normalizers.items():
        for key, norm in items.items():
            path = norm_dir / f"{model_name}_pretrain_{group}_{key}_{version}.pth"
            if not path.is_file():
                raise FileNotFoundError(f"normalizer not found: {path}")
            norm.load_variable(path)
    return normalizers


def normalize_pos_fx(
    pos: torch.Tensor,
    fx: torch.Tensor,
    normalizers: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    deform_equiv = torch.cat((pos, fx[..., :10]), dim=-1)
    load_equiv = fx[..., 10:]
    n_deform = normalizers["points"]["current_deformable_0"](deform_equiv)
    n_load = normalizers["points"]["load_0"](load_equiv)
    n_pos = n_deform[..., :3]
    n_fx = torch.cat((n_deform[..., 3:], n_load), dim=-1)
    return n_pos, n_fx


def forward_acc(
    net: torch.nn.Module,
    deform: torch.Tensor,
    load: torch.Tensor,
    normalizers: dict,
) -> torch.Tensor:
    pos, fx = deform_load_to_pos_fx(deform, load)
    n_pos, n_fx = normalize_pos_fx(pos, fx, normalizers)
    out = net(n_pos, n_fx)
    pred_full = normalizers["points"]["target_deformable_0"].inverse(out)
    return pred_full[..., :OUTPUT_DIM]


from scripts.pretrain.kinematics import integrate_state  # noqa: E402

update_state = integrate_state


def load_rollout_pt(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def prepare_rollout_tensors(
    data: dict[str, Any],
    *,
    point_sample_num: int | None = None,
    seed: int = 0,
    index: int = 0,
    rollout_id: int = 0,
    edge_knn_k: int = 0,
) -> dict[str, Any]:
    x = data["x"].float()
    v = data["v"].float()
    a = data["a"].float()
    x_rest = data["x_rest"].float()
    f_ext = data["f_ext_schedule"].float()
    dense_w = data["dense_field_weight"].float()
    edge_index = data["edge_index"].long()
    material = data.get("material", {})
    meta = dict(data.get("meta", {}))

    x, v, a, x_rest, f_ext, scale = canonicalize_rollout(x, v, a, x_rest, f_ext)

    vert_idx = None
    if point_sample_num is not None and point_sample_num > 0 and point_sample_num < x.shape[1]:
        g = torch.Generator()
        g.manual_seed(seed + index + rollout_id * 17)
        from scripts.pretrain.static_edges import subsample_vertex_indices

        vert_idx = subsample_vertex_indices(x.shape[1], point_sample_num, g)

        def _take_vert(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.ndim == 3:
                return tensor[:, vert_idx]
            if tensor.ndim == 2:
                return tensor[vert_idx]
            if tensor.ndim == 1:
                return tensor[vert_idx]
            return tensor

        x = _take_vert(x)
        v = _take_vert(v)
        a = _take_vert(a)
        f_ext = _take_vert(f_ext)
        dense_w = _take_vert(dense_w)
        x_rest = _take_vert(x_rest.unsqueeze(0)).squeeze(0)
        static_edges = subsample_edge_index(edge_index, vert_idx, num_vertices=data["x"].shape[1])
        edge_index = resolve_edge_index(static_edges, x_rest, knn_k=edge_knn_k)
    else:
        edge_index = resolve_edge_index(
            subsample_edge_index(edge_index, torch.arange(x.shape[1]), num_vertices=x.shape[1]),
            x_rest,
            knn_k=edge_knn_k,
        )

    log_k, log_c, mass, dt = extract_material_logs(material, meta)
    edge_index = to_edge_index_e2(edge_index)
    return {
        "x": x,
        "v": v,
        "a": a,
        "x_rest": x_rest,
        "f_ext": f_ext,
        "dense_w": dense_w,
        "edge_index": edge_index,
        "meta": meta,
        "material": material,
        "log_k": log_k,
        "log_c": log_c,
        "mass": mass,
        "dt": dt,
        "scale": scale,
        "vert_idx": vert_idx,
    }


def build_state_at_step(pack: dict[str, Any], t: int) -> torch.Tensor:
    return build_deformable_features(
        pack["x"][t],
        pack["v"][t],
        log_stiffness=pack["log_k"],
        log_damping=pack["log_c"],
        mass=pack["mass"],
        dt=pack["dt"],
    )


def build_load_at_step(pack: dict[str, Any], t: int) -> torch.Tensor:
    return build_load_features(
        pack["f_ext"][t],
        pack["dense_w"],
        pack["meta"],
        log_stiffness=pack["log_k"],
        log_damping=pack["log_c"],
        dt=pack["dt"],
        mass=pack["mass"],
    )


@torch.no_grad()
def autoregressive_positions(
    net: torch.nn.Module,
    pack: dict[str, Any],
    normalizers: dict,
    *,
    start_t: int = 0,
    num_steps: int | None = None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(pred_x, gt_x)`` with shape ``(T, N, 3)`` including the start frame."""
    pred_x, gt_x, _, _ = autoregressive_trajectory(
        net,
        pack,
        normalizers,
        start_t=start_t,
        num_steps=num_steps,
        device=device,
    )
    return pred_x, gt_x


@torch.no_grad()
def autoregressive_trajectory(
    net: torch.nn.Module,
    pack: dict[str, Any],
    normalizers: dict,
    *,
    start_t: int = 0,
    num_steps: int | None = None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(pred_x, gt_x, pred_v, gt_v)`` each ``(T, N, 3)`` on *device*."""
    net.eval()
    x = pack["x"].to(device, non_blocking=True)
    v = pack["v"].to(device, non_blocking=True)
    t_end = x.shape[0] - 1
    if num_steps is None:
        num_steps = t_end - start_t
    num_steps = min(num_steps, t_end - start_t)

    state = build_state_at_step(pack, start_t).to(device, non_blocking=True)
    loads = torch.stack(
        [build_load_at_step(pack, start_t + step) for step in range(num_steps)],
        dim=0,
    ).to(device, non_blocking=True)

    pred_positions = [state[..., :3]]
    pred_velocities = [state[..., 3:6]]
    gt_positions = [x[start_t]]
    gt_velocities = [v[start_t]]

    for step in range(num_steps):
        t = start_t + step
        load = loads[step : step + 1]
        pred_acc = forward_acc(net, state.unsqueeze(0), load, normalizers)
        state = update_state(state, pred_acc[0])
        pred_positions.append(state[..., :3])
        pred_velocities.append(state[..., 3:6])
        gt_positions.append(x[t + 1])
        gt_velocities.append(v[t + 1])

    return (
        torch.stack(pred_positions, dim=0),
        torch.stack(gt_positions, dim=0),
        torch.stack(pred_velocities, dim=0),
        torch.stack(gt_velocities, dim=0),
    )


def load_model_bundle(
    config: dict,
    *,
    checkpoint_path: Path | None = None,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict, dict, Path]:
    hp = config["pretrain"]["hyperparameter"]
    transolver_cfg = config["pretrain"]["transolver"]
    assets_root = Path(config["pretrain"]["assets_root"])
    model_name = config["pretrain"]["model_name"]
    version = config["pretrain"]["version"]

    if device is None:
        from scripts.pretrain.multi_gpu import apply_gpu_config

        apply_gpu_config(hp)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if checkpoint_path is None:
        checkpoint_path = resolve_checkpoint_path(assets_root, model_name, version)
    else:
        checkpoint_path = resolve_checkpoint_path(
            assets_root, model_name, version, checkpoint_path=checkpoint_path
        )

    net = get_model(build_transolver_args(transolver_cfg)).to(device)
    load_pretrain_into_transolver(net, str(checkpoint_path), map_location=device)
    normalizers = load_saved_normalizers(assets_root, model_name, version, device)
    hp = merge_hyperparameter_from_checkpoint(dict(hp), checkpoint_path)
    return net, normalizers, hp, checkpoint_path


def list_val_rollout_refs(config: dict, variant: dict[str, Any] | None = None) -> list[RolloutRef]:
    data_cfg = config["pretrain"]["data"]
    anchor = Path(data_cfg.get("_config_anchor", Path.cwd()))
    if variant is not None:
        return list_mesh_variant_refs(data_cfg, variant, anchor=anchor)
    seed = int(config["pretrain"]["hyperparameter"].get("seed", 42))
    _train, val_refs, _summary = resolve_train_val_refs(data_cfg, seed=seed)
    return val_refs
