"""Parse selectable pretrain loss terms and weights from TOML."""

from __future__ import annotations

from scripts.pretrain.kinematics import RELATIVE_LOSS_EPS

LOSS_NAMES = ("acc", "pos", "strain", "edge", "rollout", "penetration", "ccd")

DEFAULT_WEIGHTS: dict[str, float] = {
    "acc": 1.0,
    "pos": 0.1,
    "strain": 0.05,
    "edge": 0.0,
    "rollout": 0.1,
    "penetration": 0.05,
    "ccd": 0.0,
}

DEFAULT_ENABLED: tuple[str, ...] = ("acc", "pos", "strain")


def parse_loss_config(pretrain_cfg: dict) -> dict:
    """
    Return ``{"enabled": [...], "weights": {name: float}}``.

    ``[pretrain.loss]`` controls active terms; ``[pretrain.loss.weights]`` sets coefficients.
    Legacy ``[pretrain.hyperparameter]`` keys are used only when absent from ``loss.weights``.
    """
    loss_cfg = pretrain_cfg.get("loss") or {}
    weights_cfg = dict(loss_cfg.get("weights") or {})
    weights = dict(DEFAULT_WEIGHTS)
    weights.update({k: float(v) for k, v in weights_cfg.items()})

    hp = pretrain_cfg.get("hyperparameter") or {}
    legacy_map = {
        "edge": "edge_loss_weight",
        "pos": "position_loss_weight",
        "rollout": "rollout_loss_weight",
    }
    for name, hp_key in legacy_map.items():
        if name not in weights_cfg and hp_key in hp:
            weights[name] = float(hp[hp_key])

    enabled = list(loss_cfg.get("enabled", DEFAULT_ENABLED))
    enabled_set = set(enabled)
    enabled_set.add("acc")

    for name in LOSS_NAMES:
        if name != "acc" and name not in enabled_set:
            weights[name] = 0.0

    active_enabled = [n for n in LOSS_NAMES if n in enabled_set and (n == "acc" or weights.get(n, 0.0) > 0.0)]
    if "acc" not in active_enabled:
        active_enabled.insert(0, "acc")

    ccd_cfg = loss_cfg.get("ccd") or {}
    pose_cfg = loss_cfg.get("pose") or {}
    pos_mode = str(loss_cfg.get("pos_mode") or pose_cfg.get("mode", "absolute"))
    pos_rel_eps = float(
        loss_cfg.get("pos_rel_eps", pose_cfg.get("rel_eps", RELATIVE_LOSS_EPS))
    )
    pos_abs_floor = float(loss_cfg.get("pos_abs_floor", pose_cfg.get("abs_floor", 1.0)))
    pos_abs_weight = float(
        loss_cfg.get("pos_abs_weight", pose_cfg.get("abs_weight", 1.0))
    )
    out: dict = {
        "enabled": active_enabled,
        "weights": weights,
        "pos_mode": pos_mode,
        "pos_rel_eps": pos_rel_eps,
        "pos_abs_floor": pos_abs_floor,
        "pos_abs_weight": pos_abs_weight,
        "ccd": {
            "pos_weight": float(ccd_cfg.get("pos_weight", 1.0)),
            "acc_weight": float(ccd_cfg.get("acc_weight", 1.0)),
        },
    }
    return out


def loss_weight(loss_cfg: dict, name: str) -> float:
    return float(loss_cfg["weights"].get(name, 0.0))


def is_loss_enabled(loss_cfg: dict, name: str) -> bool:
    return name in loss_cfg["enabled"] and loss_weight(loss_cfg, name) > 0.0


def format_loss_summary(loss_cfg: dict) -> str:
    parts = [f"{name}={loss_weight(loss_cfg, name):g}" for name in LOSS_NAMES]
    pos_mode = loss_cfg.get("pos_mode", "absolute")
    pos_detail = f" pos_mode={pos_mode}"
    if pos_mode in ("absolute", "hybrid"):
        pos_detail += f" abs_floor={loss_cfg.get('pos_abs_floor', 1.0):g}"
    if pos_mode in ("relative", "hybrid"):
        pos_detail += f" rel_eps={loss_cfg.get('pos_rel_eps', RELATIVE_LOSS_EPS):g}"
    if pos_mode == "hybrid":
        pos_detail += f" abs_weight={loss_cfg.get('pos_abs_weight', 1.0):g}"
    return f"enabled={loss_cfg['enabled']} weights({', '.join(parts)}){pos_detail}"
