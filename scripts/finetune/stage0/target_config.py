"""Target selection and AR curriculum config for stage0 finetune."""

from __future__ import annotations

TARGET_MODE_CLOTH_ONLY = "cloth_only_baseline"
TARGET_MODE_DYNAMIC = "dynamic_body"


def parse_target_mode(data_cfg: dict) -> str:
    """
    ``cloth_only_baseline``: legacy cloth-only prediction (baseline checkpoint behavior).
    ``dynamic_body``: every active cloth + volume body may be the AR target.
    """
    mode = str(data_cfg.get("target_mode", TARGET_MODE_DYNAMIC))
    if mode not in (TARGET_MODE_CLOTH_ONLY, TARGET_MODE_DYNAMIC):
        raise ValueError(f"unknown target_mode={mode!r}")
    return mode


def expand_val_targets(data_cfg: dict) -> bool:
    if "expand_val_dynamic_bodies" in data_cfg:
        return bool(data_cfg["expand_val_dynamic_bodies"])
    return bool(data_cfg.get("expand_val_cloth_slots", True))


def expand_train_targets(data_cfg: dict) -> bool:
    """Enumerate every active dynamic body as a train sample (more steps/epoch)."""
    return bool(data_cfg.get("expand_train_dynamic_bodies", True))


def parse_volume_strain_cfg(data_cfg: dict, loss_cfg: dict | None = None) -> dict:
    """Volume strain: masked by default; optional down-weight instead of full disable."""
    loss_cfg = loss_cfg or {}
    weights = (loss_cfg.get("weights") or {})
    masked = bool(data_cfg.get("volume_strain_masked", True))
    weight = float(data_cfg.get("volume_strain_weight", weights.get("volume_strain", 0.0)))
    if masked and weight <= 0.0:
        weight = 0.0
    return {"masked": masked and weight <= 0.0, "weight": weight}


def parse_contact_sampling_cfg(data_cfg: dict) -> dict:
    return {
        "contact_rich_oversample": float(data_cfg.get("contact_rich_oversample", 1.0)),
        "contact_band_gap_scale": float(data_cfg.get("contact_band_gap_scale", 2.0)),
    }


def parse_scheduled_sampling_cfg(data_cfg: dict, hp: dict) -> dict:
    """
    Scheduled sampling: during AR, inject GT state between steps with probability ``tf_ratio``.

    When disabled, AR state advances purely from model integration (unless DCCL is on).
    """
    ar_warmup = int(hp.get("ar_warmup_epochs", 0))
    enabled = bool(data_cfg.get("scheduled_sampling", False))
    end_ratio = float(data_cfg.get("teacher_forcing_ratio", 1.0))
    start_ratio = float(data_cfg.get("teacher_forcing_ratio_start", 1.0))
    t0 = int(data_cfg.get("teacher_forcing_anneal_start_epoch", ar_warmup))
    duration = max(1, int(data_cfg.get("teacher_forcing_anneal_epochs", ar_warmup or 1)))
    return {
        "enabled": enabled,
        "teacher_forcing_ratio_end": end_ratio,
        "teacher_forcing_ratio_start": start_ratio,
        "teacher_forcing_anneal_start_epoch": t0,
        "teacher_forcing_anneal_epochs": duration,
    }


def teacher_forcing_ratio_at_epoch(epoch: int, ss_cfg: dict) -> float:
    """Linear anneal of GT-state injection probability (1.0 = always GT, 0.0 = always pred)."""
    if not ss_cfg.get("enabled", False):
        return 0.0
    start = float(ss_cfg["teacher_forcing_ratio_start"])
    end = float(ss_cfg["teacher_forcing_ratio_end"])
    t0 = int(ss_cfg["teacher_forcing_anneal_start_epoch"])
    duration = max(1, int(ss_cfg["teacher_forcing_anneal_epochs"]))
    if epoch < t0:
        return start
    if epoch >= t0 + duration:
        return end
    progress = (epoch - t0) / duration
    return start + (end - start) * progress


def merge_stage0_ar_cfg(ar_cfg: dict, data_cfg: dict, hp: dict, *, epoch: int) -> dict:
    """Inject stage0 scheduled-sampling fields into the pretrain AR config dict."""
    out = dict(ar_cfg)
    ss = parse_scheduled_sampling_cfg(data_cfg, hp)
    out["scheduled_sampling"] = ss["enabled"]
    out["teacher_forcing_ratio"] = teacher_forcing_ratio_at_epoch(epoch, ss)
    return out


def format_ar_training_log(data_cfg: dict, hp: dict, *, epoch: int = 0) -> str:
    ss = parse_scheduled_sampling_cfg(data_cfg, hp)
    cs = parse_contact_sampling_cfg(data_cfg)
    tf = teacher_forcing_ratio_at_epoch(epoch, ss)
    ctx = str(data_cfg.get("rollout_context_mode", data_cfg.get("eval_rollout_context", "gt_pin")))
    return " ".join(
        [
            f"rollout_train_steps={int(hp.get('rollout_train_steps', 8))}",
            f"rollout_context={ctx}",
            f"scheduled_sampling={'on' if ss['enabled'] else 'off'}",
            f"tf_ratio={tf:.3f}",
            f"contact_oversample={cs['contact_rich_oversample']:.2f}",
            f"contact_band={cs['contact_band_gap_scale']:.2f}x gap_scale",
        ]
    )


def format_sampling_log(data_cfg: dict, hp: dict, *, epoch: int = 0) -> str:
    return format_ar_training_log(data_cfg, hp, epoch=epoch)
