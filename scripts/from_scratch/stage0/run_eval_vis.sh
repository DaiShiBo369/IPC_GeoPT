#!/usr/bin/env bash
# Eval + metrics table + GIFs for stage0 from-scratch test scenes.
#
# Pipeline order: [1] loss curve → [2] metrics → [3] summary → [4] GIF
#
# Usage:
#   DEVICE=cuda:0 bash scripts/from_scratch/stage0/run_eval_vis.sh
#   VARIANT=stage0_0003 DEVICE=cuda:0 bash scripts/from_scratch/stage0/run_eval_vis.sh
#   DEVICE=cuda:0 bash scripts/from_scratch/stage0/run_eval_vis.sh --skip-vis
#   DEVICE=cuda:0 bash scripts/from_scratch/stage0/run_eval_vis.sh --skip-eval --viz-mode target
#   SKIP_LOSS=1 DEVICE=cuda:0 bash scripts/from_scratch/stage0/run_eval_vis.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEOPT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${GEOPT_ROOT}"

CONFIG="${GEOPT_FROM_SCRATCH_EVAL_CONFIG:-${GEOPT_ROOT}/scripts/from_scratch/stage0/configs/stage0_meshground_eval.toml}"
DEVICE="${DEVICE:-}"
CHECKPOINT="${CHECKPOINT:-}"
VARIANT="${VARIANT:-}"
PYTHON="${PYTHON:-python}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-geopt}"
export GEOPT_FROM_SCRATCH_EVAL_CONFIG="${CONFIG}"
export GEOPT_FINETUNE_EVAL_CONFIG="${CONFIG}"

SKIP_EVAL="${SKIP_EVAL:-0}"
SKIP_VIS="${SKIP_VIS:-0}"
SKIP_LOSS="${SKIP_LOSS:-0}"
user_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-eval) SKIP_EVAL=1; shift ;;
    --skip-vis) SKIP_VIS=1; shift ;;
    --skip-loss) SKIP_LOSS=1; shift ;;
    --) shift; user_args+=("$@"); break ;;
    *) user_args+=("$1"); shift ;;
  esac
done

read -r ASSETS_ROOT TEST_K STEP_DIR VERSION TRAIN_LOG FULL_MESH EXPORT_GIF LOSS_CURVE_ENABLED LOSS_SCALE CKPT_PATH VARIANT_LIST <<<"$("${PYTHON}" - "${CONFIG}" "${GEOPT_ROOT}" "${VARIANT}" "${ROLLOUT_STEPS:-}" "${CHECKPOINT:-}" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[2])
from scripts.finetune.stage0.checkpoint import resolve_finetune_checkpoint
from scripts.finetune.stage0.eval_config import (
    default_test_rollout_steps,
    eval_export_gif,
    eval_loss_curve_enabled,
    eval_loss_curve_scale,
    eval_viz_mode,
    finetune_log_path,
    gif_val_rollout_dir,
    load_stage0_eval_config,
)
from scripts.metric.config import parse_metric_config

cfg, variants = load_stage0_eval_config(
    Path(sys.argv[1]),
    repo_root=Path(sys.argv[2]),
    variant_name=(sys.argv[3] or None),
)
assets = Path(cfg["pretrain"]["assets_root"])
test_k = default_test_rollout_steps(cfg, None)
rol = int(sys.argv[4]) if sys.argv[4] else test_k
version = cfg["pretrain"]["version"]
step_dir = gif_val_rollout_dir(rol, version, eval_viz_mode(cfg))
train_log = finetune_log_path(cfg)
full_mesh = parse_metric_config(cfg["pretrain"])["full_mesh"]
export_gif = eval_export_gif(cfg)
loss_curve_enabled = eval_loss_curve_enabled(cfg)
loss_scale = eval_loss_curve_scale(cfg)
ckpt_override = sys.argv[5] or None
ckpt_path = resolve_finetune_checkpoint(
    cfg,
    checkpoint_path=Path(ckpt_override) if ckpt_override else None,
)
print(
    assets, test_k, step_dir, version, train_log,
    int(full_mesh),
    int(export_gif),
    int(loss_curve_enabled),
    loss_scale,
    ckpt_path,
    " ".join(v["name"] for v in variants),
)
PY
)"

ROLLOUT_STEPS="${ROLLOUT_STEPS:-${TEST_K}}"
OUT_DIR="${OUT_DIR:-${ASSETS_ROOT}/gif_val/${STEP_DIR}}"
RESULTS_DIR="${OUT_DIR}/results"
mkdir -p "${OUT_DIR}" "${RESULTS_DIR}"

echo "=== GeoPT stage0 from-scratch eval bundle ==="
echo "config:        ${CONFIG}"
echo "version:       ${VERSION}"
echo "checkpoint:    ${CKPT_PATH}"
echo "test_K:        ${ROLLOUT_STEPS}"
echo "full_mesh:     ${FULL_MESH}"
echo "export_gif:    ${EXPORT_GIF}"
echo "loss_curve:    enabled=${LOSS_CURVE_ENABLED} scale=${LOSS_SCALE}"
echo "skip_loss:     ${SKIP_LOSS}"
echo "skip_eval:     ${SKIP_EVAL}"
echo "skip_vis:      ${SKIP_VIS}"
echo "test_scenes:   ${VARIANT_LIST}"
echo "out_dir:       ${OUT_DIR}"
echo "results_dir:   ${RESULTS_DIR}"

common_extra=(--out-dir "${OUT_DIR}" --rollout-steps "${ROLLOUT_STEPS}")
gif_extra=(--out-dir "${OUT_DIR}" --rollout-steps "${ROLLOUT_STEPS}" --fps 8)
if [[ -n "${CHECKPOINT}" ]]; then
  common_extra+=(--checkpoint "${CHECKPOINT}")
  gif_extra+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${DEVICE}" ]]; then
  common_extra+=(--device "${DEVICE}")
  gif_extra+=(--device "${DEVICE}")
fi
if [[ -n "${VARIANT}" ]]; then
  common_extra+=(--variant "${VARIANT}")
  gif_extra+=(--variant "${VARIANT}")
fi

echo "--- [1/4] loss curve (${VERSION}, scale=${LOSS_SCALE}) ---"
if [[ "${SKIP_LOSS}" == "1" ]]; then
  echo "skipped (--skip-loss or SKIP_LOSS=1)"
elif [[ "${LOSS_CURVE_ENABLED}" != "1" ]]; then
  echo "skipped ([eval.loss_curve].enabled=false)"
elif [[ -f "${TRAIN_LOG}" ]]; then
  bash "${GEOPT_ROOT}/scripts/pretrain/plot_loss.sh" \
    --self "${TRAIN_LOG}" \
    --label "${VERSION}" \
    --scale "${LOSS_SCALE}" \
    --out-png "${RESULTS_DIR}/loss_curve.png" \
    --out-json "${RESULTS_DIR}/loss_curve.json"
else
  echo "WARN: missing training log ${TRAIN_LOG}"
fi

echo "--- [2/4] test metrics (all scenes) ---"
if [[ "${SKIP_EVAL}" == "1" ]]; then
  echo "skipped (--skip-eval or SKIP_EVAL=1)"
else
  bash "${SCRIPT_DIR}/eval_val.sh" "${common_extra[@]}" "${user_args[@]}"
fi

echo "--- [3/4] compare summary + metrics table ---"
if [[ "${SKIP_EVAL}" == "1" ]]; then
  echo "skipped (--skip-eval or SKIP_EVAL=1)"
else
  "${PYTHON}" -u scripts/finetune/stage0/compare_summary.py \
    --config "${CONFIG}" \
    --out-dir "${OUT_DIR}" \
    --rollout-steps "${ROLLOUT_STEPS}"
fi

echo "--- [4/4] test GIFs (all scenes) ---"
if [[ "${SKIP_VIS}" == "1" ]]; then
  echo "skipped (--skip-vis or SKIP_VIS=1)"
elif [[ "${EXPORT_GIF}" == "1" ]]; then
  bash "${SCRIPT_DIR}/export_gif.sh" "${gif_extra[@]}" "${user_args[@]}"
else
  echo "skipped ([eval].export_gif=false; override with EXPORT_GIF=1)"
fi

echo "done → ${OUT_DIR} (metrics under ${RESULTS_DIR}/)"
