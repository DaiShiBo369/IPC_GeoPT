#!/usr/bin/env bash
# Eval + GIFs for each mesh group in [[variants]] (val seqs + optional train seqs).
#
# Usage:
#   DEVICE=cuda:0 bash scripts/pretrain/run_eval_vis.sh
#   VARIANT=test_n17 DEVICE=cuda:0 bash scripts/pretrain/run_eval_vis.sh
#   VERSION=pretrain_v4 DEVICE=cuda:0 bash scripts/pretrain/run_eval_vis.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEOPT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${GEOPT_ROOT}"

CONFIG="${GEOPT_PRETRAIN_CONFIG:-${GEOPT_ROOT}/scripts/pretrain/configs/pseudo_pretrain_eval.toml}"
DEVICE="${DEVICE:-}"
CHECKPOINT="${CHECKPOINT:-}"
VARIANT="${VARIANT:-}"
PYTHON="${PYTHON:-python}"
# Use conda env packages only (avoid ~/.local matplotlib vs conda numpy mismatch).
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-geopt}"
export GEOPT_PRETRAIN_CONFIG="${CONFIG}"

read -r ASSETS_ROOT TEST_K STEP_DIR VERSION GEOPT_LOG UNISOMA_LOG FULL_MESH EXPORT_GIF CKPT_PATH VARIANT_LIST <<<"$("${PYTHON}" - "${CONFIG}" "${GEOPT_ROOT}" "${VARIANT}" "${ROLLOUT_STEPS:-}" "${CHECKPOINT:-}" <<'PY'
import os
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[2])
from scripts.metric.config import parse_metric_config
from scripts.pretrain.checkpoint import resolve_pretrain_checkpoint
from scripts.pretrain.compare_config import (
    default_test_rollout_steps,
    eval_export_gif,
    gif_val_rollout_dir,
    load_mesh_variants,
    loss_compare_log_paths,
)

cfg, variants = load_mesh_variants(
    Path(sys.argv[1]),
    repo_root=Path(sys.argv[2]),
    variant_name=(sys.argv[3] or None),
)
assets = Path(cfg["pretrain"]["assets_root"])
test_k = default_test_rollout_steps(cfg, None)
rol = int(sys.argv[4]) if sys.argv[4] else test_k
version = cfg["pretrain"]["version"]
step_dir = gif_val_rollout_dir(rol, version)
geopt_log, unisoma_log = loss_compare_log_paths(version)
full_mesh = parse_metric_config(cfg["pretrain"])["full_mesh"]
export_gif = eval_export_gif(cfg)
ckpt_override = sys.argv[5] or None
ckpt_path = resolve_pretrain_checkpoint(
    cfg,
    checkpoint_path=Path(ckpt_override) if ckpt_override else None,
)
print(
    assets, test_k, step_dir, version, geopt_log, unisoma_log,
    int(full_mesh),
    int(export_gif),
    ckpt_path,
    " ".join(v["name"] for v in variants),
)
PY
)"

ROLLOUT_STEPS="${ROLLOUT_STEPS:-${TEST_K}}"
OUT_DIR="${OUT_DIR:-${ASSETS_ROOT}/gif_val/${STEP_DIR}}"
RESULTS_DIR="${OUT_DIR}/results"
mkdir -p "${OUT_DIR}" "${RESULTS_DIR}"

echo "=== GeoPT eval + vis bundle ==="
echo "config:        ${CONFIG}"
echo "version:       ${VERSION}"
echo "checkpoint:    ${CKPT_PATH}"
echo "test_K:        ${ROLLOUT_STEPS}"
echo "full_mesh:     ${FULL_MESH}  ([pretrain.metric].full_mesh in config)"
echo "export_gif:    ${EXPORT_GIF}  ([eval].export_gif; override with EXPORT_GIF=0)"
echo "mesh_groups:   ${VARIANT_LIST}"
echo "out_dir:       ${OUT_DIR}"
echo "results_dir:   ${RESULTS_DIR}"

common_extra=(--out-dir "${OUT_DIR}" --rollout-steps "${ROLLOUT_STEPS}")
gif_extra=(--out-dir "${OUT_DIR}" --rollout-steps "${ROLLOUT_STEPS}" --fps 8)
if [[ -n "${CHECKPOINT}" ]]; then
  common_extra+=(--checkpoint "${CHECKPOINT}")
  gif_extra+=(--checkpoint "${CHECKPOINT}")
  export CHECKPOINT
fi
if [[ -n "${DEVICE}" ]]; then
  export DEVICE
  common_extra+=(--device "${DEVICE}")
  gif_extra+=(--device "${DEVICE}")
fi
if [[ -n "${VARIANT}" ]]; then
  common_extra+=(--variant "${VARIANT}")
  gif_extra+=(--variant "${VARIANT}")
fi

echo "--- [1/4] val metrics (all mesh groups) ---"
bash "${SCRIPT_DIR}/eval_val.sh" "${common_extra[@]}"

echo "--- [2/4] compare summary + metrics table ---"
"${PYTHON}" -u scripts/pretrain/compare_summary.py \
  --config "${CONFIG}" \
  --out-dir "${OUT_DIR}" \
  --rollout-steps "${ROLLOUT_STEPS}"

METRIC_KS="$("${PYTHON}" -c "
import sys
from pathlib import Path
sys.path.insert(0, '${GEOPT_ROOT}')
from scripts.pretrain.compare_config import load_toml
from scripts.metric.config import parse_metric_config
cfg = load_toml(Path('${CONFIG}'))
print(' '.join(str(k) for k in parse_metric_config(cfg['pretrain'])['rollout_steps']))
")"
for K in ${METRIC_KS}; do
  if [[ "${K}" == "${ROLLOUT_STEPS}" ]]; then
    continue
  fi
  echo "--- metrics table @K=${K} ---"
  "${PYTHON}" -u scripts/metric/export_table.py \
    --config "${CONFIG}" \
    --out-dir "${OUT_DIR}" \
    --rollout-steps "${K}" || true
done

echo "--- [3/4] val GIFs (all mesh groups) ---"
if [[ "${EXPORT_GIF}" == "1" ]]; then
  bash "${SCRIPT_DIR}/export_gif.sh" "${gif_extra[@]}"
else
  echo "skipped ([eval].export_gif=false)"
fi

echo "--- [4/4] loss compare (GeoPT vs Unisoma, ${VERSION}) ---"
if [[ -f "${GEOPT_LOG}" || -f "${UNISOMA_LOG}" ]]; then
  loss_extra=(--geopt-log "${GEOPT_LOG}" --unisoma-log "${UNISOMA_LOG}")
  loss_extra+=(--out-png "${RESULTS_DIR}/loss_curve.png" --out-json "${RESULTS_DIR}/loss_curve.json")
  if [[ ! -f "${UNISOMA_LOG}" ]]; then
    loss_extra+=(--no-unisoma)
    echo "note: missing Unisoma log ${UNISOMA_LOG}; plotting GeoPT only"
  fi
  if [[ ! -f "${GEOPT_LOG}" ]]; then
    echo "note: missing GeoPT log ${GEOPT_LOG}; plotting Unisoma only"
  fi
  bash "${SCRIPT_DIR}/plot_loss.sh" "${loss_extra[@]}"
else
  echo "WARN: no training logs for version=${VERSION}"
  echo "  expected: ${GEOPT_LOG}"
  echo "  expected: ${UNISOMA_LOG}"
fi

echo "done → ${OUT_DIR} (metrics under ${RESULTS_DIR}/{family}/; overall when all families)"
