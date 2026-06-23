#!/usr/bin/env bash
# Export GT vs Pred GIFs for pseudo-pretrain val rollouts.
#
# Usage:
#   ./scripts/pretrain/export_gif.sh
#   DEVICE=cuda:0 ./scripts/pretrain/export_gif.sh --stride 2 --fps 15
#   DRAW_GROUND=1 ./scripts/pretrain/export_gif.sh
#   full_mesh: set [pretrain.metric].full_mesh in pseudo_pretrain_eval.toml
#
# Output:
#   results/pseudo_pretrain_dense_field/assets/gif_val/

set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${GEOPT_ROOT}"

CONFIG="${GEOPT_PRETRAIN_CONFIG:-${GEOPT_ROOT}/scripts/pretrain/configs/pseudo_pretrain_eval.toml}"
CHECKPOINT="${CHECKPOINT:-}"
DEVICE="${DEVICE:-}"
PYTHON="${PYTHON:-python}"
# Default subdir: gif_val/rollout_steps_{K}_{version} (override with OUT_DIR or run_eval_vis.sh).
if [[ -z "${OUT_DIR:-}" ]]; then
  read -r STEP_DIR_DEFAULT <<<"$("${PYTHON}" - "${CONFIG}" "${GEOPT_ROOT}" <<'PY' 2>/dev/null || echo "rollout_steps_3_v1"
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[2])
from scripts.pretrain.compare_config import (
    default_test_rollout_steps,
    gif_val_rollout_dir,
    load_mesh_variants,
)

cfg, _ = load_mesh_variants(Path(sys.argv[1]), repo_root=Path(sys.argv[2]))
test_k = default_test_rollout_steps(cfg, None)
print(gif_val_rollout_dir(test_k, cfg["pretrain"]["version"]))
PY
)"
  OUT_DIR="${GEOPT_ROOT}/results/pseudo_pretrain_dense_field/assets/gif_val/${STEP_DIR_DEFAULT}"
fi
# Use conda env packages only — ~/.local matplotlib needs numpy>=1.23 and breaks geopt (numpy 1.22).
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-geopt}"

DATASET_ROOT="${DATASET_ROOT:-/essfs10/qianrui/code/geometry_dataset_factory/data/processed/small}"

extra_args=(--dataset-root "${DATASET_ROOT}")
if [[ -n "${CHECKPOINT}" ]]; then
  extra_args+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${DEVICE}" ]]; then
  extra_args+=(--device "${DEVICE}")
fi
echo "=== GeoPT pseudo-pretrain val GIF export ==="
echo "config:  ${CONFIG}"
echo "out_dir: ${OUT_DIR}"

export GEOPT_PRETRAIN_CONFIG="${CONFIG}"
"${PYTHON}" -u scripts/pretrain/export_gif.py \
  --config "${CONFIG}" \
  --out-dir "${OUT_DIR}" \
  "${extra_args[@]}" \
  "$@"
