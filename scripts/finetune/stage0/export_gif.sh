#!/usr/bin/env bash
# Export GT vs Pred GIFs for stage0 finetune test scenes.
#
# Usage:
#   DEVICE=cuda:0 bash scripts/finetune/stage0/export_gif.sh
#   VARIANT=stage0_0003 DEVICE=cuda:0 bash scripts/finetune/stage0/export_gif.sh --fps 12
#
# Output:
#   results/stage0_meshground/assets/gif_val/rollout_steps_{K}_{version}/{scene_id}/slot000/

set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${GEOPT_ROOT}"

CONFIG="${GEOPT_FINETUNE_EVAL_CONFIG:-${GEOPT_ROOT}/scripts/finetune/stage0/configs/stage0_meshground_eval.toml}"
CHECKPOINT="${CHECKPOINT:-}"
DEVICE="${DEVICE:-}"
PYTHON="${PYTHON:-python}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-geopt}"

if [[ -z "${OUT_DIR:-}" ]]; then
  read -r STEP_DIR_DEFAULT <<<"$("${PYTHON}" - "${CONFIG}" "${GEOPT_ROOT}" <<'PY' 2>/dev/null || echo "rollout_steps_80"
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[2])
from scripts.finetune.stage0.eval_config import (
    default_test_rollout_steps,
    eval_viz_mode,
    gif_val_rollout_dir,
    load_stage0_eval_config,
)

cfg, _ = load_stage0_eval_config(Path(sys.argv[1]), repo_root=Path(sys.argv[2]))
test_k = default_test_rollout_steps(cfg, None)
print(gif_val_rollout_dir(test_k, cfg["pretrain"]["version"], eval_viz_mode(cfg)))
PY
)"
  ASSETS_ROOT="$(grep -E '^assets_root\s*=' "${CONFIG}" | head -1 | sed 's/.*=\s*"\?\([^"#]*\)"\?.*/\1/' | tr -d ' ' | sed 's|^\./||')"
  OUT_DIR="${GEOPT_ROOT}/${ASSETS_ROOT:-results/stage0_meshground/assets}/gif_val/${STEP_DIR_DEFAULT}"
fi

RAW_ROOT="${RAW_ROOT:-}"

extra_args=()
if [[ -n "${RAW_ROOT}" ]]; then
  extra_args+=(--raw-root "${RAW_ROOT}")
fi
if [[ -n "${CHECKPOINT}" ]]; then
  extra_args+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${DEVICE}" ]]; then
  extra_args+=(--device "${DEVICE}")
fi
if [[ -n "${VARIANT:-}" ]]; then
  extra_args+=(--variant "${VARIANT}")
fi

echo "=== GeoPT stage0 finetune GIF export ==="
echo "config:  ${CONFIG}"
echo "out_dir: ${OUT_DIR}"

export GEOPT_FINETUNE_EVAL_CONFIG="${CONFIG}"
"${PYTHON}" -u scripts/finetune/stage0/export_gif.py \
  --config "${CONFIG}" \
  --out-dir "${OUT_DIR}" \
  "${extra_args[@]}" \
  "$@"
