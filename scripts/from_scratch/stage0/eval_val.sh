#!/usr/bin/env bash
# Evaluate stage0 from-scratch checkpoint on held-out test scenes.
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${GEOPT_ROOT}"

CONFIG="${GEOPT_FROM_SCRATCH_EVAL_CONFIG:-${GEOPT_ROOT}/scripts/from_scratch/stage0/configs/stage0_meshground_eval.toml}"
CHECKPOINT="${CHECKPOINT:-}"
DEVICE="${DEVICE:-}"
PYTHON="${PYTHON:-python}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export GEOPT_FINETUNE_EVAL_CONFIG="${CONFIG}"

extra=()
if [[ -n "${CHECKPOINT}" ]]; then
  extra+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${DEVICE}" ]]; then
  extra+=(--device "${DEVICE}")
fi

echo "=== GeoPT stage0 from-scratch test eval ==="
echo "config: ${CONFIG}"
"${PYTHON}" -u scripts/finetune/stage0/eval_val.py "${extra[@]}" "$@"
