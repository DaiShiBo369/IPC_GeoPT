#!/usr/bin/env bash
# Evaluate best pseudo-pretrain checkpoint on all val rollouts.
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${GEOPT_ROOT}"

CONFIG="${GEOPT_PRETRAIN_CONFIG:-${GEOPT_ROOT}/scripts/pretrain/configs/pseudo_pretrain_eval.toml}"
# Default metrics JSON: assets/gif_val/rollout_steps_{K}_{version}/results/<variant>/val_metrics_{version}.json
# (set explicitly by run_eval_vis.sh or --out-json)
CHECKPOINT="${CHECKPOINT:-}"
DEVICE="${DEVICE:-}"
PYTHON="${PYTHON:-python}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

extra=()
if [[ -n "${CHECKPOINT}" ]]; then
  extra+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${DEVICE}" ]]; then
  extra+=(--device "${DEVICE}")
fi

echo "=== GeoPT pseudo-pretrain val eval ==="
echo "config: ${CONFIG}"
export GEOPT_PRETRAIN_CONFIG="${CONFIG}"
"${PYTHON}" -u scripts/pretrain/eval_val.py "${extra[@]}" "$@"
