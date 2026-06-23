#!/usr/bin/env bash
# Preprocess stage0 raw_data → ready_data.
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${GEOPT_ROOT}"

DATASET_ROOT="${DATASET_ROOT:-/essfs10/qianrui/data/stage0_random_drop_1k_meshground_a}"
PYTHON="${PYTHON:-python}"

echo "=== Stage0 preprocess ==="
echo "dataset_root: ${DATASET_ROOT}"

# Allow optional `bash preprocess.sh -- --overwrite` (strip leading `--`).
args=("$@")
if [[ ${#args[@]} -gt 0 && "${args[0]}" == "--" ]]; then
  args=("${args[@]:1}")
fi

"${PYTHON}" -u scripts/finetune/stage0/run_preprocess.py \
  --dataset-root "${DATASET_ROOT}" \
  "${args[@]}"
