#!/usr/bin/env bash
# Export rest SDF sidecars for Plan-B ready_data (cloth + volume).
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${GEOPT_ROOT}"

RAW_ROOT="${RAW_ROOT:-/essfs10/qianrui/data/stage0_random_drop_1k_meshground_a/raw_data}"
READY_ROOT="${READY_ROOT:-/Node10_nvme/iat2/geopt_cache/stage0_meshground_a/ready_data}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export LD_LIBRARY_PATH="${CONDA_PREFIX:-/Node10_nvme/iat2/miniconda3}/lib:${LD_LIBRARY_PATH:-}"
GRID_RES="${GRID_RES:-128}"

echo "=== Stage0 export rest SDF ==="
echo "raw_root:   ${RAW_ROOT}"
echo "ready_root: ${READY_ROOT}"
echo "grid_res:   ${GRID_RES}"

args=("$@")
if [[ ${#args[@]} -gt 0 && "${args[0]}" == "--" ]]; then
  args=("${args[@]:1}")
fi

"${PYTHON}" -u scripts/finetune/stage0/export_sdf_rest.py \
  --raw-root "${RAW_ROOT}" \
  --ready-root "${READY_ROOT}" \
  --grid-res "${GRID_RES}" \
  "${args[@]}"
