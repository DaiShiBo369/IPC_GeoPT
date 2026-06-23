#!/usr/bin/env bash
# Smoke: 2 epochs from random init (requires ready_data).
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${GEOPT_ROOT}"

export GEOPT_FROM_SCRATCH_CONFIG="${GEOPT_ROOT}/scripts/from_scratch/stage0/configs/stage0_meshground_smoke.toml"
echo "=== Stage0 from-scratch smoke (2 epochs) ==="
python -u scripts/from_scratch/stage0/train.py
