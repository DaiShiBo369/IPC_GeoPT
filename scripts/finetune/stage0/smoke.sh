#!/usr/bin/env bash
# Smoke: 2 epochs on stage0 (requires ready_data).
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${GEOPT_ROOT}"

export GEOPT_FINETUNE_CONFIG="${GEOPT_ROOT}/scripts/finetune/stage0/configs/stage0_meshground_smoke.toml"
echo "=== Stage0 finetune smoke (2 epochs) ==="
python -u scripts/finetune/stage0/train.py
