#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON:-/Node10_nvme/iat2/miniconda3/envs/geopt/bin/python}"

"$PYTHON_BIN" data_preprocess/datapreprocess_ipc_dev.py \
  --raw-root data_ipc/dev/raw/cybertetic_hands_affine_parts_selfcontact_210f \
  --out-root data_ipc/dev/processed_11d_full/cybertetic_hands_affine_parts_selfcontact_210f \
  --downsample 1 \
  --start-frame 1 \
  --end-frame 209 \
  --overwrite
