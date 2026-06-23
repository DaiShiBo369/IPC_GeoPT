#!/usr/bin/env bash
# Move legacy flat layout → raw_data/ (+ optional logs).
set -euo pipefail

DATASET_ROOT="${1:-/essfs10/qianrui/data/stage0_random_drop_1k_meshground_a}"
cd "${DATASET_ROOT}"

mkdir -p raw_data ready_data

shopt -s nullglob
for d in stage0_*; do
  if [[ -d "${d}" && ! -L "${d}" ]]; then
    if [[ ! -e "raw_data/${d}" ]]; then
      mv "${d}" "raw_data/${d}"
      echo "moved ${d} → raw_data/${d}"
    fi
  fi
done

for f in worker_gpu*.log launcher.log launcher.exit; do
  if [[ -f "${f}" && ! -e "raw_data/${f}" ]]; then
    mv "${f}" "raw_data/${f}"
    echo "moved ${f} → raw_data/${f}"
  fi
done

echo "Done. raw_data scenes: $(ls -d raw_data/stage0_* 2>/dev/null | wc -l)"
echo "Run preprocess: bash scripts/finetune/stage0/preprocess.sh"
