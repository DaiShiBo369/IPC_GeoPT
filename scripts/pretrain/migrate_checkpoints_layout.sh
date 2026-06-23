#!/usr/bin/env bash
# Move flat checkpoints/*.pt into checkpoints/<version>/ subfolders.
# Filename pattern: {Model}_pretrain_{best|epoch_XXXX}_{version}.pt
set -euo pipefail

CKPT_ROOT="${1:?usage: migrate_checkpoints_layout.sh <checkpoints_dir>}"

moved=0
skipped=0

for f in "${CKPT_ROOT}"/*.pt; do
  [[ -e "$f" ]] || continue
  base="$(basename "$f")"
  if [[ ! "$base" =~ _pretrain_(best|epoch_[0-9]+)_(pretrain_.+)\.pt$ ]]; then
    echo "skip (unrecognized name): $base"
    skipped=$((skipped + 1))
    continue
  fi
  ver="${BASH_REMATCH[2]}"
  dest_dir="${CKPT_ROOT}/${ver}"
  mkdir -p "${dest_dir}"
  dest="${dest_dir}/${base}"
  if [[ -e "$dest" ]]; then
    echo "skip (already exists): ${ver}/${base}"
    skipped=$((skipped + 1))
    continue
  fi
  mv "$f" "$dest"
  echo "mv ${base} -> ${ver}/"
  moved=$((moved + 1))
done

echo "done: moved=${moved} skipped=${skipped} root=${CKPT_ROOT}"
