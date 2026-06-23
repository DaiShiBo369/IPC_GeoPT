#!/usr/bin/env bash
# Migrate legacy gif_val layout:
#   rollout_steps_{K}  ->  rollout_steps_{K}_v1
#   val/ (combined)    ->  test_n17/, test_n35/, test_n51/
set -euo pipefail

GIF_VAL_ROOT="${1:?usage: migrate_gif_val_layout.sh <gif_val_root>}"

migrate_rollout_dir() {
  local old_dir="$1"
  local base new_dir
  base="$(basename "${old_dir}")"
  if [[ ! "${base}" =~ ^rollout_steps_[0-9]+$ ]]; then
    return 0
  fi

  new_dir="$(dirname "${old_dir}")/${base}_v1"
  if [[ -d "${new_dir}" ]]; then
    echo "skip already migrated ${new_dir}"
    return 0
  fi

  echo "rename ${old_dir} -> ${new_dir}"
  mv "${old_dir}" "${new_dir}"

  for seq in 17 35 51; do
    local dest="${new_dir}/test_n${seq}"
    mkdir -p "${dest}/error_maps"

    for src in "${new_dir}/val" "${new_dir}"; do
      [[ -d "${src}" ]] || continue
      shopt -s nullglob
      for f in "${src}"/prism_n${seq}_*; do
        [[ -e "${f}" ]] || continue
        echo "  move $(basename "${f}") -> test_n${seq}/"
        mv "${f}" "${dest}/"
      done
      if [[ -d "${src}/error_maps" ]]; then
        for f in "${src}/error_maps"/prism_n${seq}_*; do
          [[ -e "${f}" ]] || continue
          echo "  move error_maps/$(basename "${f}") -> test_n${seq}/error_maps/"
          mv "${f}" "${dest}/error_maps/"
        done
      fi
      shopt -u nullglob
    done
  done

  if [[ -d "${new_dir}/val" ]]; then
    rmdir "${new_dir}/val/error_maps" 2>/dev/null || true
    if ! rmdir "${new_dir}/val" 2>/dev/null; then
      echo "  note: ${new_dir}/val not empty (re-run eval for per-mesh metrics)"
    fi
  fi
  rmdir "${new_dir}/error_maps" 2>/dev/null || true
}

for d in "${GIF_VAL_ROOT}"/rollout_steps_*; do
  [[ -d "${d}" ]] || continue
  migrate_rollout_dir "${d}"
done

echo "done: ${GIF_VAL_ROOT}"
