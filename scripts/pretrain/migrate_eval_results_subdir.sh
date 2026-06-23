#!/usr/bin/env bash
# Move metrics/JSON/TSV from bundle root into results/ subfolder.
# GIFs stay under {bundle}/{variant}/test_n*/var*/
set -euo pipefail

BUNDLE="${1:?usage: migrate_eval_results_subdir.sh <rollout_steps_dir>}"

RESULTS="${BUNDLE}/results"
mkdir -p "${RESULTS}"

move_if_exists() {
  local src="$1"
  local dest="$2"
  if [[ -e "${src}" ]]; then
    mkdir -p "$(dirname "${dest}")"
    mv "${src}" "${dest}"
    echo "  ${src} -> ${dest}"
  fi
}

for pattern in compare_summary.json loss_curve.json loss_curve.png metrics_table_* metrics_summary_* metrics_report_*; do
  shopt -s nullglob
  for f in "${BUNDLE}/${pattern}"; do
    move_if_exists "${f}" "${RESULTS}/$(basename "${f}")"
  done
  shopt -u nullglob
done

for variant_dir in "${BUNDLE}"/*/; do
  [[ -d "${variant_dir}" ]] || continue
  base="$(basename "${variant_dir}")"
  [[ "${base}" == "results" ]] && continue
  metrics_json=( "${variant_dir}"/val_metrics_*.json )
  if [[ -e "${metrics_json[0]}" ]]; then
    mkdir -p "${RESULTS}/${base}"
    for mj in "${variant_dir}"/val_metrics_*.json; do
      move_if_exists "${mj}" "${RESULTS}/${base}/$(basename "${mj}")"
    done
  fi
done

echo "done: metrics in ${RESULTS}"
