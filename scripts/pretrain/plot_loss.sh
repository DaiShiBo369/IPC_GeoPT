#!/usr/bin/env bash
# Plot train/val loss curves from the log registry or a single log.
#
# Edit log paths in: scripts/pretrain/configs/plot_loss_logs.toml
#
# Usage:
#   bash scripts/pretrain/plot_loss.sh                         # all enabled series
#   bash scripts/pretrain/plot_loss.sh --compare v1-4 v1-5     # subset by label
#   bash scripts/pretrain/plot_loss.sh --list                  # show registry
#   bash scripts/pretrain/plot_loss.sh --self /path/to.log --label v1-4
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEOPT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${GEOPT_ROOT}"

PYTHON="${PYTHON:-python}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-geopt}"

LOGS_CONFIG="${PLOT_LOSS_CONFIG:-${SCRIPT_DIR}/configs/plot_loss_logs.toml}"

if [[ "${1:-}" == "--list" ]]; then
  exec "${PYTHON}" -u scripts/pretrain/plot_loss.py --list --logs-config "${LOGS_CONFIG}"
fi

if [[ "${1:-}" == "--self" ]]; then
  shift
  LOG_PATH="${1:?usage: plot_loss.sh --self /path/to.log [--label NAME] [--out-png PATH] [--out-json PATH]}"
  shift
  extra=(--self-log "${LOG_PATH}")
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --label) extra+=(--label "$2"); shift 2 ;;
      --out-png) extra+=(--out-png "$2"); shift 2 ;;
      --out-json) extra+=(--out-json "$2"); shift 2 ;;
      --title) extra+=(--title "$2"); shift 2 ;;
      --scale) extra+=(--scale "$2"); shift 2 ;;
      *) extra+=("$1"); shift ;;
    esac
  done
  echo "=== Plot pretrain loss (single run) ==="
  exec "${PYTHON}" -u scripts/pretrain/plot_loss.py "${extra[@]}"
fi

if [[ "${1:-}" == "--compare" ]]; then
  shift
  if [[ $# -lt 1 ]]; then
    echo "usage: plot_loss.sh --compare LABEL [LABEL ...]" >&2
    exit 1
  fi
  labels_csv="$(IFS=,; echo "$*")"
  shift $# || true
  extra=(--logs-config "${LOGS_CONFIG}" --labels "${labels_csv}")
  while [[ $# -gt 0 ]]; do
    extra+=("$1")
    shift
  done
  echo "=== Plot pretrain loss compare (${labels_csv}) ==="
  exec "${PYTHON}" -u scripts/pretrain/plot_loss.py "${extra[@]}"
fi

echo "=== Plot pretrain loss (registry: ${LOGS_CONFIG}) ==="
exec "${PYTHON}" -u scripts/pretrain/plot_loss.py --logs-config "${LOGS_CONFIG}" "$@"
