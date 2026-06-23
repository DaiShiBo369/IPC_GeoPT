#!/usr/bin/env bash
# Full stage0 from-scratch training (background).
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${GEOPT_ROOT}"

CONFIG="${GEOPT_FROM_SCRATCH_CONFIG:-${GEOPT_ROOT}/scripts/from_scratch/stage0/configs/stage0_meshground.toml}"
VERSION="from_scratch_stage0_v0-1"
if [[ -f "${CONFIG}" ]]; then
  VERSION="$(grep -E '^version\s*=' "${CONFIG}" | head -1 | sed 's/.*=\s*"\?\([^"#]*\)"\?.*/\1/' | tr -d ' ')"
fi

ASSETS_ROOT_REL="$(grep -E '^assets_root\s*=' "${CONFIG}" | head -1 | sed 's/.*=\s*"\?\([^"#]*\)"\?.*/\1/' | tr -d ' ' | sed 's|^\./||')"
LOG_DIR="${GEOPT_ROOT}/${ASSETS_ROOT_REL:-results/stage0_meshground_from_scratch/assets}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/from_scratch_${VERSION}.log"
PID_FILE="${LOG_DIR}/from_scratch_${VERSION}.pid"

export GEOPT_FROM_SCRATCH_CONFIG="${CONFIG}"

RESUME_ARGS=()
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  RESUME_ARGS=(--resume "${RESUME_CHECKPOINT}")
fi

echo "=== GeoPT stage0 from-scratch (random init) ==="
echo "config: ${CONFIG}"
echo "log:    ${LOG_FILE}"
echo "results: ${GEOPT_ROOT}/results/stage0_meshground_from_scratch/"

args=("$@")
if [[ ${#args[@]} -gt 0 && "${args[0]}" == "--" ]]; then
  args=("${args[@]:1}")
fi

if [[ "${LOG_APPEND:-0}" == "1" ]]; then
  setsid python -u scripts/from_scratch/stage0/train.py "${RESUME_ARGS[@]}" "${args[@]}" >> "${LOG_FILE}" 2>&1 &
else
  setsid python -u scripts/from_scratch/stage0/train.py "${RESUME_ARGS[@]}" "${args[@]}" > "${LOG_FILE}" 2>&1 &
fi
echo $! > "${PID_FILE}"
echo "pid: $(cat "${PID_FILE}")"
echo "tail -f ${LOG_FILE}"
