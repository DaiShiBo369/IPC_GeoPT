#!/usr/bin/env bash
# Launch full pseudo-pretrain (Transolver, Unisoma parity) in background.
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${GEOPT_ROOT}"

CONFIG="${GEOPT_PRETRAIN_CONFIG:-${GEOPT_ROOT}/scripts/pretrain/configs/pseudo_pretrain_dense_field.toml}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"
VERSION="pretrain_v1"
if [[ -f "${CONFIG}" ]]; then
  VERSION="$(grep -E '^version\s*=' "${CONFIG}" | head -1 | sed 's/.*=\s*"\?\([^"#]*\)"\?.*/\1/' | tr -d ' ')"
fi

ASSETS_ROOT_REL="$(grep -E '^assets_root\s*=' "${CONFIG}" | head -1 | sed 's/.*=\s*"\?\([^"#]*\)"\?.*/\1/' | tr -d ' ' | sed 's|^\./||')"
LOG_DIR="${GEOPT_ROOT}/${ASSETS_ROOT_REL:-results/pseudo_pretrain_dense_field/assets}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/pretrain_${VERSION}.log"
PID_FILE="${LOG_DIR}/pretrain_${VERSION}.pid"

export GEOPT_PRETRAIN_CONFIG="${CONFIG}"
# GPUs are selected from TOML hyperparameter.gpu_ids (physical indices).

RESUME_ARGS=()
if [[ -n "${RESUME_CHECKPOINT}" ]]; then
  RESUME_ARGS=(--resume "${RESUME_CHECKPOINT}")
  LOG_APPEND="${LOG_APPEND:-1}"
fi

echo "=== GeoPT Transolver pseudo-pretrain ==="
echo "config: ${CONFIG}"
echo "log:    ${LOG_FILE}"
if [[ -n "${RESUME_CHECKPOINT}" ]]; then
  echo "resume: ${RESUME_CHECKPOINT}"
fi

if [[ "${LOG_APPEND:-0}" == "1" ]]; then
  setsid python -u scripts/pretrain/train.py "${RESUME_ARGS[@]}" >> "${LOG_FILE}" 2>&1 &
else
  setsid python -u scripts/pretrain/train.py "${RESUME_ARGS[@]}" > "${LOG_FILE}" 2>&1 &
fi
echo $! > "${PID_FILE}"
echo "pid: $(cat "${PID_FILE}")"
echo "tail -f ${LOG_FILE}"
