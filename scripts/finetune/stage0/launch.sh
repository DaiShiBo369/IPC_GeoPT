#!/usr/bin/env bash
# Full stage0 finetune (background).
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${GEOPT_ROOT}"

CONFIG="${GEOPT_FINETUNE_CONFIG:-${GEOPT_ROOT}/scripts/finetune/stage0/configs/stage0_meshground.toml}"
VERSION="finetune_stage0_v1"
if [[ -f "${CONFIG}" ]]; then
  VERSION="$(grep -E '^version\s*=' "${CONFIG}" | head -1 | sed 's/.*=\s*"\?\([^"#]*\)"\?.*/\1/' | tr -d ' ')"
fi

ASSETS_ROOT_REL="$(grep -E '^assets_root\s*=' "${CONFIG}" | head -1 | sed 's/.*=\s*"\?\([^"#]*\)"\?.*/\1/' | tr -d ' ' | sed 's|^\./||')"
LOG_DIR="${GEOPT_ROOT}/${ASSETS_ROOT_REL:-results/stage0_meshground/assets}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/finetune_${VERSION}.log"
PID_FILE="${LOG_DIR}/finetune_${VERSION}.pid"

export GEOPT_FINETUNE_CONFIG="${CONFIG}"

RESUME_ARGS=()
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  RESUME_ARGS=(--resume "${RESUME_CHECKPOINT}")
fi

echo "=== GeoPT stage0 finetune ==="
echo "config: ${CONFIG}"
echo "log:    ${LOG_FILE}"
echo "multi-GPU: auto DDP spawn from gpu_ids in TOML (no torchrun required)"

if [[ "${LOG_APPEND:-0}" == "1" ]]; then
  setsid python -u scripts/finetune/stage0/train.py "${RESUME_ARGS[@]}" >> "${LOG_FILE}" 2>&1 &
else
  setsid python -u scripts/finetune/stage0/train.py "${RESUME_ARGS[@]}" > "${LOG_FILE}" 2>&1 &
fi
echo $! > "${PID_FILE}"
echo "pid: $(cat "${PID_FILE}")"
echo "tail -f ${LOG_FILE}"
