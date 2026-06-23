#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON:-/Node10_nvme/iat2/miniconda3/envs/geopt/bin/python}"
FROM_SCRATCH_GPU="${FROM_SCRATCH_GPU:-2}"
FINETUNE_GPU="${FINETUNE_GPU:-3}"
MODE="${1:-both}"

COMMON_ARGS=(
  --task IPC
  --loader IPC
  --data_path data_ipc/dev/processed_11d/cybertetic_hands_affine_parts_selfcontact_210f
  --lr 0.0001
  --weight_decay 0.00001
  --pct_start 0.3
  --optimizer AdamW
  --scheduler OneCycleLR
  --step_size 100
  --gamma 0.5
  --space_dim 3
  --fun_dim 11
  --out_dim 3
  --geotype unstructured
  --model Transolver
  --n_hidden 256
  --n_layers 8
  --n_heads 8
  --act gelu
  --mlp_ratio 2
  --dropout 0.0
  --checkpoint 0
  --slice_num 32
  --batch-size 4
  --num_points 28294
  --full_mesh_batch_size 1
  --ntrain 180
  --ntest 29
  --epochs 500
  --eval 0
  --normalize 1
  --vis_num 0
)

usage() {
  echo "Usage: $0 [both|from_scratch|finetune]"
  echo "Env: PYTHON=/path/to/python FROM_SCRATCH_GPU=2 FINETUNE_GPU=3"
}

launch() {
  local tag="$1"
  local gpu="$2"
  shift 2

  local out_file="${tag}.out"
  local pid_file="${tag}.pid"

  PYTHONUNBUFFERED=1 nohup "$PYTHON_BIN" run.py \
    "${COMMON_ARGS[@]}" \
    --gpu "$gpu" \
    "$@" \
    > "$out_file" 2>&1 < /dev/null &

  echo "$!" > "$pid_file"
  echo "${tag} pid=$(cat "$pid_file") gpu=${gpu} log=${out_file}"
}

launch_from_scratch() {
  launch ipc_geopt_from_scratch_500ep "$FROM_SCRATCH_GPU" \
    --finetune 0 \
    --save_name ipc_geopt_from_scratch_500ep
}

launch_finetune() {
  launch ipc_geopt_finetune_500ep "$FINETUNE_GPU" \
    --finetune 1 \
    --finetune_name GeoPT_8layers \
    --save_name ipc_geopt_finetune_500ep
}

case "$MODE" in
  both)
    launch_from_scratch
    launch_finetune
    ;;
  from_scratch|scratch)
    launch_from_scratch
    ;;
  finetune)
    launch_finetune
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
