#!/usr/bin/env bash

"${PYTHON:-python}" run.py \
  --task IPC \
  --loader IPC \
  --data_path data_ipc/dev/processed_11d/cybertetic_hands_affine_parts_selfcontact_210f \
  --gpu "${GPU:-0}" \
  --space_dim 3 \
  --fun_dim 11 \
  --out_dim 3 \
  --geotype unstructured \
  --model Transolver \
  --n_hidden 256 \
  --n_layers 8 \
  --n_heads 8 \
  --mlp_ratio 2 \
  --slice_num 32 \
  --batch-size 4 \
  --num_points 28294 \
  --full_mesh_batch_size 1 \
  --ntrain 180 \
  --ntest 29 \
  --epochs 20 \
  --normalize 1 \
  --finetune 1 \
  --finetune_name GeoPT_8layers \
  --save_name ipc_geopt_finetune
