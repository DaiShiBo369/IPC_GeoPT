#!/usr/bin/env bash
# Smoke: factory split + prism family, 2 epochs.
set -euo pipefail

GEOPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${GEOPT_ROOT}"

SMOKE_CONFIG="${GEOPT_ROOT}/scripts/pretrain/configs/pseudo_pretrain_smoke.toml"
cat > "${SMOKE_CONFIG}" <<'EOF'
title = "GeoPT Transolver pseudo-pretrain smoke"
model_name = "Transolver"
version = "pretrain_smoke"

assets_root = "./results/pseudo_pretrain_dense_field/assets"

[pretrain.data]
output_root = "/essfs10/qianrui/code/geometry_pretrain_factory/pseudo_data/output"
split_mode = "factory"
train_subdir = "pseudo_pretrain_dense_field"
val_subdir = "pseudo_pretrain_val_dense_field"
families = ["prism"]
point_sample_num = 512
max_train_rollouts = 200
max_val_rollouts = 3
use_static_edges = true

[pretrain.hyperparameter]
seed = 42
lr = 3e-4
lr_decay = 5
epochs = 2
weight_decay = 0.0
batch_size = 1
eval_per_epoch = 1
eval_batches = 3
normalizer_batches = 30
noise_sigma = 1e-3
gpu_ids = [0]
criterion = "mse l2"
edge_loss_weight = 0.05
rollout_train_steps = 3
rollout_loss_weight = 0.1
ar_warmup_epochs = 1

[pretrain.transolver]
space_dim = 3
fun_dim = 22
out_dim = 3
n_hidden = 256
n_layers = 8
n_heads = 8
mlp_ratio = 2
slice_num = 32
geotype = "unstructured"
act = "gelu"
dropout = 0.0
checkpoint = false
EOF

export GEOPT_PRETRAIN_CONFIG="${SMOKE_CONFIG}"
echo "=== Smoke pretrain (factory split, prism, 2 epochs) ==="
python -u scripts/pretrain/train.py
