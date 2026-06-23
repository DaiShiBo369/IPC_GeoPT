# GeoPT stage0 from-scratch (random init baseline)

Train **Transolver from random weights** on the same stage0 Plan-B data / loss as
`scripts/finetune/stage0/`, for comparing against **pretrain-init finetune**.

All from-scratch code and configs live under **`scripts/from_scratch/stage0/`**.  
All outputs go to **`results/stage0_meshground_from_scratch/`** (separate from finetune).

## Compare with finetune

| | Finetune | From-scratch |
|--|----------|--------------|
| Init | `pretrain_v2-1` checkpoint | Random |
| Scripts | `scripts/finetune/stage0/` | `scripts/from_scratch/stage0/` |
| Results | `results/stage0_meshground/assets/` | `results/stage0_meshground_from_scratch/assets/` |
| Train config | `GEOPT_FINETUNE_CONFIG` | `GEOPT_FROM_SCRATCH_CONFIG` |
| Eval config | `GEOPT_FINETUNE_EVAL_CONFIG` | `GEOPT_FROM_SCRATCH_EVAL_CONFIG` |

Training hyperparameters in `configs/stage0_meshground.toml` are aligned with finetune v0-1
(single-step AR, relative pos, CCD, Plan-B ready_data).

## Prerequisites

Same Plan-B `ready_data` as finetune:

```bash
bash scripts/finetune/stage0/preprocess.sh --overwrite \
  --ready-root /Node10_nvme/iat2/geopt_cache/stage0_meshground_a/ready_data
```

## Train

```bash
conda activate geopt
cd /essfs10/qianrui/code/GeoPT

# Smoke (2 epochs)
bash scripts/from_scratch/stage0/smoke.sh

# Full run (background, default GPU 4/5/6)
bash scripts/from_scratch/stage0/launch.sh

tail -f results/stage0_meshground_from_scratch/assets/logs/from_scratch_from_scratch_stage0_v0-1.log
```

Override config:

```bash
export GEOPT_FROM_SCRATCH_CONFIG=/path/to/stage0_meshground.toml
bash scripts/from_scratch/stage0/launch.sh
```

## Eval + GIF

```bash
DEVICE=cuda:0 bash scripts/from_scratch/stage0/run_eval_vis.sh
```

Outputs:

```
results/stage0_meshground_from_scratch/assets/
  checkpoints/from_scratch_stage0_v0-1/
  logs/from_scratch_from_scratch_stage0_v0-1.log
  gif_val/rollout_steps_210_stage0_v0-1/
  metrics/
```

## File map

```
scripts/from_scratch/stage0/
  train.py              # entry → engine.run_stage0_training(section=from_scratch)
  launch.sh / smoke.sh
  run_eval_vis.sh       # metrics + GIF + loss curve
  eval_val.sh / export_gif.sh
  configs/
    stage0_meshground.toml
    stage0_meshground_smoke.toml
    stage0_meshground_eval.toml
```

Implementation reuses `scripts/finetune/stage0/{engine,dataset,rollout,eval_val}.py`.
