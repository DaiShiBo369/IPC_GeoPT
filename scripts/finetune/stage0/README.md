# GeoPT stage0 meshground finetune

Fine-tune Transolver on libuipc **stage0_random_drop** IPC data, initialized from pseudo-pretrain (e.g. `pretrain_v2-1`).

Training strategy (ClothTransformer-inspired, simplified baseline):

- **Single-step AR** (`rollout_train_steps=1`, `ar_warmup_epochs=0`)
- **MSE losses**: acc + **relative** pos + strain + **ground CCD**
- **No** edge / penetration training losses
- **Load features**: KNN nearest-body contact (`use_triangle_contact=false`)
- **Inference**: CCD ground projection each AR step when `project_ground=true`

## Data layout (Plan B)

```
/essfs10/qianrui/data/stage0_random_drop_1k_meshground_a/
├── manifest.json
├── raw_data/                    # libuipc simulation output (read-only)
│   └── stage0_0000/ ...
└── ready_data/                  # processed tensors for training
    └── stage0_0000/
        ├── context.npz          # shared scene GT (other bodies for load)
        └── bodies/
            ├── cloth000.npz
            └── volume001.npz
```

Migrate flat layout:

```bash
bash scripts/finetune/stage0/reorganize_raw_layout.sh
```

## Preprocess

Reprocess is required once after switching to Plan B:

```bash
bash scripts/finetune/stage0/preprocess.sh -- --overwrite
```

## Train

```bash
conda activate geopt
cd /essfs10/qianrui/code/GeoPT

bash scripts/finetune/stage0/smoke.sh      # 2-epoch smoke
bash scripts/finetune/stage0/launch.sh     # full run (background)
```

Override config:

```bash
export GEOPT_FINETUNE_CONFIG=/path/to/stage0_meshground.toml
bash scripts/finetune/stage0/launch.sh
```

## Config

| File | Purpose |
|------|---------|
| `configs/stage0_meshground.toml` | Full finetune (`version = finetune_stage0_v1`) |
| `configs/stage0_meshground_smoke.toml` | 2-epoch smoke |
| `configs/stage0_meshground_eval.toml` | Eval + GIF |

Key fields in `stage0_meshground.toml`:

- `rollout_train_steps = 1` — pure single-step training
- `use_triangle_contact = false` — faster KNN load features
- `project_ground = true` — CCD ground projection during AR + rollout
- `[finetune.loss]` — `acc`, `pos` (relative), `strain`, `ccd`
- `[finetune.loss.weights]` — acc=0.4, pos=0.4, strain=0.1, ccd=0.4

## Eval

```bash
VERSION=finetune_stage0_v1 DEVICE=cuda:0 bash scripts/finetune/stage0/run_eval_vis.sh
```

Outputs under `results/stage0_meshground/assets/`:

```
checkpoints/finetune_stage0_v1/
logs/finetune_finetune_stage0_v1.log
metrics/metrics_table_*_latest.tsv
gif_val/rollout_steps_210_*/
```

## File map

```
scripts/finetune/stage0/
  preprocess.py / run_preprocess.py   # raw → Plan-B ready_data
  manifest.py / dataset.py            # body-unit indexing + training samples
  contact_geom.py                     # contact load + ground CCD
  train_loss.py                       # AR batch loss wrapper
  engine.py                           # training entry
  rollout.py / eval_val.py            # K=210 rollout eval + GIF
  configs/stage0_meshground*.toml
```
