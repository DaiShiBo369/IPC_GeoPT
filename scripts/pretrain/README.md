# GeoPT Transolver pseudo-pretrain (Unisoma parity)

Dynamics-lifted pretraining on pseudo rollouts from `geometry_pretrain_factory`. Trains **Transolver from scratch** on the same data, split, features, loss, and hyperparameters as the reference **Unisoma** run in `/essfs10/qianrui/code/Unisoma/scripts/pretrain/`.

---

## 训练策略详解（中文 · 可学习版）

> Unisoma 侧对照实现见 `/essfs10/qianrui/code/Unisoma/scripts/pretrain/README.md` 同名章节；**数据、损失、课程、验证逻辑两边共用**，仅 forward 与硬件不同。

### 0. 一句话目标

在 **相同伪数据与训练协议** 下，对比 **GeoPT（Transolver 点云 Transformer）** 与 **Unisoma（图网络）** 学习「布料顶点加速度」的能力；训练分 **单步 warmup** 与 **多步自回归（AR）** 两阶段，为后续 IPC rollout 提供初始化权重。

### 1. 端到端流水线

```mermaid
flowchart TD
  A[rollout_*.pt 磁盘文件] --> B[manifest 索引 train/val]
  B --> C[Dataset.__getitem__ 单样本]
  C --> D[DataLoader + collate 组 batch]
  D --> E{训练开始前}
  E --> F[300 batch 拟合 Normalizer]
  F --> G[训练 epoch 循环]
  G --> H[按 epoch 决定 rollout_steps]
  H --> I[_compute_batch_loss AR 循环]
  I --> J[backward + optimizer + scheduler]
  J --> G
  G --> K{每 5 epoch?}
  K -->|是| L[val 同 rollout_steps]
  L --> M[best / periodic checkpoint]
```

**代码入口：** `train.py::main()` → `build_datasets()` → `train_loop()`。

---

### 2. 数据从哪里来（`manifest.py`）

1. 扫描 `output_root/{train_subdir, val_subdir}/** /rollout_*.pt`。
2. 路径解析为 `RolloutRef`：`group/mesh_id`（如 `prism/prism_n17`）、`rollout_id`。
3. `split_mode=factory`：train / val **目录物理隔离**（val 为 OOD 几何）。
4. `families=["prism"]`：只保留 prism 子目录。
5. prism 子集：**train 35 mesh × 25 rollout = 875**；**val 3 mesh × 1 rollout = 3**。

每个 `rollout_*.pt` 含：`x,v,a`（位姿/速度/加速度轨迹）、`f_ext_schedule`、`dense_field_weight`、`edge_index`（静态网格边）、`material`、`meta`（`dt`、`force_direction` 等）。

---

### 3. 单个训练样本如何构造（`dataset.py::__getitem__`）

**定义：** 一个样本 = **一条 rollout 上的一个随机起始时刻 `t₀`**，并预取最长 `K=max_ar_steps`（v2 为 12）步 GT 序列。

逐步操作：

| 步骤 | 操作 | 张量形状 / 说明 |
|------|------|-----------------|
| ① 加载 | `torch.load(rollout_*.pt)` | `x,v,a`: `[T,N_full,3]` |
| ② 规范化 | `canonicalize_rollout()` | 用 `x_rest` 求 center；`scale=max‖x_rest-center‖`；`x,v,a,f_ext` 除以 scale |
| ③ 选 `t₀` | `rng.randint(0, T-K-1)` | 保证后面还有 K 步 GT |
| ④ 顶点子采样 | `subsample_vertex_indices(N_full → N)` | GeoPT v2: N=720；Unisoma: N=512；可复现 seed |
| ⑤ 边重索引 | `subsample_edge_index()` | 只保留两端都在子集内的边；索引映射到 `[0,N-1]`；**不同 mesh 的 E 不同** |
| ⑥ 构特征序列 | `k=0..K-1` 循环 | 见下节 |

对每一步 `k`，时刻 `t = t₀+k`：

- `deformable_seq[k]`：`build_deformable_features(x[t], v[t], mat)` → **`(1,N,13)`**
- `load_seq[k]`：`build_load_features(f_ext[t], dense_w, meta)` → **`(1,N,12)`**
- `target_acc_seq[k]`：GT 加速度 `a[t]` → **`(1,N,3)`**
- `next_pos_seq[k]`：GT 下一帧位置 `x[t+1]` → **`(1,N,3)`**（供 edge loss）

返回 dict：`deformable_seq`（长度 K 的 list）、`load_seq`、`target_acc_seq`、`next_pos_seq`、`edge_index (E,2)`。

---

### 4. 特征语义（`features.py`）

#### 4.1 Deformable 13 维（Unisoma 原生流）

```
[pos_x, pos_y, pos_z,           # 3  当前位置
 vel_x, vel_y, vel_z,           # 3  当前速度
 log10(k), log10(c), mass, dt,  # 4  材料标量（每顶点广播）
 0, 0, 0]                       # 3  padding
```

#### 4.2 Load 12 维（外力 + dense field 提示）

```
[f_ext_x,y,z,                   # 3  外力
 dense_field_weight,             # 1  体素场权重
 force_dir_x,y,z,                # 3  meta 中力方向
 force_strength,                 # 1
 log10(k), log10(c), dt, mass]  # 4  与 deformable 一致的全局材料
```

#### 4.3 GeoPT 映射（仅 Transolver）

```python
pos = deform[..., :3]                          # (B,N,3)
fx  = cat(deform[..., 3:], load, dim=-1)      # (B,N,22) = vel(3)+mat(7)+load(12)
net(pos, fx) → acc (B,N,3)
```

**Unisoma 不拆 pos/fx**，直接把 13D deform + 12D load + 边特征送入图网络。

---

### 5. Batch 拼接（`collate_pretrain_batch`）

`batch_size=2` 时：

1. **顶点数 N、AR 长度 K** 必须一致 → `deformable_seq[k]` 等在 dim=0 **cat** 成 `(B,N,·)`。
2. **边数 E** 可不一致 → 若 `E` 相同则 `edge_index` stack 为 `(B,E,2)`；否则退回 **`list[Tensor(E_b,2)]`**。
3. Edge loss / Unisoma forward 对 list **逐样本循环**；GeoPT Transolver forward **始终 batched**，不受边 list 影响。

---

### 6. Normalizer（`normalizers.py`）— 训练前统计

**四个在线归一化器**（与 Unisoma 布局一致）：

| 名称 | 维度 | 累积对象 |
|------|------|----------|
| `current_deformable_0` | 13 | `deformable_seq[0]` |
| `load_0` | 12 | `load_seq[0]` |
| `target_deformable_0` | 3 | `target_acc_seq[0]`（预测目标） |
| `current_deformable_0_edges` | 1 | 边长 `‖x_i-x_j‖` |

**流程：**

1. 训练前遍历 **300 个 train batch**，`accumulate=True` 只更新 running mean/std，**不反传**。
2. 保存到 `normalizers/*.pth`。
3. 训练时：`x_norm = (x - mean) / std`；loss 在 **归一化加速度空间** 算 MSE；`inverse()` 还原物理加速度用于积分状态。

GeoPT 额外拆分：deform normalizer 作用于 `pos+fx[:10]`，load normalizer 作用于 `fx[10:]`，与 Unisoma 两路统计一致。

---

### 7. 单步前向与损失（`_step_loss`）

对 **某一个 AR 步 k**，输入当前 `state`（即 deformable 特征）：

#### GeoPT

```
1. pos = state[..., :3]
2. 训练噪声：pos_noisy = pos + N(0, σ²), σ=noise_sigma=1e-3
3. deform_load_to_pos_fx → (pos_noisy, fx)
4. 归一化 → Transolver(n_pos, n_fx) → n_acc → inverse → pred_acc
5. loss_acc = MSE(normalize(pred_acc), normalize(target_acc))
6. pred_pos = Euler一步：pos + (vel + pred_acc)  （_update_state）
7. loss_edge = edge_strain_loss(pred_pos, gt_next_pos, edge_index)
```

#### Unisoma（差异）

- Forward **使用边**：`edges_from_index` 得边长 → edge normalizer → `net([load],[deform],edges)`。
- 噪声加在 **整个 state** 上（`_maybe_noise`），不只 pos。
- 若 `edge_index` 为 per-sample list，**逐样本 forward 再 cat**。

#### 边应变损失（`cloth_physics_loss.py`）

对每条边 `(i,j)`：

```
strain = (‖pred_i-pred_j‖ - ‖gt_i-gt_j‖) / denom
loss_edge = mean(strain²)   # denom 用 median(gt边长) 做鲁棒归一化，strain 截断到 ±10
```

---

### 8. 多步 AR 训练核心（`_compute_batch_loss`）

**当前 epoch 的有效步数：**

```python
rollout_steps = 1                    if epoch < ar_warmup_epochs  # ep 0..49 → 1
              = rollout_train_steps  else                         # ep 50.. → 12
```

**对一个 batch 的循环（`k = 0 .. rollout_steps-1`）：**

```
state ← batch["deformable_seq"][0]     # k=0 用 GT 初始状态

for k in 0..K-1:
    用 state, load_seq[k], target_acc_seq[k], next_pos_seq[k] 算 _step_loss
    若 k==0: 累加 loss_acc, loss_edge 到 total_acc, total_edge
    若 k>0:  累加 (loss_acc + w_edge*loss_edge) 到 total_ar

    # 截断 BPTT（关键！）
    state ← Euler更新(state, pred_acc) 后 .detach()   # 下一步输入切断反传链

总 loss:
L = total_acc + w_edge·total_edge + w_rollout · (total_ar / max(1, K-1))
    w_edge=0.05, w_rollout=0.1
```

**语义解读：**

| 阶段 | `k=0` | `k≥1` |
|------|-------|-------|
| 输入状态 | GT `deformable_seq[0]` | **上一步模型预测** 更新后的状态（已 detach） |
| 监督 | GT `target_acc_seq[k]` | 同左 |
| 损失权重 | 进入主项 `L_acc + w_edge·L_edge` | 进入 rollout 项，均值后 ×0.1 |

**这不是 teacher forcing 全 GT 状态**：从第 2 步起，状态由 **模型自己的加速度预测** 积分得到（与推理一致），但 **梯度不穿过整个时间链**（截断 BPTT），每步独立反传，省内存且 GeoPT 可双卡并行。

**Warmup（K=1）**：只执行 `k=0`，等价于纯单步动力学学习。

---

### 9. 一个 training step 的时间线

以 v2、epoch 60（`rollout_steps=12`）、`batch_size=2` 为例：

```
1. DataLoader 取出 2 个样本 → collate → deformable_seq[0] 形状 (2,N,13)
2. optimizer.zero_grad()
3. _compute_batch_loss:
     重复 12 次：
       a. GeoPT: 一次 batched Transolver forward (2,N,·)  [DataParallel 拆到 2 GPU]
       b. 算 loss_acc + loss_edge
       c. state ← detach 后的预测状态
     合并为标量 loss
4. loss.backward()        # 12 个独立 forward 的梯度累加到参数
5. [Unisoma] clip_grad_norm_(max=1)
6. optimizer.step()
7. CosineAnnealingLR.step()   # 按 **每个 batch** 步进，总步数 = epochs × batches_per_epoch
```

**耗时：** AR 阶段约为 warmup 的 **~12×** /epoch（每 batch 12 次 forward）。

---

### 10. 验证（val loss 怎么算？）

**与训练使用完全相同的 `rollout_steps` 和 `_compute_batch_loss`**，包裹在 `torch.no_grad()`：

| Epoch | `rollout_steps` | 含义 |
|-------|-----------------|------|
| 1–50 | **1** | val 只评单步加速度误差 |
| 51–250 | **12** | val 评 12 步 AR 协议下的复合 loss |

**不是**「val 永远 1 步」或「val 用全轨迹积分」；日志里 `val_loss=... ar_steps=...` 必须一起看。

Val DataLoader：`batch_size=1`，最多 `eval_batches=100` 个 batch，对 3 个 val rollout 重复采样。

---

### 11. Checkpoint

| 类型 | 触发 | 文件名 | 内容 |
|------|------|--------|------|
| Best | val 创新低 | `*_best_pretrain_v2.pt` | `state_dict, epoch, val_loss, train_loss, rollout_steps, config` |
| Periodic | 每 5 epoch | `*_epoch_0050_pretrain_v2.pt` | 同上 |

**注意：** AR 阶段 val 常高于 warmup best → **评估 12 步 rollout 应用 periodic 存档**，不要只用 warmup 的 best。

---

### 12. GeoPT vs Unisoma 差异一览

| 环节 | GeoPT | Unisoma |
|------|-------|---------|
| 点子采样 N | 720（v2 config） | 512 |
| Forward 输入 | `pos(3)+fx(22)` | deform13 + load12 + **边特征** |
| 边在 forward | 否 | **是** (`use_edge`) |
| Forward 批处理 | 全程 batched | 边数不同时 **per-sample** |
| GPU | 双卡 DP，物理 GPU 2,6 | 单卡，物理 GPU 1 |
| AR 稳定性 | 截断 BPTT | 截断 BPTT + **grad_clip=1.0** |
| 噪声 | 只加在 position | 加在整个 state |

---

### 13. 实验版本与结果摘要

| 版本 | K | Warmup | Epochs | GeoPT best val | Unisoma best val |
|------|---|--------|--------|----------------|------------------|
| v1 | 3 | 20 | 200 | **0.0083** | 0.0314 |
| v2 warmup | 1 | 50 | — | 0.0185 @ep30 | 0.0290 @ep50 |
| v2 AR ≈ep75 | 12 | — | — | val≈0.16↓ | val≈0.08↓ |

**曾踩过的坑：**

- 12 步 **全链 BPTT** → GeoPT 系统 RAM OOM（~466GB）被 kill；已改截断 BPTT。
- 不同 mesh **边数不同** → 已实现 list collate。
- Unisoma 假多卡 → 已改单卡。

---

## GPU 配置（GeoPT / Unisoma 同一套）

TOML 里 **`gpu_ids` = 机器物理 GPU 编号**；代码自动设置 `CUDA_VISIBLE_DEVICES`，训练/推理内部统一用 `cuda:0`（多卡时为 logical `[0,1,...]` + DataParallel）。

```toml
gpu_ids = [4, 5]   # 双卡 DataParallel；batch_size >= 2
gpu_ids = [1]      # 单卡
```

Eval/GIF 临时换卡：`DEVICE=cuda:3 bash scripts/pretrain/eval_val.sh`（覆盖 TOML，物理 GPU 3）。

Transolver 每 AR 步做一次 **batched** forward，DataParallel 可正常利用双卡。AR 步间使用截断 BPTT，避免 12 步全链反传导致内存爆炸。

## Quick start

```bash
conda activate geopt   # needs torch, toml
cd /essfs10/qianrui/code/GeoPT

# Smoke test (~2 epochs, prism subset)
bash scripts/pretrain/smoke.sh

# Full factory split (background)
bash scripts/pretrain/launch.sh

# Or foreground with default config:
python -u scripts/pretrain/train.py
```

Override config:

```bash
export GEOPT_PRETRAIN_CONFIG=/path/to/your.toml
```

## Unisoma parity table

| Item | Unisoma | GeoPT (this) |
|------|---------|--------------|
| Data root | `geometry_pretrain_factory/pseudo_data/output` | same |
| Split | `factory`, `families=["prism"]` | same |
| Train / val | 35 meshes / 875 rollouts · 3 / 3 | same (one sample per rollout) |
| Vertex sample | 512 (GeoPT v2 当前 720，见 config) | same recipe |
| Canonicalize | center + scale from `x_rest` | same formulas |
| Feature semantics | deform 13D + load 12D | `pos=x`, `fx=v+mat+load` (22D) |
| Normalizers | 300 batches, deform/load/target/edge | same accumulators (split applied to pos/fx) |
| Loss | MSE acc + 0.05 edge + 0.1 AR | same |
| AR warmup | v1: 20ep K=1→K=3; **v2: 50ep K=1→K=12** | same |
| Optimizer | Adam lr=3e-4, cosine floor lr/5 | same |
| Backbone | Unisoma 128D × 4 processors | Transolver 8L × 256D |
| Edges in forward | yes (`use_edge`) | no (edge loss only) |
| Init | random | random (no `GeoPT_8layers.pt`) |

## Feature mapping

Unisoma streams → Transolver inputs:

```
pos = x_t                           # (N, 3)
fx  = v_t                           # (N, 3)
    + log10(k), log10(c), mass, dt, pad(3)   # (N, 7)
    + f_ext, dense_w, force_dir, strength, log10(k), log10(c), dt, mass  # (N, 12)
```

Normalization uses Unisoma-equivalent per-stream stats: deform normalizer on `pos + fx[:10]`, load normalizer on `fx[10:]`.

## Config

| File | Purpose |
|------|---------|
| `configs/pseudo_pretrain_dense_field.toml` | Main run (**v2**, K=12) |
| `configs/pseudo_pretrain_v1_eval.toml` | v1 eval/vis (K=3) |
| `configs/pseudo_pretrain_smoke.toml` | Auto-generated by `smoke.sh` |

`[pretrain.transolver]` replaces Unisoma's `[pretrain.unisoma]`; all data/hyperparameter keys match.

## Outputs

```
results/pseudo_pretrain_dense_field/assets/
  checkpoints/pretrain_v2/
    Transolver_pretrain_best_pretrain_v2.pt
    Transolver_pretrain_epoch_0050_pretrain_v2.pt   # periodic (every 5 ep)
  normalizers/Transolver_pretrain_{points|edges}_{name}_{version}.pth
  logs/pretrain_pretrain_v2.log
```

Compare with Unisoma:

```
/essfs10/qianrui/code/Unisoma/results/pseudo_pretrain_dense_field/assets/logs/pretrain_pretrain_v1.log
```

## File map

```
scripts/pretrain/
  train.py              Transolver training loop
  dataset.py            PseudoPretrainDataset (ported)
  manifest.py           Factory split indexing
  features.py           build_geopt_features + canonicalize
  static_edges.py       Vertex/edge subsample
  normalizers.py        Online normalizers (Unisoma parity)
  cloth_physics_loss.py edge_strain_loss
  checkpoint.py         Load pretrain weights
  launch.sh / smoke.sh
  configs/
```

## Post-train val eval & visualization (v1, K=3)

**v2 is training with K=12** — for test/vis use the finished **v1** checkpoint and `pseudo_pretrain_v1_eval.toml` (defaults in shell scripts).

| What | v1 (test now) | v2 (training) |
|------|---------------|---------------|
| Config | `configs/pseudo_pretrain_v1_eval.toml` | `configs/pseudo_pretrain_dense_field.toml` |
| AR steps | **3** | 12 |
| Checkpoint | `Transolver_pretrain_best_pretrain_v1.pt` | `…_pretrain_v2.pt` (in progress) |
| Val meshes | 3 prism OOD (`prism_n17/35/51`) | same when using prism `families` |

### One-shot bundle (recommended)

```bash
cd /essfs10/qianrui/code/GeoPT
DEVICE=cuda:3 bash scripts/pretrain/run_eval_vis.sh
```

Writes everything under `assets/gif_val/rollout_steps_{K}_{version}/` (v1 K=3 → `rollout_steps_3_v1/`):

```
gif_val/rollout_steps_3_v1/
  compare_summary.json
  loss_curve.png
  test_n17/
    val_metrics_pretrain_v1.json
    prism_n17_init_000_obj_00_gt.gif
    prism_n17_init_000_obj_00_pred.gif
    error_maps/...
  test_n35/...
  test_n51/...
  train_n18/...
  train_n50/...
```

### Individual steps

```bash
# 1) metrics only
DEVICE=cuda:0 bash scripts/pretrain/eval_val.sh --rollout-steps 3

# 2) GIFs only (defaults to gif_val/rollout_steps_{K}_{version}/)
DEVICE=cuda:0 FULL_MESH=1 bash scripts/pretrain/export_gif.sh --stride 2 --fps 15 --max-frames 30

# 3) loss plot only
bash scripts/pretrain/plot_loss.sh --out-png assets/gif_val/rollout_steps_3_v1/loss_curve.png

# 4) single val mesh only
VARIANT=test_n17 DEVICE=cuda:0 bash scripts/pretrain/run_eval_vis.sh
```

**Override checkpoint** (if not using default v1 best):

```bash
CHECKPOINT=results/pseudo_pretrain_dense_field/assets/checkpoints/pretrain_v1/Transolver_pretrain_best_pretrain_v1.pt \
  DEVICE=cuda:0 bash scripts/pretrain/eval_val.sh --rollout-steps 3
```

**When v2 finishes**, point at v2 config + checkpoint:

```bash
GEOPT_PRETRAIN_CONFIG=scripts/pretrain/configs/pseudo_pretrain_dense_field.toml \
CHECKPOINT=results/.../Transolver_pretrain_best_pretrain_v2.pt \
DEVICE=cuda:0 bash scripts/pretrain/eval_val.sh --rollout-steps 12
```

Outputs:

```
assets/eval/val_metrics_pretrain_v1.json
assets/eval/loss_curve_pretrain_v1.png
assets/eval/loss_curve_pretrain_v1.json
assets/gif_val/{mesh}_obj_00_gt.gif
assets/gif_val/{mesh}_obj_00_pred.gif
assets/gif_val/export.log
```

## Load checkpoint

```python
from scripts.pretrain.checkpoint import load_pretrain_into_transolver
from scripts.pretrain.train import _build_model

net = _build_model(config["pretrain"]["transolver"])
missing, unexpected = load_pretrain_into_transolver(
    net, "results/pseudo_pretrain_dense_field/assets/checkpoints/pretrain_v1/Transolver_pretrain_best_pretrain_v1.pt"
)
```
