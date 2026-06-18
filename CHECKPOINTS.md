# Checkpoint 选模说明

汇总各 IR-Drop 实验的最优 epoch 与 NRMS/SSIM 等指标，便于从 `checkpoints/` 选取权重。指标来自 `train.log` 中 Test Epoch 记录；部分实验另有 FP16 部署验证。

> **权重位置**：`checkpoints/`（约 1.7 GB，已在 `.gitignore` 中）  
> **下载方式**：从 [GitHub Release v1.0.0](https://github.com/cwr-2001/pdn-irdrop-analysis/releases/tag/v1.0.0) 下载 `checkpoints-v1.0.0.tar.gz`，解压到仓库根目录：
>
> ```bash
> cd CircuitNet-IRDrop
> curl -L -o checkpoints.tar.gz \
>   https://github.com/cwr-2001/pdn-irdrop-analysis/releases/download/v1.0.0/checkpoints-v1.0.0.tar.gz
> tar -xzf checkpoints.tar.gz -C checkpoints/
> ```

---

## 方法总览

| ID | 方法 | 数据集 | Best Epoch | NRMS ↓ | SSIM ↑ | 权重文件 |
|----|------|--------|------------|--------|--------|----------|
| `mavi_attention_n28` | MAVI_Attention | N28 Layout 26ch | 90 | 0.1007 | 0.8156 | `mavi_attention_n28.pth` |
| `mavi_tsde_layout_n28` | MAVI_TSDE Layout | N28 | 115 | 0.0824 | — | `mavi_tsde_layout_n28.pth` |
| `mavi_tsde_m1_n28` | MAVI_TSDE + M1 | N28 | 150 | 0.0799 | 0.8592 | `mavi_tsde_m1_n28.pth` |
| **`mavi_tsde_m1_m8_n28`** | **MAVI_TSDE + M1+M8 ★ N28 主模型** | N28 | 135 | **0.0793** | **0.8643** | `mavi_tsde_m1_m8_n28.pth` |
| `mavi_tsde_m1_m6_n28` | MAVI_TSDE + M1+M6 | N28 | 130 | 0.0792 | 0.8598 | `mavi_tsde_m1_m6_n28.pth` |
| `mavi_tsde_m1_n14` | MAVI_TSDE + M1 | N14 | 80 | 0.1546 | 0.6143 | `mavi_tsde_m1_n14.pth` |
| **`mavi_tsde_tm2_n14`** | **MAVI_TSDE + TM2 ★ N14 最优** | N14 | 105* | **0.1343** | 0.6729 | `mavi_tsde_tm2_n14.pth`† |
| `mavi_tsde_m6_n14` | MAVI_TSDE + M6 | N14 | 85 | 0.1541 | 0.6263 | `mavi_tsde_m6_n14.pth` |
| `power_only_n14_mae` | 仅功耗消融 | N14 | 70 | 0.1750 | 0.5545 | `power_only_n14_mae.pth` |

\* 训练日志显示 ep105 NRMS 最低（0.1343），但该 epoch 权重已从磁盘清理。  
† 当前保留 ep155（NRMS 0.1357）作为可用最优 checkpoint。

---

## 选模要点

### N28 主模型：`mavi_tsde_m1_m8_n28`

- 实验目录：`irdrop_m1_m8_tsde`
- 输入：M1 FOLLOWPIN + M8 STRIPE（M1 掩膜）+ 功耗时序，共 26 通道
- ep135：NRMS 0.0793，SSIM 0.8643，F1 0.800
- FP16 部署与 FP32 数值一致（Δ NRMS ≈ 0），batch=1 约 10.9 ms

### N14 最优：`mavi_tsde_tm2_n14`

- 实验目录：`irdrop_m1_tm2_n14`
- TM2 特征在 N14 上显著优于 M1-only（0.1343 vs 0.1546）
- 配置：`configs/mavi_tsde_tm2_n14.json`，CSV 为 `files/filtered/*_tm2.csv`

### 消融：`power_only_n14_mae`

- 仅 24 通道功耗图 + L1Loss，NRMS 0.175
- 说明 PDN 几何特征对精度有显著贡献

---

## 实验演进

```
Layout 26ch
  ├── MAVI_Attention     → NRMS 0.1007 (ep90)
  └── MAVI_TSDE          → NRMS 0.0824 (ep115)
        └── + M1           → NRMS 0.0799 (ep150)
              ├── + M8     → NRMS 0.0793 (ep135) ★ N28 最优
              └── + M6     → NRMS 0.0792 (ep130)

N14 迁移
  ├── M1                 → NRMS 0.1546 (ep80)
  ├── TM2                → NRMS 0.1343 (ep105) ★ N14 最优
  ├── M6                 → NRMS 0.1541 (ep85)
  └── Power-only         → NRMS 0.1750 (ep70)
```

---

## 使用示例

```bash
cd ir_drop_prediction

# 测试 N28 主模型（先在 JSON 中设置 dataroot）
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json --test_only

# FP16 部署评测
python deploy/test_eval.py \
  --arg_file configs/mavi_tsde_m1_m8_n28.json \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth \
  --backend fp16
```

---

## 数据目录对照

| 方法 | 数据目录（打包后） | 标注 CSV |
|------|-------------------|----------|
| N28 Layout | `data/IR_drop` | `files/train_N28.csv` |
| N28 M1 | `data/IR_drop_m1_followpin` | 同上 |
| N28 M1+M8 | `data/IR_Drop_m1_m8` | 同上 |
| N28 M1+M6 | `data/IR_Drop_m1_m6` | 同上 |
| N14 M1 | `data/IR_drop_N14` | `files/filtered/train_N14.csv` |
| N14 TM2 | `data/IR_Drop_m1_tm2` | `files/filtered/train_N14_tm2.csv` |
| N14 M6 | `data/IR_Drop_m1_m6` | `files/filtered/train_N14_m6.csv` |

打包命令见 `preprocess_scripts/generate_training_set.py --help`。
