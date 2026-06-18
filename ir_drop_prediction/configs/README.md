# 预设配置说明

所有配置通过 `python main.py --arg_file configs/<name>.json` 加载。  
测试前请确认 `dataroot` 与 `pretrained` 指向本地路径。

## N28（CircuitNet-N28，测试 3164 样本）

| 文件 | 模型 | 输入特征 | 说明 |
|------|------|----------|------|
| `mavi_tsde_m1_m8_n28.json` | MAVI_TSDE | M1 + M8_m1mask + power（26ch） | **N28 主模型**，NRMS 0.0793 |
| `mavi_tsde_m1_m6_n28.json` | MAVI_TSDE | M1 + M6_m1mask + power | M6 变体，指标与 M8 接近 |
| `mavi_tsde_m1_n28.json` | MAVI_TSDE | M1 + power（25ch） | 仅 M1 PDN |
| `mavi_tsde_layout_n28.json` | MAVI_TSDE | Layout 26ch（cell_density 等） | TSDE 架构消融基线 |
| `mavi_attention_n28.json` | MAVI_Attention | Layout 26ch | Attention 基线 |

**数据目录**（打包后）：

| 配置 | `dataroot` 示例 |
|------|-----------------|
| layout / attention | `./data/IR_drop` |
| M1 only | `./data/IR_drop_m1_followpin` |
| M1+M8 | `./data/IR_Drop_m1_m8` |
| M1+M6 | `./data/IR_Drop_m1_m6` |

标注 CSV 统一使用 `files/train_N28.csv`、`files/test_N28.csv`。

## N14（CircuitNet-N14，测试约 3500 样本）

| 文件 | 模型 | 输入特征 | 说明 |
|------|------|----------|------|
| `mavi_tsde_tm2_n14.json` | MAVI_TSDE | M1 + TM2_m1mask + power | **N14 最优** |
| `mavi_tsde_m1_n14.json` | MAVI_TSDE | M1 + power | N14 M1 基线 |
| `mavi_tsde_m6_n14.json` | MAVI_TSDE | M1 + M6_m1mask + power | N14 M6 变体 |
| `power_only_n14_mae.json` | MAVI_TSDE | 仅 power 24ch + L1Loss | 消融：验证 PDN 特征必要性 |

标注 CSV 统一使用 `files/train_N14.csv`、`files/test_N14.csv`。

## 常用字段

| 字段 | 含义 |
|------|------|
| `task` | `irdrop_mavi_tsde` 等，决定 `configs.py` 中的默认参数组 |
| `test_only` | `true` 时只跑测试集评测 |
| `dataroot` | 含 `feature/`、`label/` 子目录的数据根路径 |
| `pretrained` | 测试时加载的 `.pth` 路径 |
| `save_path` | 训练输出目录（checkpoint、日志、可视化） |
| `eval_metric` | 评测指标列表 |
| `f1_mode` | `top10`（默认）或 `fixed` |
| `edge_weight` | `IRDropHybridLoss` 中 Sobel 边缘项权重 |

## 打包命令对照

```bash
python preprocess_scripts/generate_training_set.py --task IR_Drop_m1_m8 ...
python preprocess_scripts/generate_training_set.py --task IR_Drop_m1_m6 ...
python preprocess_scripts/generate_training_set.py --task IR_Drop_m1_tm2 ...
python preprocess_scripts/generate_training_set.py --task IR_Drop_m6_tm2 ...
python preprocess_scripts/generate_training_set.py --task IR_drop ...      # layout 26ch
```
