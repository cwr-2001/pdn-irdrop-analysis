# PDN Geometry Feature Extraction (from Route DEF)

从 CircuitNet route DEF 的 `SPECIALNETS` 提取 PDN 几何栅格特征。按 **工艺节点（N28 / N14）** 与 **PDN 组合** 组织流水线；各层也可单独提取。

所有逻辑集中在 **`pdn_features.py`**，流水线入口为 **`run_pipeline.sh`**。

## 推荐配方 ★

与仓库最优 checkpoint 对应，优先使用以下两条流水线：

```bash
# N28 主实验（MAVI_TSDE + M1+M8，NRMS 0.0793）
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m8

# N14 最优（MAVI_TSDE + M1+TM2，NRMS 0.1343）
bash feature_extraction/pdn/run_pipeline.sh pack n14_m1_tm2
```

| 工艺 | 组合 | pack 配方 | 打包 `--task` | PDN 通道 |
|------|------|-----------|---------------|----------|
| **N28 ★** | M1 + M8 | `n28_m1_m8` | `IR_Drop_m1_m8` | M1 + M8_m1mask + power（26ch） |
| **N14 ★** | M1 + TM2 | `n14_m1_tm2` | `IR_Drop_m1_tm2` | M1 + TM2_m1mask + power（26ch） |

## 其他变体

| 工艺 | 组合 | pack 配方 | 打包 `--task` | PDN 通道 |
|------|------|-----------|---------------|----------|
| N28 | M1 + M6 | `n28_m1_m6` | `IR_Drop_m1_m6` | M1 + M6_m1mask + power（26ch） |
| N14 | M6 + TM2 | `n14_m6_tm2` | `IR_Drop_m6_tm2` | M6_m1mask + TM2_m1mask + power（26ch） |

N28 / N14 使用各自的 route DEF 目录（见下方环境变量）。

## 单层提取（CLI）

| 子命令 | `--feature` | DEF 规则 | 默认输出 |
|--------|-------------|----------|----------|
| `extract` | `m1` | `M1 ... SHAPE FOLLOWPIN` | `m1_features_decompressed/M1_followpin/` |
| `extract` | `m8` | `M8 ... SHAPE STRIPE` | `m8_features_decompressed/M8_stripe/` |
| `extract` | `m6` | `M6 ... SHAPE STRIPE` | `m6_features_decompressed/M6_stripe/` |
| `extract` | `tm2` | `M7 ... SHAPE STRIPE` | `tm2_features_decompressed/TM2_stripe/` |
| `mask` | `m6` / `m8` / `tm2` | — | `{layer}_stripe_m1mask/` |

掩膜公式：`stripe_masked = stripe * 1(M1_followpin > threshold)`

## 准备 DEF

```text
data/DEF_extracted/
├── N28/DEF/    # CircuitNet-N28 route DEF
└── N14/DEF/    # CircuitNet-N14 route DEF
```

若仅有一个 DEF 目录，可设置 `DEF_SRC` 作为 N28/N14 的回退路径。

## 单独提取某一层

```bash
# N28 工艺
bash feature_extraction/pdn/run_pipeline.sh extract m1  --node N28
bash feature_extraction/pdn/run_pipeline.sh extract m8  --node N28
bash feature_extraction/pdn/run_pipeline.sh mask m8

# N14 工艺
bash feature_extraction/pdn/run_pipeline.sh extract m1  --node N14
bash feature_extraction/pdn/run_pipeline.sh extract tm2 --node N14
bash feature_extraction/pdn/run_pipeline.sh mask tm2
```

等价的底层命令：

```bash
python feature_extraction/pdn/pdn_features.py extract --feature m8 \
  --src ./data/DEF_extracted/N28/DEF \
  --dst ./data/m8_features_decompressed --jobs 8
```

## 一键打包（extract + mask + pack）

推荐：

```bash
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m8   # N28 ★ M1+M8
bash feature_extraction/pdn/run_pipeline.sh pack n14_m1_tm2  # N14 ★ M1+TM2
```

其他变体：

```bash
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m6   # N28 M1+M6
bash feature_extraction/pdn/run_pipeline.sh pack n14_m6_tm2  # N14 M6+TM2
```

旧别名仍可用：`m1_m8` → `n28_m1_m8`，`m1_m6` → `n28_m1_m6`，`m1_tm2` → `n14_m1_tm2`。

## 环境变量

| 变量 | 含义 |
|------|------|
| `DEF_SRC_N28` | N28 route DEF 目录（默认 `data/DEF_extracted/N28/DEF`） |
| `DEF_SRC_N14` | N14 route DEF 目录（默认 `data/DEF_extracted/N14/DEF`） |
| `DEF_SRC` | 上述两者均未设置时的回退路径 |
| `DATA_ROOT` | 特征解压/输出根目录（默认 `data/`） |
| `SAVE_ROOT` | 打包后训练集输出根目录 |
| `JOBS` | 并行 worker 数 |

## 手动打包

还需 CircuitNet `IR_drop_features_decompressed/`（功耗 + 标签）：

```bash
cd ir_drop_prediction
python preprocess_scripts/generate_training_set.py \
  --task IR_Drop_m1_tm2 \
  --data_path ../data \
  --save_path ../data
```

## Python API

```python
from feature_extraction.pdn import FEATURE_SPECS, extract_from_def, mask_by_m1

extract_from_def(def_path, out_root, FEATURE_SPECS["tm2"])
```
