# PDN Geometry Feature Extraction (from Route DEF)

从 CircuitNet route DEF 的 `SPECIALNETS` 提取 PDN 几何栅格特征，作为 IR-Drop 模型的空间先验通道（M1 FOLLOWPIN、M6/M8/TM2 STRIPE 等）。

所有提取与掩膜逻辑集中在 **`pdn_features.py`**（统一实现）。`extract_m1.py` 等四个脚本为向后兼容的薄封装，内部调用同一套逻辑。

## 架构

```
pdn_features.py          # 核心：DEF 解析、栅格化、批量提取、M1 掩膜
├── extract m1|m6|m8|tm2
└── mask    m6|m8|tm2

extract_m1.py            # 兼容封装 → extract --feature m1
extract_m6_stripe.py     # 兼容封装 → extract --feature m6
extract_m8_stripe.py     # 兼容封装 → extract --feature m8
extract_tm2_stripe.py    # 兼容封装 → extract --feature tm2
```

## CLI Overview

| Subcommand | `--feature` | DEF rule | Default output |
|------------|-------------|----------|----------------|
| `extract` | `m1` | `M1 ... SHAPE FOLLOWPIN` | `m1_features_decompressed/M1_followpin/` |
| `extract` | `m8` | `M8 ... SHAPE STRIPE` | `m8_features_decompressed/M8_stripe/` |
| `extract` | `m6` | `M6 ... SHAPE STRIPE` | `m6_features_decompressed/M6_stripe/` |
| `extract` | `tm2` | `M7 ... SHAPE STRIPE` (N14) | `tm2_features_decompressed/TM2_stripe/` |
| `mask` | `m8` | — | `M8_stripe_m1mask/` |
| `mask` | `m6` | — | `M6_stripe_m1mask/` |
| `mask` | `tm2` | — | `TM2_stripe_m1mask/` |

Mask formula: `stripe_masked = stripe * 1(M1_followpin > threshold)`

## Quick Start

### 1. Prepare DEF files

Unpack route DEF files to `data/DEF_extracted/DEF/`.

### 2. Extract M1 FOLLOWPIN

```bash
python feature_extraction/pdn/pdn_features.py extract --feature m1 \
  --src ./data/DEF_extracted/DEF \
  --dst ./data/m1_features_decompressed \
  --jobs 8
```

### 3. Extract M8 STRIPE and apply M1 mask (N28 main experiment)

```bash
python feature_extraction/pdn/pdn_features.py extract --feature m8 \
  --src ./data/DEF_extracted/DEF \
  --dst ./data/m8_features_decompressed \
  --jobs 8

python feature_extraction/pdn/pdn_features.py mask --feature m8 \
  --stripe-dir ./data/m8_features_decompressed/M8_stripe \
  --m1-dir ./data/m1_features_decompressed/M1_followpin \
  --out-dir ./data/m8_features_decompressed/M8_stripe_m1mask \
  --jobs 8
```

Legacy flags `--m6-dir`, `--m8-dir`, and `--tm2-dir` are still accepted by the `mask` subcommand.

### 4. Package training set

You also need CircuitNet `IR_drop_features_decompressed/` (power + labels):

```bash
cd routability_ir_drop_prediction
python preprocess_scripts/generate_training_set.py \
  --task IR_Drop_m1_m8 \
  --data_path ../data \
  --save_path ../data
```

This produces `data/IR_Drop_m1_m8/{feature,label}/` with 26 input channels.

## Supported `--task` names

| `--task` | PDN features | Channels |
|----------|--------------|----------|
| `IR_drop` | M1 only + power | 25 |
| `IR_Drop_m1_m8` | M1 + M8_m1mask + power | 26 |
| `IR_Drop_m1_m6` | M1 + M6_m1mask + power | 26 |
| `IR_Drop_m1_tm2` | M1 + TM2_m1mask + power | 26 |

## One-shot pipelines

```bash
# N28 M1+M8
bash feature_extraction/pdn/run_m1_m8_pipeline.sh

# N28 M1+M6
bash feature_extraction/pdn/run_m1_m6_pipeline.sh

# N14 M1+TM2
bash feature_extraction/pdn/run_m1_tm2_pipeline.sh
```

Environment variables: `DEF_SRC`, `DATA_ROOT`, `SAVE_ROOT`, `JOBS`.

## Python API

```python
from feature_extraction.pdn import rasterize_m1_followpin, mask_m8_by_m1, parse_gcell_grid
```

## Further reading

Full experiment workflow and paper comparisons:
[`routability_ir_drop_prediction/docs/FEATURE_EXTRACTION.md`](../../routability_ir_drop_prediction/docs/FEATURE_EXTRACTION.md)
