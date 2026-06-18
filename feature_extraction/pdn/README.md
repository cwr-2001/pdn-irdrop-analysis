# PDN Geometry Feature Extraction (from Route DEF)

Rasterize PDN geometry from CircuitNet route DEF `SPECIALNETS` as spatial prior channels for IR-Drop models. Pipelines are organized by **process node (N28 / N14)** and **PDN combination**; individual layers can also be extracted alone.

All logic lives in **`pdn_features.py`**; **`run_pipeline.sh`** is the pipeline entry point.

## Recommended recipes ★

These match the best checkpoints in the repository:

```bash
# N28 main experiment (MAVI_TSDE + M1+M8, NRMS 0.0793)
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m8

# N14 best (MAVI_TSDE + M1+TM2, NRMS 0.1343)
bash feature_extraction/pdn/run_pipeline.sh pack n14_m1_tm2
```

| Node | Combo | Pack recipe | `--task` | Channels |
|------|-------|-------------|----------|----------|
| **N28 ★** | M1 + M8 | `n28_m1_m8` | `IR_Drop_m1_m8` | M1 + M8_m1mask + power (26ch) |
| **N14 ★** | M1 + TM2 | `n14_m1_tm2` | `IR_Drop_m1_tm2` | M1 + TM2_m1mask + power (26ch) |

## Other variants

| Node | Combo | Pack recipe | `--task` | Channels |
|------|-------|-------------|----------|----------|
| N28 | M1 + M6 | `n28_m1_m6` | `IR_Drop_m1_m6` | M1 + M6_m1mask + power (26ch) |
| N14 | M6 + TM2 | `n14_m6_tm2` | `IR_Drop_m6_tm2` | M6_m1mask + TM2_m1mask + power (26ch) |

N28 and N14 use separate route DEF directories (see environment variables below).

## Single-layer CLI

| Subcommand | `--feature` | DEF rule | Default output |
|------------|-------------|----------|----------------|
| `extract` | `m1` | `M1 ... SHAPE FOLLOWPIN` | `m1_features_decompressed/M1_followpin/` |
| `extract` | `m8` | `M8 ... SHAPE STRIPE` | `m8_features_decompressed/M8_stripe/` |
| `extract` | `m6` | `M6 ... SHAPE STRIPE` | `m6_features_decompressed/M6_stripe/` |
| `extract` | `tm2` | `M7 ... SHAPE STRIPE` | `tm2_features_decompressed/TM2_stripe/` |
| `mask` | `m6` / `m8` / `tm2` | — | `{layer}_stripe_m1mask/` |

Mask formula: `stripe_masked = stripe * 1(M1_followpin > threshold)`

## Prepare DEF files

```text
data/DEF_extracted/
├── N28/DEF/    # CircuitNet-N28 route DEF
└── N14/DEF/    # CircuitNet-N14 route DEF
```

If you only have one DEF tree, set `DEF_SRC` as a fallback for both nodes.

## Extract a single layer

```bash
# N28
bash feature_extraction/pdn/run_pipeline.sh extract m1  --node N28
bash feature_extraction/pdn/run_pipeline.sh extract m8  --node N28
bash feature_extraction/pdn/run_pipeline.sh mask m8

# N14
bash feature_extraction/pdn/run_pipeline.sh extract m1  --node N14
bash feature_extraction/pdn/run_pipeline.sh extract tm2 --node N14
bash feature_extraction/pdn/run_pipeline.sh mask tm2
```

Equivalent low-level command:

```bash
python feature_extraction/pdn/pdn_features.py extract --feature m8 \
  --src ./data/DEF_extracted/N28/DEF \
  --dst ./data/m8_features_decompressed --jobs 8
```

## One-shot pack (extract + mask + pack)

Recommended:

```bash
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m8   # N28 ★ M1+M8
bash feature_extraction/pdn/run_pipeline.sh pack n14_m1_tm2  # N14 ★ M1+TM2
```

Other variants:

```bash
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m6   # N28 M1+M6
bash feature_extraction/pdn/run_pipeline.sh pack n14_m6_tm2  # N14 M6+TM2
```

Legacy aliases: `m1_m8` → `n28_m1_m8`, `m1_m6` → `n28_m1_m6`, `m1_tm2` → `n14_m1_tm2`.

## Environment variables

| Variable | Meaning |
|----------|---------|
| `DEF_SRC_N28` | N28 route DEF dir (default `data/DEF_extracted/N28/DEF`) |
| `DEF_SRC_N14` | N14 route DEF dir (default `data/DEF_extracted/N14/DEF`) |
| `DEF_SRC` | Fallback when node-specific paths are unset |
| `DATA_ROOT` | Feature output root (default `data/`) |
| `SAVE_ROOT` | Packed training-set output root |
| `JOBS` | Parallel worker count |

## Manual packing

You also need CircuitNet `IR_drop_features_decompressed/` (power + labels):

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
