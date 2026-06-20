# Preset Configuration Reference

Load any preset with `python main.py --config configs/<name>.json` (alias `--arg_file`).  
Before testing, set `dataroot` and `pretrained` to local paths.  
Pretrained weights: [Google Drive](https://drive.google.com/drive/folders/1XASObE39uaO1KNJmVd_NYTBPWkAdyygS) → `checkpoints/` (see [checkpoints/README.md](../../checkpoints/README.md)).

## N28 (CircuitNet-N28, 3164 test samples)

| File | Model | Input features | Notes |
|------|-------|----------------|-------|
| `irdrop_m1_m6_6s20t_n28.json` | MAVI_TSDE | M1 + M6, 6 spatial + 20 temporal | 6s20t training preset |
| `irdrop_m1_m8_6s20t_n28.json` | MAVI_TSDE | M1 + M8, 6 spatial + 20 temporal | 6s20t training preset |
| `mavi_tsde_m1_m8_n28.json` | MAVI_TSDE | M1 + M8_m1mask + power (26ch) | **N28 main model**, NRMS 0.0793 |
| `mavi_tsde_m1_m6_n28.json` | MAVI_TSDE | M1 + M6_m1mask + power | M6 variant, metrics close to M8 |
| `mavi_tsde_m1_n28.json` | MAVI_TSDE | M1 + power (25ch) | M1 PDN only |
| `mavi_tsde_layout_n28.json` | MAVI_TSDE | Layout 26ch (cell_density, etc.) | TSDE architecture ablation |
| `mavi_attention_n28.json` | MAVI_Attention | Layout 26ch | Attention baseline |

**Data directories** (after packing):

| Config | Example `dataroot` |
|--------|-------------------|
| layout / attention | `./data/IR_drop` |
| M1 only | `./data/IR_drop_m1_followpin` |
| M1+M8 | `./data/IR_Drop_m1_m8` |
| M1+M6 | `./data/IR_Drop_m1_m6` |

Annotation CSVs: `files/train_N28.csv`, `files/test_N28.csv`.

## N14 (CircuitNet-N14, ~3500 test samples)

| File | Model | Input features | Notes |
|------|-------|----------------|-------|
| `mavi_tsde_tm2_n14.json` | MAVI_TSDE | M1 + TM2_m1mask + power | **N14 best** |
| `mavi_tsde_m1_n14.json` | MAVI_TSDE | M1 + power | N14 M1 baseline |
| `mavi_tsde_m6_n14.json` | MAVI_TSDE | M1 + M6_m1mask + power | N14 M6 variant |
| `power_only_n14_mae.json` | MAVI_TSDE | power 24ch + L1Loss | Ablation: PDN necessity |

Annotation CSVs: `files/train_N14.csv`, `files/test_N14.csv`.

## Common JSON fields

| Field | Meaning |
|-------|---------|
| `task` | e.g. `irdrop_mavi_tsde`; base template in `irdrop_mavi_tsde.json` |
| `test_only` | `true` runs test-set evaluation only |
| `dataroot` | Root with `feature/` and `label/` subdirectories |
| `pretrained` | `.pth` path for testing |
| `save_path` | Training output dir (checkpoints, logs, visuals) |
| `eval_metric` | Metric list for evaluation |
| `f1_mode` | `top10` (default) or `fixed` |
| `edge_weight` | Sobel edge term weight in `IRDropHybridLoss` |

## Packing commands

```bash
python preprocess_scripts/generate_training_set.py --task IR_Drop_m1_m8 ...
python preprocess_scripts/generate_training_set.py --task IR_Drop_m1_m6 ...
python preprocess_scripts/generate_training_set.py --task IR_Drop_m1_tm2 ...
python preprocess_scripts/generate_training_set.py --task IR_Drop_m6_tm2 ...
python preprocess_scripts/generate_training_set.py --task IR_drop ...      # layout 26ch
```
