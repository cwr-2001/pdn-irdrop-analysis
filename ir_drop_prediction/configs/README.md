# Preset Configuration Reference

Load any preset with `python main.py --config configs/<name>.json` (alias `--arg_file`).  
Before testing, set `dataroot` and `pretrained` to local paths.  
Pretrained weights: [Google Drive](https://drive.google.com/drive/folders/1XASObE39uaO1KNJmVd_NYTBPWkAdyygS) → `checkpoints/` (see [checkpoints/README.md](../../checkpoints/README.md)).

## N28 (CircuitNet-N28, 3164 test samples)

| File | Model | Input features | Notes |
|------|-------|----------------|-------|
| `irdrop_m1_m8_6s20t_n28.json` | MAVI_TSDE | M1 + M8, 6 spatial + 20 temporal | 6s20t training preset |
| `irdrop_m1_5s20t_n28.json` | MAVI_TSDE | M1 + power, 5 spatial + 20 temporal | 5s20t training preset |

**Data directory** (after packing): `./data/IR_Drop_m1_m8` (6s20t), `./data/IR_drop` (5s20t)  
Annotation CSVs: `files/train_N28.csv`, `files/test_N28.csv`.

## N14 (CircuitNet-N14, ~3500 test samples)

| File | Model | Input features | Notes |
|------|-------|----------------|-------|
| `mavi_tsde_tm2_n14.json` | MAVI_TSDE | M1 + TM2, 6 spatial + 20 temporal | **N14 best**, 6s20t training preset |

**Data directory** (after packing): `./data/IR_Drop_m1_tm2`  
Annotation CSVs: `files/train_N14.csv`, `files/test_N14.csv`.

## Common JSON fields

| Field | Meaning |
|-------|---------|
| `task` | e.g. `irdrop_mavi_tsde` |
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
python preprocess_scripts/generate_training_set.py --task IR_Drop_m1_tm2 ...
```
