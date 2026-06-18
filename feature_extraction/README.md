# IR-Drop Feature Extraction

Build gridded features for IR-Drop models from Innovus outputs (DEF, power/IR reports).

## Option 1: Official power / layout / IR labels

For the 26-channel layout baseline or as a power supplement to PDN features.

1. Place each design's Innovus workspace under `data/` (with `detailed_route.def.gz`, power and IR reports).
2. Put LEF files in `LEF/`.
3. Run:

```bash
cd feature_extraction
python process_data.py --data_root ./data --save_path ./out
```

| Output | Function | Use |
|--------|----------|-----|
| `macro_region` | `read_place_def` | layout channel / macro mask |
| `cell_density` | `compute_cell_density` | layout channel |
| `power_i/s/sca/all/t` | `get_IR_features` | static and time-sliced power |
| `IR_drop` | `get_IR_features` | training label (signoff heatmap) |

Implementation: `src/read.py`; multiprocessing helpers: `src/util.py`.

## Option 2: PDN geometry grids (M1 / M6 / M8 / TM2)

Extended features rasterized from route DEF `SPECIALNETS` for MAVI_TSDE experiments.  
N28 and N14 use separate DEF directories; see [`pdn/README.md`](pdn/README.md).

**Recommended recipes**:

| Node | Combo | One-shot command |
|------|-------|------------------|
| **N28 ★** | M1 + M8 | `bash pdn/run_pipeline.sh pack n28_m1_m8` |
| **N14 ★** | M1 + TM2 | `bash pdn/run_pipeline.sh pack n14_m1_tm2` |

Other variants (ablation / comparison):

| Node | Combo | One-shot command |
|------|-------|------------------|
| N28 | M1 + M6 | `bash pdn/run_pipeline.sh pack n28_m1_m6` |
| N14 | M6 + TM2 | `bash pdn/run_pipeline.sh pack n14_m6_tm2` |

Single-layer extraction:

```bash
bash pdn/run_pipeline.sh extract m8 --node N28
bash pdn/run_pipeline.sh extract tm2 --node N14
bash pdn/run_pipeline.sh mask tm2
```

## Pack into a training directory

After decompression or extraction, run from `ir_drop_prediction`:

```bash
python preprocess_scripts/generate_training_set.py \
  --task IR_Drop_m1_m8 \
  --data_path ../data \
  --save_path ../data
```

## Other scripts

| File | Description |
|------|-------------|
| `vis.py` | Visualize `.npy` features as PNG |
