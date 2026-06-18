# routability_ir_drop_prediction

Training, evaluation, and deployment module for the IR-Drop model. The historical directory name is retained from the original CircuitNet release; it currently contains only the IR-Drop task.

## Entry Points

| Script | Purpose |
|--------|---------|
| `main.py` | **Recommended**: training / `--test_only` evaluation |
| `deploy/infer.py` | Single-sample or CSV-list inference |
| `deploy/test_eval.py` | Full test-set deployment evaluation (multiple backends) |
| `deploy/export.py` | Export TorchScript / ONNX |
| `deploy/benchmark.py` | Single-sample latency and numerical drift comparison |

## Typical Workflow

```bash
# Training (see configs/)
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json

# Test only (test_only=true in JSON or append --test_only on the CLI)
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json --test_only \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth

# Override any JSON field from the CLI
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json --test_only --cpu
```

`main.py` writes the final arguments to `save_path/arg.json` for experiment reproducibility.

## Data Format

- **Features**: `feature/*.npy`, shape `(256, 256, C)`; `C` is typically 25 (M1+power) or 26 (M1+stripe+power)
- **Labels**: `label/*.npy`, log-normalized IR-Drop heatmaps
- **Index**: `files/*.csv`, one row per sample: `feature_path,label_path` (relative to `dataroot`)

`IRDropDataset` loads data and converts it to `(1, C, 256, 256)` tensors.

## Directory Layout

```
models/          MAVI, MAVI_Attention, MAVI_Dual, MAVI_TSDE
datasets/        IRDropDataset, Flip augmentation
utils/           configs (argument parsing), losses, metrics, visualization
deploy/          IRDropPredictor and export/runtime utilities
configs/         Experiment preset JSON files
preprocess_scripts/
  decompress_IR_drop.py      Decompress official IR_drop feature packages
  generate_training_set.py   Pack decompressed features into a training directory
files/             N28 / N14 train and test CSVs
docs/              Feature pipeline and framework documentation
```

## Loss and Metrics

- **Loss**: Default `IRDropHybridLoss` (pixel L1 + hotspot weighting + optional Sobel edge term)
  - `edge_weight`: Edge gradient weight in the main loss; **not** the removed two-stage Edge Refinement
- **Metrics**: `NRMS`, `NMAE`, `SSIM`, `R2`, `F1` (default `f1_mode=top10`, aligned with DATE 2025 hotspot definition)

## Configuration

See [`configs/README.md`](configs/README.md) for the preset JSON index.
