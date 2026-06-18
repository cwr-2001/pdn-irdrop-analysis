# CircuitNet IR-Drop Prediction

An extension of the [CircuitNet](https://circuitnet.github.io/) dataset for **IR-Drop (power grid voltage drop) prediction**, focused on MAVI-family models and PDN geometry features, with training, evaluation, and FP16/TorchScript deployment.

## Overview

| Capability | Description |
|------------|-------------|
| Models | `MAVI` / `MAVI_Attention` / `MAVI_Dual` / `MAVI_TSDE` |
| PDN features | M1 FOLLOWPIN, M6/M8 STRIPE, TM2 (M1-masked variants) |
| Datasets | CircuitNet-N28 (3164 test samples), CircuitNet-N14 (~3500 test samples) |
| Deployment | PyTorch / FP16 / `torch.compile` / CUDA Graph / TorchScript / ONNX |

> This repository keeps IR-Drop code only; congestion, DRC, and net-delay tasks have been removed.

## Layout

```
CircuitNet-IRDrop/
├── ir_drop_prediction/               # train / test / deploy (main entry)
│   ├── main.py                       # recommended entry point
│   ├── configs/                      # preset JSON configs (see configs/README.md)
│   ├── models/                       # MAVI-family networks
│   ├── datasets/                     # IRDropDataset
│   ├── deploy/                       # inference, export, benchmarking
│   ├── files/                        # train/test CSV annotations
│   └── preprocess_scripts/           # decompression and packing
├── feature_extraction/               # features from DEF/LEF
│   ├── process_data.py               # power + layout + IR labels
│   └── pdn/                          # PDN geometry grids (M1/M6/M8/TM2)
├── checkpoints/                      # best weights (see CHECKPOINTS.md, not in git)
├── CHECKPOINTS.md                    # model selection and metrics
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
# Install PyTorch for your CUDA version, e.g.:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Dependencies**: `mmcv` for some image ops; core stack is `torch`, `numpy`, `opencv-python`, `scipy`, `tqdm`.

## Quick Start

### 1. Download data

Download IR-Drop feature packages from the [CircuitNet website](https://circuitnet.github.io/intro/download.html) and extract under `data/`.

### 2. Extract PDN features (optional, for M1/M6/M8/TM2 experiments)

**Recommended** (matches best models):

```bash
# N28 ★ M1+M8 (NRMS 0.0793)
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m8

# N14 ★ M1+TM2 (NRMS 0.1343)
bash feature_extraction/pdn/run_pipeline.sh pack n14_m1_tm2
```

See [`feature_extraction/pdn/README.md`](feature_extraction/pdn/README.md) for other variants. To extract a single layer:

```bash
bash feature_extraction/pdn/run_pipeline.sh extract m8 --node N28
bash feature_extraction/pdn/run_pipeline.sh extract tm2 --node N14
```

### 3. Pack training set

If you already have decompressed `*_features_decompressed/` directories:

```bash
cd ir_drop_prediction
python preprocess_scripts/generate_training_set.py \
  --task IR_Drop_m1_m8 \
  --data_path ../data \
  --save_path ../data
```

Output: `data/IR_Drop_m1_m8/{feature,label}/`.

### 4. Checkpoints

Pretrained weights (~1.7 GB) are **not** in git. Download from [Google Drive](https://drive.google.com/drive/folders/1XASObE39uaO1KNJmVd_NYTBPWkAdyygS) and place the `.pth` files under `checkpoints/`:

```bash
mkdir -p checkpoints
# Download *.pth from Google Drive into checkpoints/
```

See [CHECKPOINTS.md](CHECKPOINTS.md) for filenames and metrics.

### 5. Test

```bash
cd ir_drop_prediction

# N28 main model (MAVI_TSDE + M1+M8, NRMS 0.0793)
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json --test_only

# N14 best (MAVI_TSDE + M1+TM2, NRMS 0.1343)
python main.py --arg_file configs/mavi_tsde_tm2_n14.json --test_only
```

Set `dataroot` in each JSON to your local data path; point `pretrained` to a file under `checkpoints/`.

### 6. Train

```bash
# Edit configs/*.json: set dataroot and test_only=false
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json
```

Logs and checkpoints go to `save_path` in the JSON (e.g. `work_dir/mavi_tsde_m1_m8_n28/`).

## Recommended Models

| Scenario | Method | NRMS ↓ | Weight file |
|----------|--------|--------|-------------|
| **N28 best** | MAVI_TSDE + M1+M8 | 0.0793 | `mavi_tsde_m1_m8_n28.pth` |
| **N14 best** | MAVI_TSDE + M1+TM2 | 0.1343 | `mavi_tsde_tm2_n14.pth` |
| N28 baseline | MAVI_TSDE Layout 26ch | 0.0824 | `mavi_tsde_layout_n28.pth` |
| N28 Attention | MAVI_Attention | 0.1007 | `mavi_attention_n28.pth` |

Full comparison: [CHECKPOINTS.md](CHECKPOINTS.md).

## Deployment

```bash
cd ir_drop_prediction

# Full test-set eval (FP16)
python deploy/test_eval.py \
  --arg_file configs/mavi_tsde_m1_m8_n28.json \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth \
  --backend fp16

# Export TorchScript / ONNX
python deploy/export.py \
  --arg_file configs/mavi_tsde_m1_m8_n28.json \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth

# Single-sample latency across backends
python deploy/benchmark.py \
  --arg_file configs/mavi_tsde_m1_m8_n28.json \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth \
  --feature /path/to/sample_feature.npy

# Single file or CSV-list inference
python deploy/infer.py \
  --arg_file configs/mavi_tsde_m1_m8_n28.json \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth \
  --feature /path/to/sample_feature.npy \
  --out_dir deploy_outputs
```

## Tasks and Configs

| `task` (configs.py) | Model | Example config |
|---------------------|-------|----------------|
| `irdrop_mavi` | MAVI | official layout baseline |
| `irdrop_mavi_attention` | MAVI_Attention | `configs/mavi_attention_n28.json` |
| `irdrop_mavi_dual` | MAVI_Dual | dual-branch variant |
| `irdrop_mavi_tsde` | MAVI_TSDE | `configs/mavi_tsde_*.json` |

JSON field reference: [`ir_drop_prediction/configs/README.md`](ir_drop_prediction/configs/README.md).

## Further Reading

- Module guide: [`ir_drop_prediction/README.md`](ir_drop_prediction/README.md)
- PDN extraction: [`feature_extraction/pdn/README.md`](feature_extraction/pdn/README.md)

## Citation

```bibtex
@inproceedings{circuitnet,
  title={CircuitNet: A Generic Neural Network Framework towards Agile Chip Design Automation},
  booktitle={DAC},
  year={2023}
}
```

## License

BSD 3-Clause. See [LICENSE](LICENSE).
