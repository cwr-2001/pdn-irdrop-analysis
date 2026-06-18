# v1.0.0 — CircuitNet IR-Drop Prediction

First public release focused on IR-Drop (power grid voltage drop) prediction.

## Included

- **MAVI models**: `MAVI` / `MAVI_Attention` / `MAVI_TSDE`
- **PDN geometry features**: M1 FOLLOWPIN, M6/M8 STRIPE, TM2 (N28/N14 process-specific pipelines)
- **Train / eval / deploy**: `ir_drop_prediction/` (FP16, TorchScript, ONNX)
- **Feature extraction**: `feature_extraction/pdn/pdn_features.py` + `run_pipeline.sh`
- **9 experiment configs** and model selection notes (`CHECKPOINTS.md`, `checkpoints/manifest.json`)

## Recommended models

| Scenario | Method | NRMS ↓ | Weight file |
|----------|--------|--------|-------------|
| **N28 best** | MAVI_TSDE + M1+M8 | 0.0793 | `mavi_tsde_m1_m8_n28.pth` |
| **N14 best** | MAVI_TSDE + M1+TM2 | 0.1343 | `mavi_tsde_tm2_n14.pth` |

## Recommended PDN pipelines

```bash
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m8   # N28 ★
bash feature_extraction/pdn/run_pipeline.sh pack n14_m1_tm2  # N14 ★
```

## Not included

- **CircuitNet dataset**: download from the [CircuitNet website](https://circuitnet.github.io/intro/download.html)

## Model weights (separate download)

Weights are not bundled in the GitHub release. Download `.pth` files from [Google Drive](https://drive.google.com/drive/folders/1XASObE39uaO1KNJmVd_NYTBPWkAdyygS) into `checkpoints/`.

## Quick start

```bash
git clone git@github.com:cwr-2001/pdn-irdrop-analysis.git
cd pdn-irdrop-analysis
pip install -r requirements.txt
# CircuitNet data -> data/; checkpoints -> https://drive.google.com/drive/folders/1XASObE39uaO1KNJmVd_NYTBPWkAdyygS
cd ir_drop_prediction
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json --test_only
```

See [README.md](README.md) and [CHECKPOINTS.md](CHECKPOINTS.md).
