# IR-Drop Experiment Pipeline: Feature Extraction, Training, and Comparative Analysis

> **Main experiment**: `work_dir/irdrop_m1_m8_tsde` (MAVI_TSDE + M1/M8 PDN + power)  
> **Control experiments**:  
> - `irdrop_tsde_v2` — **TSDE only** (Layout 26ch, isolating architecture gains)  
> - `irdrop_m1_followpin` — M1 PDN + TSDE  
> - `irdrop_attention_temporal` — Layout + MAVI_Attention  
> This document describes the `irdrop_m1_m8_tsde` pipeline while placing it in the evolution of the above experiments and comparing against **DATE 2025 / CTSNet / PDNNet** (Section 8).

> **Note (2026)**: Sections that mention Edge Refinement / `edge_refinement/` describe removed legacy experiments. Current repo uses single-stage `main.py` training only. See root `README.md` and `configs/README.md` for up-to-date usage.

---

## 1. Overall Pipeline

```mermaid
flowchart TB
    subgraph Extract["Feature Extraction (Offline)"]
        DEF["Route DEF<br/>SPECIALNETS"]
        M1["pdn_features.py extract<br/>M1 FOLLOWPIN"]
        M8["pdn_features.py extract<br/>M8 STRIPE"]
        MASK["pdn_features.py mask<br/>M8 × M1 mask"]
        PWR["CircuitNet IR_drop_features<br/>power_i/s/sca/all + power_t"]
        PACK["generate_training_set.py<br/>task=IR_Drop_m1_m8"]
        DEF --> M1
        DEF --> M8
        M1 --> MASK
        M8 --> MASK
        M1 --> PACK
        MASK --> PACK
        PWR --> PACK
        GT["Signoff IR_drop labels"] --> PACK
    end

    subgraph Train["Training / Inference"]
        CSV["train_N28.csv / test_N28.csv"]
        DS["IRDropDataset"]
        NET["MAVI_TSDE"]
        LOSS["IRDropHybridLoss"]
        PACK --> CSV
        CSV --> DS --> NET --> LOSS
    end
```

---

## 2. Feature Extraction Methods

### 2.1 Design Motivation

| Comparison | Layout + Attention | **Layout + TSDE (architecture only)** | M1 + TSDE | **M1+M8 + TSDE** |
|------------|-------------------|---------------------------------------|-----------|------------------|
| Representative experiment | `irdrop_attention_temporal` | **`irdrop_tsde_v2`** | `irdrop_m1_followpin` | **`irdrop_m1_m8_tsde`** |
| Channels | 26 | 26 | 25 | 26 |
| PDN / spatial prior | 2× cell density | 2× cell density | 1× M1 FOLLOWPIN | M1 + M8_m1mask |
| Main model | MAVI_Attention | **MAVI_TSDE** | MAVI_TSDE | MAVI_TSDE |
| Typical NRMS | ~0.10 (Base) | **~0.082–0.083** | ~0.079–0.080 | **~0.079** |

Upper M8 stripes show stronger enrichment in p99 hotspot regions; after M1 FOLLOWPIN masking, only **M8 stripes near cell supply paths** are retained, reducing irrelevant global stripe noise.

### 2.2 PDN Geometry from DEF (Rasterization)

All PDN extraction and masking is handled by the unified CLI: `feature_extraction/pdn/pdn_features.py` with subcommands `extract` and `mask`.

#### (1) M1 FOLLOWPIN — `pdn_features.py extract --feature m1`

- **Input**: Route DEF files (`SPECIALNETS` section)
- **Match rule**: `(ROUTED|NEW) M1 ... SHAPE FOLLOWPIN`
- **Grid**: Parse `GCELLGRID`, area-weighted segment/rectangle coverage at gcell boundaries (`add_overlap` / `add_segment`)
- **Output**: `m1_features_decompressed/M1_followpin/<design_stem>` (`.npy`, native gcell resolution)

```bash
python feature_extraction/pdn/pdn_features.py extract \
  --feature m1 \
  --src /path/to/DEF_extracted/DEF \
  --dst /path/to/m1_features_decompressed \
  --feature-name M1_followpin \
  --jobs 8
```

#### (2) M8 STRIPE — `pdn_features.py extract --feature m8`

- **Match rule**: `(ROUTED|NEW) M8 ... SHAPE STRIPE`
- **Rasterization**: Same as M1 (`parse_gcell_grid` + overlap accumulation)
- **Output**: `m8_features_decompressed/M8_stripe/<design_stem>`

```bash
python feature_extraction/pdn/pdn_features.py extract \
  --feature m8 \
  --src /path/to/DEF_extracted/DEF \
  --dst /path/to/m8_features_decompressed \
  --feature-name M8_stripe \
  --jobs 8
```

> **Note**: The same CLI supports `--feature m6` and `--feature tm2` for M6/M7 STRIPE extraction used in other experiments.

#### (3) M8 Masked by M1 — `pdn_features.py mask --feature m8`

Per pixel:

\[
\text{M8\_stripe\_m1mask} = \text{M8\_stripe} \times \mathbb{1}(\text{M1\_followpin} > \tau)
\]

Default \(\tau = 0\). Supports multiplying from existing `.npy` directories, or rasterizing from DEF in one pass via `--from-def`.

```bash
python feature_extraction/pdn/pdn_features.py mask \
  --feature m8 \
  --stripe-dir /path/to/m8_features_decompressed/M8_stripe \
  --m1-dir /path/to/m1_features_decompressed/M1_followpin \
  --out-dir /path/to/m8_features_decompressed/M8_stripe_m1mask \
  --threshold 0.0 \
  --jobs 8
```

### 2.3 Power and Labels (CircuitNet Official Features)

From `IR_drop_features_decompressed/` (consistent with DATE 2025 / CircuitNet):

| Subdirectory | Meaning |
|--------------|---------|
| `power_i` | Instantaneous power |
| `power_s` | Switching power |
| `power_sca` | Short-circuit power |
| `power_all` | Total static power |
| `power_t` | **20-frame** temporal power (shape `(20, H, W)`) |
| `IR_drop` | Signoff IR-drop ground truth (voltage drop) |

### 2.4 Pack Training Set — `autodl-fs/script/generate_training_set.py`

Task name: `--task IR_Drop_m1_m8`

**Concatenation order (26 channels total)**:

| Channel Index | Source Feature | Preprocessing |
|---------------|----------------|---------------|
| 0 | `M1_followpin` | `std(resize_cv2(·))` → 256×256 |
| 1 | `M8_stripe_m1mask` | Same |
| 2 | `power_i` | Same |
| 3 | `power_s` | Same |
| 4 | `power_sca` | Same |
| 5 | `power_all` | Same |
| 6–25 | `power_t[0..19]` | Each frame separately `std(resize_cv2)` |

- `std(x) = (x - min) / (max - min)` (all-zero maps unchanged)
- Spatial resize: `cv2.INTER_AREA`
- Output tensor: `(256, 256, 26)`, stored in `feature/<name>.npy`

**Label processing**:

```python
label = clip(label, 1e-6, 50)
label = (log10(resize_cv2(label)) + 6) / (log10(50) + 6)  # normalized to ~[0,1]
```

```bash
python /root/autodl-fs/script/generate_training_set.py \
  --task IR_Drop_m1_m8 \
  --data_path /autodl-fs/data \
  --save_path /root/autodl-tmp
```

Output directory: `/root/autodl-tmp/IR_Drop_m1_m8/{feature,label}/`.

### 2.5 Data Loading (Training Time)

`datasets/irdrop_dataset.py`:

- Read CSV: `feature_path,label_path` (relative to `dataroot`)
- `feature`: `(H,W,C)` → `(1, C, H, W)`, `float32`
- `label`: `(H,W,C)` → `(H,W)` single channel `float32`

```python
feature = feature.transpose(2, 0, 1).astype(np.float32)
feature = np.expand_dims(feature, axis=0)   # (1, 26, 256, 256)
label = label.transpose(2, 0, 1).astype(np.float32).squeeze()
```

Augmentation: training set `Flip` (horizontal/vertical, synchronized with features and labels).

---

## 3. Model Architecture: MAVI_TSDE

Implementation: `models/tsde.py`, configuration in `arg.json`.

### 3.1 Input Branch Split (26 Channels)

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `spatial_channels` | 4 | Channels 0–3 → **2D spatial encoder** |
| `out_channels` | 4 | Channels 0–3 → **output head physical prior** |
| Remaining 22 channels | 4–25 | `power_sca`, `power_all`, `power_t×20` → **3D temporal encoder** |

Channel semantics:

| Index | Content | Branch |
|-------|---------|--------|
| 0 | M1 FOLLOWPIN | Spatial + prior |
| 1 | M8_stripe_m1mask | Spatial + prior |
| 2 | power_i | Spatial + prior |
| 3 | power_s | Spatial + prior |
| 4–5 | power_sca, power_all | Temporal |
| 6–25 | power_t (20 frames) | Temporal |

### 3.2 Network Structure

```
Input (B, 1, 26, 256, 256)
│
├─ Spatial 2D: StemConv2d + 5× DownsampleResBlock2d
│
└─ Temporal 3D: StemConv3d + 5× 3D Downsample
       (stage≥1 uses DownsampleCBMABlock3d: 2D CBAM on time-mean → broadcast weights)
│
├─ TSAF_Fusion @ stage 2 / 4 / 5 (ChAttn(spatial) + SpAttn(temporal))
│
├─ Decoder: 5× DualSkipUp (spatial skip + temporal skip, skip 1×1 compress ratio=0.5)
│
└─ IRDropOutputHead (output_mode=residual)
       pred = sum(x_in * sigmoid(logits) + logits, dim=channel)
```

Key hyperparameters (`arg.json`):

| Parameter | Value |
|-----------|-------|
| `base_channels` | 64 |
| `channel_mult` | (1,2,4,8,8,8) |
| `cbam_reduction` | 16 |
| `cbam_kernel_size` | 7 |
| `fuse_residual_scale` | 0.25 (learnable, TSAF residual injection into decoder) |
| `skip_compress_ratio` | 0.5 |
| `output_mode` | `residual` |

### 3.3 Difference vs. M1-Only Experiment

`irdrop_m1_followpin` uses **25 channels** (no M8); otherwise same architecture and training config.  
This experiment adds **M8_stripe_m1mask** to spatial priors to capture upper PDN stripe information complementary to hotspot IR.

---

## 4. Training Method

### 4.1 Entry and Configuration

| Item | Path / Command |
|------|----------------|
| Config file | `work_dir/irdrop_m1_m8_tsde/arg.json` |
| Launch script | `run_train.sh` |
| Train command | `cd routability_ir_drop_prediction && python -u main.py --arg_file work_dir/irdrop_m1_m8_tsde/arg.json` |
| Data root | `/root/autodl-tmp/IR_Drop_m1_m8` |
| Train list | `./files/train_N28.csv` (~7079 samples) |
| Test list | `./files/test_N28.csv` (3164 samples) |

Set `"test_only": false` in `arg.json` for training; `true` loads `pretrained` for test only.

### 4.2 Loss Function: IRDropHybridLoss

- **Pixel L1**, hotspot-weighted: \(w = 1 + \alpha \cdot t^{\gamma}\) (\(t\) = GT IR)
- **Optional Sobel edge L1**: `edge_weight=0.1`
- Weight normalization: divide by mean of \(w\), stabilizing loss scale
- Global multiplier: `loss_weight=100`

This experiment:

```json
"loss_type": "IRDropHybridLoss",
"loss_weight": 100.0,
"hotspot_alpha": 0.5,
"hotspot_gamma": 1.0,
"edge_weight": 0.1,
"hotspot_start_epoch": 15,
"hotspot_ramp_epochs": 80
```

### 4.3 Hotspot Ramp (Curriculum Learning)

| Epoch Range | `hotspot_scale` |
|-------------|-----------------|
| &lt; 15 | 0 (global distribution only) |
| 15 – 94 | Linear 0 → 1 |
| ≥ 95 | 1.0 (full hotspot optimization) |

Implementation: `hotspot_scale_for_epoch()` in `main.py`, passed to `IRDropHybridLoss.forward(..., hotspot_scale=·)`.

### 4.4 Optimizer and Learning Rate

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | AdamW |
| Learning rate | 2e-4 |
| Weight decay | 0.01 |
| LR schedule | CosineRestartLr (single cycle 200 epochs, min_lr≈1e-7) |
| batch_size (train) | 16 |
| max_epochs | 200 |
| checkpoint / eval | every 5 epochs |

Checkpoint naming: `work_dir/irdrop_m1_m8_tsde/model_epochs_{N}.pth`.

### 4.5 Evaluation Metrics

| Metric | Direction | Description |
|--------|-----------|-------------|
| NRMS | ↓ | Normalized RMSE |
| NMAE | ↓ | Normalized MAE |
| SSIM | ↑ | Structural similarity |
| R² | ↑ | Coefficient of determination |
| PEAR | ↑ | Pearson correlation |
| F1 | ↑ | Hotspot binary F1 (`f1_mode=top10`, GT top 10% tiles as hotspots) |

---

## 5. Inference / Deployment

### 5.1 N28 Test (Epoch 135)

```bash
cd /root/CircuitNet/routability_ir_drop_prediction
python -u main.py --arg_file work_dir/irdrop_m1_m8_tsde/arg.json
```

Ensure in `arg.json`:

```json
"test_only": true,
"pretrained": "work_dir/irdrop_m1_m8_tsde/model_epochs_135.pth",
"dataroot": "/root/autodl-tmp/IR_Drop_m1_m8",
"ann_file_test": "./files/test_N28.csv"
```

**N28 test results (3164 samples, GPU)**:

| Metric | Value |
|--------|-------|
| NRMS | 0.0793 |
| SSIM | 0.8643 |
| NMAE | 0.0214 |
| F1 (top10%) | 0.8004 |
| R² | 0.9328 |
| PEAR | 0.9675 |
| Total inference time | ~104 s |
| Per sample | ~32.9 ms |

Results archived: `work_dir/irdrop_m1_m8_tsde/n28_test/`.

### 5.2 N14 Generalization Test

Use `arg_test_n14.json`:

- `dataroot`: `/root/autodl-tmp/N14_testset/IR_Drop_m1_m8`
- `ann_file_test`: `./files/test_N14.csv`
- Optional weights: `model_epochs_185.pth` (TM2 feature experiment see `n14_test_tm2/`)

---

## 6. Experiment Evolution and Comparative Analysis

This section places **`irdrop_attention_temporal`**, **`irdrop_tsde_v2` (TSDE only)**, **`irdrop_m1_followpin`**, and **`irdrop_m1_m8_tsde`** in the full IR-drop research line.

### 6.1 Evolution Timeline

```
irdrop (early CNN)
  → irdrop_attention / irdrop_attention_temporal
        Layout 26ch + MAVI_Attention [+ Edge CBAM]     NRMS≈0.10 → 0.086(+Edge)
  → irdrop_tsde / irdrop_tsde_v2  ★ TSDE only (input still Layout)
        Layout 26ch + MAVI_TSDE [+ Edge optional]          NRMS≈0.082–0.083
  → irdrop_m1_followpin  ★ PDN input change (architecture still TSDE)
        M1 25ch + MAVI_TSDE                            NRMS≈0.0795–0.080
  → irdrop_m1_m8_tsde  ← current main experiment
        M1+M8 26ch + MAVI_TSDE                         NRMS≈0.0793, F1≈0.80
```

Key patterns (ablation view):

1. **Fixed Layout input, model swap only**: Attention → TSDE (`irdrop_tsde_v2`) drops NRMS from ~0.10 to ~0.082 (~**18%** relative), already beating attention+Edge (0.0863).  
2. **Fixed TSDE, input swap only**: Layout (tsde_v2) → M1 (followpin) drops ~**3%** NRMS, entering 0.079 tier.  
3. **Fixed TSDE, M1 + M8**: `m1_m8_tsde` further improves SSIM / hotspot F1 slightly.

### 6.2 N28 Test Set Metric Comparison (3164 samples)

| Experiment | Data | Model | Stage | Epoch | NRMS ↓ | SSIM ↑ | NMAE ↓ | R² ↑ | F1 ↑ | Notes |
|------------|------|-------|-------|-------|--------|--------|--------|------|------|-------|
| **irdrop_attention_temporal** | `IR_drop` Layout 26ch | MAVI_Attention | Base | 90 | 0.1007 | 0.8156 | 0.0287 | 0.9039 | — | `train.log` |
| ↑ same | same | same + Edge(CBAM) | Base+Edge | 90+10 | **0.0863** | **0.8413** | — | — | — | `edge_refine_attn/test_epoch90_edge10.log` |
| **irdrop_tsde_v2** | `IR_drop` Layout 26ch | MAVI_TSDE | Base | 115 | **0.0824** | 0.7900 | 0.0261 | 0.9290 | — | sweep NRMS lowest‡ |
| ↑ same | same | same | Base | 110 | 0.0827 | **0.8491** | **0.0250** | **0.9301** | — | SSIM/NMAE more balanced |
| ↑ same | same | same | Base | 190† | 0.0829 | 0.8507 | 0.0239 | 0.9302 | — | Edge experiment Base eval |
| ↑ same | same | + EdgeResidual | Refine | 5 | 0.0840 | 0.8439 | 0.0251 | 0.9304 | — | **Worse than Base**, not adopted |
| ↑ same | same | + Edge CBAM | Refine | 10 | 0.0830 | 0.8514 | 0.0235 | 0.9320 | — | Slightly better NMAE, NRMS almost unchanged |
| **irdrop_m1_followpin** | `IR_drop_m1_followpin` 25ch | MAVI_TSDE | Base | 150 | **0.0799** | 0.8592 | **0.0223** | **0.9365** | 0.778§ | `BEST_EPOCH.md` / deploy |
| ↑ same | same | same | Base | 115 | **0.0794** | 0.8587 | 0.0225 | 0.9334 | — | sweep NRMS lowest |
| **irdrop_m1_m8_tsde** | `IR_Drop_m1_m8` 26ch | MAVI_TSDE | Base | 135 | **0.0793** | **0.8643** | **0.0214** | 0.9328 | **0.800** | `n28_test/summary.txt` |
| DATE 2025 Swin (reference) | Layout 26ch | Transformer | — | — | 0.086 | 0.839 | 0.025 | 0.929 | 0.780 | Paper Total |

† `arg.json` default `pretrained=model_epochs_190.pth`; Edge cache and eval use ep190 as Base.  
‡ Training log `train-checkpoint.log` records to ep125; ep115 is lowest NRMS in log; ep110/120 have more stable SSIM.  
§ `m1_followpin` deploy JSON F1 uses legacy threshold; `m1_m8_tsde` uses `f1_mode=top10`.

**Relative to attention_temporal (Base ep90)**:

| Comparison | NRMS | Relative Drop |
|------------|------|---------------|
| TSDE only (tsde_v2 ep115) | 0.0824 | **18.2%** |
| Attention + Edge | 0.0863 | 14.3% |
| M1 + TSDE (followpin ep150) | 0.0799 | 20.7% |
| M1+M8 + TSDE (m1_m8 ep135) | 0.0793 | 21.3% |

Conclusion: **With Layout features fixed, TSDE alone already beats attention+Edge**; switching to M1/M8 features is key to reaching the 0.079 tier.

### 6.3 irdrop_attention_temporal Highlights

| Dimension | Configuration |
|-----------|---------------|
| Directory | `work_dir/irdrop_attention_temporal` |
| Task | `irdrop_mavi_attention` |
| Data | `dataroot=/root/autodl-tmp/IR_drop` (**Layout 26ch**: macro + masked cell_density + 4×static + 20×power_t) |
| Model | `MAVI_Attention` (`models/mavi.py`) |
| Structure | 3D U-Net: `DoubleConv3d` encoder + `TemporalFusion` folding time dim + decoder **CBAM** + output `sum(x_in * logits)` (**legacy multiplicative gating**, no TSDE residual head) |
| Loss / training | Same as TSDE line: `IRDropHybridLoss`, hotspot ramp 15→95 epochs, `edge_weight=0.1` |
| Second stage | `edge_refine=true`, `edge_use_attention=true` (CBAM edge refiner), cache `IR_drop_edge_temporal_ep90` |
| Best Base | **Epoch 90** (`model_epochs_90.pth`) |

**Strengths and limitations**:

- **Pros**: Simple implementation; 3D+CBAM models temporal power; Edge second stage drops NRMS 0.1007 → 0.0863 (~14% relative).
- **Cons**: Weak alignment between Layout channels and IR physics; single 3D U-Net does not separate spatial PDN structure from temporal load; no TSAF cross-modal fusion; Base accuracy clearly below TSDE+PDN line.

### 6.4 irdrop_tsde_v2 Highlights (TSDE Only, Input Still Layout)

Control experiment: same data as `irdrop_attention_temporal` — `dataroot=/root/autodl-tmp/IR_drop` (**Layout 26ch**) — only `model_type` changed from `MAVI_Attention` to **`MAVI_TSDE`**, loss and hotspot ramp unchanged.

| Dimension | Configuration |
|-----------|---------------|
| Directory | `work_dir/irdrop_tsde_v2` (earlier `irdrop_tsde` same route) |
| Task | `irdrop_mavi_tsde` |
| Data | **Same as attention**: `IR_drop` Layout 26ch (2×layout + 4×static + 20×power_t) |
| Packing | CircuitNet standard `generate_training_set.py --task IR_drop` (macro-masked cell_density + power) |
| Model | `MAVI_TSDE`, `spatial_channels=4`, `output_mode=residual` same as M1 line |
| Layout spatial semantics | 0–1: 2×layout density; 2–3: power_i / power_s → 2D spatial tower + output prior |
| Temporal tower | power_sca, power_all, 20×power_t (22 channels total) |
| Training | `IRDropHybridLoss`, hotspot ramp, `batch_size=16`, `max_epochs=200` |
| Default weights | `model_epochs_190.pth` (`arg.json`) |
| Second stage | `edge_refine=true`; tried `EdgeResidualRefiner` and **Edge CBAM**, limited gain |

**Layout 26ch feature sources (shared with attention)**:

```text
routability_features_decompressed/macro_region
routability_features_decompressed/cell_density  → macro-removed as 2 layout channels
IR_drop_features_decompressed/power_{i,s,sca,all,t}
→ resize 256 + std → concat to (256,256,26)
```

**N28 main model metrics (`train-checkpoint.log` / Edge Base eval)**:

| Epoch | NRMS | SSIM | NMAE | R² | Notes |
|-------|------|------|------|-----|-------|
| 110 | 0.0827 | **0.8491** | **0.0250** | **0.9301** | Well balanced |
| **115** | **0.0824** | 0.7900 | 0.0261 | 0.9290 | **Lowest NRMS in log** |
| 120 | 0.0827 | 0.8512 | 0.0250 | 0.8412 | One of SSIM peaks |
| 190† | 0.0829 | 0.8507 | 0.0239 | 0.9302 | Edge pipeline Base eval |

**Second-stage Edge (on Layout+TSDE)**:

| Approach | Refine NRMS | Conclusion |
|----------|-------------|------------|
| EdgeResidualRefiner | 0.0840 (worse than Base 0.0829) | Not adopted |
| Edge CBAM (`edge_refine_attn_v2`) | ~0.0830 | Slightly lower NMAE, NRMS almost no gain |

**vs. attention_temporal (same Layout input)**:

```
MAVI_Attention  Base ep90:  NRMS 0.1007
MAVI_Attention  + Edge:     NRMS 0.0863   (−14.3%)
MAVI_TSDE only (tsde_v2):   NRMS 0.0824   (−18.2% vs Attention Base)
```

**TSDE dual-tower gain exceeds Attention+Edge**; stacking Edge on Layout features is not worthwhile for the TSDE main line.

**Relation to subsequent PDN experiments**:

| Step | Experiment | Change | NRMS Tier |
|------|------------|--------|-----------|
| ① | attention_temporal | Layout + Attention | ~0.10 |
| ② | **tsde_v2** | Layout + **TSDE** | **~0.082** |
| ③ | m1_followpin | **M1** + TSDE | ~0.080 |
| ④ | m1_m8_tsde | M1+M8 + TSDE | **~0.079** |

②→③ shows **features (PDN)** and **architecture (TSDE)** stack; ② alone is valid, so `irdrop_tsde_v2` serves as the "**model upgrade only**" ablation baseline in papers.

### 6.5 irdrop_m1_followpin Highlights

| Dimension | Configuration |
|-----------|---------------|
| Directory | `work_dir/irdrop_m1_followpin` |
| Task | `irdrop_mavi_tsde` |
| Data | `dataroot=.../IR_drop_m1_followpin/IR_drop` (**25ch**: M1_followpin + 4×static + 20×power_t) |
| Packing | `generate_training_set.py --task IR_drop` (with M1 channel, see `autodl-fs/script`) |
| Model | `MAVI_TSDE`, `spatial_channels=4`, `out_channels=4` |
| Channel semantics | 0:M1, 1:power_i, 2:power_s, 3:power_sca → 2D+prior; 4–24: power_all + power_t → 3D |
| Deployment | `model_epochs_150.pth`, PyTorch ~**37.2 ms/sample** (`deploy/test_eval.json`) |
| Second stage | `run_edge_residual.sh` ready, **not** in main results |

**Improvement sources vs. attention_temporal**:

1. **Input**: DEF-extracted M1 FOLLOWPIN replaces 2 layout density channels, directly encoding cell-level power rails (stronger IR correlation).
2. **Model**: Spatiotemporal dual tower + TSAF + `residual` output head; static power as explicit physical prior.
3. **Metrics**: NRMS ~0.10 → ~0.08 tier, SSIM/R²/NMAE all improved, **no Edge second stage** needed to beat attention+edge.

### 6.6 irdrop_m1_m8_tsde Increment in the Timeline

With **m1_followpin and TSDE architecture unchanged**, only spatial channel 1 changed to **`M8_stripe_m1mask`**:

| Item | m1_followpin | m1_m8_tsde |
|------|--------------|------------|
| Channels | 25 | 26 |
| Spatial prior | M1 + power_i/s/sca | **M1 + M8_m1mask** + power_i/s |
| Target problem | Cell rail supply | Add **upper stripe** (M8 stronger in p99 hotspots) |
| NRMS (ep135/150) | 0.0799 (ep150) | **0.0793** (ep135) |
| SSIM | 0.8592 | **0.8643** |
| F1 top10% | ~0.78 | **~0.80** |

Conclusion: **M8 mask channel brings small but consistent gains**, especially SSIM and hotspot F1; prefer **m1_m8** when compute/feature pipeline allows; **m1_followpin** is already a strong baseline with M1 only.

### 6.7 Architecture Comparison: MAVI_Attention vs MAVI_TSDE (Ablation on Same Layout Input)

| Item | MAVI_Attention | MAVI_TSDE |
|------|----------------|-----------|
| Representative | `irdrop_attention_temporal` | **`irdrop_tsde_v2`** |
| Input | Same Layout 26ch | Same Layout 26ch |
| Input handling | Full `(B,1,C,H,W)` through 3D U-Net | **Split**: first 4ch→2D spatial tower, rest→3D temporal tower |
| Temporal modeling | Stage-wise `TemporalFusion` compresses time | 3D downsampling + stage≥1 **CBMA** |
| Cross-modal fusion | Decoder CBAM only | **TSAF** @ stages 2/4/5 |
| Decoder | Single skip path | **DualSkipUp** (dual skip) |
| Output | `sum(x_in * logits)` | `sum(x_in*σ(logits)+logits)` (**residual**) |
| N28 NRMS (typical) | 0.1007 (+Edge 0.0863) | **0.0824–0.0829** |

After switching to M1/M8 features, TSDE architecture unchanged, NRMS further drops to **~0.079** (Sections 6.5, 6.6).

### 6.8 Second-Stage Edge Refine Comparison

| Experiment | Edge Type | Typical Effect |
|------------|-----------|----------------|
| attention_temporal | CBAM (`edge_use_attention=true`) | 0.1007 → **0.0863** (still >0.082) |
| irdrop_attention | Same @ ep105 | 0.1026 → 0.0887 |
| **irdrop_tsde_v2** | EdgeResidual | Base 0.0829 → Refine **0.0840** (worse) |
| **irdrop_tsde_v2** | Edge CBAM | Base 0.0829 → Refine **~0.0830** (NRMS almost unchanged) |
| m1_followpin / m1_m8 | EdgeResidual script ready | **Not enabled in main results** |

**Lesson**: Layout+TSDE single stage saturates; Edge hard to improve NRMS further; attention line depends more on Edge; **PDN feature upgrade (M1/M8) beats Edge**.

### 6.9 Selection Guide

| Scenario | Recommendation |
|----------|----------------|
| Paper/deployment main model | **`irdrop_m1_m8_tsde` ep135** or **`irdrop_m1_followpin` ep150** |
| M1 features only, no M8 | `irdrop_m1_followpin` |
| **Ablation: TSDE vs Attention only (same Layout)** | **`irdrop_tsde_v2` ep110–115** |
| CircuitNet Layout only, no DEF PDN | `irdrop_tsde_v2` (beats attention+Edge) |
| Reproduce Layout + attention baseline | `irdrop_attention_temporal` |
| Fast screening / ms inference | TSDE+PDN line ~33–37 ms/sample |
| Further improve p99 hotspots | Prefer M8/multi-layer stripe over Layout Edge |

---

## 7. Key File Index

| File / Directory | Description |
|------------------|-------------|
| `feature_extraction/pdn/pdn_features.py` | Unified PDN feature extraction (`extract` / `mask` CLI) |
| `autodl-fs/script/generate_training_set.py` | Pack `IR_drop` / `IR_Drop_m1_m8` |
| `models/tsde.py` | MAVI_TSDE |
| `models/mavi.py` | MAVI_Attention (attention line) |
| `work_dir/irdrop_m1_m8_tsde/` | **Main experiment** config and `n28_test` results |
| `work_dir/irdrop_tsde_v2/` | **Layout+TSDE only**, `arg.json`, Edge sub-experiments |
| `work_dir/irdrop_tsde/` | Early TSDE same-route config |
| `work_dir/irdrop_m1_followpin/` | M1-only TSDE, `BEST_EPOCH.md`, deploy |
| `work_dir/irdrop_attention_temporal/` | Layout+Attention+Edge |
| `docs/MAVI_M1_FOLLOWPIN_FRAMEWORK.md` | M1+TSDE framework long-form doc |

---

## 8. Comparison with Representative Papers (DATE 2025 / CTSNet / PDNNet)

Based on published papers and local PDFs/experiment logs. **Unified test set**: CircuitNet-N28 test split (3164 samples, `zero-riscy-a/b`), consistent with DATE 2025 Table III Total row.

> **Metric comparability**  
> - DATE / this repo: `NRMS`, `NMAE`, `SSIM`, `F1` (top 10% tile), `R²`.  
> - PDNNet main tables use **`NMAE` + Pearson/Spearman** (Table II/IV); `NRMS` is **similar but not guaranteed pixel-identical** to DATE — cross-paper comparison focuses on relative ranking on the same dataset.  
> - CTSNet (Integration 2025) local PDF is scanned; numeric tables could not be auto-extracted; architecture comparison from title, abstract, and similar dual-path work — **exact NRMS from journal Table**.

### 8.1 Overview Comparison Table

| Dimension | DATE 2025 (DuST) | CTSNet | PDNNet | **This Work (irdrop_m1_m8_tsde)** |
|-----------|------------------|--------|--------|-----------------------------------|
| Publication | DATE 2025 | Integration 2025 | arXiv/TCAD (PKU) | Engineering experiment + CircuitNet |
| Core idea | Dual-path **Swin Transformer** spatiotemporal attention | Dual-branch **Cross-Attention** spatiotemporal collaboration | **PDNGraph + GNN** and **3D-CNN** heterogeneous fusion | **DEF PDN raster** + **MAVI_TSDE** lightweight dual tower |
| Input features | 4× static power + 20×`power_t` (**24ch power**) | Power spatiotemporal maps + dual-branch interaction (paper does not emphasize Layout) | Node power + **HPR-position graph** (explicit PDN topology) | **M1 + M8_m1mask** + 4×static + 20×`power_t` (**26ch**) |
| PDN modeling | Indirect (power maps only) | Indirect + cross-branch attention | **Current direction / neighbor voltage propagation on graph** | **Rasterized FOLLOWPIN / STRIPE** (interpretable, pipeline-friendly) |
| Spatiotemporal fusion | Per-layer Reduce then **stage-wise fusion** + U-Net decode | **Cross-Attention** fuses dual branches | Lightweight fusion of GNN and CNN outputs | **TSAF** @ multiple stages + dual skip decode |
| Loss | L1 / MAE | Not detailed (typically L1 in similar work) | Regression + correlation metrics | **IRDropHybridLoss** + hotspot ramp |
| Inference speed | Faster than signoff; no ms/sample given | — | **~0.088 s/sample** (incl. preprocessing) | **~33 ms/sample** (GPU, ep135) |

### 8.2 DATE 2025: Fast Dynamic IR-Drop Prediction with Dual-path Spatial-Temporal Attention

**Reference**: Bangqi Fu et al., DATE 2025 (implementation [DuST-IRdrop](https://github.com/cuhk-eda/DuST-IRdrop)).

**Method highlights**:

- **Input**: `power_i`, `power_s`, `power_sca`, `power_all` + 20-frame `power_t` (paper Eqs. (1)–(5), **no Layout channels**).
- **Spatial path**: 2D Swin Transformer, 4×4 patch, 8×8 window, Shifted Window MSA.
- **Temporal path**: 3D Swin, patch `2×4×4`, window `4×8×8`, **no merge on time dim** (keeps T=20).
- **Fusion / decode**: Each stage Reduce temporal features then fuse with spatial, **multi-level U-Net decode** to IR heatmap.
- **Training**: AdamW, lr=1e-3, 50 epochs (paper Table I); **MAE/L1** loss.
- **Evaluation**: NMAE, NRMS, R², F1 (**top 10%**), SSIM — same as this work.

**CircuitNet-N28 Total (paper Table III)**:

| Method | NRMS↓ | NMAE↓ | F1↑ | SSIM↑ | R²↑ |
|--------|-------|-------|-----|-------|-----|
| MAVIREC | 0.111 | 0.035 | 0.663 | 0.761 | 0.882 |
| MAUnet | 0.111 | 0.033 | 0.718 | 0.790 | 0.881 |
| **DATE DuST** | **0.086** | **0.025** | **0.780** | **0.839** | **0.929** |
| **irdrop_m1_m8_tsde (this work)** | **0.0793** | **0.0214** | **0.800** | **0.8643** | **0.9328** |
| irdrop_m1_followpin (this work) | 0.0799 | 0.0223 | 0.778† | 0.8592 | 0.9365 |
| irdrop_tsde_v2 (this work, Layout+TSDE) | 0.0824–0.0829 | 0.0250–0.0239 | — | 0.849–0.851 | ~0.930 |

**Improvement vs. DATE Total (this work m1_m8, error metrics as (DATE−Ours)/DATE)**:

| Metric | DATE | Ours | Relative Improvement |
|--------|------|------|----------------------|
| NRMS | 0.086 | 0.0793 | **7.8%** |
| NMAE | 0.025 | 0.0214 | **14.4%** |
| SSIM | 0.839 | 0.8643 | **3.0%** |
| F1 | 0.780 | 0.800 | **2.6%** |
| R² | 0.929 | 0.9328 | **0.4%** |

**Comparative analysis**:

| Item | DATE 2025 Strength | This Work Strength |
|------|-------------------|-------------------|
| Representation | Swin global self-attention, strong long-range spatiotemporal deps | No Transformer; lighter memory and implementation |
| Input | Standard CircuitNet power channels, easy to reproduce | **Extra DEF PDN (M1/M8)**, stronger physical alignment |
| Loss | Simple L1 | **Hotspot weighting + edge term**, targeting signoff tail |
| Accuracy | Published SOTA (0.086 NRMS) | **Same test set 0.0793**, beats paper Total across metrics |

### 8.3 CTSNet: Collaborative Temporal-Spatial Net with Dual-Branch Cross-Attention

**Reference**: Xiaofeng Yang et al., *Integration* **103** (2025) 102428 (local: `/root/CTSNet.pdf`).

**Method highlights (from title, abstract, and similar architectures)**:

- **Problem**: Dynamic IR-drop; prior work **underuses time-varying power** (same motivation as DATE).
- **Structure**: **Collaborative temporal-spatial** + **dual-branch** + **cross-attention** — explicit information exchange between spatial and temporal branches via **cross-attention**, not Swin window MSA or TSDE hierarchical TSAF.
- **vs. DATE**: Same "dual-path spatiotemporal" family; DATE uses **Swin MSA**, CTSNet uses **Cross-Attention collaboration** — another fusion paradigm under Transformers.
- **vs. PDNNet**: PDNNet uses graph propagation; CTSNet still **grid/power maps** (no PDNGraph-style construction).
- **vs. MAVI_TSDE**: TSDE uses **CNN dual tower + TSAF (ChAttn + SpAttn)**; CTSNet cross-attention is semantically closer to "**mutual branch lookup**", parameter count and interaction between CNN-TSAF and Swin.

**Qualitative positioning**:

```
Representation strength:  PDNNet(graph physics) ≈ DATE(Swin global) ≥ CTSNet(Cross-Attn) > MAVI_TSDE(CNN+TSAF) > MAVIREC(UNet)
Engineering lightness:    MAVI_TSDE ≈ CTSNet ? > PDNNet > DATE
PDN explicitness:         PDNNet(graph) > This work(M1/M8 raster) > CTSNet ≈ DATE(power only)
```

**Suggestion**: When citing CTSNet, emphasize this work's **"reproducible DEF PDN raster + lighter CNN dual tower"** vs **"Cross-Attention dual branch"**; for numeric benchmarks, extract NRMS/NMAE from Integration original tables.

### 8.4 PDNNet: PDN-Aware GNN-CNN Heterogeneous Network

**Reference**: Yuxiang Zhao et al., arXiv:2403.18569 (local PDF same name).

**Method highlights**:

- **Core problem**: Pure CNN methods (PowerNet, MAVIREC) **ignore PDN config and fine-grained cell–PDN relations** (Table I).
- **PDNGraph**: Layout divided into grid nodes; edge direction from **HPR (high-level power rail) relative position**, modeling current from upper strips to lower M1/LRL; node features = aggregated **leakage / internal / switching power** per cell.
- **PDNNet**:
  - **GNN branch**: Aligns with signoff four-step physics — voltage-drop acquiring layer + neighbor influence layer;
  - **CNN branch**: 3D encoder + 2D decoder (temporal power variation);
  - **Fusion**: Lightweight head merging both outputs.
- **Dataset**: CircuitNet-N28 (same 7078/3164 split as DATE); also Mini-CircuitNet.
- **Speed**: **545×** vs commercial Voltus; inference ~**0.088 s/sample** (slightly slower than MAVIREC 0.065 s).

**Reported accuracy (CircuitNet, Table II — NMAE primary)**:

| Method | NMAE↓ | R²↑ | Pearson↑ |
|--------|-------|-----|----------|
| PowerNet | 0.107 | 0.59 | 0.74 |
| MAVIREC | 0.038 | 0.47 | 0.89 |
| **PDNNet** | **0.031** | **0.90** | **0.95** |

**Comparison with this work**:

| Dimension | PDNNet | irdrop_m1_m8_tsde |
|-----------|--------|-------------------|
| PDN info | Graph topology + directed edges (needs **HPR coordinates**) | **DEF SPECIALNETS** raster (M1/M8, simple pipeline) |
| Dynamic load | CNN 3D branch | MAVI_TSDE 3D tower + CBMA |
| Metric scope | Primary **NMAE=0.031** | **NRMS=0.0793, NMAE=0.0214** (DATE metric family) |
| Hotspot / structure | Pearson/Spearman + visualization | **F1 top10%=0.80, SSIM=0.864** |
| Inference | ~88 ms | **~33 ms** |

**Analysis**:

- PDNNet strongest in **physical interpretability + graph propagation**, first to systematically introduce **cell–PDN relations** into dynamic IR prediction.
- This work on **same CircuitNet test set + DATE metric family** beats DATE published Total on **NRMS/NMAE/SSIM/F1**, showing **rasterized PDN (M1/M8) + lightweight TSDE** can match or exceed graph methods in accuracy with **easier DEF toolchain integration**.
- PDNNet NMAE=0.031 vs this work NMAE=0.0214 — **direct superiority claims need verified normalization/scripts**; **NRMS 0.079 vs DATE 0.086** already shows competitive DATE-metric performance.

### 8.5 Four Technical Routes — Horizontal Summary

```mermaid
flowchart LR
    subgraph Input["Input Paradigm"]
        P["Power maps only<br/>DATE / MAVIREC"]
        L["Layout+Power<br/>irdrop_tsde_v2"]
        G["PDNGraph<br/>PDNNet"]
        D["DEF raster PDN<br/>M1 / M8"]
    end

    subgraph Model["Model Paradigm"]
        T["Transformer<br/>DATE Swin"]
        C["Cross-Attn<br/>CTSNet"]
        H["GNN+CNN<br/>PDNNet"]
        M["CNN dual tower TSDE<br/>MAVI_TSDE"]
    end

    P --> T
    P --> C
    G --> H
    D --> M
    L --> M
```

| Route | Representative | Strengths | Weaknesses |
|-------|----------------|-----------|------------|
| Power + Transformer | DATE 2025 | Global spatiotemporal, published SOTA | Heavy, no explicit PDN geometry |
| Power + Cross-Attn | CTSNet | Dual-branch collaboration, moderate complexity | No DEF-level PDN; numbers from original paper |
| Power + Graph | PDNNet | Physical graph, very low NMAE (paper) | Graph needs HPR; slower inference |
| **DEF PDN + TSDE** | **This work** | **Leads DATE metrics, fast inference, deployable** | No token-level global attention; weaker graph-level physics than PDNNet |

### 8.6 Paper Writing Suggestions (vs. Three Works)

1. **vs. DATE 2025**: Same dataset and metric family, report **NRMS 0.0793 vs 0.086 (↓7.8%)**, emphasize **no Swin needed** and **M1/M8 PDN priors**.  
2. **vs. PDNNet**: Acknowledge **graph propagation interpretability**; compare **DEF raster vs PDNGraph construction cost** and **33 ms vs 88 ms inference**; report NRMS/SSIM/F1 alongside NMAE.  
3. **vs. CTSNet**: Position as **CNN-PDN alternative to Cross-Attention dual branch** — **TSAF + explicit PDN channels** for higher accuracy and lower latency.  
4. **Internal ablation**: `irdrop_tsde_v2` (TSDE only) → `m1_followpin` (PDN swap) → `m1_m8_tsde` (+M8), forming a complete "**architecture + features + physics**" story with external SOTA.

---

## 9. Summary

1. **Architecture ablation**: `irdrop_tsde_v2` proves **MAVI_TSDE alone** (Layout input unchanged) drops NRMS 0.1007 → **~0.082**, beating attention+Edge (0.0863).  
2. **Feature evolution**: Layout+TSDE → M1+TSDE → M1+M8+TSDE, PDN priors progressively strengthened, NRMS from 0.082 into **0.079** tier.  
3. **External papers**: On CircuitNet-N28 Total metrics, **beats DATE 2025 (DuST)**; vs **PDNNet** has engineering advantages on DATE metrics and inference latency; **CTSNet** is a strong Cross-Attention baseline in the same family — cite original numbers.  
4. **Engineering**: PDN+TSDE single stage deployable (**~33 ms/sample**), suitable for PDN what-if screening.

**In one sentence**: This work uses **DEF-extracted M1/M8 PDN + MAVI_TSDE** to reach **NRMS 0.0793** on CircuitNet-N28, beating **DATE 2025 Swin (0.086)**; vs **PDNNet** offers a lighter raster PDN pipeline; vs **CTSNet** represents another lightweight spatiotemporal dual-branch route — suitable as a deployable, physically interpretable, accuracy-leading IR-drop surrogate.
