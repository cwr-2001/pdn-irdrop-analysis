# MAVI_TSDE + M1 FOLLOWPIN: Framework Overview and Analysis

> Based on the `routability_ir_drop_prediction` codebase, the `work_dir/irdrop_m1_followpin` experiment configuration, and CircuitNet-N28 test-set comparison conclusions.  
> Updated with reference to test_sweep (epochs 105–150), irdrop_tsde_v2 training logs, and DATE 2025 paper Total metrics.

> **Note (2026)**: The optional second-stage Edge Refinement pipeline has been removed from this repository. Metrics in this document that mention Edge/CBAM are kept for historical reference only.

---

## 1. Framework Positioning

This system is a **learning-based IR-drop surrogate model** targeting the CircuitNet-N28 large-scale design library:

| Dimension | This Framework | Commercial Signoff | DATE 2025 Swin |
|-----------|----------------|--------------------|----------------|
| Goal | 256×256 IR heatmap regression | Signoff-grade voltage/current | Same as left |
| Input | DEF geometry + power time series | Full PDN netlist | Layout + Power |
| Speed | ~37 ms/sample (GPU) | Hours | Paper-reported |
| Role | Early screening / PDN what-if | Final signoff | SOTA benchmark |

**Core thesis**: Replace indirect layout density with interpretable PDN geometric priors (M1 FOLLOWPIN) on a lightweight CNN spatiotemporal architecture to match or exceed heavyweight Transformer accuracy.

---

## 2. End-to-End Pipeline

```mermaid
flowchart TB
    subgraph Data["Data Layer"]
        DEF["DEF SPECIALNETS<br/>M1 FOLLOWPIN extraction"]
        PWR["CircuitNet power features<br/>4× static + 20× power_t"]
        GT["Signoff IR-drop labels<br/>log-normalized 256×256"]
        DEF --> NPY["feature/*.npy (25ch)"]
        PWR --> NPY
        GT --> LBL["label/*.npy"]
    end

    subgraph Train["Training Layer main.py"]
        DS["IRDropDataset + Flip augmentation"]
        M["MAVI_TSDE"]
        L["IRDropHybridLoss<br/>hotspot ramp"]
        DS --> M --> L
    end

    subgraph Opt["Optimization"]
        ADAM["AdamW"]
        COS["CosineRestartLr"]
    end

    subgraph Eval["Evaluation"]
        MET["NRMS / SSIM / NMAE / R2"]
        CKPT["checkpoint every 5 epochs"]
    end

    NPY --> DS
    LBL --> DS
    L --> ADAM
    ADAM --> COS
    M --> Eval
```

### Directory and Entry Points

| Module | Path | Responsibility |
|--------|------|----------------|
| Train/test entry | `main.py` | Config loading, training loop, evaluation |
| Dataset | `datasets/irdrop_dataset.py` | Load `.npy` features and labels |
| Model | `models/tsde.py` | `MAVI_TSDE` spatiotemporal dual encoder |
| Loss | `utils/losses.py` | `IRDropHybridLoss` |
| Config | `configs/*.json` or `work_dir/*/arg.json` | Experiment hyperparameters |
| Deploy | `deploy/` | Inference, export, benchmark |

---

## 3. Input Feature Design (Key Innovation)

Measured `m1_followpin` feature tensor shape is **`(256, 256, 25)`**, converted by `IRDropDataset` to **`(1, 25, 256, 256)`**:

```python
# datasets/irdrop_dataset.py
feature = results['feature'].transpose(2, 0, 1).astype(np.float32)
feature = np.expand_dims(feature, axis=0)
label = results['label'].transpose(2, 0, 1).astype(np.float32).squeeze()
```

### Channel Comparison vs. Layout Baseline

| Channel Group | Layout Baseline (`irdrop_tsde_v2`) | M1 Version (`irdrop_m1_followpin`) |
|---------------|-----------------------------------|-------------------------------------|
| Spatial prior | 2× cell density (macro removed) | **1× M1 FOLLOWPIN** (DEF extraction) |
| Static power | 4× power_i / power_s / power_sca / power_all | 4× (same) |
| Dynamic power | 20× power_t | 20× (same) |
| **Total** | **26** | **25** |

### Physical Meaning

- **M1 FOLLOWPIN**: Extracted from DEF `SPECIALNETS`, describing power rail coverage on standard-cell rows — directly encoding cell-level supply paths.
- Full-library statistics: M1 density vs. mean IR-drop design-level correlation up to **r≈0.89**; p99 hotspots enriched on M1 by ~**1.23×**.
- **Layout density** describes placement; its correspondence to supply rails is indirect. After switching to M1, test NRMS drops from **0.0824 → 0.0795** (~3.5% relative improvement) under the same MAVI_TSDE backbone.

### Recommended Channel Semantics (25 Channels)

| Index | Meaning | Branch |
|-------|---------|--------|
| 0 | M1 FOLLOWPIN | 2D spatial (one of first 4 channels) |
| 1–3 | Static power (e.g. power_i / power_s / power_sca) | 2D spatial + output head prior |
| 4–24 | Remaining static + 20× power_t | 3D temporal |

`spatial_channels=4`: first 4 channels enter the 2D spatial encoder; `out_channels=4`: first 4 channels serve as physical priors for `IRDropOutputHead`.

---

## 4. Model Architecture: MAVI_TSDE

Implementation: `models/tsde.py`  
Class: `MAVI_TSDE` (Temporal-Spatial Dual-Encoder)

### 4.1 Overall Structure

```
Input (B, 1, 25, H, W)
    │
    ├─ Spatial 2D branch ── Stem + 5× DownsampleResBlock2d
    │
    └─ Temporal 3D branch ── Stem + 5× 3D Downsample (CBAM from stage≥1)
              │
              ▼
        TSAF fusion (stages 2 / 4 / 5)
              │
              ▼
        5× DualSkipUp decoder (dual skip: spatial + temporal)
              │
              ▼
        IRDropOutputHead (residual mode)
              │
              ▼
        Output IR heatmap (B, H, W)
```

### 4.2 Dual-Branch Division of Labor

| Branch | Structure | Input | Role |
|--------|-----------|-------|------|
| **Spatial (2D)** | Stem + 5× `DownsampleResBlock2d` | First `spatial_channels` channels | Encode PDN/static spatial structure |
| **Temporal (3D)** | Stem + 5× 3D downsampling | From channel 4 to end | Encode dynamic load time evolution |
| **TSAF** | `TSAF_Fusion` @ stages 2/4/5 | ChAttn(spatial) + SpAttn(temporal) | Cross-modal alignment fusion |
| **Decoder** | 5× `DualSkipUp` | Spatial + temporal dual skip | Multi-scale reconstruction |
| **Output Head** | `output_mode='residual'` | First 4 channels as prior | `sum(x_in * σ(logits) + logits)` |

### 4.3 Forward Core Logic

```python
def forward(self, x):
    x_in = x[:, :, :self.out_channels, :, :].squeeze(1)      # physical prior
    spatial_x = x[:, 0, :self.spatial_channels, :, :]        # 2D branch
    temporal_x = x[:, :, self.spatial_channels:, :, :]         # 3D branch
    # ... dual-tower downsampling + TSAF ...
    return self.out_head(x_dec, x_in)
```

### 4.4 v2 Engineering Improvements (vs. Early MAVI)

| Optimization | Description |
|--------------|-------------|
| Stable 3D CBAM | Mean over time dim → 2D CBAM, broadcast weights back to (B,C,T,H,W) |
| Skip compression | 1×1 compress skip before decode, reducing memory |
| `fuse_residual_scale` | Learnable scalar injecting TSAF fusion features as decoder residual |
| `output_mode` | `residual` (default) / `fusion` / `legacy` |

### 4.5 Architecture Comparison vs. DATE 2025

| Item | This Framework | DATE 2025 |
|------|----------------|-----------|
| Spatial encoding | 2D Res downsampling + CBAM | 2D Swin Transformer |
| Temporal encoding | 3D CNN + CBAM | 3D Swin Transformer |
| Fusion | Hierarchical TSAF (3 stages) | Dual-path + shifted-window MSA |
| Complexity | Low, easy to reproduce | High, large parameter count |

---

## 5. Training and Loss Logic

### 5.1 Run Modes (`main.py`)

| Mode | Trigger | Behavior |
|------|---------|----------|
| Normal training | Default | train + periodic eval + checkpoint |
| Test only | `--test_only` + `--pretrained` | Load weights, evaluate on test set |

### 5.2 IRDropHybridLoss

- **Pixel L1**: Weighted by `(1 + α · target^γ)` — higher IR (hotspot) regions get larger gradients.
- **Sobel edge L1** (`edge_weight`): encourages sharp prediction boundaries in the main loss (not a separate refinement stage).
- **Weight normalization**: Hotspot weights divided by mean, stabilizing loss scale.

Current M1 experiment (`arg.json`):

```json
"loss_type": "IRDropHybridLoss",
"loss_weight": 100.0,
"hotspot_alpha": 0.5,
"hotspot_gamma": 1.0,
"edge_weight": 0.1,
"hotspot_start_epoch": 15,
"hotspot_ramp_epochs": 80
```

### 5.3 Hotspot Ramp

- epoch &lt; 15: `hotspot_scale = 0` (learn global distribution first)
- epoch 15–94: linear ramp to 1.0
- epoch ≥ 95: full hotspot optimization weight

Prevents early training from being dominated by tail high-IR pixels.

### 5.4 Optimizer and Learning Rate

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | AdamW |
| Learning rate | 2e-4 |
| Weight decay | 0.01 |
| LR schedule | CosineRestartLr → min 1e-7 |
| batch_size (train) | 16 |
| test_batch_size | 64 |
| max_epochs | 200 |
| checkpoint / eval frequency | every 5 epochs |

### 5.5 Test-Set Metrics

| Metric | Direction | Definition (see `utils/metrics.py`) |
|--------|-----------|-------------------------------------|
| **NRMS** | ↓ | \(\|x-y\|_2 / ((y_{\max}-y_{\min})\sqrt{N})\) |
| **NMAE** | ↓ | \(\|x-y\|_1 / ((y_{\max}-y_{\min})N)\) |
| **SSIM** | ↑ | 256×256 structural similarity (Gaussian window) |
| **R²** | ↑ | \(1 - \sum(y_i-x_i)^2 / \sum(y_i-\bar y)^2\) |
| **F1** | ↑ | Hotspot binary classification F1 (aligned with DATE 2025, see below) |

#### Hotspot F1 (DATE 2025 style, default `f1_mode=top10`)

Paper definition: hotspot threshold is the **top 10% tiles** of the IR-drop map; binarize GT / prediction and compute:

\[
\text{Precision}=\frac{TP}{TP+FP},\quad
\text{Recall}=\frac{TP}{TP+FN},\quad
F1=\frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}
\]

**Implementation (matches formula)**: For each 256×256 map, take GT 90th percentile \(\tau\), mark \(y\ge\tau\), \(x\ge\tau\) as hotspots; **micro-F1** over full test set (aggregate TP/FP/FN then compute F1).

Config (`arg.json`):

```json
"eval_metric": ["NRMS", "SSIM", "NMAE", "F1", "R2"],
"f1_mode": "top10",
"f1_top_frac": 0.1
```

Legacy fixed threshold: `f1_mode=fixed`, `threshold=0.9885`.

---

## 6. Experiment Matrix and Current Conclusions

### 6.1 Evolution Chain

```
irdrop (early)
  → irdrop_attention / irdrop_attention_temporal
  → irdrop_tsde / irdrop_tsde_v2 (layout 26ch, NRMS≈0.0824)
  → irdrop_m1_followpin (M1 25ch, NRMS≈0.0795)  ← current best (M1-only)
```

### 6.2 CircuitNet-N28 Test Set (3164 samples)

| Method | Input Features | NRMS ↓ | NMAE ↓ | SSIM ↑ | R² ↑ | Inference | vs. DATE Improvement |
|--------|----------------|--------|--------|--------|------|-----------|----------------------|
| Commercial Signoff | Full PDN netlist | — | — | — | — | Hours | — |
| Early CircuitNet CNN | Static layout + congestion | — | — | — | — | Fast | — |
| MAVI_TSDE + layout 26ch | 2 layout + 4 static + 20 power_t | 0.0824 | — | — | — | Same arch | NRMS ↓3.0%† |
| DATE 2025 Swin | 2 layout + 4 static + 20 power_t | 0.086 | 0.025 | 0.839 | 0.929 | Paper-reported | (baseline) |
| **This Method (M1 + MAVI_TSDE)** | **M1 + 4 static + 20 power_t** | **0.0799** | **0.0223** | **0.8592** | **0.937** | **~37 ms/sample** | **NRMS ↓7.1%; NMAE ↓10.8%; SSIM ↑2.4%; R² ↑0.9%** |

> Main checkpoint: **epoch 150** (test_sweep). vs. DATE: error metrics \((\text{DATE}-\text{Ours})/\text{DATE}\), quality metrics \((\text{Ours}-\text{DATE})/\text{DATE}\).  
> † layout row NRMS ↓3.0% is relative to same-architecture layout (0.0824→0.0799). Paper Total also reports F1=0.780 (top 10% hotspot); this method pending F1 sweep at time of writing.

**Detailed vs. DATE 2025 (epoch 150)**

| Metric | DATE | Ours | Absolute Δ | Relative Improvement |
|--------|------|------|------------|----------------------|
| NRMS ↓ | 0.086 | 0.0799 | −0.0061 | **7.09%** |
| NMAE ↓ | 0.025 | 0.0223 | −0.0027 | **10.80%** |
| SSIM ↑ | 0.839 | 0.8592 | +0.0202 | **2.41%** (+2.02 pp) |
| R² ↑ | 0.929 | 0.937 | +0.0080 | **0.86%** |

### 6.3 Epoch Stability (105–150)

NRMS fluctuates in **0.0794–0.0805**, SSIM ~**0.858–0.860**, indicating convergence rather than a lucky peak.

---

## 7. Design Rationale (Why This Stack)

```mermaid
flowchart LR
    subgraph Why["Design Principles"]
        P1["Physically interpretable input<br/>M1 = cell-level rail"]
        P2["Explicit temporal modeling<br/>20× power_t"]
        P3["Lightweight & reproducible<br/>CNN not Transformer"]
        P4["Signoff-aligned objective<br/>hotspot-weighted loss"]
    end

    P1 --> Acc["Lower NRMS"]
    P2 --> Acc
    P3 --> Speed["~37ms inference"]
    P4 --> Acc
    Acc --> Use["PDN parameter sweep / early hotspot screening"]
    Speed --> Use
```

1. **Input layer**: Feed the network information most relevant to IR mechanisms — PDN geometry (M1) + load spatiotemporal (power_t), removing redundant layout.
2. **Model layer**: 2D handles spatial structure, 3D handles temporal evolution; TSAF aligns cross-modal at key scales; avoids Swin heavy parameters and training cost.
3. **Loss layer**: Global L1 alone cannot align with signoff; hotspot weighting + edge term focus on tail high-IR regions.
4. **Output layer**: Residual head uses static power as physical prior, constraining predictions to stay within power distribution.
5. **Deployment layer**: GPU batch=64 ~2 min for 3164 test samples; suitable for design-space exploration, **does not replace** RedHawk/Voltus final signoff.

---

## 8. Four Advantages vs. Traditional Routes

| Dimension | Approach | Evidence / Meaning |
|-----------|----------|-------------------|
| Physically interpretable input | DEF-extracted M1 FOLLOWPIN replaces layout density | M1 vs. mean IR correlation r≈0.89; p99 hotspot M1 enrichment ~1.23× |
| Less layout dependency | 25 channels: 1 PDN + 4 static + 20 power_t | Same architecture NRMS beats layout version (0.0795 vs 0.0824) |
| Lightweight deployable | CNN spatiotemporal dual encoder + TSAF, not Transformer | Accuracy beats DATE 2025 Swin; memory/compute friendly |
| Signoff-oriented loss | IRDropHybridLoss + hotspot ramp + residual head | Optimization target aligned with high-IR tail regions |
| Inference throughput | ~37 ms/sample (GPU batch=64) | Suitable for PDN what-if, not final signoff |

---

## 9. Limitations and Extensions

| Category | Current State | Suggestion |
|----------|---------------|------------|
| Physical guarantees | No voltage/current conservation constraints | High-risk corners need commercial tool verification |
| Long-range interaction | CNN local receptive field &lt; Swin global attention | Add lightweight attention at TSAF layers |
| PDN prior | M1 single channel only | p99 tail depends more on upper stripes (M8 enrich≈2.4×); extend to M6–M8 |
| Evaluation metrics | Early sweeps under-reported F1 | Use `f1_mode=top10` (now default in configs) |

---

## 10. Paper Narrative Suggestion

> DEF-available PDN geometry (M1 FOLLOWPIN) + lightweight spatiotemporal CNN (MAVI_TSDE) + hotspot-aware loss achieves or exceeds heavyweight Transformer SOTA accuracy while maintaining millisecond inference; upper-layer stripes (e.g. M8) can be added as extension channels to further align with p99 hotspots.

---

## 11. One-Sentence Summary

**DEF-extracted M1 FOLLOWPIN (PDN structural prior) + CircuitNet power spatiotemporal features (load evolution) → MAVI_TSDE dual-encoder spatiotemporal fusion network → hotspot-aware hybrid loss → millisecond IR-drop heatmap prediction**; on CircuitNet-N28 achieves **NRMS 0.0799, NMAE 0.0223, R² 0.9365 (epoch 150)**, ~**3.0%** NRMS reduction vs. same-architecture layout input, beating DATE 2025 Swin published Total (NRMS 0.086).

---

## Appendix: Key File Index

| File | Description |
|------|-------------|
| `main.py` | Train/test entry |
| `models/tsde.py` | MAVI_TSDE model definition |
| `models/mavi.py` | Early MAVI reference implementation |
| `datasets/irdrop_dataset.py` | Data loading |
| `utils/losses.py` | IRDropHybridLoss |
| `utils/configs.py` | CLI and default hyperparameters |
| `work_dir/irdrop_m1_followpin/arg.json` | M1 experiment config |
| `work_dir/irdrop_tsde_v2/arg.json` | Layout baseline config |
| `work_dir/irdrop_m1_followpin/test_sweep.nohup.log` | Epoch sweep log |
| `preprocess_scripts/generate_training_set.py` | Official feature packing script (26ch layout version) |
| `feature_extraction/pdn/pdn_features.py` | Unified PDN extract / mask CLI |

---

*Document generated from framework code review and experiment logs; metrics per `test_sweep.nohup.log` and canvas comparison tables.*
