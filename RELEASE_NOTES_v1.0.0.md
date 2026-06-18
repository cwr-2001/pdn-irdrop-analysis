# v1.0.0 — CircuitNet IR-Drop Prediction

首个公开版本，聚焦 IR-Drop（电源压降）预测。

## 包含内容

- **MAVI 系列模型**：`MAVI` / `MAVI_Attention` / `MAVI_TSDE`
- **PDN 几何特征**：M1 FOLLOWPIN、M6/M8 STRIPE、TM2（N28/N14 分工艺流水线）
- **训练 / 评测 / 部署**：`ir_drop_prediction/`（FP16、TorchScript、ONNX）
- **特征提取**：`feature_extraction/pdn/pdn_features.py` + `run_pipeline.sh`
- **9 套实验配置**与选模说明（`CHECKPOINTS.md`、`checkpoints/manifest.json`）

## 推荐模型

| 场景 | 方法 | NRMS ↓ | 权重文件 |
|------|------|--------|----------|
| **N28 最优** | MAVI_TSDE + M1+M8 | 0.0793 | `mavi_tsde_m1_m8_n28.pth` |
| **N14 最优** | MAVI_TSDE + M1+TM2 | 0.1343 | `mavi_tsde_tm2_n14.pth` |

## 推荐 PDN 提取流水线

```bash
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m8   # N28 ★
bash feature_extraction/pdn/run_pipeline.sh pack n14_m1_tm2  # N14 ★
```

## 不含内容

- **CircuitNet 数据集**：需从 [CircuitNet 官网](https://circuitnet.github.io/intro/download.html) 下载

## 模型权重（单独下载）

权重未随 GitHub Release 打包，请从 [Google Drive](https://drive.google.com/drive/folders/1XASObE39uaO1KNJmVd_NYTBPWkAdyygS) 下载 `.pth` 文件至 `checkpoints/`。

## 快速开始

```bash
git clone git@github.com:cwr-2001/pdn-irdrop-analysis.git
cd pdn-irdrop-analysis
pip install -r requirements.txt
# CircuitNet data -> data/; checkpoints -> https://drive.google.com/drive/folders/1XASObE39uaO1KNJmVd_NYTBPWkAdyygS
cd ir_drop_prediction
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json --test_only
```

详见 [README.md](README.md) 与 [CHECKPOINTS.md](CHECKPOINTS.md)。
