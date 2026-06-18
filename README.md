# CircuitNet IR-Drop Prediction

基于 [CircuitNet](https://circuitnet.github.io/) 数据集的 **IR-Drop（电源压降）预测** 扩展仓库，聚焦 MAVI 系列模型与 PDN 几何特征，支持训练、评测与 FP16/TorchScript 部署。

## 功能概览

| 能力 | 说明 |
|------|------|
| 模型 | `MAVI` / `MAVI_Attention` / `MAVI_Dual` / `MAVI_TSDE` |
| PDN 特征 | M1 FOLLOWPIN、M6/M8 STRIPE、TM2（M1 掩膜版） |
| 数据集 | CircuitNet-N28（测试 3164）、CircuitNet-N14（测试约 3500） |
| 部署 | PyTorch / FP16 / `torch.compile` / CUDA Graph / TorchScript / ONNX |

> 本仓库仅保留 IR-Drop 相关代码；拥塞预测、DRC、Net Delay 等任务已移除。

## 目录结构

```
CircuitNet-IRDrop/
├── ir_drop_prediction/               # 训练 / 测试 / 部署（主入口）
│   ├── main.py                       # 推荐入口
│   ├── configs/                      # 预设 JSON 配置（见 configs/README.md）
│   ├── models/                       # MAVI 系列网络
│   ├── datasets/                     # IRDropDataset
│   ├── deploy/                       # 推理、导出、压测
│   ├── files/                        # train/test CSV 标注
│   ├── preprocess_scripts/           # 解压与打包
│   └── docs/                         # 实验与特征说明
├── feature_extraction/               # 从 DEF/LEF 提取特征
│   ├── process_data.py               # 功耗 + layout + IR 标签
│   └── pdn/                          # PDN 几何栅格（M1/M6/M8/TM2）
├── checkpoints/                      # 最优权重（见 CHECKPOINTS.md，不入 git）
├── CHECKPOINTS.md                    # 选模依据与指标
└── requirements.txt
```

## 环境准备

```bash
pip install -r requirements.txt
# PyTorch 请按 CUDA 版本自行安装，例如：
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**依赖说明**：`mmcv` 用于部分图像算子；训练与推理核心依赖 `torch`、`numpy`、`opencv-python`、`scipy`、`tqdm`。

## 快速开始

### 1. 下载数据

从 [CircuitNet 官网](https://circuitnet.github.io/intro/download.html) 获取 IR-Drop 特征包，解压到 `data/`。

### 2. 提取 PDN 特征（可选，使用 M1/M6/M8/TM2 实验时需要）

**推荐**（与最优模型一致）：

```bash
# N28 ★ M1+M8（NRMS 0.0793）
bash feature_extraction/pdn/run_pipeline.sh pack n28_m1_m8

# N14 ★ M1+TM2（NRMS 0.1343）
bash feature_extraction/pdn/run_pipeline.sh pack n14_m1_tm2
```

其他变体见 [`feature_extraction/pdn/README.md`](feature_extraction/pdn/README.md)。单独提取某一层：

```bash
bash feature_extraction/pdn/run_pipeline.sh extract m8 --node N28
bash feature_extraction/pdn/run_pipeline.sh extract tm2 --node N14
```

### 3. 打包训练集

若已有解压后的 `*_features_decompressed/`，可执行：

```bash
cd ir_drop_prediction
python preprocess_scripts/generate_training_set.py \
  --task IR_Drop_m1_m8 \
  --data_path ../data \
  --save_path ../data
```

输出目录：`data/IR_Drop_m1_m8/{feature,label}/`。

### 4. 获取 checkpoint

将训练好的 `.pth` 权重放入 `checkpoints/`（已在 `.gitignore` 中，v1.0.0 Release 仅含源码）。文件名与指标对照见 [CHECKPOINTS.md](CHECKPOINTS.md)。

### 5. 测试

```bash
cd ir_drop_prediction

# N28 主模型（MAVI_TSDE + M1+M8，NRMS 0.0793）
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json --test_only

# N14 最优（MAVI_TSDE + TM2，NRMS 0.1343）
python main.py --arg_file configs/mavi_tsde_tm2_n14.json --test_only
```

测试前请在对应 JSON 中将 `dataroot` 改为本地数据路径；`pretrained` 指向 `checkpoints/` 下权重。

### 6. 训练

```bash
# 编辑 configs/*.json：设置 dataroot，并将 test_only 设为 false
python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json
```

训练日志与 checkpoint 默认写入 JSON 中的 `save_path`（如 `work_dir/mavi_tsde_m1_m8_n28/`）。

## 推荐模型

| 场景 | 方法 | NRMS ↓ | 权重文件 |
|------|------|--------|----------|
| **N28 最优** | MAVI_TSDE + M1+M8 | 0.0793 | `mavi_tsde_m1_m8_n28.pth` |
| **N14 最优** | MAVI_TSDE + TM2 | 0.1343 | `mavi_tsde_tm2_n14.pth` |
| N28 基线 | MAVI_TSDE Layout 26ch | 0.0824 | `mavi_tsde_layout_n28.pth` |
| N28 Attention | MAVI_Attention | 0.1007 | `mavi_attention_n28.pth` |

完整对比与选模理由：[CHECKPOINTS.md](CHECKPOINTS.md)。

## 部署

```bash
cd ir_drop_prediction

# 全测试集评测（FP16）
python deploy/test_eval.py \
  --arg_file configs/mavi_tsde_m1_m8_n28.json \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth \
  --backend fp16

# 导出 TorchScript / ONNX
python deploy/export.py \
  --arg_file configs/mavi_tsde_m1_m8_n28.json \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth

# 单样本多后端延迟对比（需准备一个 feature .npy）
python deploy/benchmark.py \
  --arg_file configs/mavi_tsde_m1_m8_n28.json \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth \
  --feature /path/to/sample_feature.npy

# 单文件 / CSV 列表推理
python deploy/infer.py \
  --arg_file configs/mavi_tsde_m1_m8_n28.json \
  --pretrained ../checkpoints/mavi_tsde_m1_m8_n28.pth \
  --feature /path/to/sample_feature.npy \
  --out_dir deploy_outputs
```

## 任务与配置

| `task`（configs.py） | 模型 | 示例配置 |
|----------------------|------|----------|
| `irdrop_mavi` | MAVI | 官方 layout 基线 |
| `irdrop_mavi_attention` | MAVI_Attention | `configs/mavi_attention_n28.json` |
| `irdrop_mavi_dual` | MAVI_Dual | 双分支变体 |
| `irdrop_mavi_tsde` | MAVI_TSDE | `configs/mavi_tsde_*.json` |

各 JSON 字段说明见 [`ir_drop_prediction/configs/README.md`](ir_drop_prediction/configs/README.md)。

## 延伸阅读

- 模块使用说明：[`ir_drop_prediction/README.md`](ir_drop_prediction/README.md)
- PDN 特征提取：[`feature_extraction/pdn/README.md`](feature_extraction/pdn/README.md)
- 实验框架分析：[`ir_drop_prediction/docs/MAVI_M1_FOLLOWPIN_FRAMEWORK.md`](ir_drop_prediction/docs/MAVI_M1_FOLLOWPIN_FRAMEWORK.md)

## 引用

```bibtex
@inproceedings{circuitnet,
  title={CircuitNet: A Generic Neural Network Framework towards Agile Chip Design Automation},
  booktitle={DAC},
  year={2023}
}
```

## 许可证

BSD 3-Clause，详见 [LICENSE](LICENSE)。
