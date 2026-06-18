# IR-Drop 特征提取

从 Innovus 输出（DEF、功耗/IR 报告）生成 IR-Drop 模型所需的栅格特征。

## 方式一：官方功耗 / layout / IR 标签

适用于 Layout 26ch 基线或作为 PDN 特征的功耗补充。

1. 将各 design 的 Innovus 工作目录放入 `data/`（含 `detailed_route.def.gz`、功耗与 IR 报告）。
2. LEF 放入 `LEF/`。
3. 运行：

```bash
cd feature_extraction
python process_data.py --data_root ./data --save_path ./out
```

| 输出特征 | 提取函数 | 用途 |
|----------|----------|------|
| `macro_region` | `read_place_def` | layout 通道 / macro 掩膜 |
| `cell_density` | `compute_cell_density` | layout 通道 |
| `power_i/s/sca/all/t` | `get_IR_features` | 静态与分时功耗 |
| `IR_drop` | `get_IR_features` | 训练标签（signoff 热力图） |

实现见 `src/read.py`；多进程与路径工具见 `src/util.py`。

## 方式二：PDN 几何栅格（M1 / M6 / M8 / TM2）

本仓库扩展特征，从 route DEF 的 `SPECIALNETS` 栅格化 PDN 走线，用于 MAVI_TSDE 主实验。

```bash
# N28 主实验一键流水线
bash pdn/run_m1_m8_pipeline.sh
```

详细 CLI、通道数与 `--task` 对照见 [`pdn/README.md`](pdn/README.md)。

## 打包为训练目录

解压或提取完成后，在 `routability_ir_drop_prediction` 下执行：

```bash
python preprocess_scripts/generate_training_set.py \
  --task IR_Drop_m1_m8 \
  --data_path ../data \
  --save_path ../data
```

## 其他脚本

| 文件 | 说明 |
|------|------|
| `vis.py` | 将 `.npy` 特征可视化为 PNG |

完整实验流程与论文对比：[`../routability_ir_drop_prediction/docs/FEATURE_EXTRACTION.md`](../routability_ir_drop_prediction/docs/FEATURE_EXTRACTION.md)
