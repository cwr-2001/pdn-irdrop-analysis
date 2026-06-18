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
N28 与 N14 使用各自的 DEF 目录，详见 [`pdn/README.md`](pdn/README.md)。

**推荐配方**：

| 工艺 | 组合 | 一键命令 |
|------|------|----------|
| **N28 ★** | M1 + M8 | `bash pdn/run_pipeline.sh pack n28_m1_m8` |
| **N14 ★** | M1 + TM2 | `bash pdn/run_pipeline.sh pack n14_m1_tm2` |

其他变体（消融 / 对比实验）：

| 工艺 | 组合 | 一键命令 |
|------|------|----------|
| N28 | M1 + M6 | `bash pdn/run_pipeline.sh pack n28_m1_m6` |
| N14 | M6 + TM2 | `bash pdn/run_pipeline.sh pack n14_m6_tm2` |

单独提取某一层：

```bash
bash pdn/run_pipeline.sh extract m8 --node N28
bash pdn/run_pipeline.sh extract tm2 --node N14
bash pdn/run_pipeline.sh mask tm2
```

## 打包为训练目录

解压或提取完成后，在 `ir_drop_prediction` 下执行：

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
