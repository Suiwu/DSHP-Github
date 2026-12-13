# Optional External Real-Data Directory (`external_data/`)

为了保持 GitHub 仓库轻量（总大小 ~20 MB、单文件均 `< 2 MB`，无需 Git LFS），本仓库未提交约 **1.2 GB** 的原始 GTEx 多组织表达矩阵。

- **无需任何外部数据即可运行的全部内容**：
  - 核心库 `dshp/`、单元测试 `tests/`、Proposition 1、Stress Tests 1–3 (`R=500`)、Exp S1–S3C（9 方法基准）、Exp S4C (`RAB3A`)、Exp C3 合成重叠供体实验、Exp C4（高相关缓解）、Exp C5（近似齐性风险-结构对偶）、离线 Nadeau–Bengio 检验、全部 15 幅图表重绘（读取预存 `results/`）以及 XeLaTeX PDF 导出。
- **如需重跑真实 GTEx 实验（Exp S4A/B/D、Exp C1、Exp C2 真数据部分、Exp C3 真数据诊断）**：
  1. 将 GTEx 原始与筛选表达目录放置于 `external_data/GTEx/`（该目录已在 `.gitignore` 中自动忽略，不会误提交至 GitHub），或通过环境变量指定任意本机路径：
     ```bash
     export DSHP_GTEX_DIR=/path/to/your/GTEx_dir
     ```
  2. 期望目录内包含以下文件（与 `dshp/dshp_gtex_pipeline.py` 中 `load_screened_gtex_dir` / `load_real_ucsc_xena_gtex` 对齐）：
     - `genetype_screened.csv`（原始筛选 6,000 基因矩阵，用于 `screened` 实验）
     - `genetype_screened_tidle.csv`（MOFA 校正 6,000 基因矩阵，用于 `MOFA` 实验）
     - `GTEx_v8_tpm_6000.csv` 及表型注释表（用于 `top10` 样本量前十组织实验）
  3. 即使不放置原始 GTEx 文件，上述全部实验的完整逐次与汇总结果均已完整保存在 [`../results/`](../results/) 中，可直接用于复算、制图与二次分析。
