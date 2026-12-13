# Distributed Sparse Heterogeneity Pursuit (DSHP 2.0)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1B365D.svg)](#2-环境安装与快速上手)
[![R 4.2+](https://img.shields.io/badge/R-4.2%2B-2B5B84.svg)](#2-环境安装与快速上手)
[![License: MIT](https://img.shields.io/badge/License-MIT-047857.svg)](./LICENSE)
[![CI](https://img.shields.io/badge/Tests-15%20Unit%20%2B%20Prop1%20100--Seed-0F766E.svg)](./.github/workflows/ci.yml)

面向多中心高维异质回归的**两轮通信、精确有限样本 FWL Schur 补**分布式统计学习与推断框架（**DSHP 2.0**）——包含统一合优 Python/R 核心算法库、全量对抗压力测试与补充实验代码、原始/汇总数据结果、全部 15 幅出版级图表（PNG + 矢量 PDF）以及按顶级统计学期刊标准撰写的完整专论报告。

> **核心阅读入口**
> - **GitHub 开源仓库**：[https://github.com/Suiwu/DSHP-Github](https://github.com/Suiwu/DSHP-Github)
> - **综合统计专论（Markdown，GitHub 原生支持公式与 Mermaid 架构图渲染）**：[docs/DSHP_Comprehensive_Statistical_Report.md](./docs/DSHP_Comprehensive_Statistical_Report.md)
> - **综合统计专论（出版级 XeLaTeX PDF，含矢量图与 TikZ 架构图）**：[docs/DSHP_Comprehensive_Statistical_Report.pdf](./docs/DSHP_Comprehensive_Statistical_Report.pdf)
> - **二次开发与模块修改指南（面向协作者与 Fork 开发者）**：[CONTRIBUTING.md](./CONTRIBUTING.md)

---

## 1. 核心方法亮点与关键实证结果

重构版 **DSHP 2.0** 通过将“跨中心方向谱筛选候选超集（Stage 1–2）”与“回到原始量纲验证严格系数齐性（Stage 3）”解耦，并依托 **Proposition 1（有限样本精确 FWL Schur 补恒等式）** 在服务端零重传地完成支持动态重投影、异方差/重叠供体聚类三明治协方差与同时置信带（SCB）构造，彻底克服了传统 Rank-1 SVD + Entry-gap（Old DSHP）的尺度不变非可识别缺陷：

| 核心验证维度 | 关键定量结果（均已预存原始数据于 [`results/`](./results/)） | 对应章节与图表 |
| :--- | :--- | :--- |
| **Proposition 1 精确代数恒等式** | Python（100 种子）与 R（20 种子）误差全项 $\le 2.0 \times 10^{-15}$；列主元 QR 修复秩亏投影误差 `1.016e-2 → 4.44e-16`；R/Python 跨语言最大差 `2.91e-14` | [§3.1](./docs/DSHP_Comprehensive_Statistical_Report.md#31-精确代数恒等式秩亏列主元-qr-与跨语言-pythonr-验证) · [fig5](./figures/fig5_prop1_and_r_verification.png) |
| **对抗同号异质、宽动态与空集（ST1–2B）** | ST1（`p=1000, R=500`）精确恢复 `95.6%–97.5%`、`Full_L2` 较旧源码 `alg.py` 降 `80%`、`CP ≈ 95%, SCB ≈ 95%`；ST2A/2B 均为 **`500/500`**（旧法全为 `0/500`） | [§3.2](./docs/DSHP_Comprehensive_Statistical_Report.md#32-对抗性结构压力测试stress-tests-1-2a-2b真实旧源码配对与逐阶段门控归因) · [fig1](./figures/fig1_stress_test_1.png) · [fig2](./figures/fig2_stress_test_2.png) |
| **9 方法论文基准与重尾鲁棒性（Exp S3）** | 跨异质度、高维扩展（$p \to 2000, K \to 40$，区间宽度严格按 $1/\sqrt{N}$ 收缩）及无限峰度 $t_3$ / 10% 离群污染全程紧贴 Oracle，HC1 覆盖稳守 `94.1%–95.4%` | [§3.4](./docs/DSHP_Comprehensive_Statistical_Report.md#34-超参数架构消融exp-s1与论文级-9-方法系统基准exp-s3as3c) · [fig7](./figures/fig7_exp_s3a_heterogeneity.png) · [fig8](./figures/fig8_exp_s3b_scalability.png) · [fig9](./figures/fig9_exp_s3c_noise_robustness.png) |
| **近似齐性风险-结构对偶（ST3 & Exp C5）** | 揭示 BIC 风险鼓包（`3.94×` Local），提出服务端零额外通信不等样本 **`DSHP-DL-EB-Soft`**，在全部 20 档 $\tau \in [0, 0.24]$ 上**严格一致支配 `Local_FWL`（`Peak = 0.971×`）** | [§3.3](./docs/DSHP_Comprehensive_Statistical_Report.md#33-近似齐性相变风险-结构分离与零额外通信对偶机制st3-exp-s2--exp-c5) · [fig3](./figures/fig3_stress_test_3_phase_transition.png) · [fig15](./figures/fig15_exp_c5_risk_structure_duality.png) |
| **强相关两阶段失效与缓解（Exp C4）** | 解析定位 $\sqrt{\mathrm{VIF}}$ 与交替符号抵消两阶段机理；组合 `S1_LocalP_c4 + S3b_Q0.5_r1` 将 $\rho=0.70$ 由 **`16% → 100%`**、$\rho=0.80$ 由 **`0% → 63%`**，并证伪 `ElasticNet` 替换 Stage 1 | [§3.5](./docs/DSHP_Comprehensive_Statistical_Report.md#35-高相关协变量两阶段崩溃机理sqrtmathrmvif-与符号抵消及靶向缓解exp-c4) · [fig14](./figures/fig14_exp_c4_high_corr_mitigation.png) |
| **重叠供体校准与零通信 Hotelling-$F$（Exp C3）** | 无重缩放 DGP 实证 `Indep CI/SCB` 崩至 `79.5%/70.0%` 而 **`Clustered` 稳守 `~95%`**；零额外通信 `(Q_clu, Z_clu)` 砍纯零误报 `7.7–8.8×`，在真 GTEx 上自动剔除争议基因 `TSPOAP1` 保留 `SNRPN` | [§3.6](./docs/DSHP_Comprehensive_Statistical_Report.md#36-重叠供体推断校准与零额外通信-hotelling-f-q_textclu-z_textclu-门控exp-c3--exp-s4c) · [fig13](./figures/fig13_exp_c3_donor_clustered_qclu.png) |
| **真实 GTEx 10 组织与 Nadeau–Bengio 合规（Exp S4 / C1 / C2）** | 共同原始输入尺度纠偏 `n_factors` 量纲假象；Stage 4 补集精炼在 MOFA（`ElasticNetCV = 0.3608, NB p ≤ 0.0107`）与无 MOFA `top10_f3`（`HuberCV_L2 = 0.1870, NB p = 0.0024`）均全面击败基线 | [§3.7](./docs/DSHP_Comprehensive_Statistical_Report.md#37-真实-gtex-10-组织多中心实证深度剖析exp-s4abd-exp-c1-exp-c2--nadeaubengio-合规) · [fig4](./figures/fig4_gtex_results.png) · [fig10](./figures/fig10_exp_s4_gtex_deep.png) · [fig11](./figures/fig11_exp_c1_raw_gtex_scale_tail.png) · [fig12](./figures/fig12_exp_c2_abess_paths.png) |

---

## 2. 环境安装与快速上手

### 2.1 安装依赖（支持标准可编辑安装）

```bash
# 推荐：以可编辑包安装（安装后可在任意目录直接 import dshp）
pip install -e .

# （可选）安装高速 C++ L0 拼接后端 abess；未安装时自动无缝回退至等价纯 NumPy 求解器
pip install -e ".[fast]"

# （可选）安装开发/测试依赖
pip install -e ".[dev]"
```

### 2.2 一键验证（2 秒完成全套回归测试）

```bash
python3 tests/verify_unified_core.py
```

自动运行 15 项核心单元测试、秩亏列主元 QR 精度验算、100 种子 Proposition 1 恒等式、三种 `abess_mode` 一致性核验以及可选的 R/Python 跨语言一致性测试（检测到 `Rscript` 时自动激活）。

### 2.3 最小可运行示例（Python）

```python
import numpy as np
from dshp import DSHP, verify_fwl_schur_identity

# 1) 构造多中心高维异质数据（K=10 中心, n_k=200, p=200）
#    真实共享集 S_g* = {0, 1, 2}，对抗全正异质特征 j=3（跨中心幅度 0.5 -> 2.0）
rng = np.random.default_rng(2026)
K, n_k, p = 10, 200, 200
X_list, y_list = [], []
for k in range(K):
    Xk = rng.normal(size=(n_k, p))
    beta_k = np.zeros(p)
    beta_k[:3] = [1.2, -1.0, 0.9]          # 严格共享公共效应 S_g*
    beta_k[3] = 0.5 + 1.5 * k / (K - 1)    # 全中心同号异质干扰（不可强行合并）
    beta_k[10 + k] = 1.0                   # 单中心局部特异信号
    yk = Xk @ beta_k + rng.normal(scale=np.sqrt(1.0 + 0.5 * Xk[:, 0] ** 2))
    X_list.append(Xk)
    y_list.append(yk)

# 2) 运行两轮五阶段 New DSHP（默认 BIC + HC1 + 零通信高斯乘子 SCB）
res = DSHP(
    r_max=2,           # 高维强异质/强共线可设 1
    ic_type="bic",     # 结构发现模式务必使用 "bic"，切勿切换为 "gic"
    hc_type="HC1",     # 自由度修正三明治方差（切勿退回 HC0）
    abess_mode="warm", # 可选 "cold_single" 或 "best_of_two"（超宽数据敏感性审计）
).fit(X_list, y_list)

print("Recovered common support S_g_hat:", res.S_g_hat.tolist())   # [0, 1, 2]
print("Rejected heterogeneous U_hat:    ", res.U_hat.tolist())     # 包含 3
print("Pooled beta_g_hat on S_g_hat:    ", res.beta_g_hat[res.S_g_hat].round(4))
print("95% Marginal CI:\n", res.ci_ind.round(4))
print("95% Simultaneous Confidence Band:\n", res.scb_ind.round(4))
print("Proposition 1 max error:", verify_fwl_schur_identity(seed=42))
```

若队列含跨中心重叠供体，仅需传入 `.fit(X_list, y_list, donor_ids_list=donor_ids_list)`，即在不增加通信轮次的前提下同步输出供体聚类三明治标准误 `res.se_clu`、置信区间 `res.ci_clu` 与同时置信带 `res.scb_clu`。

---

## 3. 仓库目录结构

```text
DSHP-GitHub/
├── README.md                                        # GitHub 项目主页（本文件）
├── CONTRIBUTING.md                                  # 二次开发挂钩点、数学不变量与 PR 指南
├── LICENSE                                          # MIT 许可证模板
├── pyproject.toml                                   # PEP 621 标准 Python 包配置（支持 pip install -e .）
├── requirements.txt                                 # 兼容依赖清单
├── .gitignore / .gitattributes                      # 仓库卫生配置
├── .github/workflows/ci.yml                         # GitHub Actions 自动化持续集成测试
├── dshp/                                            # ★ 核心算法库（Python + R 统一合优定稿）
│   ├── __init__.py
│   ├── dshp_core.py                                 # 两轮五阶段核心引擎
│   ├── dshp_stress_tests.py                         # Stress Tests 1–3 基准
│   ├── dshp_gtex_pipeline.py                        # GTEx 重叠供体无泄漏流水线
│   ├── dshp_core_and_experiments.R                  # 同步 R 实现（abess 0.4.8 + 纯 R 拼接）
│   └── patches/                                     # 历史演进差异补丁
├── baselines/                                       # 旧版 Old DSHP 与论文竞品基线源码（75 KB）
│   ├── Code/{alg.py, base1.py}
│   └── Simulation/linear_util.py
├── experiments/                                     # 全部 17 份 100% 路径可移植实验、绘图与 PDF 导出脚本
├── tests/                                           # 单元测试与一键综合回归验收套件
├── results/                                         # 全部 68 份实验原始逐次与汇总数据 CSV/JSON（均 < 1.8 MB）
├── figures/                                         # 全部 15 幅出版级图表（300 dpi PNG + 无损矢量 PDF）
├── docs/                                            # ★ 完整综合专论报告（MD + 34 页 PDF）及 4 份分项溯源报告
│   ├── DSHP_Comprehensive_Statistical_Report.md
│   ├── DSHP_Comprehensive_Statistical_Report.pdf
│   └── sub_reports/                                 # 分项实验报告 + 交互式判定网页 decision.html
└── external_data/
    └── README.md                                    # 可选 1.2 GB 真实 GTEx 原始数据挂载说明（DSHP_GTEX_DIR）
```

---

## 4. 综合报告逐章节完全复现索引

下表将 [`docs/DSHP_Comprehensive_Statistical_Report.md`](./docs/DSHP_Comprehensive_Statistical_Report.md) 的每一组实验、表格与插图精确映射至对应脚本与数据文件（全部合成仿真、离线统计检验、绘图与 PDF 编译脚本均 **100% 无需外部数据即可独立运行**）：

| 报告章节 | 对应表 / 图 | 复现命令 | 预存结果文件（`results/`） | 需外部 GTEx？ |
| :--- | :--- | :--- | :--- | :---: |
| **§3.1** Prop 1 & R 验证 | 表 3.1 · `fig5` | `python3 tests/verify_unified_core.py`<br>`Rscript experiments/run_r_verification.R` | `prop1_verification_100seeds.csv`<br>`r_prop1_verification_20seeds.csv`, `r_stress_test_1_*.csv` | 否 |
| **§3.2** ST1 / 2A / 2B | 表 3.2–3.4 · `fig1`, `fig2` | `python3 experiments/run_stress_and_prop1.py` | `stress_test_{1,2,2a,2b}_*.csv`<br>`codex_paired/{summary,gates_summary}.csv` | 否 |
| **§3.3** ST3 / Exp S2 / Exp C5 | 表 3.5 · `fig3`, `fig15` | `python3 experiments/run_ablation_and_phase.py`<br>`python3 experiments/run_exp_c5_risk_structure_duality.py` | `stress_test_3_*.csv`, `exp_s2_phase_bic_gic_*.csv`<br>`exp_c5_risk_structure_duality_*.csv` | 否 |
| **§3.4** Exp S1 & Exp S3A–S3C | 表 3.6–3.7 · `fig6`–`fig9` | `python3 experiments/run_ablation_and_phase.py`<br>`python3 experiments/run_paper_benchmarks.py` | `exp_s1_ablation_p1000_*.csv`<br>`exp_s3{a,b,c}_*.csv` | 否 |
| **§3.5** 高相关缓解 Exp C4 | 表 3.8 · `fig14` | `python3 experiments/run_exp_c4_high_corr_mitigation.py` | `exp_c4_high_corr_mitigation_*.csv` | 否 |
| **§3.6** 重叠供体 Exp C3 & S4C | 表 3.9 · `fig13`, `fig10` | `python3 experiments/run_exp_c3_donor_clustered_cov_qclu.py` | `exp_c3_donor_clustered_cov_and_qclu_*.csv`<br>`exp_s4c_rab3a_sweep_*.csv` | 仿真否 / 真 GTEx 可选 |
| **§3.7** GTEx & NB 合规 | 表 3.10–3.12 · `fig4`, `fig10`–`fig12` | `python3 experiments/run_offline_compliance.py`<br>`DSHP_GTEX_DIR=... python3 experiments/run_exp_c1_gtex_raw_stage4.py` | `offline_compliance_summary.csv`, `gtex_*.csv`<br>`exp_s4{a,b,d}_*.csv`, `exp_c1_*`, `exp_c2_*` | 离线否 / 重跑真 GTEx 是 |
| **一键重绘全部 15 图** | `fig1`–`fig15` | `python3 experiments/plot_results.py && python3 experiments/plot_supplementary.py && python3 experiments/plot_codex_consensus.py` | 直接读取 `results/` 输出至 `figures/` | 否 |
| **重编出版级 PDF** | `DSHP_Comprehensive_Statistical_Report.pdf` | `python3 experiments/export_report_pdf.py` | 需 TeX Live `XeLaTeX` + `Noto CJK` / `STIXTwo` | 否 |

---

## 5. 克隆与使用

```bash
git clone https://github.com/Suiwu/DSHP-Github.git
cd DSHP-Github
pip install -e .
python3 tests/verify_unified_core.py
```

---

## 6. 引用（Citation）

若本代码库或综合分析报告对你的研究或工程有所帮助，请参考如下格式引用：

```bibtex
@misc{dshp2026,
  title  = {Distributed Sparse Heterogeneity Pursuit (DSHP 2.0): Statistical Theory, Adversarial Stress Tests, and Unified Two-Round Modular Architecture},
  author = {Suiwu},
  year   = {2026},
  url    = {https://github.com/Suiwu/DSHP-Github}
}
```
