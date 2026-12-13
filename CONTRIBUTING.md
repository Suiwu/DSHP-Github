# Secondary Development & Contribution Guide (`CONTRIBUTING.md`)

欢迎基于本仓库（**DSHP 2.0**）开展方法学拓展、新算法变体对比或跨领域应用。本文档梳理了核心代码的可修改挂钩点、不可破坏的数学不变量以及提交修改前的标准回归测试流程。

---

## 1. 核心代码模块与二次开发挂钩点（Extension Hooks）

全部核心算法封装在 [`dshp/dshp_core.py`](./dshp/dshp_core.py)（与同步 R 实现 [`dshp/dshp_core_and_experiments.R`](./dshp/dshp_core_and_experiments.R)）的五阶段两轮架构中：

| 架构阶段 | 核心入口（`dshp/dshp_core.py`） | 典型二次开发方向 | 已有可参考实验原型 |
| :--- | :--- | :--- | :--- |
| **Stage 1（本地初估）** | `fit_abess_gic()` / `splicing_l0_path_numpy()` | 替换为自适应局部尺度 $p$、提升交换数 `c_max`、或拓展至 GLM（Logistic/Cox）局部 $L_0$ 拟合。<br>**⚠️ 警示**：切勿用稠密 `ElasticNet` 直接替代 Stage 1，否则响应侧 $S_{k,Y}$ 膨胀会摧毁下游 FWL 推断覆盖率（参见 Exp C4）。 | `experiments/run_exp_c2_abess_path_ablation.py`<br>`experiments/run_exp_c4_high_corr_mitigation.py` |
| **Stage 2（候选超集）** | `DSHP.fit()` Round 1 Broadcast 段 | 调整 `r_max`（高维强异质建议 `1`）、噪声底线 $\eta$ 或样本量加权共识分解规则。 | `experiments/run_ablation_and_phase.py` |
| **Stage 3a（FWL 与三明治）** | `residualize_against_nuisance()` 与 `DSHP.fit()` Round 2 Upload 段 | 扩展双重选择策略、替换稳健得分函数（如 Huber M-估计去偏得分）或集成安全聚合（SecAgg）。<br>**⚠️ 警示**：必须保留列主元 QR 秩亏保护与 `S_k_Y` 优先自由度截断。 | `dshp/dshp_core.py` |
| **Stage 3b（服务端零重传引擎）** | `DSHP.fit()` Round 2 Broadcast 段 | 1. 强共线温和收紧门控 $Q \le 0.5(K-1)\log N$；<br>2. 重叠供体零额外通信 Hotelling-$F$ 门控 $(Q_{\text{clu}}, Z_{\text{clu}})$；<br>3. 近似齐性不等样本 DerSimonian–Laird 经验贝叶斯软池化（`DL-EB-Soft`）或非对称 `RiskAIC`。 | `experiments/run_exp_c3_donor_clustered_cov_qclu.py`<br>`experiments/run_exp_c4_high_corr_mitigation.py`<br>`experiments/run_exp_c5_risk_structure_duality.py` |
| **Stage 4（互斥补集精炼）** | `DSHP.fit()` Local Finalization 段 | 在保持 $\widehat\delta_{k, \widehat S_g} \equiv \mathbf{0}$ 的前提下，将补集拟合器从 `L0-GIC` 切换为 `ElasticNetCV` / `HuberCV_L2` / `RidgeCV` 或跨中心层次迁移模型。 | `experiments/run_gtex_stage4_tuning.py`<br>`experiments/run_exp_c1_gtex_raw_stage4.py` |

---

## 2. 修改代码时必须坚守的 5 条数学与工程不变量

无论拓展何种新功能，以下 5 项底线不变量均受 [`tests/`](./tests/) 自动回归守卫：

1. **Proposition 1 有限样本精确 FWL Schur 补恒等式**：固定支持划分 $(S, U)$ 与满秩设计时，服务端经 $L_k$ 变换重构的 $\widehat\Sigma_{\text{agg}}, \widehat g_{\text{agg}}, \widehat\beta_g, \widehat\Omega_{\text{HC1}}, \widehat\Omega_{\text{clu}}$ 相对假设 3 轮直接重新对 $D_k \cup U$ 投影的误差必须 `< 1e-12`（实测 $\le 1.6 \times 10^{-15}$）。
2. **秩亏干扰设计的列主元 QR 安全性**：当 $X_{k, D_k}$ 含完全共线列时，`residualize_against_nuisance()` 误差必须 `< 1e-13`（严禁退回无主元裸 `np.linalg.qr`）。
3. **严格互斥分解一致性**：硬共享模式下必须逐元素满足 $\max_k \|\widehat\delta_{k, \widehat S_g}\|_\infty = 0$。
4. **退化输入健壮性**：全零列矩阵、空候选超集（$T = \varnothing$）、全拒绝空共享集（$S = \varnothing$）及供体哈希映射必须返回维度自洽的空数组且不抛出奇异矩阵异常。
5. **跨语言与无泄漏纪律**：若同步修改 R 端 [`dshp/dshp_core_and_experiments.R`](./dshp/dshp_core_and_experiments.R)，须保持 `fit.intercept = FALSE` 及与 Python 端 `< 1e-12` 对齐；真实多组织切分评估必须严格按供体 ID 分组、折内拟合预处理、还原共同输入尺度并报告 Nadeau–Bengio（2003）校正检验。

---

## 3. 推荐开发与提交流程

```bash
# 1) 安装开发模式（支持任意目录直接 import dshp）
pip install -e ".[dev]"
# （可选：如需高速 C++ abess 后端）
pip install abess==0.4.7

# 2) 修改代码后运行完整回归验收（< 2 秒）
python3 tests/verify_unified_core.py
pytest -v

# 3) 若新增实验或修改报告，重绘对应图表并检验离线合规
python3 experiments/run_offline_compliance.py
python3 experiments/plot_results.py
python3 experiments/plot_supplementary.py
python3 experiments/plot_codex_consensus.py
```

### 优先推荐的 4 个可合并 PR 方向
1. 将 `Exp C3`（`donor_gate="hotelling_f"`）、`Exp C4`（`q_scale` / `stage1_local_p`）、`Exp C5`（`pooling_mode="dl_eb_soft"`）与 `Exp C1`（`stage4_estimator`）的实验原型直接合入 `DSHP.__init__` 作为原生可选参数；
2. 扩展至广义线性模型（Logistic / Poisson / Cox 比例风险）的 2 轮去偏得分 Schur 补框架；
3. 增加基于 Data Carving 或条件选择后推断（Selective Inference）的真实数据区间校准模块；
4. 基于 gRPC / Flower 封装真实多机通信协议与 Round 2 安全聚合（SecAgg）接口。
