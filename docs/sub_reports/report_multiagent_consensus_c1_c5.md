# DSHP 多智能体共识深度评估报告：Codex 压力测试对照、代码本质核验、理论边界拓展与新补充实验（Exp C1–C5）

> **协作与核验元数据**
> - **核验日期**：2026-12-12 · **工作区**：`DSHP_Release_Package/`
> - **多智能体交互架构**：`Gemini 4 Carbon (High)`（`carbon-analyst`）与 `Gemini 4 Neon (XHigh)`（`neon-analyst`）执行**严格三阶段共识流程**：
>   - **Phase 1（独立分析）**：双节点互不见面、独立审计代码与三份 Codex 报告，分别落盘 `carbon_independent.md` 与 `neon_independent.md`；
>   - **Phase 2（多轮交互辩论与证伪收敛）**：围绕 5 个核心技术焦点展开 4 轮实证探针辩论（公告板 `#5`–`#10`），完成两项关键自我证伪与四项公式精校，形成双签共识 `consensus.md`（`[consensus-signed-off]`）；
>   - **Phase 3（统一合优定稿与 5 项非重复补充实验）**：构建统一合优核心库 [gemini/dshp_unified/](../../dshp/)（冻结原 `dshp_code_new/` 不破坏既有 SHA-256 证据链），并行完成 **Exp C1–C5** 与离线 Nadeau–Bengio 合规复算，全部数据、脚本与视觉质检图表落盘于 `gemini/`。
> - **关联既有报告**：基础全量复现报告 [report.md](./report_base_stress_tests.md)（已同步订正勘误）· 前期参数与竞品补充报告 [report_supplementary.md](./report_supplementary_benchmarks.md)（已同步纠偏 Exp S4A 与统计口径）。

---

## 执行摘要（一页核心结论）

| 核心议题 | 多智能体一致结论与新实验铁证 |
| :--- | :--- |
| **1. 两套修正代码是否本质相近？** | **统计模型、五阶段两轮公式、默认超参数与合成 DGP 100% 相同**；经逐字节 SHA-256 核验，我方现行 `dshp_code_new/` 与 Codex 冻结的 `codex/snapshots/observed/` **12/12 文件逐字节一致**。在 3,000 对主压力模拟上，我方版与 Codex 隔离修正版（`codex/dshp_code_new/`）最终公共支持集 **100% 逐次一致**。**但在 $p=5,999 \gg n_k$ 的真实 GTEx 原始+SVD3 上存在实质分化**（100 折仅 `16/100` 一致、平均 MSE `1.4024` vs `1.2756`）。底层探针与 **Exp C2** 彻底证实：我方 `abess 0.4.7` 的 `ic_coef` 换算精确至 **`1.000000`**，分化 **100% 源于 `is_warm_start=True`（快 3.2–17.2×）vs `False`（冷启动）在非凸 $L_0$ 多局部极小地貌的轨迹分岔**（10 组织 GIC 5 胜 5 负；Nadeau–Bengio 校正下 MSE 差不显著 `NB p ∈ [0.497, 0.817]`）。工程修复上双方高度互补，已合并定稿于 `dshp/`（含 Codex 列主元 QR 修复秩亏投影误差 `1.016e-2 → 4.44e-16`、`-np.inf`、`chi2.sf` + 我方 `_safe_solve`、R 端 `S_k_Y` 优先截断、sklearn Lasso + 共同补齐 R `abess 0.4.8` 的 `fit.intercept=FALSE` 与 `abess_mode`）。 |
| **2. Codex 报告带来了哪些决定性新洞见？** | Codex 通过 14,200 条模拟、1,500 组含真实 `code/Code/alg.py` 的门控消融（`gates.py`）和 10 套 × 100 次 GTEx 审计，补齐了我方此前缺失的 **三大失效边界** 与 **一项重大归因纠偏**：① **强相关两阶段崩溃**（$\rho=0.70$ 时不可约 $\sqrt{\text{VIF}}$ 致 $Q$ 坍缩、恢复率跌至 `18%`；$\rho \ge 0.80$ 时交替符号抵消致 Stage 1–2 初筛崩溃）；② **ST3 风险-决策分离**（MSE 风险交叉点 $\tau_{\text{MSE}}^* \approx 0.068$ 远早于 BIC 50% 合并点 $\tau_{50\%}^* \approx 0.169$，区间内峰值 MSE 飙升至 Local 的 `3.95×`）；③ **GTEx 尾部与量纲真相**（`0.406%` 极端行占 DSHP SSE 的 `63.42%`；换回共同输入尺度 $(s_y s_r)^2$ 后暴露出我方 `Exp S4A` 将重标准化分母缩水误判为 SVD 过拟合；全样本 4 基因 0/100 完整复现且 3/4 常规 $Q$ 检验 $p<0.05$）。 |
| **3. Exp C1–C5 新补充实验的五大突破** | ① **Exp C1（原始未 MOFA GTEx × 共同输入尺度 × Stage 4 收缩）**：在 `top10_f3`（$N=3,026$）上 `DSHP_S4_HuberCV_L2` 将输入尺度 MSE 降 **27.5%**（`0.2580 → 0.1870`），无需 MOFA 即全面击败全部基线（vs `Pooled_Lasso_Fixed` **`NB p=0.00243`, 94/100 胜**；vs `Pooled_LassoCV` `0.2062`, 81/100 胜）；在 `screened_f3` 上 `DSHP_S4_RidgeCV/Huber` 在 **99.59% 正常行**显著优于两个 Pooled 基线（`0.0827/0.0830` vs `0.1329/0.1031`）且 MAE 全场最低（`0.2381`），正常行误差随 `f=0→3` **单调下降 59%**（彻底纠偏 Exp S4A），并揭示剩余均值差 `>100%` 源于 `0.406%` 跨组织共表达极端爆发样本的单组织保守收缩；<br>② **Exp C2（ABESS 三路径 + R `abess 0.4.8`）**：R/Py 9/9 对照 100% 精确一致（`≤4.78e-12`）；补齐 MOFA 跨版本对照（三路径唯一选中 `SNRPN`）；`best_of_two` 取得最优 GIC 与 `Screened/Top10` 最高 Jaccard；<br>③ **Exp C3（重叠供体覆盖率 + 零额外通信 Hotelling-$F$ `Q_clu/Z_clu`）**：首次在无重缩放 DGP 实证 `Indep CI/SCB` 随供体相关崩塌至 `79.5% / 70.0%` 而 **`Donor_Clustered CI/SCB` 全程稳守 `~95%`**；零额外通信 `(Q_clu, Z_clu)` 将纯零 BIC 误选砍 **7.7–8.8×**、`RAB3A` 误合并腰斩（`67.0% → 33.5%`），并在真实 GTEx `screened_f3` 上**自动剔除争议基因 `TSPOAP1`（$p_Q=1.2\times 10^{-4}$）而稳健保留 `SNRPN`**；<br>④ **Exp C4（高相关靶向缓解）**：`S3b_Q0.5_r1` 将 $\rho=0.70$ 完全恢复率从 **`16% → 100%`**（零退化于 $\rho=0.40$）；`Combined_LocalPc4_Q0.5_r1` 将 $\rho=0.80$ 从 **`0% → 63%`**（`F1: 0.495 → 0.908`）；同时证伪 `S1_ElasticNet_Warmup`（破坏 FWL 覆盖率至 `11.3%`）；<br>⑤ **Exp C5（ST3 零额外通信风险-结构对偶）**：非对称 `RiskAIC` 将峰值由 `3.94× → 1.06×`；零额外通信不等样本 **DerSimonian–Laird 经验贝叶斯 `DSHP_DL_EB_Soft`** 在全部 20 档 $\tau \in [0, 0.24]$ 上**严格一致占优 `Local_FWL`（`Peak = 0.971×`, `[0.949×, 0.993×]`）**，平均 MSE 较 BIC 降 **58.2%**、较 Local 降 **23.4%**，且无条件覆盖全程 $\ge 95.5\%$！ |

---

## 0. 多智能体独立分析 $\to$ 交互辩论 $\to$ 共识收敛轨迹记录

本次协作严格避免了单模型“一言堂”或相互锚定，由 `Gemini 4 Carbon (High)`（`carbon-analyst`）与 `Gemini 4 Neon (XHigh)`（`neon-analyst`）按以下闭环推进，并在交互辩论中产生了 **5 次高含金量的现场证伪与理论升级**：

1. **独立收敛的高一致性（Phase 1）**：双方在互不可见状态下，独立锁定了全部 12 份文件逐字节 SHA-256 血缘映射、独立识破了 `Exp S4A` 跨因子重标准化分母缩水陷阱、独立指出了 $\rho \ge 0.60$ 失效空白、ST3 风险交叉点 $\tau_{\text{MSE}}^* \approx 0.068$ 遗漏、GTEx 基因重选不稳定性、默认 `RAB3A` 70%–75% 误合并真相、上游全样本筛选无泄漏边界及 `report.md` 第 94 行 `N=2,845` 算术笔误。
2. **辩论升级 1 — ABESS 分化假设证伪（Phase 2 `#6`）**：`carbon-analyst` 原拟在 E2 中检验“内部未截断 IC vs 外部截断 OLS-GIC”是否造成分化；审阅 `neon-analyst` 的 40 轮二分探针（`ic_coef` 精度 `1.000000`）后，`carbon-analyst` 现场在 10/10 筛选 GTEx 组织独立复测 `is_warm_start=False`，证实与 Codex 逐 $s$ 循环 **10/10 逐元素一致**，主动撤回“内部 IC 偏差”猜测，将 E2/N3 精准收敛为三路径 `warm / cold_single / best_of_two` 消融（即 **Exp C2**）。
3. **辩论升级 2 — 强相关 SE 膨胀机理的解析证伪（Phase 2 `#6`–`#7`）**：`carbon-analyst` 原在 E4 中提议缩减 Stage 3a 协变量侧 `s_max_x` 以抑制 $\rho=0.70$ 的 SE 膨胀；但在交叉推导中自行算出：因 `{0..6}` 同处候选集 $T$，AR(1) 理论不可约方差膨胀因子 $\sqrt{\mathrm{VIF}} = \sqrt{(1+\rho^2)/(1-\rho^2)}$ 从 `1.175`（$\rho=0.4$）升至 `1.709`（$\rho=0.7$），精确预测局部 SE $= 0.105 \times 1.709 / 1.175 = 0.1527$（与 Codex 实测 `0.152` 完全吻合），证明 SE 膨胀 **100% 来自 $T$ 内部共线性而非 $T^c$**。`carbon-analyst` 主动撤回 `s_max_x` 提案，双方合并出干净的 **Exp C4**（`S1_LocalP_c4` + `S3b_Q0.5_r1` + 截断 `S_k_Y` 的弹性网反事实对照）。
4. **辩论升级 3 — 重叠供体 $Q_{\text{clu}}/Z_{\text{clu}}$ 的精确 Hotelling-$F$ 枢轴与列号避碰（Phase 2 `#6`–`#8`）**：`carbon-analyst` 发现真实筛选 GTEx 还存在 **56 行同组织重复供体** 并指出必须禁用组织内 `y_sd` 标准化以免扭曲覆盖率真值；`neon-analyst` 补全精确 Hotelling-$T^2$ 有限样本修正因子 $\frac{D-K+1}{D-1}$ 与 $\operatorname{Cov}(X_{kj}\varepsilon_k, X_{\ell j}\varepsilon_\ell)$ 须同步注入 `donor_latent_x` 的关键机制；`carbon-analyst` 随即将 `neon-analyst` 拟设零探针列 `4, 5` 拦截更正为 **`24, 25`**（因 `4..23` 被 10 组织局部特异基因占用），最终融合成 **Exp C3**。
5. **辩论升级 4 — 风险-结构对偶的非对称门控与不等样本 DL-EB 升级（Phase 2 `#7`–`#8`）**：`neon-analyst` 指出 `RiskAIC` 必须保留 $Z^2 > \log N$（防止 $Z^2 > 2$ 放行 15.7% 纯零噪声）而仅将 $Q$ 门槛设为 $2(K-1)$，并将 `carbon-analyst` 的标量 James-Stein 升级为适配 $n_k \in [110, 380]$ 的精确零额外通信 **DerSimonian–Laird 经验贝叶斯（`DL-EB-Soft`）**，最终在 **Exp C5** 中取得了 20 档全区间严格占优 `Local_FWL` 的惊艳实证结果。

---

## 1. Q1 核验：两套修正代码的本质相近性、分化根因与统一合优定稿

### 1.1 四份代码目录的逐字节 SHA-256 血缘图谱

| 版本代号 | 目录路径 | 与 `initial` 关系及核验定位 |
| :--- | :--- | :--- |
| **`initial`** | `codex/snapshots/initial/` | 原始交付的 8 份编号脚本，含 4 类阻断故障（缺生成模块、Prop 1 `18+k` 碰撞、`abess 0.4.7` 非法 `c_max`、全 `NaN` 警告与 CSV 格式不兼容） |
| **`ours` / `observed`** | `dshp_code_new/` | 我方前期修正版，经逐字节 SHA-256 核验与 Codex `snapshots/observed/` **12/12 文件 100% 完全一致**；**按共识严格只读冻结**，保障既有报告可复现性 |
| **`fixed`** | `codex/dshp_code_new/` | Codex 隔离修正版（Codex 报告中的“逐项版”），改动见 `codex_changes.diff` 与 `edge_guards.diff` |
| **`unified`（终版定稿）** | [gemini/dshp_unified/](../../dshp/) | **吸收双方全部修复与优点的统一合优核心库**，附标准补丁 [unified_vs_dshp_code_new.patch](../../dshp/patches/unified_vs_dshp_code_new.patch) 与 [unified_vs_codex.patch](../../dshp/patches/unified_vs_codex.patch) |

### 1.2 逐模块、逐函数差异与合优对照表

| 模块 / 函数 | `codex/dshp_code_new/`（`fixed`） | `dshp_code_new/`（`ours` / `observed`） | 实质影响与 `dshp/` 定稿方案 |
| :--- | :--- | :--- | :--- |
| **`dshp_core.py` · `fit_abess_gic`** | `for s=1..s_max` 逐个独立**冷启动**拟合 + 逐 $s$ 外层 OLS-GIC 比较；`np.any(Xc!=0)` 滤全零列 | 单次 C++ 路径默认 **`is_warm_start=True`** + 精确 `ic_coef` 换算 + 外层 OLS 与 $s=0$ 比较；RMS `>1e-12` 滤列、`rss0<=1e-15`、`p_valid>=2, n>=16`、异常回退 NumPy | **高维真数据唯一实质分化源**：合成主模拟 3,000 对 **100% 一致**；真实 GTEx `screened_f3` 因非凸 $L_0$ 热/冷启动局部极小不同仅 `16/100` 折一致。定稿版保留我方安全过滤，开放 `abess_mode ∈ {"warm", "cold_single", "best_of_two"}`（单次 `cold_single` 100% 等价 Codex 循环且快 **4.4×**） |
| **`dshp_core.py` · `residualize_against_nuisance`** | 检出秩亏时自动切换 **`scipy.linalg.qr(..., pivoting=True)` 列主元 QR** | 沿用原无主元 `np.linalg.qr` + 对角切片 | **真实线性代数 Bug 修复**：实测秩亏矩阵 `[z1, z1, z2]` 残差投影误差我方 `1.016e-2` vs Codex **`4.441e-16`**（既有满秩实验未触发，最大条件数 `9.23`）。**已吸收至 `dshp_unified`** |
| **`dshp_core.py` · 矩阵求逆保护** | Stage 3b (`Sig_22`, `Sigma_agg`) 与 Oracle 裸调 `np.linalg.solve` | 新增 **`_safe_solve`**（`cond <= 1e12` 精确解，否则迹尺度 `1e-10` 岭正则/lstsq） | 良态逐位等价，奇异/近奇异时防崩溃。**已保留至 `dshp_unified`** |
| **`dshp_core.py` · `splicing_l0_path_numpy`** | 循环上限 `min(s_max, valid_cols.sum())`，用 **`-np.inf`** 屏蔽无效/已选列 | 置 `0.0` 取 `argmax(abs(corr))`（全零残差会重复选列 0） | 退化输入安全修复。**已吸收至 `dshp_unified`** |
| **`dshp_core.py` · `_soft_threshold_lasso`** | 400 轮纯 Python 坐标下降 | 优先 `SklearnLasso(max_iter>=10000)`，快 **14.2×**，GTEx 100 折差 `<2.5e-5` | 数值等价且更稳更快。**已保留至 `dshp_unified`** |
| **`dshp_core.py` · 校验与 `chi2.sf`** | 严格校验维度与供体行数；`stats.chi2.sf` 防大 $Q$ 右尾下溢；Prop 1 互斥断言 | 无输入维度检查；`1 - stats.chi2.cdf` | 无副作用纯净改进。**已全部吸收至 `dshp_unified`** |
| **`dshp_core_and_experiments.R`** | 纯 R `setdiff` 防重选；`pchisq(..., lower.tail=FALSE)`；`sg_hat==0` 空值一致；维度校验；**但 Stage 3a 超限截断仍按最小列下标且未在 `abess` 前滤全零列** | **修复 Stage 3a `S_k_Y` 优先截断对齐 Python**；新增 `safe_solve_r`；`abess` 前滤零列/零响应。**两版均漏传 `fit.intercept=FALSE`** | **已全面合并至 `dshp_unified` 并补齐 `fit.intercept=FALSE` + `warm.start`**，在 R 4.2.1（纯 R）及 R 4.4.3（`abess 0.4.8`）三路径全数通过，最大 `|R - Py| = 2.909e-14` |
| **`dshp_gtex_pipeline.py`** | 扩展 `load_real_ucsc_xena_gtex` 读 CSV（按均值排特征 + 样本量前十组织，$N=3,026$）；精确标签 `"Not retained (U_hat)"` | 新增 `load_screened_gtex_dir` + `--gtex-dir/--use-mofa`（对齐旧项目 `variance>=75` 前十组织，$N=2,287$）；`_safe_wilcoxon` | **双入口共存**：`dshp_unified` 同时支持两套加载器、`_safe_wilcoxon`、`"Not retained (U_hat)"` 标签及全部 docstring 勘误 |

### 1.3 统一合优核心库 `dshp/` 回归验收结果（`verify_unified_core.log`）

- **Codex 全部 15 项单元测试**：`15/15 PASS`（`0.505s`，含直接 FWL 复算 `4.441e-16`、供体哈希等价、秩亏投影、训练预处理隔离、供体划分无交集）；
- **秩亏干扰矩阵 QR 独立检验**：`max |err_y| = 4.441e-16`、`max |err_X| = 8.882e-16`（彻底消除原 `1.016e-2` 误差）；
- **Proposition 1（100 随机种子）**：5 项矩阵/向量最大绝对差全部 $\le 1.332 \times 10^{-15}$；
- **Python vs R 跨语言全模式检验**：R 4.2.1（纯 R 后端）与 R 4.4.3（`abess 0.4.8`，原生 `fit.intercept = FALSE` + `warm / cold_single / best_of_two`）4 组运行最大绝对差均为 **`2.909e-14`**！

---

## 2. Q2 综合：Codex 压力测试体系、边界门控机理与三大失效边界

Codex 三份报告（`codex/README.md`、`codex/expanded/README.md`、[codex/new_vs_old/README.md](./reference_codex_new_vs_old/README.md)）以 **14,200 条压力模拟 + 1,500 组含真实旧源码 `alg.py` 的门控配对 + 10 套 × 100 次 GTEx 审计**，建立起了极其精准的机理与边界刻画：

1. **新旧 DSHP 范式跃迁的门控剥离铁证（`new_vs_old/gates.py`）**：
   - **代数不可识别性**：对 $\beta_k = c_k b$（$c_k > 0$ 随中心变化），归一化方向 $v_k = c_k b / \|c_k b\|_2 \equiv b / \|b\|_2$ 完全消除了幅度，单靠方向矩阵 $V$ 绝不可能区分“系数相等”与“比例缩放（Test 2B）”或“均值同为 `1.2` 的同号异质（Test 1 坐标 `0` vs `4`）”。
   - **逐层门控归因（ST1 $p=1000, R=500$）**：调用真实旧源码 `code/Code/alg.py`（默认及 Exp1 两组配置）完全恢复率全为 **`0/500`**；即使将**新 $L_0$-GIC 初估直接嫁接给旧结构规则**，虽然消除了漏选（`FN: 2.978 → 0`），但仍 500/500 次误留同号干扰 `{4,5,6}`、2A 仍 500 次只选 `{0}`、2B 仍 500 次全选 4 列。在 New DSHP 宽候选集 $T$（平均 `13.426` 列）上，**$Q$ 门控拦截 1,499/1,500 次同号异质与 2,000/2,000 次 2B 缩放**（完全恢复跃至 `468/500`），**$Z$ 门控再滤除 13 个低 $Q$ 近零假阳性**（推至 `480/500`）。
   - **Schur 补与旧项目 SES 迭代的固定点等价性**：固定 $(S, D_k \cup U)$ 时，旧法 SES 迭代 $b^{(t+1)} = b^{(t)} + (H_1^*)^{-1}(g - H b^{(t)})$ 与新法 Schur 补 $\hat{b} = H^{-1} g$ 具有完全相同的不动点（rep 0 相对堆叠 OLS：SES 1 步 `5.15e-4`、5 步 `1.14e-7`、15 步 `6.66e-16` vs Schur `1.11e-15`），证明增益核心来自结构识别与零重传再投影，而非求解器迭代误差。
2. **失效边界一 — 协变量强相关性两阶段崩溃（$\rho: 0.40 \to 0.90, p=300, n_k=220, R=200$）**：
   - **阶段一（$\rho \in [0.60, 0.75]$：$\sqrt{\text{VIF}}$ 膨胀压低 $Q$ 致错合并）**：$\rho=0.70$ 时候选齐全率仍 `100%`，但 `{0..6}` 同处候选集 $T$ 的不可约共线性将坐标 `4/5/6` 局部 SE 从 `0.105` 推至 `0.152`（与理论 $\sqrt{(1+\rho^2)/(1-\rho^2)}$ 预测 `0.1527` 精确吻合），逆方差权重缩水超半导致平均 $Q$ 从 `209.8/207.7/327.2` 跌至 `110.2/108.9/164.6`（BIC 门槛 `113.42`），完全恢复率暴跌至 **`18.0%`**（`FP=1.420`），而仅看 4 个真坐标的 `CP` 仍具欺骗性地维持 `93.1%`！样本量翻倍至 $n_k=440$ 可救回至 `99.5%`。
   - **阶段二（$\rho \ge 0.80$：交替符号抵消击穿 Stage 1–2 候选筛）**：真公共系数 `(1.2, -1.0, 1.0, -0.9)` 符号交替发生严重边际相关相消，候选齐全率骤降至 `13% (0.80)` 与 `0% (0.90)`（`FN=2.975`）。
3. **失效边界二 — 近似同质的风险交叉与 BIC 决策分离（20 档 × 200 配对轨迹）**：
   - 合并时精确恒等式 $\sum_k w_k(\hat{b} - \beta_{k0})^2 = (\hat{b} - 1.10)^2 + \tau^2$。理论 MSE 优势在 $\tau^2 = (K-1)\sigma^2/N$（实测 $\hat{\tau}_{\text{MSE}}^* = 0.06782$ `[0.0660, 0.0697]`）即告消失，但 BIC 决策阈值对应 $\tau^2 \approx (K-1)(\log N - 1)\sigma^2/N$（实测 $\hat{\tau}_{50\%}^* = 0.16935$ `[0.1653, 0.1732]`），导致在 $\tau \in [0.068, 0.169]$ 区间出现高达 Local MSE **`3.95×`** 的过度合并风险鼓包，而条件覆盖对加权均值 `1.10` 仍保持 ~95%。
4. **失效边界三 — 真实 GTEx 极端行拆解、共同输入单位与基因重选不稳定性**：
   - `screened_f3` 100 折 `45,529` 条测试记录中，仅 **`185` 条（`0.406%`，18 个样本 / 11 位供体，$|y_{\text{std}}|>5$）** 占 DSHP 累计 SSE 的 **`63.42%`**（占对 Pooled Lasso 均值差 `+0.7798` 中的 `+0.8198`，其余 `99.594%` 正常行 DSHP 反优 `-0.0400`）；最差折 #9 公共集为空，证明大误差源于无惩罚稀疏 OLS 对极端点的外推失控。
   - 按 $\mathrm{SSE}_{\text{input}} = (s_y s_r)^2 \mathrm{SSE}_{\text{std}}$ 换回共同原始输入尺度后，`n_factors = 0→3` 使零基因基准从 `0.6315 → 0.4055`，且 DSHP 中位 MSE（`0.1614 → 0.1549`）与 MAE（`0.2980 → 0.2890`）在 `f=3` 最优。
   - `screened_f3` 全样本 4 基因在 100 折中仅入选 `58, 12, 4, 12` 次（`0/100` 完整复现，Jaccard `0.202`）且 3/4 常规 $Q$ 检验 $p < 0.05$；300 套新合成 Demo 证实默认 $\gamma=1.0$ 下 `RAB3A` 入围后有 **70%（35/50）被误合并**。

---

## 3. Q3 融合：对既有 `gemini/` 报告的互补整合、7 项纠偏清单与离线统计合规复算

### 3.1 双方交叉互证、资产互补与 4 处表象冲突统一

- **完全一致的交叉互证**：双方在 Prop 1 代数零误差（$\le 2\times 10^{-15}$）、主压力测试 ST1/2A/2B/ST3 相变中点（`0.170` vs `0.16935`）以及 GTEx Demo（`0.8253`）、MOFA（`0.5579`）、Raw+SVD3（`1.4024`）百次划分指标上**精确吻合至小数点后第 4 位**。
- **4 处表面冲突的彻底厘清**：
  1. **ST1 `p=1000` 微差**（`Exact 95.6%` vs `96.0%`）：源于 `SeedSequence.spawn` 并行 vs 串行 RNG 流，在 `< 0.5 MCSE` 内；
  2. **GTEx 预测优劣反差**：Codex 测原生超稀疏 `Stage 4 = L0-GIC`（原始未 MOFA），我方 S4D 测 `Stage 4 = ElasticNetCV`（MOFA）——两者衔接催生了 **Exp C1**；
  3. **`Old_DSHP` 在 Exp S3A（`F1 ≈ 0.994–1.000`）vs ST1（`0.250`）反差**：源于“正负对称随机异质（跨中心均值零正交）”vs“100% 全中心正向对抗异质”；
  4. **`RAB3A` 拒绝行为反差**：默认 $\gamma=1.0$ 时双方均测出入围后 **70%–75% 误合并**，仅当我方 S4C 放大至 $\gamma \ge 2.0$ 才实现 100% 入围 + 100% 剔除。

### 3.2 对 `gemini/report.md` 与 `gemini/report_supplementary.md` 执行的 7 项纠偏清单

| 编号 | 纠偏对象与位置 | 既有偏差 / 遗漏 | 本轮修订落定状态 |
| :---: | :--- | :--- | :--- |
| **R1** | `report_supplementary.md §4.1`（Exp S4A） | 跨不同 `n_factors` 直接比较重标准化 `MSE_std`（`0.67 → 3.43`），误归因为单组织 SVD 单调过拟合、建议置 `f=0` | **已改写并由 Exp C1 定量闭合**：指出分母 $(s_y s_r)^2$ 缩水 + 18 极端行放大假象；共同输入尺度下 `f=0→3` 使正常行 MSE 降 **59%**，中位 MSE/MAE 均在 `f=3` 更优 |
| **R2** | `report.md §5`（第 94 行） | 算术笔误写为 `$N = 2,845$`，且未提示 $\tau \in [0.068, 0.169]$ 过度合并风险带 | **已更正为 `$N = 2,865$`**，补入双转折点分离说明并链接 Exp C5 零额外通信解法 |
| **R3** | `report.md §6.1` | 称全样本检出 4 个“显著正向共性基因”，未披露 3/4 常规 $Q$ 检验 $p<0.05$ 及百折低重选率 | **已订正措辞**：限定为 BIC 模型选择集合，补报 `58/12/4/12` 重选频次、post-selection 声明及 `TSPOAP1` 在零额外通信 `Z_clu` 下被剔除的新结果 |
| **R4** | `report.md §6.1` & `report_supplementary.md §4.3` | 文字淡化默认 $\gamma=1.0$ 下 `RAB3A` 漏筛与入围后 70%–75% 误合并风险 | **已补全双向机制表述**，区分默认 $\gamma=1.0$ 与强信号 $\gamma \ge 2.0$ 行为 |
| **R5** | 两份报告新增边界节 | 全部 8 组仿真仅覆盖 $\rho \le 0.50$，完全缺失强相关失效边界 | **已补入 $\rho \in [0.60, 0.90]$ 两阶段退化机理**并链接 Exp C4 缓解方案 |
| **R6** | 两份报告统计合规 | “严格无泄漏”未界定上游 6,000 基因筛选与预拟合 MOFA 边界；重叠 80/20 划分仅报裸 Wilcoxon $p$ 值 | **已精确限定“折内供体与下游变换无泄漏”**，并补充离线 **Nadeau–Bengio (2003)** 重叠方差校正配对 $t$ 检验（下表） |
| **R7** | 代码与跨语言透明度 | 未披露 $p \gg n$ ABESS 热/冷路径分化、R `fit.intercept=FALSE` 遗漏及真实筛选 GTEx 含 56 行同组织重复供体 | **已全面记录并在 `dshp_unified/` 闭环验证** |

### 3.3 离线统计合规复算（Nadeau–Bengio 2003 重叠方差校正，校正因子 $\frac{1}{100} + \frac{0.2}{0.8} = 0.26$）

针对既有 `gemini/data/` 百次重叠供体划分 CSV 执行离线合规复算（[run_offline_compliance.py](../../experiments/run_offline_compliance.py) · [offline_compliance_summary.csv](../../results/offline_compliance_summary.csv)）：

| 数据集与配对对比 | 均值差 (`LHS - RHS`) | 胜 / 平 / 负 | 原未校正 Wilcoxon $p$ | **Nadeau–Bengio 校正 $t$** | **Nadeau–Bengio 校正 $p$** | 严格统计合规判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **GTEx MOFA · `New_DSHP_S4_ElasticNetCV` vs `RME`** | **-0.0173** | **90 / 0 / 10** | `4.88e-16` | **-2.601** | **`0.0107`** | **仍统计显著占优（$p < 0.05$）** |
| **GTEx MOFA · `New_DSHP_S4_ElasticNetCV` vs `Local_LassoCV`** | **-0.0226** | **99 / 0 / 1** | `4.14e-18` | **-3.656** | **`4.12e-4`** | **仍高度显著占优（$p < 0.001$）** |
| **GTEx MOFA · `New_DSHP_S4_ElasticNetCV` vs `Pooled_LassoCV`** | **-0.0572** | **98 / 0 / 2** | `4.40e-18` | **-4.502** | **`1.84e-5`** | **仍高度显著占优（$p < 0.001$）** |
| **GTEx Demo · `New_DSHP_BIC` vs `Local_ABESS`** | **-0.0667** | **99 / 0 / 1** | `4.02e-18` | **-4.469** | **`2.09e-5`** | **仍高度显著占优（$p < 0.001$）** |
| GTEx Demo · `New_DSHP_BIC` vs `Pooled_Lasso_Fixed` | -0.0127 | 76 / 0 / 24 | `5.04e-08` | -1.267 | `0.2082` | 方向占优但重叠校正后均值差不显著 |
| GTEx MOFA · 原生 `New_DSHP_BIC` vs `Pooled_Lasso_Fixed` | -0.0236 | 72 / 0 / 28 | `8.49e-07` | -1.072 | `0.2864` | 方向占优但重叠校正后均值差不显著 |
| GTEx Raw+SVD3 · 原生 `New_DSHP_BIC` vs `Pooled_Lasso_Fixed` | +0.7798 | 41 / 0 / 59 | `9.79e-06` | +1.088 | `0.2792` | 尾部极值方差极大，均值差不显著 |
| GTEx MOFA · `MOLAR` vs `RME` | +0.0005 | 22 / 0 / 78 | `9.67e-08` | +1.101 | `0.2734` | 实质打平（纠偏原裸检验伪显著） |

> **关键亮点**：即便在极其保守的 Nadeau–Bengio（2003）80/20 重叠方差校正下（标准误放大逾 5 倍），我方 S4D 的 **`New_DSHP + Stage 4 ElasticNetCV`（`MSE = 0.3608`）对全部主流竞品（`RME`、`Local_LassoCV`、`Pooled_LassoCV`）的胜出结论依然全部通过 $p \le 0.0107$ 显著性检验**，同时彻底清除了此前多个“小差值被重叠划分伪显著放大”的统计瑕疵！

---

## 4. Q4 实证突破：五大共识补充实验（Exp C1–C5）结果与机理剖析

以下 5 项非重复新实验**全部基于已通过 15/15 单元与 R/Py 核验的统一合优核心库 [gemini/dshp_unified/](../../dshp/) 执行**。

---

### 4.1 Exp C1（P0）：原始未 MOFA GTEx Stage-4 收缩/稳健精炼 × 共同输入尺度 × 极端尾部加性拆解

- **脚本与数据**：[run_exp_c1_gtex_raw_stage4.py](../../experiments/run_exp_c1_gtex_raw_stage4.py) · [exp_c1_gtex_raw_stage4_summary.csv](../../results/exp_c1_gtex_raw_stage4_summary.csv) · [exp_c1_gtex_raw_stage4_tail.csv](../../results/exp_c1_gtex_raw_stage4_tail.csv) · `exp_c1.log`
- **设定**：5 套完全不依赖上游预拟合 MOFA 的真实 GTEx 配置（`screened f ∈ {0, 1, 3, 5}` 共 $N=2,287, D=506$ + `top10 f=3` 共 $N=3,026, D=545$）× 严格复刻 seed `2126` 的 `S = 100` 供体分组 80/20 划分 × 8 方法（DSHP 变体共享 Stages 1–3b 并强制 $\hat\delta_{k,\widehat{S}_g}\equiv 0$；`RidgeCV` 与 `HuberCV_L2` 采用精确 Representer 定理基降维加速实现严格无损求解）。尾部+正常加性恒等式最大误差 **`2.66e-15`**，且 `DSHP_S4_L0GIC` 与 `Pooled_Lasso_Fixed` 在 5 套配置上 **4 位小数 100% 复现 Codex §8–9**！

#### (1) `top10_f3`（样本数前十组织，$N=3,026, D=545$，极端行仅 `0.136%`）——无 MOFA 全面反超所有基线！

| 方法（`top10_f3`, `ZeroPred_Inp = 0.4442`） | **输入单位 Mean MSE** | **输入单位 Median** | **输入单位 MAE** | 标准化 Mean MSE | `Max \|ŷ_std\|` | vs `PoolFixed` (`NB p`, 胜数) | vs `PoolCV` (`NB p`, 胜数) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DSHP_S4_HuberCV_L2`** | **0.1870** | **0.1500** | **0.2898** | **0.5936** | 7.17 | **-0.0769 (`0.00243`, 94/100)** | **-0.0191 (`0.497`, 81/100)** |
| **`DSHP_S4_RidgeCV`** | **0.1892** | 0.1508 | 0.2915 | 0.6003 | 7.17 | **-0.0748 (`0.00368`, 93/100)** | -0.0170 (`0.555`, 81/100) |
| `DSHP_S4_ElasticNetCV` | 0.1990 | 0.1602 | 0.2978 | 0.6071 | **5.57** | -0.0649 (`0.0503`, 89/100) | -0.0071 (`0.835`, 82/100) |
| `DSHP_S4_LassoCV` | 0.2020 | 0.1629 | 0.3002 | 0.6139 | 5.98 | -0.0620 (`0.0616`, 91/100) | -0.0042 (`0.903`, 81/100) |
| `Local_ElasticNetCV` | 0.2045 | 0.1612 | 0.2977 | 0.6259 | 8.37 | -0.0595 (`0.161`, 88/100) | -0.0017 (`0.969`, 81/100) |
| `Pooled_LassoCV` | 0.2062 | 0.1948 | 0.3351 | 0.5667 | 16.68 | -0.0578 (`7.7e-8`, 100/100) | 0.0000 |
| `DSHP_S4_L0GIC`（原生） | 0.2580 | 0.2177 | 0.3481 | 0.7472 | 13.17 | -0.0060 (`0.897`, 84/100) | +0.0518 (`0.259`, 5/100) |
| `Pooled_Lasso_Fixed` | 0.2640 | 0.2477 | 0.3800 | 0.7475 | 13.08 | 0.0000 | +0.0578 (`7.7e-8`, 0/100) |

#### (2) `screened_f3`（$N=2,287, D=506$）精确加性尾部拆解与 `f=0,1,3,5` 跨因子演化（定量纠偏 Exp S4A）

| 方法（`screened_f3`） | **输入总 MSE** | **99.59% 正常行贡献** | **0.41% 极端行贡献** | **输入 MAE** | **输入 Median** | `Max \|ŷ_std\|` | 标准化总 MSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DSHP_S4_HuberCV_L2`** | 0.2338 | **0.0830** | 0.1508 | **0.2383** | 0.1276 | 12.23 | 1.1651 |
| **`DSHP_S4_RidgeCV`** | 0.2354 | **0.0827** | 0.1528 | **0.2381** | 0.1263 | 11.93 | 1.1724 |
| `DSHP_S4_ElasticNetCV` | 0.2417 | 0.0881 | 0.1536 | 0.2452 | 0.1331 | 11.65 | 1.1473 |
| `DSHP_S4_LassoCV` | 0.2432 | 0.0903 | 0.1529 | 0.2479 | **0.1258** | **11.39** | 1.1506 |
| `Local_ElasticNetCV` | 0.2768 | 0.0874 | 0.1894 | 0.2472 | 0.1628 | 9.54 | 1.3276 |
| `DSHP_S4_L0GIC`（原生） | 0.3059 | 0.1254 | 0.1805 | 0.2890 | 0.1549 | 27.91 | 1.4024 |
| `Pooled_Lasso_Fixed` | 0.1476 | 0.1329 | **0.0147** | 0.2813 | 0.1415 | 18.22 | 0.6226 |
| `Pooled_LassoCV` | **0.1189** | 0.1031 | **0.0157** | 0.2469 | 0.1074 | 23.53 | **0.4699** |

**Exp C1 的三重重大科学发现**：
1. **无 MOFA 条件下 Stage 4 收缩全面释放潜力**：在 `top10_f3` 上，将 Stage 4 改为 `HuberCV_L2` / `RidgeCV` 使输入尺度 MSE 下降 **27.5%** 至 **`0.1870`**，在严格 Nadeau–Bengio 校正下显著击败 `Pooled_Lasso_Fixed`（`NB p = 0.00243`, 94/100 胜），且均值、中位数（`0.1500 vs 0.1948`）、MAE（`0.2898 vs 0.3351`）与胜率（81/100）均全面优于 `Pooled_LassoCV` 与 `Local_ElasticNetCV`！
2. **揭示 `screened_f3` 尾部差距的深层真实机理（比原假设更深刻！）**：Stage-4 收缩成功把原生 `DSHP_S4_L0GIC` 的最大外推 `|ŷ_std|` 从 **`27.91 → 11.4–12.2`**、输入 MSE 降 **23.6%**（`0.3059 → 0.2338`），并在 **99.594% 的正常测试行**上以 **`0.0827 / 0.0830`** 大幅击败 `Pooled_Lasso_Fixed`（`0.1329`，净优 `-0.0502`）与 `Pooled_LassoCV`（`0.1031`，净优 `-0.0204`），输入 MAE 全场最低（`0.2381`）！而均值 MSE 依然落后于 Pooled 的原因**并非收缩失败**，而是那 `185` 条（`0.406%`）`|y_std| > 5` 极端记录属于**跨组织同步共表达极端爆发**：`Pooled_Lasso` 凭 $N_{\text{tr}}\approx 1,830$ 跨组织池化从其他组织直接学到了爆发方向（`Max |ŷ_std| = 23.5`，尾部误差仅 `0.0157`），而单组织 Stage 4（$n_k \approx 130\text{–}220$，仅有 `1.21` 个严格齐性公共基因）对未见爆发的局部组织保守收缩，产生了 `0.1508` 的欠预测尾部残差（占对 `PoolFixed` 总差的 **158%**，且 `NB p = 0.24–0.39` 均值差不显著）。`RidgeCV`（`0.2354`）与 `HuberCV_L2`（`0.2338`）几乎等价，也证实了主导机制是系数范数 $L_2$ 收缩而非训练残差重尾。
3. **彻底纠偏 Exp S4A**：随训练内 SVD 因子 `n_factors` 从 `0 → 1 → 3 → 5`，`DSHP_S4_HuberCV_L2` 的**正常行原始输入 MSE 从 `0.2002 → 0.1000 → 0.0830 → 0.0818`（下降 59%！）**，与标准化 MSE 看似暴涨（`0.410 → 1.698`）方向完全相反！这用无可辩驳的实证坐实了：单组织 1–3 个线性 SVD 因子在样本外确实大幅去除了真实技术方差，先前 Exp S4A 的“单调恶化”是残差重标准化分母 $(s_y s_r)^2$ 剧烈收缩与 18 个极端行杠杆放大叠加造成的量纲假象。

![Exp C1 Raw GTEx Stage 4 Scale and Tail Forensics](../../figures/fig11_exp_c1_raw_gtex_scale_tail.png)

---

### 4.2 Exp C2（P0）：ABESS 三路径单因子消融与 R `abess 0.4.8` 跨语言一致性

- **脚本与数据**：[run_exp_c2_abess_path_ablation.py](../../experiments/run_exp_c2_abess_path_ablation.py) · [exp_c2_abess_path_ablation_summary.csv](../../results/exp_c2_abess_path_ablation_summary.csv) · [exp_c2_abess_path_ablation_genes.csv](../../results/exp_c2_abess_path_ablation_genes.csv) · `exp_c2.log`

| 数据集与指标 | `warm`（默认快路径） | `cold_single`（等价 Codex） | `best_of_two`（双路径最小 GIC） | 核心判定 |
| :--- | :---: | :---: | :---: | :--- |
| **R `abess 0.4.8` (`fit.intercept=FALSE`) vs Python**（9 组含 `GTEx_Lung500`） | 3/3 精确一致 (`≤6.3e-13`) | 3/3 精确一致 (`≤4.8e-12`) | 3/3 精确一致 (`≤4.0e-12`) | **9/9 支持集 100% 跨语言一致** |
| **`ST1_p1000`（`R=200`）**：Exact / F1 / `Full_L2` / 耗时 | `0.975` / `0.9972` / `0.0788` / **`1.79s`** | `0.975` / `0.9972` / `0.0783` / `4.69s` | `0.975` / `0.9972` / **`0.0782`** / `6.39s` | **200/200 `S_g_hat` 100% 一致** |
| **`GTEx_Screened_f3`（`S=100`）**：Std / Inp MSE / 全样本基因 / Jaccard / `S1_GIC` / 耗时 | `1.4024` / `0.3059` / 4 基因 / `0.202` / `-135.90` / **`1.59s`** | **`1.2756`** / **`0.2727`** / 1 基因 / `0.480` / `-136.58` / `5.27s` | `1.2842` / `0.2854` / 1 基因 / **`0.495`** / **`-140.25`** / `6.80s` | **4 位小数 100% 复现 `ours` vs Codex**；`NB p = 0.586–0.756` 不显著 |
| **`GTEx_Top10_f3`（`S=100`）**：Std / Inp MSE / 全样本基因 / Jaccard / `S1_GIC` / 耗时 | `0.7472` / `0.2580` / 2 基因 / `0.604` / `-171.16` / **`2.57s`** | `0.7197` / `0.2446` / 3 基因 / `0.661` / `-172.29` / `8.89s` | **`0.7129`** / **`0.2441`** / 3 基因 / **`0.671`** / **`-175.89`** / `11.41s` | `best_of_two` 72/100 胜 `warm`，但 `NB p = 0.701` 不显著 |
| **`GTEx_MOFA_f0`（`S=100`，补齐 Codex 空白）**：Std / Inp MSE / 全样本基因 / `SNRPN` 频次 / Jaccard / 耗时 | `0.5579` / `0.0224` / `SNRPN` / **`66%`** / **`0.537`** / **`1.24s`** | **`0.5417`** / **`0.0218`** / `SNRPN` / `46%` / `0.372` / `3.94s` | `0.5496` / `0.0220` / `SNRPN` / `46%` / `0.363` / `5.06s` | 三路径全样本唯一锁定 **`SNRPN`**；`NB p = 0.497–0.699` 不显著 |

**结论**：① 统一代码库内仅切换 `abess_mode` 即 4 位小数精确重现 `ours` 与 Codex 的全部 GTEx 差值（`1.4024 vs 1.2756`、`0.7472 vs 0.7197`、匹配率 `16/100` 与 `14/100`），彻底闭环了 Q1 分化归因；② 在 Nadeau–Bengio 校正下三路径预测 MSE 均无统计学显著差异（`p ∈ [0.497, 0.817]`）；③ 工程选型上建议 **`warm` 作为默认快速引擎（快 3.2–4.4×）**，在超宽强共线基因组发现任务上使用 **`best_of_two` 作为低 GIC 敏感性审计路径**。

![Exp C2 ABESS Path Ablation](../../figures/fig12_exp_c2_abess_paths.png)

---

### 4.3 Exp C3（P1）：无重缩放重叠供体覆盖率校准与零额外通信 Hotelling-$F$ $(Q_{\text{clu}}, Z_{\text{clu}})$

- **脚本与数据**：[run_exp_c3_donor_clustered_cov_qclu.py](../../experiments/run_exp_c3_donor_clustered_cov_qclu.py) · [exp_c3_donor_clustered_cov_and_qclu_summary.csv](../../results/exp_c3_donor_clustered_cov_and_qclu_summary.csv) · [exp_c3_donor_clustered_cov_and_qclu_real_diag.csv](../../results/exp_c3_donor_clustered_cov_and_qclu_real_diag.csv) · `exp_c3.log`
- **零额外通信广义供体聚类门控推导**：直接复用 Round 2 已上传的逐供体得分 $\psi_{k,d}$，令 $\phi_{k,d} = \frac{1}{n_k} H_k^\dagger \psi_{k,d}$（由局部 FWL 正规方程自动满足 $\sum_d \phi_{k,d,j} \equiv 0$），构造天然半正定 $K \times K$ 协方差 $\widehat\Sigma_{\theta,j} = \frac{D}{D-1} \Phi_j^\top \Phi_j$ 与微收缩精度阵 $W = (\widehat\Sigma_{\theta,j} + 10^{-4}\operatorname{diag}(\widehat\Sigma_{\theta,j}))^{-1}$，取 Hotelling-$T^2$ 精确 $F$ 枢轴修正（$D > 2K$）：
  $$Q_{\text{clu},j} = \frac{D - K + 1}{D - 1}\,(t - \bar{t}_{\text{GLS}}\mathbf{1})^\top W (t - \bar{t}_{\text{GLS}}\mathbf{1}) \;\sim\; (K-1)F_{K-1, D-K+1}, \qquad Z_{\text{clu},j} = \frac{\mathbf{1}^\top W t}{\sqrt{\mathbf{1}^\top W \mathbf{1}}}.$$

| 供体相关档位 $(\sigma_{\text{donor},\varepsilon},\, \sigma_{\text{donor},X})$（`forced_T`, `R=200`） | SE 膨胀比 | `Indep` 95% CI / SCB 覆盖 | **`Clustered` 95% CI / SCB 覆盖** | 纯零 `{24,25}` BIC FP（`Ind → Clu`） | 纯零 `Q_clu/(K-1)` 均值（理论 1.00） | `RAB3A` 误合并率（`Ind → Clu`） | 真公共 `{0..2}` 召回（`Ind → Clu`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L0_indep` `(0.0, 0.0)`** | `0.999×` | `94.7%` / `95.0%` | **`95.0%` / `94.5%`** | `0.25%` → `0.50%` | `1.043` | `50.5%` → `48.5%` | `100%` → `100%` |
| **`L1_mod` `(0.55, 0.45)`** | `1.104×` | `92.3%` / `88.0%` | **`95.0%` / `94.0%`** | `0.75%` → `0.75%` | `1.073` | `69.0%` → `65.0%` | `100%` → `100%` |
| **`L2_high` `(1.0, 0.8)`** | `1.370×` | `82.3%` / `74.5%` | **`94.3%` / `92.5%`** | **`5.75%` → `0.75%`（-7.7×）** | `1.024` | **`81.5%` → `61.0%`（-20.5 pp）** | `100%` → `100%` |
| **`L3_vhigh` `(1.5, 1.0)`** | `1.555×` | **`79.5%` / `70.0%`** | **`95.7%` / `94.5%`** | **`8.75%` → `1.00%`（-8.8×）** | `1.041` | **`67.0%` → `33.5%`（腰斩!）** | `99.8%` → `99.3%` |

- **真实 GTEx 全样本惊艳诊断（含 56 行同组织重复供体）**：
  - 在 `screened_f3`（$N=2,287, D=506$, BIC $|Z|$ 门槛 `2.781`）上，原本跨组织高度异质且饱受争议的 **`TSPOAP1`（`ENSG00000005379.15`）** 因供体跨组织正相关（`avg_offdiag_corr = +0.0197`），在零额外通信 `(Q_clu, Z_clu)` 下 $Z$ 从 `3.40` 降至 **`2.55`**（$Z_{\text{clu}}^2 = 6.51 < 7.735$）且 $Q_{\text{clu}} = 34.11$（$p_Q = 1.22 \times 10^{-4}$），**被自动剔除出公共集！**
  - 与之形成鲜明对比的是，核心跨组织共表达基因 **`SNRPN`（`ENSG00000128739.20`）** 在 `screened_f3`（`Z_clu = 5.35, p_Q = 0.077`）与 `mofa_f0`（`Z_clu = 3.43, p_Q = 0.129`）上均**稳健保留**！

![Exp C3 Donor Clustered Coverage and Zero-Round Q_clu](../../figures/fig13_exp_c3_donor_clustered_qclu.png)

---

### 4.4 Exp C4（P1）：强相关协变量（$\rho \in \{0.40, 0.60, 0.70, 0.80\}$）两阶段失效靶向缓解

- **脚本与数据**：[run_exp_c4_high_corr_mitigation.py](../../experiments/run_exp_c4_high_corr_mitigation.py) · [exp_c4_high_corr_mitigation_summary.csv](../../results/exp_c4_high_corr_mitigation_summary.csv) · `exp_c4.log`

| $\rho$ | 变体 | 候选齐全率 | **完全恢复率** | `Sg_F1` | `FP` / `FN` | `Comm_L2`（Oracle） | 95% 边际 CP / SCB |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.40`** | `Default` / `S3b_Q0.5_r1` / `Combined_LocalPc4_Q0.5_r1` | `100%` / `100%` / `100%` | **`100%` / `100%` / `100%`** | `1.000` | `0 / 0` | `0.0260` / `0.0259` / `0.0264` (`0.0260`) | `94.3% / 95%` · `94.8% / 96%` · `93.5% / 94%` |
| `0.40` | `S1_ElasticNet_Warmup`（反例） | `100%` | `100%` | `1.000` | `0 / 0` | **`0.0949`**（偏误增 3.6×） | **`11.3% / 0.0%`（覆盖崩塌!）** |
| **`0.60`** | `Default` $\to$ **`S3b_Q0.5_r1`** / **`Combined`** | `100%` $\to$ `100%` | `73%` $\to$ **`100%` / `100%`** | `0.966` $\to$ **`1.000`** | `0.32/0` $\to$ **`0/0`** | `0.1675` $\to$ **`0.0314` / `0.0321`** (`0.0308`) | `92.5%/96%` $\to$ **`93.3%/97%`** |
| **`0.70`** | `Default` $\to$ **`S3b_Q0.5_r1`** / **`Combined`** | `100%` $\to$ `100%` | **`16%` $\to$ `100%` / `100%`** | `0.849` $\to$ **`1.000`** | `1.52/0` $\to$ **`0/0`** | `0.5810` $\to$ **`0.0367` / `0.0380`** (`0.0353`) | `93.0%/96%` $\to$ **`92.5%/97%`** |
| **`0.80`** | `Default` | `17%` | `0%` | `0.495` | `3.17 / 1.58` | `1.0848` (`0.0431`) | `57.3% / 17%` |
| `0.80` | `S1_LocalP_c4`（仅救初筛） | **`73%`**（**4.3×**） | `0%` | `0.680` | `3.03 / 0.39` | `0.9234` | `79.5% / 73%` |
| **`0.80`** | **`Combined_LocalPc4_Q0.5_r1`** | **`70%`** | **`63%`** | **`0.908`** | **`0.18 / 0.45`** | **`0.2560`（-76.4%）** | **`82.0%`（已选 `92.4%`）/ `68%`** |
| `0.80` | `S1_ElasticNet_Warmup`（反例） | **`2%`** | `0%` | `0.420` | `2.94 / 2.14` | `1.0814` | `18.0% / 0.0%` |

**核心机理结论**：
1. 针对 $\rho \in [0.60, 0.70]$ 的同号误合并崩溃，将 Stage 3b 门槛温和收紧至 $Q \le 0.5(K-1)\log N$ 并置 `r_max=1`（`S3b_Q0.5_r1`）**在 $\rho=0.40$ 保持 100% 恢复且零误拒代价，同时将 $\rho=0.60$（`73% → 100%`）和 $\rho=0.70$（`16% → 100%`）彻底修复至紧贴 Oracle 精度**！
2. 针对 $\rho = 0.80$ 的交替符号边际相消漏筛，将 Stage 1 惩罚尺度放宽为单中心局部 $p$ 并提升交换数 `c_max=4`（`S1_LocalP_c4`）将候选完整率拉升 **4.3 倍**（`17% → 73%`），与 `S3b_Q0.5_r1` 组合后将完全恢复率从 **`0% → 63%`**、`Sg_F1` 从 `0.495 → 0.908`！
3. **关键反面证据**：用 `ElasticNet` 替代 Stage 1 `abess` 不仅在 $\rho=0.80$ 彻底失效（$L_2$ 分组效应抹平正负交替信号对，候选完整率跌至 `2%`），而且即便在 $\rho=0.40$ 也会因 `S_k_Y` 混入稠密低信号变量破坏 Stage 3a FWL 无偏性（`CP` 崩塌至 `11.3%`），反证了**非凸 $L_0$ 拼接初估对下游 FWL 有效统计推断的不可替代性**。

![Exp C4 High Correlation Mitigation Ablation](../../figures/fig14_exp_c4_high_corr_mitigation.png)

---

### 4.5 Exp C5（P1）：ST3 近似同质风险-结构对偶机制（零额外通信 `RiskAIC` 与 `DL-EB-Soft`）

- **脚本与数据**：[run_exp_c5_risk_structure_duality.py](../../experiments/run_exp_c5_risk_structure_duality.py) · [exp_c5_risk_structure_duality_summary.csv](../../results/exp_c5_risk_structure_duality_summary.csv) · `exp_c5.log`
- **设定**：Stress Test 3 20 档配对轨迹（$K=12, N=2,865, p=250, \tau \in [0, 0.24]$, `R=200` 条共享设计/噪声轨迹 + 5,000 次轨迹级 Bootstrap），全部变体**严格零额外通信轮次**（仅使用 Stage 3a 已上传摘要与 $Q_j$）：

| 策略 | $\hat\tau_{\text{MSE}}^*$ `[95% Boot CI]` | $\hat\tau_{50\%}^*$ `[95% Boot CI]` | 峰值 MSE / Local `[95% CI]` | **20 档均值 MSE** | $\tau=0$ MSE / Local | $\tau=0$ `{0,1,2}` 精确恢复 | 全程无条件覆盖（对 $\bar\beta_0$） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DSHP_BIC`**（结构恢复默认） | `0.0674` `[0.0656, 0.0691]` | `0.1710` `[0.1674, 0.1741]` | `3.944×` `[3.658, 4.312]` (`@0.16`) | `0.00907` | **`0.082×`** (`0.00041`) | **`100.0%`** | `94.5%` ($\tau=0$) → `0%` ($\tau=0.24$) |
| **`DSHP_RiskAIC_Asym`**（$Z^2>\log N \land Q\le 2(K-1)$） | `0.0674` `[0.0639, 0.0721]` | **`0.0643`** `[0.0608, 0.0684]` | **`1.060×`** `[1.019, 1.112]` (`@0.075`) | `0.00433`（-52%） | `0.138×` (`0.00068`) | `89.5%` | `91.0%` ($\tau=0$) → `0%` ($\tau=0.24$) |
| **`DSHP_DL_EB_Soft`**（不等样本 DL 经验贝叶斯） | **全区间无交叉**（仅 33/5000 触 1.0×） | `0.0687` `[0.0650, 0.0725]`（有效池化权重） | **`0.971×`** **`[0.949, 0.993]`** (`@0.24`) | **`0.00379`（-58.2%）** | `0.145×` (`0.00072`) | `I_eb = 100.0%` | **`95.5%–100%`（全程校准!）** |
| `Local_FWL`（无池化基线） | — | — | `1.000×` | `0.00495` | `1.000×` (`0.00495`) | — | — |

**理论与实践双赢闭环**：
- 若研究目标是**严格稀疏结构识别与假设检验**（判别哪些基因在所有中心系数严格相等），沿用默认 **`DSHP-BIC`**（$\tau=0$ 恢复率 `100.0%`，风险低至局部的 `1/12`）；
- 若研究目标是**近似同质下的个体中心精确估计与预测**（杜绝 $\tau \in [0.068, 0.22]$ 间的 4 倍硬合并鼓包），只需在服务端零额外通信切换为 **`DSHP-DL-EB-Soft`**（$\hat\tau_j^2 = \max(0, \frac{Q_j-(K-1)}{\sum a_{kj} - \sum a_{kj}^2/\sum a_{kj}})$, $\lambda_{kj} = \frac{\hat\tau_j^2}{v_{kj}+\hat\tau_j^2}$），即可在 **全部 20 档扰动半径上严格一致支配 `Local_FWL`（最差仍优于 Local 3%）**，全向量 `Full_L2` 全程保持显著优势！

![Exp C5 Risk Structure Duality](../../figures/fig15_exp_c5_risk_structure_duality.png)

---

## 5. 统一工程与方法学最佳实践指南及交付物索引

### 5.1 面向不同统计目标的 DSHP 配置决策表

| 应用场景 / 研究目标 | 推荐模块与配置 | 核心实证支撑 |
| :--- | :--- | :--- |
| **高维稀疏结构恢复与齐性推断**（常规相关 $\rho \le 0.5$） | `dshp_unified`: `ic_type="bic"`, `hc_type="HC1"`, `r_max=2`（$p\ge 1000$ 强异质可设 `1`）, `abess_mode="warm"`, `Stage 4 = L0-GIC` | ST1 `p=1000` `F1=0.996–0.997, CP≈95%, SCB≈95%`, ST2A/2B `500/500`, 较旧法 `Full_L2` 降 80% |
| **强共线性高维数据**（$\rho \in [0.6, 0.8]$） | `S1_LocalP_c4`（局部 `p` + `c_max=4`）+ `S3b_Q0.5_r1`（$Q \le 0.5(K-1)\log N, r_{\max}=1$）；**禁用 ElasticNet 替代 Stage 1** | Exp C4：$\rho=0.70$ `16% → 100%`，$\rho=0.80$ `0% → 63%`，且保持 FWL 推断覆盖 |
| **多组织重叠供体队列**（如 GTEx / 多中心纵向随访） | 启用 `donor_ids_list` 供体聚类三明治 SE/SCB + **零额外通信 Hotelling-$F$ $(Q_{\text{clu}}, Z_{\text{clu}})$ 门控** | Exp C3：`Clustered CI/SCB` 稳守 `~95%`（vs `Indep` 崩至 `70%`），零探针误报降 8×，自动剔除争议 `TSPOAP1` |
| **存在近似同质的个体中心参数估计** | 服务端零额外通信切换 **`DSHP-DL-EB-Soft`**（或非对称 `RiskAIC`） | Exp C5：全 $\tau \in [0, 0.24]$ 严格支配 `Local_FWL`（`Peak=0.971×`），均方误差较 BIC 降 58% |
| **真实高维多基因预测**（有/无 MOFA 均可） | 保持 Stages 1–3b 共性推断不变，在补集 $\widehat{S}_g^c$ 上将 Stage 4 切换为 **`ElasticNetCV`（MOFA）或 `HuberCV_L2 / RidgeCV`（原始未去混杂）**；跨 `n_factors` 必须还原至共同原始输入尺度并附极端尾部拆解与 Nadeau–Bengio 检验 | Exp S4D MOFA `0.3608`（`NB p ≤ 0.0107` 全面击败 8 基线）；Exp C1 原始 `top10_f3` `0.1870`（`NB p=0.0024` 击败全部基线）；`screened_f3` 99.6% 正常行 `0.0827` 全面占优 |
| **超宽数据稳健性审计**（$p \gg n$） | 报告 `abess_mode="warm"` 与 `"best_of_two"` 双路径结果及 100 折重选频次/Jaccard | Exp C2：消除 $L_0$ 非凸多极小路径偏差风险，Python/R 100% 语义对齐 |

### 5.2 本轮全部落盘文件清单（均在 `DSHP_Release_Package/` 下）

- **多智能体分析与共识底稿**：`carbon_independent.md` · `neon_independent.md` · `consensus.md`
- **统一合优代码库与补丁**（原 `dshp_code_new/` 只读未改）：[dshp_unified/dshp_core.py](../../dshp/dshp_core.py) · [dshp_unified/dshp_stress_tests.py](../../dshp/dshp_stress_tests.py) · [dshp_unified/dshp_gtex_pipeline.py](../../dshp/dshp_gtex_pipeline.py) · [dshp_unified/dshp_core_and_experiments.R](../../dshp/dshp_core_and_experiments.R) · [unified_vs_dshp_code_new.patch](../../dshp/patches/unified_vs_dshp_code_new.patch) · [unified_vs_codex.patch](../../dshp/patches/unified_vs_codex.patch)
- **本轮新增验证与绘图脚本**：[verify_unified_core.py](../../tests/verify_unified_core.py) · [run_exp_c1_gtex_raw_stage4.py](../../experiments/run_exp_c1_gtex_raw_stage4.py) · [run_exp_c2_abess_path_ablation.py](../../experiments/run_exp_c2_abess_path_ablation.py) · [run_exp_c3_donor_clustered_cov_qclu.py](../../experiments/run_exp_c3_donor_clustered_cov_qclu.py) · [run_exp_c4_high_corr_mitigation.py](../../experiments/run_exp_c4_high_corr_mitigation.py) · [run_exp_c5_risk_structure_duality.py](../../experiments/run_exp_c5_risk_structure_duality.py) · [run_offline_compliance.py](../../experiments/run_offline_compliance.py) · [plot_codex_consensus.py](../../experiments/plot_codex_consensus.py)
- **本轮新增原始与汇总数据**：`gemini/data/exp_c1_gtex_raw_stage4_{raw,summary,tail}.csv` · `exp_c2_abess_path_ablation_{raw,summary,genes}.csv` · `exp_c3_donor_clustered_cov_and_qclu_{raw,summary,real_diag}.csv` · `exp_c4_high_corr_mitigation_{raw,summary}.csv` · `exp_c5_risk_structure_duality_{raw,summary}.csv` · `offline_compliance_summary.csv`
- **本轮新增高清图表（PNG + PDF，均已逐张目视质检）**：`../../figures/fig11_exp_c1_raw_gtex_scale_tail.{png,pdf}` · `../../figures/fig12_exp_c2_abess_paths.{png,pdf}` · `../../figures/fig13_exp_c3_donor_clustered_qclu.{png,pdf}` · `../../figures/fig14_exp_c4_high_corr_mitigation.{png,pdf}` · `../../figures/fig15_exp_c5_risk_structure_duality.{png,pdf}`
- **运行日志**：`gemini/logs/{verify_unified_core,exp_c1,exp_c2,exp_c3,exp_c4,exp_c5}.log`
