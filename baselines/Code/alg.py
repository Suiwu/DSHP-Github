import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LassoCV
import warnings
import pandas as pd
warnings.filterwarnings('ignore')

# 辅助函数: MCP 求解器
def mcp_derivative(beta, lambda_val, gamma=3.0):
    """计算 MCP 惩罚项的导数"""
    abs_beta = np.abs(beta)
    return np.maximum(lambda_val - abs_beta / gamma, 0.0)


def _solve_weighted_lasso_cd(
    X,
    y,
    penalty_weights,
    beta_init=None,
    max_iter=5000,
    tol=1e-7,
):
    """Solve a weighted L1 problem, including exactly unpenalized columns."""
    n, p = X.shape
    weights = np.asarray(penalty_weights, dtype=float)
    if weights.shape != (p,) or np.any(weights < 0):
        raise ValueError("penalty_weights must be a nonnegative p-vector")

    beta = (
        np.zeros(p, dtype=float)
        if beta_init is None
        else np.asarray(beta_init, dtype=float).copy()
    )
    column_scale = np.sum(np.square(X), axis=0) / n
    residual = y - X @ beta

    for _ in range(max_iter):
        max_change = 0.0
        for j in range(p):
            scale_j = column_scale[j]
            if scale_j <= 1e-14:
                if beta[j] != 0:
                    residual += X[:, j] * beta[j]
                    beta[j] = 0.0
                continue

            old_value = beta[j]
            residual += X[:, j] * old_value
            score = float(X[:, j] @ residual / n)
            magnitude = max(abs(score) - weights[j], 0.0)
            new_value = np.copysign(magnitude, score) / scale_j
            beta[j] = new_value
            residual -= X[:, j] * new_value
            max_change = max(max_change, abs(new_value - old_value))

        if max_change <= tol * max(1.0, float(np.max(np.abs(beta)))):
            break
    return beta


def _solve_weighted_lasso(
    X,
    y,
    penalty_weights,
    max_iter=10000,
    tol=1e-8,
):
    """Solve weighted L1 quickly by residualizing zero-penalty columns."""
    n, p = X.shape
    weights = np.asarray(penalty_weights, dtype=float)
    if weights.shape != (p,) or np.any(weights < 0):
        raise ValueError("penalty_weights must be a nonnegative p-vector")

    penalized = weights > 1e-12
    unpenalized = ~penalized
    beta = np.zeros(p, dtype=float)
    if not np.any(penalized):
        beta[:] = np.linalg.lstsq(X, y, rcond=None)[0]
        return beta

    X_penalized = X[:, penalized]
    y_residual = y
    if np.any(unpenalized):
        X_unpenalized = X[:, unpenalized]
        y_projection = np.linalg.lstsq(
            X_unpenalized, y, rcond=None
        )[0]
        x_projection = np.linalg.lstsq(
            X_unpenalized, X_penalized, rcond=None
        )[0]
        y_residual = y - X_unpenalized @ y_projection
        X_penalized_residual = (
            X_penalized - X_unpenalized @ x_projection
        )
    else:
        X_unpenalized = None
        X_penalized_residual = X_penalized

    reference_penalty = float(np.max(weights[penalized]))
    penalty_factors = weights[penalized] / reference_penalty
    transformed_x = X_penalized_residual / penalty_factors
    model = Lasso(
        alpha=reference_penalty,
        fit_intercept=False,
        max_iter=max_iter,
        tol=tol,
        selection="cyclic",
    )
    model.fit(transformed_x, y_residual)
    beta[penalized] = model.coef_ / penalty_factors

    if X_unpenalized is not None:
        residual = y - X_penalized @ beta[penalized]
        beta[unpenalized] = np.linalg.lstsq(
            X_unpenalized, residual, rcond=None
        )[0]
    return beta


def solve_mcp_lla(X, y, lambda_val, gamma=3.0, max_iter=20, tol=1e-4):
    """Solve MCP by local linear approximation and weighted L1 updates."""
    if lambda_val <= 0:
        raise ValueError("lambda_val must be positive")
    if gamma <= 1:
        raise ValueError("gamma must exceed 1")

    initial_model = Lasso(
        alpha=lambda_val,
        fit_intercept=False,
        max_iter=10000,
    )
    initial_model.fit(X, y)
    beta = initial_model.coef_.copy()
    
    for _ in range(max_iter):
        beta_old = beta.copy()
        penalty_weights = mcp_derivative(beta, lambda_val, gamma)
        beta = _solve_weighted_lasso(
            X,
            y,
            penalty_weights,
        )
        if np.linalg.norm(beta - beta_old) <= tol * max(
            1.0, np.linalg.norm(beta_old)
        ):
            break
    return beta

# ============================================================================
# 辅助函数: SCAD 求解器 (基于 LLA 算法)
# ============================================================================
def scad_derivative(beta, lambda_val, a=3.7):
    """计算 SCAD 惩罚项的导数 (用于构造 LLA 权重)"""
    abs_beta = np.abs(beta)
    return (lambda_val * (abs_beta <= lambda_val) + 
            np.maximum(a * lambda_val - abs_beta, 0) / (a - 1) * (abs_beta > lambda_val))

def solve_scad_lla(X, y, lambda_val, a=3.7, max_iter=20, tol=1e-4):
    """
    使用局部线性近似 (LLA) 算法求解 SCAD
    原理: 将非凸 SCAD 转化为迭代加权 Lasso
    """
    n, p = X.shape
    
    # 1. 初始化: 使用标准 Lasso 得到初值
    initial_model = Lasso(alpha=lambda_val, fit_intercept=False)
    initial_model.fit(X, y)
    beta = initial_model.coef_
    
    for t in range(max_iter):
        beta_old = beta.copy()
        
        # 2. 计算 LLA 权重: w_j = p'_lambda(|beta_j|) / lambda
        # 避免除以零，加上极小值
        w = scad_derivative(beta, lambda_val, a) / (lambda_val + 1e-10)
        
        # 3. 转化为加权 Lasso 求解
        # 变换 X_tilde = X / w, beta_tilde = beta * w
        # 实际上 sklearn Lasso 的 alpha 是常数，我们需要对每一列调整
        # 等价变换: X_new = X / w. 求解后 beta = beta_new / w
        
        weights = 1.0 / (w + 1e-10) # 倒数，用于缩放 X
        X_weighted = X / weights[np.newaxis, :]
        
        # 求解标准 Lasso (alpha 固定为 lambda_val)
        model = Lasso(alpha=lambda_val, fit_intercept=False)
        model.fit(X_weighted, y)
        
        beta = model.coef_ / weights
        
        # 4. 收敛检查
        if np.linalg.norm(beta - beta_old) < tol:
            break
            
    return beta


# ============================================================================
# 阶段 1: 本地稀疏 Warm-up
# ============================================================================

def phase1_local_warmup(Xs, ys, alpha=0.2, init='lasso', max_iter=5000, verbose=True):
    """
    阶段1：每个节点并行计算本地稀疏估计
    
    参数:
    - Xs: list of np.array, 每个节点的设计矩阵 (n_k × p)
    - ys: list of np.array, 每个节点的响应变量 (n_k,)
    - alpha: 惩罚参数（对于 abess，表示支持集大小）
    - init: 初始化方法 ('lasso', 'ols', 'adaptive_lasso', 'scad', 'mcp', 'abess')
    - max_iter: 最大迭代次数
    
    返回:
    - beta_list: list of np.array, 每个节点的估计
    """
    K = len(Xs)
    p = Xs[0].shape[1]
    beta_list = []
    
    if verbose:
        print("\n" + "="*70)
        print(f"阶段 1: 本地稀疏 Warm-up (方法: {init})")
        print("="*70)
    
    for k in range(K):
        X_k = Xs[k]
        y_k = ys[k]
        
        if init == 'lasso':
            # 标准 Lasso
            lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=max_iter)
            lasso.fit(X_k, y_k)
            beta_k = lasso.coef_
            
        elif init == 'ols':
            # 普通最小二乘 + 硬阈值
            num = 30  # 仅使用前30个变量进行OLS估计
            beta_k = np.zeros(p)
            beta_k[:num] = np.linalg.lstsq(X_k[:,:num], y_k, rcond=None)[0]
            threshold = alpha * np.sqrt(np.log(p) / len(y_k))
            beta_k[np.abs(beta_k) < threshold] = 0
            
        elif init == 'adaptive_lasso':
            # Adaptive Lasso
            ridge_init = np.linalg.lstsq(X_k, y_k, rcond=None)[0]
            gamma = 1.0
            weights = 1.0 / (np.abs(ridge_init) ** gamma + 1e-8)
            X_weighted = X_k / weights[np.newaxis, :]
            lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=max_iter)
            lasso.fit(X_weighted, y_k)
            beta_k = lasso.coef_ / weights
            
        elif init == 'scad':
            # SCAD: 使用 LLA 算法
            beta_k = solve_scad_lla(X_k, y_k, lambda_val=alpha, a=3.7, max_iter=20)
            
        elif init == 'mcp':
            # MCP: 使用 LLA 算法
            beta_k = solve_mcp_lla(X_k, y_k, lambda_val=alpha, gamma=3.0, max_iter=20)
            
        elif init == 'abess':
            # ABESS: Adaptive Best-Subset Selection
            try:
                from abess.linear import LinearRegression as ABESSLinear
                # alpha 在 abess 中表示支持集大小，自动选择
                model = ABESSLinear(support_size=None, ic_type='ebic')
                model.fit(X_k, y_k)
                beta_k = model.coef_
            except ImportError:
                if verbose:
                    print("  ⚠️  abess 包未安装，回退到 Lasso")
                lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=max_iter)
                lasso.fit(X_k, y_k)
                beta_k = lasso.coef_
            
        else:
            raise ValueError(f"Unknown init method: {init}. Choose from 'lasso', 'ols', 'adaptive_lasso', 'scad', 'mcp', 'abess'")
        
        beta_list.append(beta_k)
        
        if verbose:
            nnz = np.sum(np.abs(beta_k) > 1e-6)
            idx_nonzero = np.where(np.abs(beta_k) > 1e-6)[0]
            print(f"节点 {k+1}: 非零位置: {sorted(list(idx_nonzero.tolist()))} \n参数值: {beta_k[idx_nonzero].round(3)}")
    
    if verbose:
        print(f"\n✓ 完成本地 {init} 估计，准备发送归一化方向向量...")
    
    return beta_list


# ============================================================================
# 阶段 2: 聚合与结构识别 (APM)
# ============================================================================

def phase2_structure_identification(beta_list, method='entry_gap',
                                   m_g_max=None, global_num=None, verbose=True):
    """
    阶段2：基于 APM 的结构识别

    参数:
    - beta_list: list of np.array, 来自阶段1的本地估计
    - method: 全局支持集选择方法
      * 'entry_gap': Entry-gap 准则（默认）
      * 'kmeans': K-means 二分类
      * 'quantile': 分位数阈值
      * 'global_num': 手动指定全局变量数量（需配合 global_num 参数）
    - m_g_max: Entry-gap 方法的最大候选数量
    - global_num: 当 method='global_num' 时，指定选择 score 最大的前 global_num 个变量作为全局变量

    返回:
    - S_g_hat: set, 全局共性支持集
    - S_d_hat: set, 异质支持集并集
    - S_d_hat_list: list of set, 每个节点的异质支持集
    - r_hat: int, 检测到的全局模式数量
    - diagnostics: dict, 诊断信息
    """
    K = len(beta_list)
    p = len(beta_list[0])
    
    if verbose:
        print("\n" + "="*70)
        print("阶段 2: 聚合与结构识别 (Aggregated Projection Method)")
        print("="*70)
    
    # Step 1: 构造归一化方向矩阵 V (p × K)
    V = np.zeros((p, K))
    for k in range(K):
        beta_k = beta_list[k]
        norm_k = np.linalg.norm(beta_k)
        if norm_k > 1e-10:
            V[:, k] = beta_k / norm_k
    
    if verbose:
        print(f"\n[2.1] 构造方向矩阵 V: {V.shape}")
        print(f"      非零列数: {np.sum(np.linalg.norm(V, axis=0) > 1e-6)}")
    
    # Step 2: SVD 分解
    U, sigma, Vt = np.linalg.svd(V / np.sqrt(K), full_matrices=False)
    eigenvalues = sigma ** 2
    
    if verbose:
        print(f"\n[2.2] SVD 分解完成")
        print(f"      特征值（前8个）: {eigenvalues[:min(8, K)]}")
    
    # Step 3: 确定全局模式数量 r（Gap 准则）
    gaps = eigenvalues[:-1] - eigenvalues[1:]
    r_hat = int(np.argmax(gaps) + 1)
    
    if verbose:
        print(f"\n[2.3] 特征值间隙分析")
        print(f"      间隙值（前5个）: {gaps[:min(5, len(gaps))]}")
        print(f"      最大间隙位置: {r_hat}")
        print(f"      → 检测到的全局模式数量: r_hat = {r_hat}")
    
    # Step 4: 提取全局子空间
    U_global = U[:, :r_hat]
    global_scores = np.linalg.norm(U_global, axis=1)
    
    if verbose:
        print(f"\n[2.4] 计算全局重要性得分（行范数）")
        print(f"      得分范围: [{global_scores.min():.6f}, {global_scores.max():.6f}]")
        idx_sorted = np.argsort(global_scores)[::-1]
        print(f"      Top 10 变量及得分:")
        for i in range(min(10, p)):
            print(f"        变量 {idx_sorted[i]:4d}: {global_scores[idx_sorted[i]]:.6f}")
    
    # Step 5: 选择全局支持集
    if method == 'entry_gap':
        S_g_hat = _select_support_entry_gap(global_scores, m_g_max, verbose)
    elif method == 'kmeans':
        S_g_hat = _select_support_kmeans(global_scores, verbose)
    elif method == 'quantile':
        S_g_hat = _select_support_quantile(global_scores, tau=0.95, verbose=True)
    elif method == 'global_num':
        S_g_hat = _select_support_topk(global_scores, global_num, verbose)
    else:
        raise ValueError(f"Unknown method: {method}. Choose from 'entry_gap', 'kmeans', 'quantile', 'global_num'")
    
    if verbose:
        print(f"\n[2.5] 全局支持集识别完成")
        print(f"      方法: {method}")
        print(f"      检测到的全局变量数: |S_g| = {len(S_g_hat)}")
        print(f"      全局变量索引: {sorted(list(S_g_hat))}")
    
    # Step 6: 识别异质支持集
    V_residual = V - U_global @ (U_global.T @ V)
    hetero_scores = np.mean(np.abs(V_residual), axis=1)
    
    if verbose:
        print(f"\n[2.6] 计算异质性残差得分")
        print(f"      残差得分范围: [{hetero_scores.min():.6f}, {hetero_scores.max():.6f}]")
    
    # 使用 K-means 识别异质支持
    kmeans_d = KMeans(n_clusters=2, random_state=0, n_init=10)
    labels_d = kmeans_d.fit_predict(hetero_scores.reshape(-1, 1))
    high_cluster_d = np.argmax(kmeans_d.cluster_centers_)
    S_d_candidates = set(np.where(labels_d == high_cluster_d)[0].tolist())
    S_d_hat = S_d_candidates - S_g_hat
    S_d_k_list = []
    ## 为每个节点识别异质支持集 就是局部支持减去全局支持集
    for k in range(K):
        beta_k = beta_list[k]
        local_support = set(np.where(np.abs(beta_k) > 1e-6)[0].tolist())
        S_d_k = local_support - S_g_hat
        S_d_k_list.append(S_d_k)
    
    if verbose:
        print(f"      检测到的异质变量数: |S_d| = {len(S_d_hat)}")
        print(f"      异质变量索引: {sorted(list(S_d_hat))[:20]}")
    
    diagnostics = {
        'eigenvalues': eigenvalues,
        'gaps': gaps,
        'r_hat': r_hat,
        'global_scores': global_scores,
        'hetero_scores': hetero_scores,
        'U_global': U_global
    }
    
    return S_g_hat, S_d_hat, S_d_k_list, r_hat, diagnostics


def _select_support_entry_gap(scores, m_max=None, verbose=False):
    """Entry-gap 准则选择支持集"""
    p = len(scores)
    if m_max is None:
        m_max = min(50, p // 10)
    
    sorted_indices = np.argsort(scores)[::-1]
    sorted_scores = scores[sorted_indices]
    
    gaps = sorted_scores[:-1] - sorted_scores[1:]
    m_hat = int(np.argmax(gaps[:m_max]) + 1)
    
    S_hat = set(sorted_indices[:m_hat].tolist())
    
    if verbose:
        print(f"      Entry-gap: m_hat = {m_hat}, 最大间隙 = {gaps[m_hat-1]:.6f}")
    
    return S_hat


def _select_support_kmeans(scores, verbose=False):
    """K-means 二分类选择支持集"""
    kmeans = KMeans(n_clusters=2, random_state=0, n_init=10)
    labels = kmeans.fit_predict(scores.reshape(-1, 1))
    high_cluster = np.argmax(kmeans.cluster_centers_)
    S_hat = set(np.where(labels == high_cluster)[0].tolist())
    
    if verbose:
        centers = kmeans.cluster_centers_.flatten()
        print(f"      K-means: 高/低中心 = {centers[high_cluster]:.6f} / {centers[1-high_cluster]:.6f}")
    
    return S_hat


def _select_support_quantile(scores, tau=0.95, verbose=False):
    """分位数阈值选择支持集"""
    threshold = np.quantile(scores, tau)
    S_hat = set(np.where(scores > threshold)[0].tolist())

    if verbose:
        print(f"      分位数 {tau}: 阈值 = {threshold:.6f}")

    return S_hat


def _select_support_topk(scores, k, verbose=False):
    """手动指定选择 score 最大的前 k 个变量作为全局支持集"""
    if k is None or k <= 0:
        raise ValueError("global_num 必须是正整数")

    p = len(scores)
    k = min(k, p)  # 确保 k 不超过总变量数

    sorted_indices = np.argsort(scores)[::-1]  # 降序排列
    S_hat = set(sorted_indices[:k].tolist())

    if verbose:
        threshold = scores[sorted_indices[k-1]] if k > 0 else 0
        print(f"      Top-K: 选择前 {k} 个变量, 最小得分阈值 = {threshold:.6f}")

    return S_hat

# ============================================================================
# 阶段 3: 共性参数全局拟合 (SES)
# ============================================================================

# def phase3_global_parameter_estimation(Xs, ys, S_g_hat, S_d_hat, 
#                                       beta_list, S_d_k_list=None, 
#                                       proj='local', num_steps=2, verbose=True):
#     """
#     阶段3：基于 Surrogate Efficient Score 的共性参数估计
    
#     参数:
#     - Xs, ys: 各节点数据
#     - S_g_hat, S_d_hat: 识别的支持集
#     - beta_list: 本地 Lasso 估计（用于初始化）
#     - S_d_k_list: 各节点的局部异质性集合列表 (仅在 proj='local' 时需要)
#     - proj: 投影方式，'global' 或 'local'
#            - 'global': 对全局异质性集合 S_d_hat 投影 (默认)
#            - 'local': 对各节点局部异质性集合 S_d_k 投影
#     - num_steps: 迭代更新步数，默认为2（2步更新）
#     - verbose: 是否打印详细信息
    
#     返回:
#     - beta_g_hat: 全局共性参数估计（仅在 S_g_hat 上非零）
#     """
#     K = len(Xs)
#     p = Xs[0].shape[1]
#     n_k_list = [X.shape[0] for X in Xs]
#     n_total = sum(n_k_list)
    
#     S_g_list = sorted(list(S_g_hat))
#     S_d_list = sorted(list(S_d_hat))
    
#     # 参数验证
#     if proj not in ['global', 'local']:
#         raise ValueError("proj 参数必须是 'global' 或 'local'")
    
#     if proj == 'local' and S_d_k_list is None:
#         raise ValueError("当 proj='local' 时，必须提供 S_d_k_list 参数")
    
#     if verbose:
#         print("\n" + "="*70)
#         print("阶段 3: 共性参数全局拟合 (Surrogate Efficient Score)")
#         print("="*70)
#         print(f"\n目标参数维度: |S_g| = {len(S_g_list)}")
#         print(f"干扰参数维度: |S_d| = {len(S_d_list)}")
#         print(f"投影方式: {proj}")
#         print(f"迭代步数: {num_steps}")
#         if proj == 'local':
#             local_sizes = [len(S_d_k) for S_d_k in S_d_k_list]
#             print(f"各节点局部异质性维度: {local_sizes}")
    
#     # Step 1: 初始化 - 加权平均
#     if verbose:
#         print(f"\n[3.1] 初始化共性参数")
    
#     beta_g_init = np.zeros(len(S_g_list))
#     for k in range(K):
#         beta_k_Sg = beta_list[k][S_g_list]
#         beta_g_init += (n_k_list[k] / n_total) * beta_k_Sg
    
#     if verbose:
#         print(f"      初始估计范数: {np.linalg.norm(beta_g_init):.4f}")
#         print(f"      初始非零系数: {np.sum(np.abs(beta_g_init) > 1e-6)}")
    
#     # Step 2: 各节点计算正交化数据
#     if verbose:
#         print(f"\n[3.2] 各节点计算正交化数据（Partialling-out）")
    
#     # 预先计算所有节点的正交化数据（只需做一次）
#     X_g_tilde_list = []
#     y_tilde_list = []
#     Sigma_list = []
    
#     for k in range(K):
#         X_k_g = Xs[k][:, S_g_list]
#         y_k = ys[k]
        
#         # 根据投影方式选择投影集合
#         if proj == 'global':
#             # 全局投影：使用全局异质性集合 S_d_hat
#             S_proj_k = S_d_list
#         else:  # proj == 'local'
#             # 局部投影：使用节点 k 的局部异质性集合
#             S_proj_k = sorted(list(S_d_k_list[k]))
        
#         # 正交化：去除投影集合的影响
#         if len(S_proj_k) > 0:
#             X_k_d = Xs[k][:, S_proj_k]
            
#             # 计算残差（等价于投影到 X_k_d 的正交补）
#             # y_tilde = (I - P_{X_k_d}) y_k
#             # X_g_tilde = (I - P_{X_k_d}) X_k_g
            
#             # 方法：对 X_k_d 做回归取残差
#             coef_d_y = np.linalg.lstsq(X_k_d, y_k, rcond=None)[0]
#             y_tilde = y_k - X_k_d @ coef_d_y
            
#             X_g_tilde = np.zeros_like(X_k_g)
#             for j in range(X_k_g.shape[1]):
#                 coef_d_xj = np.linalg.lstsq(X_k_d, X_k_g[:, j], rcond=None)[0]
#                 X_g_tilde[:, j] = X_k_g[:, j] - X_k_d @ coef_d_xj
#         else:
#             y_tilde = y_k
#             X_g_tilde = X_k_g
        
#         X_g_tilde_list.append(X_g_tilde)
#         y_tilde_list.append(y_tilde)
        
#         # 计算本地 Hessian（用于主节点）
#         Sigma_k = (1 / n_k_list[k]) * X_g_tilde.T @ X_g_tilde
#         Sigma_list.append(Sigma_k)
        
#         if verbose and k == 0:
#             print(f"      节点 {k+1}: 投影变量数 {len(S_proj_k)}, 正交化后数据形状 {X_g_tilde.shape}")
    
#     # Step 3: 主节点聚合并更新（多步迭代）
#     if verbose:
#         if num_steps == 1:
#             print(f"\n[3.3] 主节点执行代理一步更新")
#         else:
#             print(f"\n[3.3] 主节点执行代理 {num_steps} 步迭代更新")
    
#     # 使用主节点（节点1）的 Hessian 作为代理
#     Sigma_1 = Sigma_list[0]
    
#     # 检查条件数并计算 Hessian 逆
#     try:
#         cond_num = np.linalg.cond(Sigma_1)
#         if verbose:
#             print(f"      主节点 Hessian 条件数: {cond_num:.2e}")
        
#         if cond_num > 1e10:
#             # 添加正则化
#             reg = 1e-6 * np.trace(Sigma_1) / len(S_g_list)
#             Sigma_1_reg = Sigma_1 + reg * np.eye(len(S_g_list))
#             Sigma_1_inv = np.linalg.inv(Sigma_1_reg)
#             if verbose:
#                 print(f"      ⚠️  条件数过大，添加正则化 {reg:.2e}")
#         else:
#             Sigma_1_inv = np.linalg.inv(Sigma_1)
#     except np.linalg.LinAlgError:
#         if verbose:
#             print(f"      ⚠️  Hessian 奇异，使用伪逆")
#         Sigma_1_inv = np.linalg.pinv(Sigma_1)
    
#     # 多步迭代更新
#     beta_current = beta_g_init.copy()
    
#     for t in range(num_steps):
#         # 1. 广播当前估计 beta_current（在实际分布式系统中完成）
        
#         # 2. 各节点计算有效得分（梯度）
#         U_list = []
#         for k in range(K):
#             residual = y_tilde_list[k] - X_g_tilde_list[k] @ beta_current
#             U_k = (1 / n_k_list[k]) * X_g_tilde_list[k].T @ residual
#             U_list.append(U_k)
        
#         # 3. 上传梯度到主节点（在实际分布式系统中完成）
        
#         # 4. 全局聚合与更新
#         U_avg = np.mean(U_list, axis=0)
#         beta_next = beta_current + Sigma_1_inv @ U_avg
        
#         if verbose and (num_steps <= 3 or t == 0 or t == num_steps - 1):
#             update_norm = np.linalg.norm(Sigma_1_inv @ U_avg)
#             gradient_norm = np.linalg.norm(U_avg)
#             print(f"      迭代 {t+1}/{num_steps}: 梯度范数={gradient_norm:.6f}, 更新步长={update_norm:.6f}")
        
#         beta_current = beta_next
    
#     beta_g_hat_Sg = beta_current
    
#     if verbose:
#         print(f"      最终估计范数: {np.linalg.norm(beta_g_hat_Sg):.4f}")
    
#     # 扩展到全维度
#     beta_g_hat = np.zeros(p)
#     beta_g_hat[S_g_list] = beta_g_hat_Sg
    
#     if verbose:
#         print(f"\n✓ 共性参数估计完成")
#         print(f"  非零系数数量: {np.sum(np.abs(beta_g_hat) > 1e-6)}")
    
#     return beta_g_hat

def phase3_global_parameter_estimation(Xs, ys, S_g_hat, S_d_hat, 
                                      beta_list, S_d_k_list=None, 
                                      proj='local', num_steps=5, 
                                      method='ses', verbose=True):
    """
    阶段3：共性参数估计
    
    参数:
    - Xs, ys: 各节点数据
    - S_g_hat, S_d_hat: 识别的支持集
    - beta_list: 本地 Lasso 估计（用于初始化）
    - S_d_k_list: 各节点的局部异质性集合列表 (仅在 proj='local' 时需要)
    - proj: 投影方式，'global' 或 'local'
           - 'global': 对全局异质性集合 S_d_hat 投影
           - 'local': 对各节点局部异质性集合 S_d_k 投影
    - num_steps: 迭代更新步数，默认为2（2步更新）
    - method: 估计方法，'ses' 或 'average'
             - 'ses': Surrogate Efficient Score方法（默认）
             - 'average': Oracle聚合方法（节点估计+平均）
    - verbose: 是否打印详细信息
    
    返回:
    - beta_g_hat: 全局共性参数估计（仅在 S_g_hat 上非零）
    """
    K = len(Xs)
    p = Xs[0].shape[1]
    n_k_list = [X.shape[0] for X in Xs]
    n_total = sum(n_k_list)
    
    S_g_list = sorted(list(S_g_hat))
    S_d_list = sorted(list(S_d_hat))
    
    # 参数验证
    if method not in ['ses', 'average']:
        raise ValueError("method 参数必须是 'ses' 或 'average'")
    
    if proj not in ['global', 'local']:
        raise ValueError("proj 参数必须是 'global' 或 'local'")
    
    if proj == 'local' and S_d_k_list is None:
        raise ValueError("当 proj='local' 时，必须提供 S_d_k_list 参数")
    
    if verbose:
        print("\n" + "="*70)
        if method == 'ses':
            print("阶段 3: 共性参数全局拟合 (Surrogate Efficient Score)")
        else:
            print("阶段 3: 共性参数全局拟合 (Average Method)")
        print("="*70)
        print(f"\n估计方法: {method.upper()}")
        print(f"目标参数维度: |S_g| = {len(S_g_list)}")
        print(f"干扰参数维度: |S_d| = {len(S_d_list)}")
        if method == 'ses':
            print(f"投影方式: {proj}")
            print(f"迭代步数: {num_steps}")
            if proj == 'local':
                local_sizes = [len(S_d_k) for S_d_k in S_d_k_list]
                print(f"各节点局部异质性维度: {local_sizes}")
    
    # ========== Method: Average（Oracle聚合法）==========
    if method == 'average':
        if verbose:
            print(f"\n[3.1] 使用Average方法：节点估计 + 全局平均")
        
        # Step 1: 各节点在其识别的支持集上做OLS估计
        beta_k_full_list = []
        for k in range(K):
            beta_k_full = np.zeros(p)
            
            # 节点k的支持集 = S_g_hat ∪ S_d_k
            if proj == 'local' and S_d_k_list is not None:
                S_k = sorted(list(S_g_hat | S_d_k_list[k]))
            else:
                S_k = sorted(list(S_g_hat | S_d_hat))
            
            if len(S_k) > 0:
                X_k_Sk = Xs[k][:, S_k]
                beta_k_full[S_k] = np.linalg.lstsq(X_k_Sk, ys[k], rcond=None)[0]
            
            beta_k_full_list.append(beta_k_full)
        
        if verbose:
            print(f"      各节点独立OLS估计完成")
        
        # Step 2: 在全局支持集上对各节点估计取平均
        beta_g_hat = np.zeros(p)
        if len(S_g_list) > 0:
            # 提取各节点在全局支持集上的估计
            beta_g_estimates = np.array([beta_k[S_g_list] for beta_k in beta_k_full_list])
            # 取均值作为全局参数估计（异质性被平均掉）
            beta_g_hat[S_g_list] = np.mean(beta_g_estimates, axis=0)
        
        if verbose:
            print(f"      全局参数聚合完成（均值法）")
            print(f"      最终估计范数: {np.linalg.norm(beta_g_hat):.4f}")
            print(f"\n✓ 共性参数估计完成 (Average Method)")
            print(f"  非零系数数量: {np.sum(np.abs(beta_g_hat) > 1e-6)}")
        
        return beta_g_hat
    
    # ========== Method: SES（Surrogate Efficient Score）==========
    # Step 1: 初始化 - 加权平均
    if verbose:
        print(f"\n[3.1] 初始化共性参数")
    
    beta_g_init = np.zeros(len(S_g_list))
    for k in range(K):
        beta_k_Sg = beta_list[k][S_g_list]
        beta_g_init += (n_k_list[k] / n_total) * beta_k_Sg
    
    if verbose:
        print(f"      初始估计范数: {np.linalg.norm(beta_g_init):.4f}")
        print(f"      初始非零系数: {np.sum(np.abs(beta_g_init) > 1e-6)}")
    
    # Step 2: 各节点计算正交化数据
    if verbose:
        print(f"\n[3.2] 各节点计算正交化数据（Partialling-out）")
    
    # 预先计算所有节点的正交化数据（只需做一次）
    X_g_tilde_list = []
    y_tilde_list = []
    Sigma_list = []
    
    for k in range(K):
        X_k_g = Xs[k][:, S_g_list]
        y_k = ys[k]
        
        # 根据投影方式选择投影集合
        if proj == 'global':
            # 全局投影：使用全局异质性集合 S_d_hat
            S_proj_k = S_d_list
        else:  # proj == 'local'
            # 局部投影：使用节点 k 的局部异质性集合
            S_proj_k = sorted(list(S_d_k_list[k]))
        
        # 正交化：去除投影集合的影响
        if len(S_proj_k) > 0:
            X_k_d = Xs[k][:, S_proj_k]
            
            # 计算残差（等价于投影到 X_k_d 的正交补）
            # y_tilde = (I - P_{X_k_d}) y_k
            # X_g_tilde = (I - P_{X_k_d}) X_k_g
            
            # 方法：对 X_k_d 做回归取残差
            coef_d_y = np.linalg.lstsq(X_k_d, y_k, rcond=None)[0]
            y_tilde = y_k - X_k_d @ coef_d_y
            
            X_g_tilde = np.zeros_like(X_k_g)
            for j in range(X_k_g.shape[1]):
                coef_d_xj = np.linalg.lstsq(X_k_d, X_k_g[:, j], rcond=None)[0]
                X_g_tilde[:, j] = X_k_g[:, j] - X_k_d @ coef_d_xj
        else:
            y_tilde = y_k
            X_g_tilde = X_k_g
        
        X_g_tilde_list.append(X_g_tilde)
        y_tilde_list.append(y_tilde)
        
        # 计算本地 Hessian（用于主节点）
        Sigma_k = (1 / n_k_list[k]) * X_g_tilde.T @ X_g_tilde
        Sigma_list.append(Sigma_k)
        
        if verbose and k == 0:
            print(f"      节点 {k+1}: 投影变量数 {len(S_proj_k)}, 正交化后数据形状 {X_g_tilde.shape}")
    
    # Step 3: 主节点聚合并更新（多步迭代）
    if verbose:
        if num_steps == 1:
            print(f"\n[3.3] 主节点执行代理一步更新")
        else:
            print(f"\n[3.3] 主节点执行代理 {num_steps} 步迭代更新")
    
    # 使用主节点（节点1）的 Hessian 作为代理
    Sigma_1 = Sigma_list[0]
    
    # 检查条件数并计算 Hessian 逆
    try:
        cond_num = np.linalg.cond(Sigma_1)
        if verbose:
            print(f"      主节点 Hessian 条件数: {cond_num:.2e}")
        
        if cond_num > 1e10:
            # 添加正则化
            reg = 1e-6 * np.trace(Sigma_1) / len(S_g_list)
            Sigma_1_reg = Sigma_1 + reg * np.eye(len(S_g_list))
            Sigma_1_inv = np.linalg.inv(Sigma_1_reg)
            if verbose:
                print(f"      ⚠️  条件数过大，添加正则化 {reg:.2e}")
        else:
            Sigma_1_inv = np.linalg.inv(Sigma_1)
    except np.linalg.LinAlgError:
        if verbose:
            print(f"      ⚠️  Hessian 奇异，使用伪逆")
        Sigma_1_inv = np.linalg.pinv(Sigma_1)
    
    # 多步迭代更新
    beta_current = beta_g_init.copy()
    
    for t in range(num_steps):
        # 1. 广播当前估计 beta_current（在实际分布式系统中完成）
        
        # 2. 各节点计算有效得分（梯度）
        U_list = []
        for k in range(K):
            residual = y_tilde_list[k] - X_g_tilde_list[k] @ beta_current
            U_k = (1 / n_k_list[k]) * X_g_tilde_list[k].T @ residual
            U_list.append(U_k)
        
        # 3. 上传梯度到主节点（在实际分布式系统中完成）
        
        # 4. 全局聚合与更新
        U_avg = sum(
            (n_k_list[k] / n_total) * U_list[k] for k in range(K)
        )
        beta_next = beta_current + Sigma_1_inv @ U_avg
        
        if verbose and (num_steps <= 3 or t == 0 or t == num_steps - 1):
            update_norm = np.linalg.norm(Sigma_1_inv @ U_avg)
            gradient_norm = np.linalg.norm(U_avg)
            print(f"      迭代 {t+1}/{num_steps}: 梯度范数={gradient_norm:.6f}, 更新步长={update_norm:.6f}")
        
        beta_current = beta_next
    
    beta_g_hat_Sg = beta_current
    
    if verbose:
        print(f"      最终估计范数: {np.linalg.norm(beta_g_hat_Sg):.4f}")
    
    # 扩展到全维度
    beta_g_hat = np.zeros(p)
    beta_g_hat[S_g_list] = beta_g_hat_Sg
    
    if verbose:
        print(f"\n✓ 共性参数估计完成 (SES Method)")
        print(f"  非零系数数量: {np.sum(np.abs(beta_g_hat) > 1e-6)}")
    
    return beta_g_hat
# ============================================================================
# 阶段 4: 异质偏差追踪
# ============================================================================

def phase4_heterogeneity_tracking(Xs, ys, beta_g_hat, S_g_hat, S_d_hat,
                                 beta_list_init, # 阶段1的初值，用于Adaptive Lasso权重
                                 method='lasso',
                                 scope='strict', # 'strict', 'relaxed', or 'all'
                                 alpha_d=0.1,
                                 verbose=True):
    """
    阶段4：在残差上估计各节点的异质偏差

    参数:
    - scope: 搜索范围
        * 'strict': 仅在阶段2识别的 S_d_hat 上搜索 (速度快，精度高，但可能漏变量)
        * 'relaxed': 在所有非全局变量 ({1..p} - S_g_hat) 上搜索 (查漏补缺，计算量稍大)
        * 'all': 在所有 p 个变量上搜索 (最全面，计算量最大)
    - method: 'lasso', 'adaptive_lasso', 'scad', 'mcp', 'ols', 'hybrid_adaptive_lasso'
        * 'hybrid_adaptive_lasso': 基于边际相关性和先验信息的混合自适应Lasso
    """
    K = len(Xs)
    p = Xs[0].shape[1]
    
    # 确定候选搜索集合 (Candidate Set)
    all_indices = set(range(p))
    if scope == 'strict':
        candidate_set = sorted(list(S_d_hat))
        scope_name = "异质候选集 (S_d_hat)"
    elif scope == 'relaxed':
        # 排除掉已经被判定为全局共性的变量，其他所有变量都有可能是异质的
        candidate_set = sorted(list(all_indices - S_g_hat))
        scope_name = "所有非全局变量 (Total - S_g_hat)"
    elif scope == 'all':
        # 在所有 p 个变量上搜索异质性
        candidate_set = sorted(list(all_indices))
        scope_name = "所有变量 (全部 p 个)"
    else:
        raise ValueError("scope must be 'strict', 'relaxed', or 'all'")

    if verbose:
        print("\n" + "="*70)
        print("阶段 4: 异质偏差追踪 (Local Heterogeneity Tracking)")
        print("="*70)
        print(f"搜索范围: {scope_name}, 维度 = {len(candidate_set)}")
        print(f"估计方法: {method}")
    
    delta_list = []
    beta_final_list = []
    
    for k in range(K):
        # 1. 构造全局残差: r_k = y_k - X_k_Sg * beta_g
        # 注意: beta_g_hat 是全维度的，但在非 S_g 上为0，所以直接点乘即可
        residual_k = ys[k] - Xs[k] @ beta_g_hat
        
        delta_k = np.zeros(p)
        
        if len(candidate_set) > 0:
            X_k_cand = Xs[k][:, candidate_set]
            
            # --- 方法 1: Lasso ---
            if method == 'lasso':
                model = Lasso(alpha=alpha_d, fit_intercept=False, max_iter=5000)
                model.fit(X_k_cand, residual_k)
                coef_cand = model.coef_
            
            # --- 方法 2: OLS (仅当维度很小时推荐) ---
            elif method == 'ols':
                coef_cand = np.linalg.lstsq(X_k_cand, residual_k, rcond=None)[0]
                # 简单的硬阈值截断以保持稀疏性
                coef_cand[np.abs(coef_cand) < 1e-4] = 0
            
            # --- 方法 3: Adaptive Lasso ---
            elif method == 'adaptive_lasso':
                # 获取阶段1的初值 (限制在candidate set上)
                b_init = beta_list_init[k][candidate_set]
                # 构造权重 w = 1 / |beta|^gamma
                gamma = 1.0
                weights = 1.0 / (np.abs(b_init) ** gamma + 1e-8)
                
                # 加权 Lasso 求解
                X_weighted = X_k_cand / weights[np.newaxis, :]
                model = Lasso(alpha=alpha_d, fit_intercept=False, max_iter=5000)
                model.fit(X_weighted, residual_k)
                coef_cand = model.coef_ / weights
            
            # --- 方法 4: SCAD (LLA) ---
            elif method == 'scad':
                # 使用 LLA 算法近似求解
                coef_cand = solve_scad_lla(X_k_cand, residual_k, lambda_val=alpha_d)

            # --- 方法 5: MCP (LLA) ---
            elif method == 'mcp':
                coef_cand = solve_mcp_lla(
                    X_k_cand,
                    residual_k,
                    lambda_val=alpha_d,
                    gamma=3.0,
                )
            
            # --- 方法 6: Hybrid Adaptive Lasso ---
            elif method == 'hybrid_adaptive_lasso':
                # Step 1: 计算边际回归系数 (对全变量空间)
                X_k_full = Xs[k]
                marginal_coefs = (1.0 / X_k_full.shape[0]) * (X_k_full.T @ residual_k)
                
                # Step 2: 构造混合权重
                gamma = 1.0
                
                # 先验折扣因子
                prior_discount = np.ones(p)
                for j in S_d_hat:
                    prior_discount[j] = 0.5 # S_d_hat 中的变量给予优待
                
                # 混合权重 = 1/|边际系数|^gamma * 先验折扣
                weights_full = (1.0 / (np.abs(marginal_coefs) ** gamma + 1e-8)) * prior_discount
                
                # Step 3: 提取候选集上的权重
                weights_cand = weights_full[candidate_set]
                
                # Step 4: 加权 Lasso 求解
                X_weighted = X_k_cand / weights_cand[np.newaxis, :]
                model = Lasso(alpha=alpha_d, fit_intercept=False, max_iter=5000)
                model.fit(X_weighted, residual_k)
                coef_cand = model.coef_ / weights_cand
                
            else:
                raise ValueError(f"Unknown method: {method}")
            
            # 填回全维度
            delta_k[candidate_set] = coef_cand
            
        delta_list.append(delta_k)
        beta_final_list.append(beta_g_hat + delta_k)
        
        if verbose and k < 3: # 只打印前几个节点
             nnz = np.sum(np.abs(delta_k) > 1e-6)
             print(f"节点 {k+1}: 异质偏差非零数 = {nnz}")

    return delta_list, beta_final_list


# ============================================================================
# 完整算法流程
# ============================================================================

def DSHP_algorithm(Xs, ys, alpha_local=0.2, alpha_d=0.1,
                  init='lasso',
                  structure_method='entry_gap',
                  global_num=None,  # 新增: 当 structure_method='global_num' 时指定全局变量数量
                  method='ses',
                  heterogeneity_method='adaptive_lasso', ## 'lasso', 'adaptive_lasso', 'scad', 'mcp', 'ols', 'hybrid_adaptive_lasso'
                  scope='relaxed',  # 新增: 'strict' or 'relaxed'
                  proj='local',   # 新增: 阶段3投影方式 'global' or 'local'
                  verbose=True):
    """
    完整的分布式稀疏异质参数估计算法

    参数:
    - Xs, ys: 各节点的数据
    - alpha_local: 阶段1本地 Lasso 惩罚
    - alpha_d: 阶段4异质层 Lasso 惩罚
    - init: 阶段1初始化方法 ('lasso' or 'ols'、'adaptive_lasso' or 'scad','MCP','ABESS')
    - structure_method: 阶段2结构识别方法 ('entry_gap', 'kmeans', 'quantile', 'global_num')
    - global_num: 当 structure_method='global_num' 时，指定选择 score 最大的前 global_num 个变量作为全局变量
    - heterogeneity_method: 阶段4异质估计方法
    - scope: 异质估计的搜索范围 ('strict', 'relaxed', or 'all')
    - proj: 阶段3投影方式
           * 'global': 对全局异质性集合 S_d_hat 投影（默认）
           * 'local': 对各节点局部异质性集合投影
    
    返回:
    - results: dict, 包含所有估计结果
    """
    if verbose:
        print("\n" + "="*70)
        print("分布式稀疏异质参数估计算法 (DSHP)")
        print("="*70)
        K = len(Xs)
        n_total = sum(X.shape[0] for X in Xs)
        p = Xs[0].shape[1]
        print(f"节点数: K = {K}")
        print(f"总样本量: N = {n_total}")
        print(f"特征维度: p = {p}")
    
    # 阶段1: 本地 Warm-up
    beta_list = phase1_local_warmup(Xs, ys, alpha=alpha_local, init=init, verbose=verbose)
    
    # 阶段2: 结构识别
    S_g_hat, S_d_hat, S_d_k_list, r_hat, diagnostics = phase2_structure_identification(
        beta_list, method=structure_method, global_num=global_num, verbose=verbose
    )
    
    # 阶段3: 全局参数估计
    if proj == 'local':
        # 局部投影：传入各节点的局部异质性集合（默认）
        beta_g_hat = phase3_global_parameter_estimation(
            Xs, ys, S_g_hat, S_d_hat, beta_list, method=method,
            S_d_k_list=S_d_k_list, proj='local', verbose=verbose
        )
    else:
        # 全局投影
        beta_g_hat = phase3_global_parameter_estimation(
            Xs, ys, S_g_hat, S_d_hat, beta_list, method=method,
            proj='global', verbose=verbose
        )
    
    # 阶段4: 异质偏差追踪
    delta_list, beta_final_list = phase4_heterogeneity_tracking(
        Xs, ys, beta_g_hat, S_g_hat, S_d_hat, beta_list,
        method=heterogeneity_method, scope=scope, alpha_d=alpha_d, verbose=verbose
    )
    
    results = {
        'beta_g_hat': beta_g_hat,
        'delta_list': delta_list,
        'beta_final_list': beta_final_list,
        'S_g_hat': S_g_hat,
        'S_d_hat': S_d_hat,
        'S_d_hat_list': S_d_k_list,  # 保存各节点局部异质性集合
        'r_hat': r_hat,
        'diagnostics': diagnostics
    }
    
    return results
