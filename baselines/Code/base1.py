"""
分布式高维稀疏回归 - Baseline方法对比实验
包含方法：
1. Local Lasso - 本地独立Lasso
2. Pooled Lasso - 全局聚合Lasso
3. RME - Robust Multitask Estimation (MS 2025)
4. MOLAR - Multitask Learning (JASA 2025)
5. PerFL-RSR - Personalized Federated Learning (2024)
6. Oracle - 理论最优估计（多个版本）
7. DSHP - 我们提出的方法
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, lasso_path
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. 数据生成
# ============================================================================

def generate_synthetic_data(K=8, n_k=400, p=1000, noise=1.0, seed=42):
    """
    生成合成数据
    
    参数:
        K: 节点数
        n_k: 每个节点样本量
        p: 特征维度
        noise: 噪声标准差
        seed: 随机种子
    
    返回:
        Xs, ys: 各节点的数据
        beta_ks_true: 各节点真实参数
        beta_g: 真实全局参数
        Sg_true: 真实全局支持集
        Sd_true_union: 真实异质支持集并集
    """
    rng = np.random.RandomState(seed)
    
    # 全局参数
    beta_g = np.zeros(p)
    global_idx = np.array([0, 1, 2, 3])
    beta_g[global_idx] = np.array([2.0, 2.0, -2.0, -1.5])
    
    # 异质参数池（不与全局参数重叠）
    heter_pool = np.array(list(set(range(p)) - set(global_idx)))
    
    deltas, beta_ks_true, Xs, ys = [], [], [], []
    
    for k in range(K):
        # 每个节点2个异质坐标，系数±1.5
        delta_k = np.zeros(p)
        
        if len(heter_pool) < 2:
            raise ValueError("Heterogeneity pool exhausted")
        
        idx = rng.choice(heter_pool, size=2, replace=False)
        heter_pool = np.setdiff1d(heter_pool, idx)
        
        delta_k[idx] = rng.choice([1.5, -1.5], size=2)
        deltas.append(delta_k)
        
        beta_k_true = beta_g + delta_k
        beta_ks_true.append(beta_k_true)
        
        # 生成数据
        X_k = rng.normal(size=(n_k, p))
        eps = rng.normal(scale=noise, size=n_k)
        y_k = X_k @ beta_k_true + eps
        Xs.append(X_k)
        ys.append(y_k)
    
    # 计算真实支持集
    Sg_true = set(global_idx.tolist())
    Sd_true_union = set()
    for delta_k in deltas:
        idx_k = set(np.where(np.abs(delta_k) > 1e-8)[0].tolist())
        Sd_true_union |= idx_k
    Sd_true_union -= Sg_true
    
    print(f"数据生成: K={K}, n_k={n_k}, p={p}, noise={noise}")
    print(f"真实全局支持集: {sorted(list(Sg_true))}")
    print(f"真实异质支持集并集大小: {len(Sd_true_union)}")
    
    return Xs, ys, beta_ks_true, beta_g, Sg_true, Sd_true_union


# ============================================================================
# 2. 评估指标
# ============================================================================

def metric_error(beta_hat_list, beta_true_list, beta_g_true, Sg_true, relative = True):
    """
    计算全参数误差、全局参数误差、异质参数误差的L1, L2, L∞范数
    
    返回:
        dict包含: 'full', 'global', 'heterogeneity'
        每个键对应: (l1_avg, l2_avg, linf_max, l2_list)
    """
    K = len(beta_hat_list)
    p = len(beta_hat_list[0])
    
    Sg_true_list = sorted(list(Sg_true))
    non_Sg_list = sorted(list(set(range(p)) - set(Sg_true)))
    
    l1_full, l2_full, linf_full = [], [], []
    l1_global, l2_global, linf_global = [], [], []
    l1_hetero, l2_hetero, linf_hetero = [], [], []

    for k in range(K):
        beta_k_hat = beta_hat_list[k]
        beta_k_true = beta_true_list[k]
        

        # 1. 全参数误差
        if relative:
            l1_full.append(np.linalg.norm(beta_k_hat - beta_k_true, ord=1)/np.linalg.norm(beta_k_true, ord = 1))
            l2_full.append(np.linalg.norm(beta_k_hat - beta_k_true, ord=2)/np.linalg.norm(beta_k_true, ord = 2))
            linf_full.append(np.linalg.norm(beta_k_hat - beta_k_true, ord=np.inf)/np.linalg.norm(beta_k_true, ord = np.inf))

        else:
            l1_full.append(np.linalg.norm(beta_k_hat - beta_k_true, ord=1))
            l2_full.append(np.linalg.norm(beta_k_hat - beta_k_true, ord=2))
            linf_full.append(np.linalg.norm(beta_k_hat - beta_k_true, ord=np.inf))
        
        # 2. 全局参数误差
        if len(Sg_true_list) > 0:
            if relative:
                l1_global.append(np.linalg.norm(beta_k_hat[Sg_true_list] - beta_k_true[Sg_true_list], ord=1)/np.linalg.norm(beta_k_true[Sg_true_list], ord = 1))
                l2_global.append(np.linalg.norm(beta_k_hat[Sg_true_list] - beta_k_true[Sg_true_list], ord=2)/np.linalg.norm(beta_k_true[Sg_true_list], ord = 2))
                linf_global.append(np.linalg.norm(beta_k_hat[Sg_true_list] - beta_k_true[Sg_true_list], ord=np.inf)/np.linalg.norm(beta_k_true[Sg_true_list], ord = np.inf))
            else:
                l1_global.append(np.linalg.norm(beta_k_hat[Sg_true_list] - beta_k_true[Sg_true_list], ord=1))
                l2_global.append(np.linalg.norm(beta_k_hat[Sg_true_list] - beta_k_true[Sg_true_list], ord=2))
                linf_global.append(np.linalg.norm(beta_k_hat[Sg_true_list] - beta_k_true[Sg_true_list], ord=np.inf))
        

        if len(non_Sg_list) > 0:
            
            if relative:
                if np.any(beta_k_true[non_Sg_list] != 0): 
                    l1_hetero.append(np.linalg.norm(beta_k_hat[non_Sg_list] - beta_k_true[non_Sg_list], ord=1)/np.linalg.norm(beta_k_true[non_Sg_list], ord = 1))
                    l2_hetero.append(np.linalg.norm(beta_k_hat[non_Sg_list] - beta_k_true[non_Sg_list], ord=2)/np.linalg.norm(beta_k_true[non_Sg_list], ord = 2))
                    linf_hetero.append(np.linalg.norm(beta_k_hat[non_Sg_list] - beta_k_true[non_Sg_list], ord=np.inf)/np.linalg.norm(beta_k_true[non_Sg_list], ord = np.inf))
                else:
                    l1_hetero.append(0)
                    l2_hetero.append(0)
                    linf_hetero.append(0)
            else:
                l1_hetero.append(np.linalg.norm(beta_k_hat[non_Sg_list] - beta_k_true[non_Sg_list], ord=1))
                l2_hetero.append(np.linalg.norm(beta_k_hat[non_Sg_list] - beta_k_true[non_Sg_list], ord=2))
                linf_hetero.append(np.linalg.norm(beta_k_hat[non_Sg_list] - beta_k_true[non_Sg_list], ord=np.inf))
    
    result = {
        'full': (np.mean(l1_full), np.mean(l2_full), np.max(linf_full), l2_full),
        'global': (np.mean(l1_global), np.mean(l2_global), np.max(linf_global), l2_global),
        'heterogeneity': (np.mean(l1_hetero), np.mean(l2_hetero), np.max(linf_hetero), l2_hetero)
    }
    
    return result


# ============================================================================
# 3. Baseline方法实现
# ============================================================================

def local_lasso(Xs, ys, alpha=None):
    """Local Lasso - 各节点独立Lasso"""
    beta_hats = []
    for k in range(len(Xs)):
        if alpha is None:
            model = LassoCV(fit_intercept=False, max_iter=10000, cv=10)
        else:
            model = Lasso(alpha = alpha, fit_intercept=False, max_iter=10000)
        model.fit(Xs[k], ys[k])
        beta_hats.append(model.coef_)
    return beta_hats


def pooled_lasso(Xs, ys, alphas=None):
    """Pooled Lasso - 全局聚合Lasso"""
    if alphas is None:
        alphas = np.logspace(-4, 0, 50)
    model = LassoCV(alphas=alphas, fit_intercept=False, max_iter=10000, cv=10)
    X_pooled = np.vstack(Xs)
    y_pooled = np.hstack(ys)
    model.fit(X_pooled, y_pooled)
    
    K = len(Xs)
    return [model.coef_] * K


def RME(Xs, ys, lam1=0.5, lam2 =0.5, omega=None, verbose=False):
    """
    Robust Multitask Estimation (MS 2025)
    
    使用修剪均值和LASSO去偏估计
    """
    K = len(Xs)
    p = Xs[0].shape[1]
    n_bank = np.array([X.shape[0] for X in Xs])
    
    # Step 1: 各节点Lasso初始估计
    beta_lasso_bank = []
    for k in range(K):
        alpha_k = lam1 * np.sqrt(np.log(p * n_bank[k]) / n_bank[k])
        model = Lasso(alpha=alpha_k, fit_intercept=False, max_iter=10000)
        model.fit(Xs[k], ys[k])
        beta_lasso_bank.append(model.coef_)
    beta_lasso_bank = np.array(beta_lasso_bank)
    
    # Step 2: 计算trimming比例
    if omega is None:
        omega = np.minimum(0.1 + 0.1*np.sqrt(np.log(p * np.amin(n_bank))/K), 0.45)
    
    # Step 3: 修剪均值作为全局中心估计
    from scipy import stats
    beta_center_est = stats.trim_mean(beta_lasso_bank, omega, axis=0)
    
    # Step 4: LASSO去偏估计
    beta_rme_list = []
    for k in range(K):
        residual_k = ys[k] - Xs[k] @ beta_center_est
        alpha_k = lam2 * np.sqrt(np.log(p * n_bank[k]) / n_bank[k])
        model = Lasso(alpha=alpha_k, fit_intercept=False, max_iter=10000)
        model.fit(Xs[k], residual_k)
        beta_k_rme = beta_center_est + model.coef_
        beta_rme_list.append(beta_k_rme)
    
    if verbose:
        print(f"RME: lam1={lam1:.4f}, lam2={lam2:.4f} omega={omega:.4f}")
    return beta_rme_list

def weighted_median(matrix, weights):
    """
        获取中位数
    """
    w_median = np.zeros_like(matrix[0])

    for k in range(len(w_median)):
        # Sort data and corresponding weights
        sorted_data, sorted_weights = zip(*sorted(zip(matrix[:, k], weights)))

        # Calculate cumulative weights
        cumulative_weights = np.cumsum(sorted_weights)

        # Find the position where cumulative weight is greater than half of the total weight
        median_position = np.searchsorted(cumulative_weights, 0.5 * cumulative_weights[-1], side = 'right')

        # If the total weight is even, interpolate between the two middle values
        if sorted_data[median_position - 1] == 0.5*cumulative_weights[-1]:
            low_value, low_weight = sorted_data[median_position-1], sorted_weights[median_position-1]
            high_value, high_weight = sorted_data[median_position], sorted_weights[median_position]
            w_median[k] = (low_value*low_weight+high_value*high_weight)/(low_weight+high_weight)
        else:
            w_median[k] = sorted_data[median_position]
    return w_median

def MOLAR(Xs, ys, lam_1 = 0.5, lam_2 = 0.5, weight = None, verbose = False):
    '''
        Get the multitask estimates of applying LASSO debiasing over the global median estimate.
    '''
    K = len(Xs)
    p = Xs[0].shape[1]
    n_bank = np.array([X.shape[0] for X in Xs])

    # Step 1: 各节点Lasso初始估计
    beta_lasso_bank = []
    for k in range(K):
        alpha_k = lam_1 * np.sqrt(np.log(p * n_bank[k]) / n_bank[k])
        model = Lasso(alpha=alpha_k, fit_intercept=False, max_iter=10000)
        model.fit(Xs[k], ys[k])
        beta_lasso_bank.append(model.coef_)
    beta_lasso_bank = np.array(beta_lasso_bank)


    if not weight:
        beta_center_est = np.median(beta_lasso_bank, axis = 0)
    else:
        beta_center_est = weighted_median(beta_lasso_bank, n_bank)
        

    beta_molar_list = []
    for k in range(K):
        residual_k = ys[k] - Xs[k] @ beta_center_est
        alpha_k = lam_2 * np.sqrt(np.log(p * n_bank[k]) / n_bank[k])
        model = Lasso(alpha=alpha_k, fit_intercept=False, max_iter=10000)
        model.fit(Xs[k], residual_k)
        beta_k_molar = beta_center_est + model.coef_
        beta_molar_list.append(beta_k_molar)

    if verbose:
        print(f"RME: lam1={lam_1:.4f}, lam2={lam_2:.4f}")
    return beta_molar_list


def _perfl_threshold(values, lam, rho, iota, regularizer):
    """Thresholding operators used in the authors' PerFL-RSR code."""
    abs_values = np.abs(values)
    soft = np.sign(values) * np.maximum(abs_values - lam / rho, 0.0)
    key = regularizer.lower()

    if key == "lasso":
        return soft
    if key == "mcp":
        denominator = 1.0 - 1.0 / (iota * rho)
        return np.where(abs_values <= lam * iota, soft / denominator, values)
    if key == "scad":
        result = np.empty_like(values)
        first = abs_values <= lam + lam / rho
        last = abs_values > iota * lam
        middle = ~(first | last)
        result[first] = soft[first]
        result[last] = values[last]
        scad_soft = np.sign(values[middle]) * np.maximum(
            abs_values[middle] - iota * lam / (rho * (iota - 1.0)),
            0.0,
        )
        result[middle] = scad_soft / (1.0 - 1.0 / ((iota - 1.0) * rho))
        return result
    raise ValueError("regularizer must be one of {'lasso', 'MCP', 'SCAD'}")


def _perfl_incidence_transpose(edge_values, edge_left, edge_right, K, p):
    """Apply (E.T kron I_p) without materializing the Kronecker matrix."""
    result = np.zeros((K, p), dtype=float)
    np.add.at(result, edge_left, edge_values)
    np.add.at(result, edge_right, -edge_values)
    return result


def _perfl_squared_loss_lipschitz(Xs):
    """Lipschitz constant of the paper's averaged federated l2 objective."""
    local_constants = []
    for X in Xs:
        gram = (X @ X.T) / X.shape[0]
        local_constants.append(float(np.linalg.eigvalsh(gram)[-1]))
    return max(local_constants) / len(Xs), local_constants


def _perfl_lasso_initialization(Xs, ys, path_size=20, max_iter=10000):
    """Reproduce the square-loss Unitfit2 Lasso/BIC initialization."""
    initial = []
    for X, y in zip(Xs, ys):
        n, p = X.shape
        lambda_max = np.max(np.abs(y @ X)) / n
        if not np.isfinite(lambda_max) or lambda_max == 0.0:
            initial.append(np.zeros(p, dtype=float))
            continue

        x_mean = X.mean(axis=0)
        x_centered = X - x_mean
        x_scale = np.sqrt(np.mean(np.square(x_centered), axis=0))
        active = np.isfinite(x_scale) & (x_scale > 1e-12)
        constant = np.flatnonzero(~active & (np.abs(x_mean) > 1e-12))
        intercept_index = int(constant[0]) if constant.size else None
        y_mean = float(y.mean())
        y_centered = y - y_mean
        if not np.any(active):
            beta = np.zeros(p, dtype=float)
            if intercept_index is not None:
                beta[intercept_index] = y_mean / x_mean[intercept_index]
            initial.append(np.round(beta, 2))
            continue
        alphas = lambda_max * np.exp(
            np.linspace(np.log(1e1), np.log(1e-6), path_size)
        )
        _, coefficient_path, _ = lasso_path(
            x_centered[:, active] / x_scale[active],
            y_centered,
            alphas=alphas,
            max_iter=max_iter,
            tol=1e-4,
        )
        best_bic = np.inf
        best_beta = np.zeros(p, dtype=float)
        for beta_on_path in coefficient_path.T:
            beta = np.zeros(p, dtype=float)
            beta[active] = beta_on_path / x_scale[active]
            if intercept_index is not None:
                beta[intercept_index] = (
                    y_mean - x_mean[active] @ beta[active]
                ) / x_mean[intercept_index]
            beta[np.abs(beta) < 1e-4] = 0.0
            residual = y - X @ beta
            sse = max(float(residual @ residual), np.finfo(float).tiny)
            degrees = int(np.count_nonzero(beta))
            bic = np.log(sse) + degrees * np.log(n) * np.log(max(p, 2)) / (2.0 * n)
            if bic < best_bic:
                best_bic = bic
                best_beta = beta
        initial.append(np.round(best_beta, 2))
    return np.asarray(initial)


def PERFL_RSR(
    Xs,
    ys,
    lambda1=0.1,
    lambda2=0.1,
    max_iter=200,
    tol=1e-5,
    verbose=False,
    regularizer="lasso",
    rho=2.0,
    tau=1.0,
    iota=3.0,
    r=None,
    mu=None,
    proportion=1.0,
    random_state=None,
    omega0=None,
    dual_init=1.0,
    round_decimals=2,
    return_info=False,
):
    """PerFL-RSR with the paper's linearized ADMM and square loss.

    This follows Algorithm 1 and the authors' real-data implementation.  Per
    the requested exception, the local Huber gradient is replaced by the l2
    gradient exactly as in the paper's ``PerFL-l2`` experiments. ``lambda1``
    controls pairwise fusion and ``lambda2`` controls coefficient sparsity.
    """
    if len(Xs) != len(ys) or len(Xs) == 0:
        raise ValueError("Xs and ys must be non-empty lists of equal length")
    if lambda1 < 0 or lambda2 < 0:
        raise ValueError("lambda1 and lambda2 must be non-negative")
    if rho <= 0 or tau <= 0 or iota <= 1:
        raise ValueError("rho and tau must be positive and iota must exceed one")
    if not 0 < proportion <= 1:
        raise ValueError("proportion must lie in (0, 1]")

    Xs = [np.asarray(X, dtype=float) for X in Xs]
    ys = [np.asarray(y, dtype=float).reshape(-1) for y in ys]
    K = len(Xs)
    p = Xs[0].shape[1]
    for center, (X, y) in enumerate(zip(Xs, ys)):
        if X.ndim != 2 or X.shape != (len(y), p):
            raise ValueError(f"center {center} has incompatible X/y dimensions")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError(f"center {center} contains non-finite values")

    sample_size = K * proportion
    clients_per_round = int(round(sample_size))
    if not np.isclose(sample_size, clients_per_round):
        raise ValueError("K * proportion must be an integer, as in the paper's sampling step")

    if omega0 is None:
        beta = _perfl_lasso_initialization(Xs, ys)
    else:
        beta = np.asarray(omega0, dtype=float)
        if beta.size != K * p:
            raise ValueError(f"omega0 must contain exactly {K * p} coefficients")
        beta = beta.reshape(K, p).copy()

    edge_left, edge_right = np.triu_indices(K, k=1)
    gamma = np.full((len(edge_left), p), float(dual_init))
    nu = np.full((K, p), float(dual_init))
    rng = np.random.default_rng(random_state)

    # A stacks the complete-graph fusion operator and the identity, hence
    # lambda_max(A.T A) = K + 1. Theorem 1 additionally requires the l2
    # gradient's Lipschitz term, which is material when p is much larger than n.
    if mu is None:
        mu, local_lipschitz = _perfl_squared_loss_lipschitz(Xs)
    else:
        mu = float(mu)
        if not np.isfinite(mu) or mu <= 0:
            raise ValueError("mu must be a finite positive Lipschitz constant")
        local_lipschitz = []
    r_lower_bound = rho * tau * (K + 1.0) + max(tau * mu / 2.0, 1.0)
    if r is None:
        r = r_lower_bound + 1.0
    else:
        r = float(r)
        if r <= r_lower_bound:
            raise ValueError(
                f"r={r:.6g} violates the paper's convergence condition "
                f"r>{r_lower_bound:.6g} for these data"
            )
    diff = np.inf
    converged = False

    for iteration in range(1, max_iter + 1):
        pair_difference = beta[edge_left] - beta[edge_right]
        delta = _perfl_threshold(
            pair_difference + gamma / rho, lambda1, rho, iota, regularizer
        )
        eta = _perfl_threshold(beta + nu / rho, lambda2, rho, iota, regularizer)
        gamma += rho * (pair_difference - delta)
        nu += rho * (beta - eta)

        omega_t_omega = _perfl_incidence_transpose(
            pair_difference, edge_left, edge_right, K, p
        )
        h_beta = (r - rho * tau) * beta - rho * tau * omega_t_omega
        pair_server_term = _perfl_incidence_transpose(
            delta - gamma / rho, edge_left, edge_right, K, p
        )
        delta_beta = h_beta / r - tau / r * (
            -rho * pair_server_term - rho * eta + nu
        )

        if clients_per_round == K:
            sampled_clients = range(K)
        else:
            sampled_clients = np.sort(
                rng.choice(K, size=clients_per_round, replace=False)
            )
        gradient = np.zeros_like(beta)
        for center in sampled_clients:
            residual = ys[center] - Xs[center] @ beta[center]
            gradient[center] = -(residual @ Xs[center]) / len(ys[center])

        updated = delta_beta - tau / r * gradient / K
        if not np.all(np.isfinite(updated)):
            raise FloatingPointError("PerFL-RSR produced non-finite coefficients")
        diff = float(np.linalg.norm(updated - beta))
        beta = updated
        if verbose and (iteration == 1 or iteration % 25 == 0):
            print(f"PerFL-l2 [{regularizer}] iter={iteration}, diff={diff:.6g}")
        if diff <= tol:
            converged = True
            break

    beta = np.round(beta, round_decimals) if round_decimals is not None else beta
    beta_list = [row.copy() for row in beta]
    info = {
        "iterations": iteration,
        "converged": converged,
        "diff": diff,
        "regularizer": regularizer,
        "loss": "l2",
        "r": r,
        "r_lower_bound": r_lower_bound,
        "mu": mu,
        "local_lipschitz": local_lipschitz,
    }
    if verbose:
        status = "converged" if converged else "reached max_iter"
        print(f"PerFL-l2 [{regularizer}] {status} at {iteration}, diff={diff:.6g}")
    return (beta_list, info) if return_info else beta_list

def oracle_optimal(Xs, ys, S_g_true, S_d_k_true_list, global_same=True, verbose=False):
    """
    Oracle-Optimal: 理论最优估计（基于Frisch-Waugh-Lovell定理）
    
    通过正交化消除异质变量干扰，在pooled数据上估计全局参数
    global_same=False 时，使用各节点已知真实非零支撑的本地最小二乘
    """
    K = len(Xs)
    p = Xs[0].shape[1]
    S_g_list = sorted(list(S_g_true))

    if not global_same:
        S_g_set = set(S_g_true)
        beta_final_list = []
        for k in range(K):
            support = sorted(list(S_g_set | set(S_d_k_true_list[k])))
            beta_k_hat = np.zeros(p)
            if len(support) > 0:
                X_k_support = Xs[k][:, support]
                lr_local = LinearRegression(fit_intercept=False)
                lr_local.fit(X_k_support, ys[k])
                beta_k_hat[support] = lr_local.coef_
            beta_final_list.append(beta_k_hat)

        beta_g_hat = np.zeros(p)
        if len(S_g_list) > 0:
            beta_g_hat[S_g_list] = np.mean(
                [beta_final_list[k][S_g_list] for k in range(K)],
                axis=0,
            )
        delta_list = [beta_final_list[k] - beta_g_hat for k in range(K)]

        if verbose:
            print("Oracle-Optimal (global_same=False): local OLS on true support")

        return beta_final_list, beta_g_hat, delta_list
    
    # 阶段1: 正交化后pooled OLS估计全局参数
    X_g_tilde_all = []
    y_tilde_all = []
    
    for k in range(K):
        X_k_g = Xs[k][:, S_g_list]
        y_k = ys[k]
        S_d_k = sorted(list(S_d_k_true_list[k]))
        
        if len(S_d_k) > 0:
            X_k_d = Xs[k][:, S_d_k]
            
            # 正交化：去除异质变量影响
            lr_y = LinearRegression(fit_intercept=False)
            lr_y.fit(X_k_d, y_k)
            y_tilde = y_k - lr_y.predict(X_k_d)
            
            X_g_tilde = np.zeros_like(X_k_g)
            for j in range(X_k_g.shape[1]):
                lr_xj = LinearRegression(fit_intercept=False)
                lr_xj.fit(X_k_d, X_k_g[:, j])
                X_g_tilde[:, j] = X_k_g[:, j] - lr_xj.predict(X_k_d)
        else:
            y_tilde = y_k
            X_g_tilde = X_k_g
        
        X_g_tilde_all.append(X_g_tilde)
        y_tilde_all.append(y_tilde)
    
    # Pooled OLS
    X_pooled = np.vstack(X_g_tilde_all)
    y_pooled = np.concatenate(y_tilde_all)
    
    lr_global = LinearRegression(fit_intercept=False)
    lr_global.fit(X_pooled, y_pooled)
    beta_g_hat_Sg = lr_global.coef_
    
    beta_g_hat = np.zeros(p)
    beta_g_hat[S_g_list] = beta_g_hat_Sg
    
    # 阶段2: 在残差上估计异质参数
    delta_list = []
    beta_final_list = []
    
    for k in range(K):
        residual_k = ys[k] - Xs[k][:, S_g_list] @ beta_g_hat_Sg
        
        delta_k = np.zeros(p)
        S_d_k = sorted(list(S_d_k_true_list[k]))
        
        if len(S_d_k) > 0:
            X_k_d = Xs[k][:, S_d_k]
            lr_hetero = LinearRegression(fit_intercept=False)
            lr_hetero.fit(X_k_d, residual_k)
            delta_k[S_d_k] = lr_hetero.coef_
        
        delta_list.append(delta_k)
        beta_final_list.append(beta_g_hat + delta_k)
    
    if verbose:
        print(f"Oracle-Optimal: 理论最优估计完成")
    
    return beta_final_list, beta_g_hat, delta_list


