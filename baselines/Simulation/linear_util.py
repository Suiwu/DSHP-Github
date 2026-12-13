import numpy as np

def compute_support_metrics(S_hat, S_true, p):
    """
    计算支持恢复?TPR / FPR / Precision / F1

    参数:
        S_hat : 估计支持 (set)
        S_true: 真实支持 (set)
        p     : 特征总数

    返回:
        dict: {TP, FP, FN, TN, recall, precision, F1, FPR}
    """
    S_hat = set(S_hat)
    S_true = set(S_true)

    TP = len(S_hat & S_true)
    FP = len(S_hat - S_true)
    FN = len(S_true - S_hat)
    TN = p - TP - FP - FN

    recall = TP / len(S_true) if len(S_true) > 0 else np.nan
    precision = TP / (TP + FP) if (TP + FP) > 0 else np.nan
    F1 = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else np.nan
    FPR = FP / (FP + TN) if (FP + TN) > 0 else np.nan

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
        "recall": recall,
        "precision": precision,
        "F1": F1,
        "FPR": FPR,
    }


# ===============================================================
# 3. metric_error 提取标量指标
# ===============================================================
def extract_scalar_errors(metric_dict):
    """
    metric_dict = metric_error(...) 的返回值
    返回简单标量：
        full_l1, full_l2, full_linf,
        global_l1, global_l2, global_linf,
        heter_l1, heter_l2, heter_linf
    """
    full_l1, full_l2, full_linf, _ = metric_dict["full"]
    glob_l1, glob_l2, glob_linf, _ = metric_dict["global"]
    het_l1, het_l2, het_linf, _ = metric_dict["heterogeneity"]

    return {
        "full_l1": full_l1,
        "full_l2": full_l2,
        "full_linf": full_linf,
        "global_l1": glob_l1,
        "global_l2": glob_l2,
        "global_linf": glob_linf,
        "heter_l1": het_l1,
        "heter_l2": het_l2,
        "heter_linf": het_linf,
    }


def sample_signed_values(rng, values, size, is_global = False):
    if np.isscalar(values):
        mags = np.full(size, float(values))
    else:
        values = np.asarray(values, dtype=float).ravel()
        if values.size == 0:
            raise ValueError("values must be non-empty")
        mags = rng.choice(values, size=size, replace=True)
    if is_global:
        return mags*rng.choice([-1.0, 1.0], size=1)
    else:
        signs = rng.choice([-1.0, 1.0], size=size)
        return mags * signs

def resolve_noise_stds(noise_std, K, hetero=False, noise_std_list=None, noise_scale=(0.5, 1.5)):
    if noise_std_list is not None:
        arr = np.asarray(noise_std_list, dtype=float).ravel()
        if arr.size != K:
            raise ValueError("noise_std_list length must equal K")
        return arr
    if not hetero:
        return np.full(K, float(noise_std))
    low, high = noise_scale
    return np.linspace(low, high, K) * float(noise_std)


def generate_data_experiment(
        K=20,
        n_k=200,
        p=1000,
        s_g=10,
        s_d=20,
        pi_het=0.3,
        rho=0.5,
        a_g=[1.5, 1.2, 1.1, 1],
        a_d=[1.0, 0.9, 0.8, 0.5],
        noise_std=1.0,
        seed=2025,
        hetero=False,
        global_same = False,
        noise_std_list=None,
        noise_scale=(0.5, 1.5),
        return_design=False,
    ):
        rng = np.random.RandomState(seed)

        all_idx = np.arange(p)
        S_g_idx = rng.choice(all_idx, size=s_g, replace=False)
        S_g_true = set(S_g_idx.tolist())

        remaining = np.setdiff1d(all_idx, S_g_idx)
        if s_d > len(remaining):
            raise ValueError("s_d is too large for the remaining indices")

        S_d_idx = rng.choice(remaining, size=s_d, replace=False)
        S_d_true_union = set(S_d_idx.tolist())

        if global_same:
            beta_g_true = np.zeros(p)
            beta_g_true[S_g_idx] = sample_signed_values(rng, a_g, s_g)
            beta_g_true = np.tile(beta_g_true,(K,1))
        else:
            beta_g_true = np.zeros((K,p))
            for j in S_g_idx:
                beta_g_true[:,j]= sample_signed_values(rng, a_g, K, is_global=True)

        S_d_k_true_list = [set() for _ in range(K)]
        m_per_var = max(1, int(round(pi_het * K)))

        for j in S_d_idx:
            active_nodes = rng.choice(np.arange(K), size=m_per_var, replace=False)
            for k in active_nodes:
                S_d_k_true_list[k].add(j)

        idx = np.arange(p)
        Sigma = rho ** np.abs(idx[:, None] - idx[None, :])
        Sigma += 1e-6 * np.eye(p)
        L = np.linalg.cholesky(Sigma)

        noise_std_vec = resolve_noise_stds(
            noise_std, K, hetero=hetero, noise_std_list=noise_std_list, noise_scale=noise_scale
        )

        Xs, ys, beta_ks_true = [], [], []
        for k in range(K):
            delta_k_true = np.zeros(p)
            heter_idx_k = sorted(list(S_d_k_true_list[k]))
            if len(heter_idx_k) > 0:
                delta_k_true[heter_idx_k] = sample_signed_values(rng, a_d, len(heter_idx_k))

            beta_k_true = beta_g_true[k,:] + delta_k_true
            beta_ks_true.append(beta_k_true)

            Z_k = rng.normal(size=(n_k, p))
            X_k = Z_k @ L.T

            eps_k = rng.normal(scale=noise_std_vec[k], size=n_k)
            y_k = X_k @ beta_k_true + eps_k

            Xs.append(X_k)
            ys.append(y_k)
        if return_design:
            return (
                Xs,
                ys,
                beta_ks_true,
                beta_g_true,
                S_g_true,
                S_d_true_union,
                S_d_k_true_list,
                L,
                noise_std_vec)

        return (
            Xs,
            ys,
            beta_ks_true,
            beta_g_true,
            S_g_true,
            S_d_true_union,
            S_d_k_true_list,
        )


def generate_test_data(beta_ks_true, L, noise_std_vec, n_test, rng):
        p = len(beta_ks_true[0])
        Xs_test, ys_test = [], []
        for k, beta_k_true in enumerate(beta_ks_true):
            Z_k = rng.normal(size=(n_test, p))
            X_k = Z_k @ L.T
            eps_k = rng.normal(scale=noise_std_vec[k], size=n_test)
            y_k = X_k @ beta_k_true + eps_k
            Xs_test.append(X_k)
            ys_test.append(y_k)
        return Xs_test, ys_test

def compute_test_mse(Xs_test, ys_test, beta_hat_list):
    mse_list = []
    for X_k, y_k, beta_k in zip(Xs_test, ys_test, beta_hat_list):
        resid = y_k - X_k @ beta_k
        mse_list.append(np.mean(resid ** 2))
    return float(np.mean(mse_list))

