#!/usr/bin/env python3
"""
Supplementary Experiment S3: Full Paper Benchmark Comparison vs ALL code/ Competitors
(New_DSHP_BIC, New_DSHP_GIC, Old_DSHP_alg, MOLAR, RME, PerFL-RSR, PooledLasso, LocalLasso, Oracle):
  - S3A: Heterogeneity Sweep (pi_het in {0.1, 0.3, 0.6, 1.0} & s_d in {0, 10, 30, 50}, R=50 each)
  - S3B: Scalability & sqrt(N) Inference Calibration (p in {200,500,1000,2000}, K in {5,10,20,40}, n_k in {100,200,400,600}, R=50 each)
  - S3C: Heavy-Tailed & Outlier-Contaminated Noise Robustness (Gaussian, Hetero, t5, t3, Contam5, Contam10, R=100 each)
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from typing import Dict, List, Tuple

for env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[env_var] = "1"

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from sklearn.linear_model import Lasso, LassoCV

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NEW_CODE_DIR = os.path.join(ROOT_DIR, "dshp")
OLD_CODE_DIR = os.path.join(ROOT_DIR, "baselines")
OLD_SIM_DIR = os.path.join(OLD_CODE_DIR, "Simulation")
DATA_DIR = os.path.join(ROOT_DIR, "results")
sys.path.insert(0, NEW_CODE_DIR)
sys.path.insert(0, OLD_CODE_DIR)
sys.path.insert(0, OLD_SIM_DIR)

from dshp_core import DSHP
from Code.alg import DSHP_algorithm
from Code.base1 import MOLAR, PERFL_RSR, RME, metric_error, oracle_optimal
from linear_util import (
    compute_support_metrics,
    compute_test_mse,
    extract_scalar_errors,
    generate_data_experiment,
    generate_test_data,
    resolve_noise_stds,
    sample_signed_values,
)


def _fast_local_lasso(Xs, ys):
    betas = []
    for X, y in zip(Xs, ys):
        m = LassoCV(cv=5, fit_intercept=False, max_iter=5000, n_alphas=25)
        m.fit(X, y)
        betas.append(m.coef_)
    return betas


def _fast_pooled_lasso(Xs, ys):
    Xp = np.vstack(Xs)
    yp = np.concatenate(ys)
    m = LassoCV(cv=5, fit_intercept=False, max_iter=5000, n_alphas=25)
    m.fit(Xp, yp)
    return [m.coef_.copy() for _ in range(len(Xs))]


def _eval_method(
    name: str,
    beta_hats: List[np.ndarray],
    beta_ks_true: List[np.ndarray],
    beta_g_true: np.ndarray,
    S_g_true: set,
    S_d_k_true_list: List[set],
    Xs_test: List[np.ndarray],
    ys_test: List[np.ndarray],
    p: int,
    S_g_hat: set | None = None,
    cov_marg: float = np.nan,
    ci_len: float = np.nan,
    cov_scb: float = np.nan,
) -> dict:
    err = extract_scalar_errors(metric_error(beta_hats, beta_ks_true, beta_g_true, S_g_true, relative=True))
    mse = compute_test_mse(Xs_test, ys_test, beta_hats)
    # Full support F1 across nodes
    f1s = []
    for k, bh in enumerate(beta_hats):
        sh = set(np.flatnonzero(np.abs(bh) > 1e-6).tolist())
        st = set(S_g_true) | set(S_d_k_true_list[k])
        f1s.append(compute_support_metrics(sh, st, p)["F1"])
    sg_f1 = compute_support_metrics(S_g_hat, S_g_true, p)["F1"] if S_g_hat is not None else np.nan
    return {
        "method": name,
        "full_l2": err["full_l2"],
        "global_l2": err["global_l2"],
        "heter_l2": err["heter_l2"],
        "test_mse": mse,
        "supp_f1": float(np.nanmean(f1s)),
        "sg_f1": float(sg_f1) if not np.isnan(sg_f1) else np.nan,
        "cov_marg": cov_marg,
        "ci_len": ci_len,
        "cov_scb": cov_scb,
    }


def _dshp_coverage(res, beta_g_vec: np.ndarray, S_g_true: set) -> Tuple[float, float, float]:
    S_g_sorted = sorted(S_g_true)
    cov_flags, ci_lens = [], []
    scb_ok = True
    for j in S_g_sorted:
        pos = np.flatnonzero(res.S_g_hat == j)
        if pos.size == 1:
            idx_p = int(pos[0])
            lo, hi = res.ci_ind[idx_p]
            cov_flags.append(float(lo <= beta_g_vec[j] <= hi))
            ci_lens.append(float(hi - lo))
            slo, shi = res.scb_ind[idx_p]
            if not (slo <= beta_g_vec[j] <= shi):
                scb_ok = False
        else:
            cov_flags.append(0.0)
            scb_ok = False
    return float(np.mean(cov_flags)), (float(np.mean(ci_lens)) if ci_lens else np.nan), float(scb_ok)


# ==============================================================================
# S3A: Heterogeneity Sweep (pi_het & s_d) - All 9 Methods
# ==============================================================================
def _worker_s3a(task: Tuple[str, float, int, int]) -> List[dict]:
    sweep_name, val, rep, seed = task
    K, n_k, p, s_g, rho = 20, 200, 500, 10, 0.5
    if sweep_name == "pi_het":
        pi_het, s_d = float(val), 20
    else:
        pi_het, s_d = 0.3, int(val)

    Xs, ys, beta_ks_true, beta_g_true, S_g_true, S_d_union, S_d_k_list, L, noise_vec = generate_data_experiment(
        K=K, n_k=n_k, p=p, s_g=s_g, s_d=s_d, pi_het=pi_het, rho=rho,
        a_g=1.5, a_d=1.0, noise_std=1.0, seed=seed, hetero=False, global_same=True, return_design=True,
    )
    rng_test = np.random.RandomState(seed + 100000)
    Xs_test, ys_test = generate_test_data(beta_ks_true, L, noise_vec, n_k, rng_test)
    bg_vec = beta_g_true[0]

    rows = []
    # 1. New DSHP (BIC & GIC)
    for ic_t, mname in (("bic", "New_DSHP_BIC"), ("gic", "New_DSHP_GIC")):
        res = DSHP(r_max=2, ic_type=ic_t, hc_type="HC1", random_state=seed).fit(Xs, ys)
        cm, cl, cs = _dshp_coverage(res, bg_vec, S_g_true)
        rows.append(_eval_method(mname, res.beta_k_hats, beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p, set(res.S_g_hat.tolist()), cm, cl, cs))

    # 2. Old DSHP (code/Code/alg.py)
    old_res = DSHP_algorithm(Xs, ys, alpha_local=0.3, alpha_d=0.005, init="lasso", structure_method="entry_gap", heterogeneity_method="adaptive_lasso", scope="relaxed", proj="local", verbose=False)
    rows.append(_eval_method("Old_DSHP", old_res["beta_final_list"], beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p, old_res["S_g_hat"]))

    # 3. Oracle
    ora_b, _, _ = oracle_optimal(Xs, ys, S_g_true, S_d_k_list, global_same=True, verbose=False)
    rows.append(_eval_method("Oracle", ora_b, beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p, S_g_true))

    # 4. MOLAR, RME, PerFL-RSR, LocalLasso, PooledLasso
    rows.append(_eval_method("MOLAR", MOLAR(Xs, ys, lam_1=0.05, lam_2=0.5), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("RME", RME(Xs, ys, lam1=0.05, lam2=0.5), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("PerFL_RSR", PERFL_RSR(Xs, ys, lambda1=0.0001, lambda2=0.01, max_iter=100), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("LocalLasso", _fast_local_lasso(Xs, ys), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("PooledLasso", _fast_pooled_lasso(Xs, ys), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))

    for row in rows:
        row.update({"sweep": sweep_name, "param_val": val, "rep": rep})
    return rows


# ==============================================================================
# S3B: Scalability Sweep (p, K, n_k)
# ==============================================================================
def _worker_s3b(task: Tuple[str, int, int, int]) -> List[dict]:
    axis, val, rep, seed = task
    if axis == "p":
        K, n_k, p = 15, 220, int(val)
    elif axis == "K":
        K, n_k, p = int(val), 200, 500
    else:
        K, n_k, p = 15, int(val), 500
    s_g, s_d, pi_het, rho = 8, 12, 0.3, 0.5

    Xs, ys, beta_ks_true, beta_g_true, S_g_true, S_d_union, S_d_k_list, L, noise_vec = generate_data_experiment(
        K=K, n_k=n_k, p=p, s_g=s_g, s_d=s_d, pi_het=pi_het, rho=rho,
        a_g=[1.5, 1.2, 1.1, 1.0], a_d=[1.0, 0.9, 0.8, 0.5], noise_std=1.0,
        seed=seed, hetero=True, global_same=True, return_design=True,
    )
    rng_test = np.random.RandomState(seed + 100000)
    Xs_test, ys_test = generate_test_data(beta_ks_true, L, noise_vec, min(n_k, 200), rng_test)
    bg_vec = beta_g_true[0]

    rows = []
    for ic_t, mname in (("bic", "New_DSHP_BIC"), ("gic", "New_DSHP_GIC")):
        res = DSHP(r_max=2, ic_type=ic_t, hc_type="HC1", random_state=seed).fit(Xs, ys)
        cm, cl, cs = _dshp_coverage(res, bg_vec, S_g_true)
        rows.append(_eval_method(mname, res.beta_k_hats, beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p, set(res.S_g_hat.tolist()), cm, cl, cs))

    old_res = DSHP_algorithm(Xs, ys, alpha_local=0.25, alpha_d=0.01, init="lasso", structure_method="entry_gap", heterogeneity_method="adaptive_lasso", scope="relaxed", proj="local", verbose=False)
    rows.append(_eval_method("Old_DSHP", old_res["beta_final_list"], beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p, old_res["S_g_hat"]))

    ora_b, _, _ = oracle_optimal(Xs, ys, S_g_true, S_d_k_list, global_same=True, verbose=False)
    rows.append(_eval_method("Oracle", ora_b, beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p, S_g_true))
    rows.append(_eval_method("MOLAR", MOLAR(Xs, ys, lam_1=0.05, lam_2=0.5), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("RME", RME(Xs, ys, lam1=0.05, lam2=0.5), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("LocalLasso", _fast_local_lasso(Xs, ys), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("PooledLasso", _fast_pooled_lasso(Xs, ys), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))

    for row in rows:
        row.update({"axis": axis, "param_val": val, "K": K, "n_k": n_k, "p": p, "N_total": K * n_k, "rep": rep})
    return rows


# ==============================================================================
# S3C: Heavy-Tailed & Contaminated Noise Robustness (R=100 per noise type)
# ==============================================================================
def _gen_noise_data(noise_type: str, seed: int, K: int = 20, n_k: int = 200, p: int = 300):
    rng = np.random.RandomState(seed)
    s_g, s_d, pi_het, rho = 8, 12, 0.3, 0.5
    all_idx = np.arange(p)
    S_g_idx = rng.choice(all_idx, size=s_g, replace=False)
    S_g_true = set(S_g_idx.tolist())
    remaining = np.setdiff1d(all_idx, S_g_idx)
    S_d_idx = rng.choice(remaining, size=s_d, replace=False)

    beta_g_vec = np.zeros(p)
    beta_g_vec[S_g_idx] = sample_signed_values(rng, [1.5, 1.2, 1.1, 1.0], s_g)
    beta_g_true = np.tile(beta_g_vec, (K, 1))

    S_d_k_list = [set() for _ in range(K)]
    m_per = max(1, int(round(pi_het * K)))
    for j in S_d_idx:
        for k in rng.choice(np.arange(K), size=m_per, replace=False):
            S_d_k_list[k].add(j)

    idx = np.arange(p)
    Sigma = rho ** np.abs(idx[:, None] - idx[None, :]) + 1e-6 * np.eye(p)
    L = np.linalg.cholesky(Sigma)

    Xs, ys, beta_ks_true = [], [], []
    Xs_test, ys_test = [], []
    for k in range(K):
        dk = np.zeros(p)
        hk = sorted(S_d_k_list[k])
        if hk:
            dk[hk] = sample_signed_values(rng, [1.0, 0.9, 0.8, 0.5], len(hk))
        bk = beta_g_vec + dk
        beta_ks_true.append(bk)

        Xk = rng.normal(size=(n_k, p)) @ L.T
        if noise_type == "gaussian":
            eps = rng.normal(0.0, 1.0, size=n_k)
        elif noise_type == "heteroskedastic":
            sig_k = 0.6 + 0.9 * (k / max(K - 1, 1))
            eps = rng.normal(0.0, sig_k * np.sqrt(1.0 + 0.5 * (Xk[:, S_g_idx[0]] ** 2)))
        elif noise_type == "t5":
            eps = t_dist.rvs(df=5, size=n_k, random_state=rng) * np.sqrt(3.0 / 5.0)
        elif noise_type == "t3":
            eps = t_dist.rvs(df=3, size=n_k, random_state=rng) * np.sqrt(1.0 / 3.0)
        elif noise_type == "contam5":
            mask = rng.rand(n_k) < 0.10
            eps = np.where(mask, rng.normal(0.0, 5.0, n_k), rng.normal(0.0, 1.0, n_k))
        elif noise_type == "contam10":
            mask = rng.rand(n_k) < 0.10
            eps = np.where(mask, rng.normal(0.0, 10.0, n_k), rng.normal(0.0, 1.0, n_k))
        else:
            raise ValueError(noise_type)
        ys.append(Xk @ bk + eps)
        Xs.append(Xk)

        # Clean Gaussian test set to evaluate pure estimation prediction risk
        Xt = rng.normal(size=(n_k, p)) @ L.T
        Xs_test.append(Xt)
        ys_test.append(Xt @ bk + rng.normal(0.0, 1.0, size=n_k))

    return Xs, ys, beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test


def _worker_s3c(task: Tuple[str, int, int]) -> List[dict]:
    noise_type, rep, seed = task
    p = 300
    Xs, ys, beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test = _gen_noise_data(noise_type, seed, p=p)
    bg_vec = beta_g_true[0]

    rows = []
    for ic_t, mname in (("bic", "New_DSHP_BIC"), ("gic", "New_DSHP_GIC")):
        res = DSHP(r_max=2, ic_type=ic_t, hc_type="HC1", random_state=seed).fit(Xs, ys)
        cm, cl, cs = _dshp_coverage(res, bg_vec, S_g_true)
        rows.append(_eval_method(mname, res.beta_k_hats, beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p, set(res.S_g_hat.tolist()), cm, cl, cs))

    old_res = DSHP_algorithm(Xs, ys, alpha_local=0.3, alpha_d=0.01, init="lasso", structure_method="entry_gap", heterogeneity_method="adaptive_lasso", scope="relaxed", proj="local", verbose=False)
    rows.append(_eval_method("Old_DSHP", old_res["beta_final_list"], beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p, old_res["S_g_hat"]))

    ora_b, _, _ = oracle_optimal(Xs, ys, S_g_true, S_d_k_list, global_same=True, verbose=False)
    rows.append(_eval_method("Oracle", ora_b, beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p, S_g_true))
    rows.append(_eval_method("MOLAR", MOLAR(Xs, ys, lam_1=0.05, lam_2=0.5), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("RME", RME(Xs, ys, lam1=0.05, lam2=0.5), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("PerFL_RSR", PERFL_RSR(Xs, ys, lambda1=0.0001, lambda2=0.01, max_iter=100), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("LocalLasso", _fast_local_lasso(Xs, ys), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))
    rows.append(_eval_method("PooledLasso", _fast_pooled_lasso(Xs, ys), beta_ks_true, beta_g_true, S_g_true, S_d_k_list, Xs_test, ys_test, p))

    for row in rows:
        row.update({"noise_type": noise_type, "rep": rep})
    return rows


def _summarize(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    agg = df.groupby(group_cols, sort=False).agg(
        reps=("rep", "count"),
        full_l2_mean=("full_l2", "mean"),
        full_l2_sd=("full_l2", "std"),
        global_l2_mean=("global_l2", "mean"),
        global_l2_sd=("global_l2", "std"),
        heter_l2_mean=("heter_l2", "mean"),
        test_mse_mean=("test_mse", "mean"),
        supp_f1_mean=("supp_f1", "mean"),
        sg_f1_mean=("sg_f1", "mean"),
        cov_marg_mean=("cov_marg", "mean"),
        ci_len_mean=("ci_len", "mean"),
        cov_scb_mean=("cov_scb", "mean"),
    ).reset_index()
    return agg


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    n_workers = 32
    timings = {}
    ctx = mp.get_context("fork")

    # --- S3A ---
    print("=" * 80)
    print("[S3A] Heterogeneity Sweep vs ALL 9 Methods (pi_het & s_d, R=50 each)")
    print("=" * 80)
    t0 = time.time()
    tasks_a = []
    for idx_v, v in enumerate((0.1, 0.3, 0.6, 1.0)):
        for r in range(50):
            tasks_a.append(("pi_het", v, r, 31000 + idx_v * 1000 + r))
    for idx_v, v in enumerate((0, 10, 30, 50)):
        for r in range(50):
            tasks_a.append(("s_d", v, r, 36000 + idx_v * 1000 + r))
    with ctx.Pool(processes=n_workers) as pool:
        res_a = pool.map(_worker_s3a, tasks_a)
    df_a_raw = pd.DataFrame([row for sub in res_a for row in sub])
    df_a_sum = _summarize(df_a_raw, ["sweep", "param_val", "method"])
    df_a_raw.to_csv(os.path.join(DATA_DIR, "exp_s3a_heterogeneity_raw.csv"), index=False)
    df_a_sum.to_csv(os.path.join(DATA_DIR, "exp_s3a_heterogeneity_summary.csv"), index=False)
    timings["s3a_sec"] = time.time() - t0
    print(df_a_sum[df_a_sum["method"].isin(["New_DSHP_BIC", "New_DSHP_GIC", "Old_DSHP", "MOLAR", "Oracle"])].to_string(index=False))
    print(f"  Elapsed: {timings['s3a_sec']:.1f}s")

    # --- S3B ---
    print("\n" + "=" * 80)
    print("[S3B] Scalability Sweep (p, K, n_k, R=50 each) vs 8 Methods")
    print("=" * 80)
    t0 = time.time()
    tasks_b = []
    for idx_v, v in enumerate((200, 500, 1000, 2000)):
        for r in range(50):
            tasks_b.append(("p", v, r, 41000 + idx_v * 1000 + r))
    for idx_v, v in enumerate((5, 10, 20, 40)):
        for r in range(50):
            tasks_b.append(("K", v, r, 46000 + idx_v * 1000 + r))
    for idx_v, v in enumerate((100, 200, 400, 600)):
        for r in range(50):
            tasks_b.append(("n_k", v, r, 51000 + idx_v * 1000 + r))
    with ctx.Pool(processes=n_workers) as pool:
        res_b = pool.map(_worker_s3b, tasks_b)
    df_b_raw = pd.DataFrame([row for sub in res_b for row in sub])
    df_b_sum = _summarize(df_b_raw, ["axis", "param_val", "method"])
    df_b_raw.to_csv(os.path.join(DATA_DIR, "exp_s3b_scaling_raw.csv"), index=False)
    df_b_sum.to_csv(os.path.join(DATA_DIR, "exp_s3b_scaling_summary.csv"), index=False)
    timings["s3b_sec"] = time.time() - t0
    print(df_b_sum[df_b_sum["method"].isin(["New_DSHP_BIC", "New_DSHP_GIC", "Old_DSHP", "Oracle"])].to_string(index=False))
    print(f"  Elapsed: {timings['s3b_sec']:.1f}s")

    # --- S3C ---
    print("\n" + "=" * 80)
    print("[S3C] Heavy-Tailed & Contaminated Noise Robustness (6 noise types, R=100 each)")
    print("=" * 80)
    t0 = time.time()
    tasks_c = []
    for idx_n, nt in enumerate(("gaussian", "heteroskedastic", "t5", "t3", "contam5", "contam10")):
        for r in range(100):
            tasks_c.append((nt, r, 61000 + idx_n * 1000 + r))
    with ctx.Pool(processes=n_workers) as pool:
        res_c = pool.map(_worker_s3c, tasks_c)
    df_c_raw = pd.DataFrame([row for sub in res_c for row in sub])
    df_c_sum = _summarize(df_c_raw, ["noise_type", "method"])
    df_c_raw.to_csv(os.path.join(DATA_DIR, "exp_s3c_noise_raw.csv"), index=False)
    df_c_sum.to_csv(os.path.join(DATA_DIR, "exp_s3c_noise_summary.csv"), index=False)
    timings["s3c_sec"] = time.time() - t0
    print(df_c_sum[df_c_sum["method"].isin(["New_DSHP_BIC", "New_DSHP_GIC", "Old_DSHP", "MOLAR", "RME", "Oracle"])].to_string(index=False))
    print(f"  Elapsed: {timings['s3c_sec']:.1f}s")

    with open(os.path.join(DATA_DIR, "exp_s3_timings.json"), "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)
    print("\nEXP S3 COMPLETED!")


if __name__ == "__main__":
    main()
