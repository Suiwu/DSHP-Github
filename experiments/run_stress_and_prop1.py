#!/usr/bin/env python3
"""
Full-scale parallel execution of Proposition 1 and Stress Tests 1, 2, 3
from dshp_code_new/dshp_core.py and dshp_code_new/dshp_stress_tests.py.

All DGP parameters, algorithm hyperparameters, and evaluation metrics strictly
match dshp_code_new/ without modifying any settings; only Monte Carlo
replication counts are scaled up for high-precision paper-grade estimates.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

# Prevent BLAS oversubscription inside multiprocessing workers
for env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[env_var] = "1"

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CODE_DIR = os.path.join(ROOT_DIR, "dshp")
DATA_DIR = os.path.join(ROOT_DIR, "results")
sys.path.insert(0, CODE_DIR)

from dshp_core import (
    DSHP,
    OldDSHP_SVD_EntryGap,
    fit_known_support_oracle,
    verify_fwl_schur_identity,
)
from dshp_stress_tests import make_ar1_chol, support_f1

# Shared read-only worker globals (copy-on-write via fork on Linux)
_G_L_CHOL: np.ndarray | None = None
_G_PARAMS: dict = {}


# ==============================================================================
# STEP 0: Proposition 1 Exact Algebraic Identity (100 random seeds)
# ==============================================================================
def run_prop1_multiseed(n_seeds: int = 100, start_seed: int = 42) -> pd.DataFrame:
    rows = []
    for s in range(start_seed, start_seed + n_seeds):
        diffs = verify_fwl_schur_identity(seed=s)
        row = {"seed": s}
        row.update(diffs)
        rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================
# STRESS TEST 1: All-Center Same-Sign Heterogeneity + Heteroskedasticity
# ==============================================================================
def _worker_st1(task: Tuple[int, np.random.SeedSequence]) -> List[Dict[str, float]]:
    r, ss = task
    rng = np.random.default_rng(ss)
    L_chol = _G_L_CHOL
    K = _G_PARAMS["K"]
    n_per_center = _G_PARAMS["n_per_center"]
    p = _G_PARAMS["p"]
    heteroskedastic = _G_PARAMS["heteroskedastic"]
    seed = _G_PARAMS["seed"]
    S_g_true = _G_PARAMS["S_g_true"]
    beta_g_true = _G_PARAMS["beta_g_true"]
    adv_coords = _G_PARAMS["adv_coords"]
    adv_profiles = _G_PARAMS["adv_profiles"]

    X_list, y_list, beta_k_trues, S_kd_trues = [], [], [], []
    for k in range(K):
        Xk = rng.standard_normal((n_per_center, p)) @ L_chol.T
        delta_k = np.zeros(p)
        delta_k[adv_coords] = adv_profiles[:, k]
        for j_extra in range(7, 15):
            if rng.uniform() < 0.30:
                delta_k[j_extra] = rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.1)
        beta_k = beta_g_true + delta_k
        sigma_k = 0.85 + 0.35 * (k / max(K - 1, 1))
        if heteroskedastic:
            sd_vec = sigma_k * np.sqrt(1.0 + 0.6 * (Xk[:, 0] ** 2))
        else:
            sd_vec = np.full(n_per_center, sigma_k)
        yk = Xk @ beta_k + rng.normal(scale=sd_vec)

        X_list.append(Xk)
        y_list.append(yk)
        beta_k_trues.append(beta_k)
        S_kd_trues.append(np.flatnonzero(np.abs(delta_k) > 1e-12))

    denom_full = float(np.mean([np.linalg.norm(bk) for bk in beta_k_trues]))
    denom_comm = float(np.linalg.norm(beta_g_true))

    out_rows: List[Dict[str, float]] = []

    # 1) New DSHP
    fit_new = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=seed + r).fit(X_list, y_list)
    f1, fp, fn = support_f1(fit_new.S_g_hat, S_g_true)
    full_l2 = float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(fit_new.beta_k_hats, beta_k_trues)]) / denom_full)
    comm_l2 = float(np.linalg.norm(fit_new.beta_g_hat - beta_g_true) / denom_comm)
    cov_flags, ci_lens = [], []
    scb_all_ok = True
    for j_true in S_g_true:
        pos = np.flatnonzero(fit_new.S_g_hat == j_true)
        if pos.size == 1:
            idx_p = int(pos[0])
            lo, hi = fit_new.ci_ind[idx_p]
            cov_flags.append(float(lo <= beta_g_true[j_true] <= hi))
            ci_lens.append(float(hi - lo))
            slo, shi = fit_new.scb_ind[idx_p]
            if not (slo <= beta_g_true[j_true] <= shi):
                scb_all_ok = False
        else:
            cov_flags.append(0.0)
            scb_all_ok = False
    out_rows.append({
        "rep": r, "method": "New_DSHP", "p": p,
        "f1": f1, "fp": fp, "fn": fn, "superset_size": int(fit_new.S_g_superset.size),
        "rejected_size": int(fit_new.U_hat.size),
        "full_l2": full_l2, "comm_l2": comm_l2,
        "cov_marg": float(np.mean(cov_flags)),
        "ci_len_mean": float(np.mean(ci_lens)) if ci_lens else np.nan,
        "ci_len_count": len(ci_lens),
        "ci_len_sum": float(np.sum(ci_lens)),
        "cov_scb": float(scb_all_ok),
    })

    # 2) Old DSHP (SVD + Entry-gap)
    fit_old = OldDSHP_SVD_EntryGap(m_g_max=15).fit(X_list, y_list)
    f1_o, fp_o, fn_o = support_f1(fit_old["S_g_hat"], S_g_true)
    full_l2_o = float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(fit_old["beta_k_hats"], beta_k_trues)]) / denom_full)
    comm_l2_o = float(np.linalg.norm(fit_old["beta_g_hat"] - beta_g_true) / denom_comm)
    cov_o, ci_lens_o = [], []
    for j_true in S_g_true:
        pos = np.flatnonzero(fit_old["S_g_hat"] == j_true)
        if pos.size == 1:
            lo, hi = fit_old["ci"][int(pos[0])]
            cov_o.append(float(lo <= beta_g_true[j_true] <= hi))
            ci_lens_o.append(float(hi - lo))
        else:
            cov_o.append(0.0)
    out_rows.append({
        "rep": r, "method": "Old_DSHP_SVD", "p": p,
        "f1": f1_o, "fp": fp_o, "fn": fn_o, "superset_size": int(fit_old["S_g_hat"].size),
        "rejected_size": 0,
        "full_l2": full_l2_o, "comm_l2": comm_l2_o,
        "cov_marg": float(np.mean(cov_o)),
        "ci_len_mean": float(np.mean(ci_lens_o)) if ci_lens_o else np.nan,
        "ci_len_count": len(ci_lens_o),
        "ci_len_sum": float(np.sum(ci_lens_o)),
        "cov_scb": np.nan,
    })

    # 3) Known-Support Oracle
    fit_or = fit_known_support_oracle(X_list, y_list, S_g_true, S_kd_trues)
    full_l2_or = float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(fit_or["beta_k_hats"], beta_k_trues)]) / denom_full)
    comm_l2_or = float(np.linalg.norm(fit_or["beta_g_hat"] - beta_g_true) / denom_comm)
    cov_or = [
        float(fit_or["ci"][i, 0] <= beta_g_true[j_true] <= fit_or["ci"][i, 1])
        for i, j_true in enumerate(S_g_true)
    ]
    ci_lens_or = (fit_or["ci"][:, 1] - fit_or["ci"][:, 0]).tolist()
    out_rows.append({
        "rep": r, "method": "Oracle", "p": p,
        "f1": 1.0, "fp": 0, "fn": 0, "superset_size": int(S_g_true.size),
        "rejected_size": 0,
        "full_l2": full_l2_or, "comm_l2": comm_l2_or,
        "cov_marg": float(np.mean(cov_or)),
        "ci_len_mean": float(np.mean(ci_lens_or)),
        "ci_len_count": len(ci_lens_or),
        "ci_len_sum": float(np.sum(ci_lens_or)),
        "cov_scb": np.nan,
    })

    return out_rows


def run_stress_test_1_parallel(
    reps: int = 500,
    K: int = 15,
    n_per_center: int = 220,
    p: int = 1000,
    rho: float = 0.4,
    heteroskedastic: bool = True,
    seed: int = 202601,
    n_workers: int = 32,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    global _G_L_CHOL, _G_PARAMS
    S_g_true = np.array([0, 1, 2, 3], dtype=int)
    beta_g_true = np.zeros(p)
    beta_g_true[S_g_true] = np.array([1.2, -1.0, 1.0, -0.9])
    adv_coords = np.array([4, 5, 6], dtype=int)
    adv_profiles = np.vstack([
        np.linspace(0.60, 1.80, K),
        np.linspace(1.75, 0.55, K),
        0.65 + 1.15 * ((np.arange(K) % 3) / 2.0),
    ])

    _G_L_CHOL = make_ar1_chol(p, rho=rho)
    _G_PARAMS = {
        "K": K, "n_per_center": n_per_center, "p": p,
        "heteroskedastic": heteroskedastic, "seed": seed,
        "S_g_true": S_g_true, "beta_g_true": beta_g_true,
        "adv_coords": adv_coords, "adv_profiles": adv_profiles,
    }

    child_seeds = np.random.SeedSequence(seed).spawn(reps)
    tasks = list(enumerate(child_seeds))
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        nested = pool.map(_worker_st1, tasks)

    raw_df = pd.DataFrame([row for sub in nested for row in sub])

    summary_rows = []
    for method in ("New_DSHP", "Old_DSHP_SVD", "Oracle"):
        sub = raw_df[raw_df["method"] == method]
        tot_ci_cnt = sub["ci_len_count"].sum()
        ci_len_overall = float(sub["ci_len_sum"].sum() / tot_ci_cnt) if tot_ci_cnt > 0 else np.nan
        scb_vals = sub["cov_scb"].dropna()
        summary_rows.append({
            "Method": method,
            "reps": reps,
            "p": p,
            "Sg_F1_mean": float(sub["f1"].mean()),
            "Sg_F1_sd": float(sub["f1"].std(ddof=1)),
            "FP_mean": float(sub["fp"].mean()),
            "FN_mean": float(sub["fn"].mean()),
            "Exact_Sg_Recovery_Rate": float(((sub["fp"] == 0) & (sub["fn"] == 0)).mean()),
            "Full_L2_mean": float(sub["full_l2"].mean()),
            "Full_L2_sd": float(sub["full_l2"].std(ddof=1)),
            "Comm_L2_mean": float(sub["comm_l2"].mean()),
            "Comm_L2_sd": float(sub["comm_l2"].std(ddof=1)),
            "Cov_95_Marg": float(sub["cov_marg"].mean()),
            "CI_Len_mean": ci_len_overall,
            "Cov_95_SCB": float(scb_vals.mean()) if len(scb_vals) > 0 else np.nan,
        })
    return raw_df, pd.DataFrame(summary_rows)


# ==============================================================================
# STRESS TEST 2: Wide Dynamic Range (2A) & Proportional Scaling Empty Sg (2B)
# ==============================================================================
def _worker_st2(task: Tuple[int, np.random.SeedSequence, np.random.SeedSequence]) -> Tuple[dict, dict]:
    r, ss_a, ss_b = task
    L_chol = _G_L_CHOL
    K = _G_PARAMS["K"]
    n_per_center = _G_PARAMS["n_per_center"]
    p = _G_PARAMS["p"]
    seed = _G_PARAMS["seed"]
    S_g_2a = _G_PARAMS["S_g_2a"]
    beta_g_2a = _G_PARAMS["beta_g_2a"]
    beta_base = _G_PARAMS["beta_base"]
    scales = _G_PARAMS["scales"]

    # --- 2A ---
    rng_a = np.random.default_rng(ss_a)
    X_list_a, y_list_a = [], []
    for k in range(K):
        Xk = rng_a.standard_normal((n_per_center, p)) @ L_chol.T
        dk = np.zeros(p)
        dk[4 + (k % 6)] = rng_a.choice([-1.0, 1.0]) * 0.9
        yk = Xk @ (beta_g_2a + dk) + rng_a.standard_normal(n_per_center)
        X_list_a.append(Xk)
        y_list_a.append(yk)
    res_new_a = DSHP(r_max=2, ic_type="bic", random_state=seed + r).fit(X_list_a, y_list_a)
    res_old_a = OldDSHP_SVD_EntryGap(m_g_max=12).fit(X_list_a, y_list_a)
    f1_n, fp_n, fn_n = support_f1(res_new_a.S_g_hat, S_g_2a)
    f1_o, fp_o, fn_o = support_f1(res_old_a["S_g_hat"], S_g_2a)
    row_a = {
        "rep": r,
        "New_DSHP_F1": f1_n, "New_DSHP_FP": fp_n, "New_DSHP_FN": fn_n,
        "Old_EntryGap_F1": f1_o, "Old_EntryGap_FP": fp_o, "Old_EntryGap_FN": fn_o,
    }

    # --- 2B ---
    rng_b = np.random.default_rng(ss_b)
    X_list_b, y_list_b = [], []
    for k in range(K):
        Xk = rng_b.standard_normal((n_per_center, p)) @ L_chol.T
        yk = Xk @ (scales[k] * beta_base) + rng_b.standard_normal(n_per_center)
        X_list_b.append(Xk)
        y_list_b.append(yk)
    res_new_b = DSHP(r_max=2, ic_type="bic", random_state=seed + 5000 + r).fit(X_list_b, y_list_b)
    res_old_b = OldDSHP_SVD_EntryGap(m_g_max=12).fit(X_list_b, y_list_b)
    row_b = {
        "rep": r,
        "New_DSHP_Sg_size": int(res_new_b.S_g_hat.size),
        "New_DSHP_ExactEmpty": float(res_new_b.S_g_hat.size == 0),
        "New_DSHP_Superset_size": int(res_new_b.S_g_superset.size),
        "Old_SVD_Sg_size": int(res_old_b["S_g_hat"].size),
        "Old_SVD_ExactEmpty": float(res_old_b["S_g_hat"].size == 0),
    }
    return row_a, row_b


def run_stress_test_2_parallel(
    reps: int = 500,
    K: int = 12,
    n_per_center: int = 200,
    p: int = 300,
    rho: float = 0.35,
    seed: int = 202602,
    n_workers: int = 32,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    global _G_L_CHOL, _G_PARAMS
    S_g_2a = np.array([0, 1, 2, 3], dtype=int)
    beta_g_2a = np.zeros(p)
    beta_g_2a[S_g_2a] = np.array([3.0, 0.8, -0.8, 0.8])
    beta_base = np.zeros(p)
    beta_base[[0, 1, 2, 3]] = np.array([1.2, -1.0, 0.9, -1.1])
    scales = np.linspace(0.5, 2.5, K)

    _G_L_CHOL = make_ar1_chol(p, rho=rho)
    _G_PARAMS = {
        "K": K, "n_per_center": n_per_center, "p": p, "seed": seed,
        "S_g_2a": S_g_2a, "beta_g_2a": beta_g_2a,
        "beta_base": beta_base, "scales": scales,
    }

    ss_root = np.random.SeedSequence(seed)
    ss_a_list = ss_root.spawn(reps)
    ss_b_list = np.random.SeedSequence(seed + 50000).spawn(reps)
    tasks = [(r, ss_a_list[r], ss_b_list[r]) for r in range(reps)]

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        results = pool.map(_worker_st2, tasks)

    df_2a = pd.DataFrame([x[0] for x in results])
    df_2b = pd.DataFrame([x[1] for x in results])

    df_summary = pd.DataFrame([
        {
            "Scenario": "2A_WideDynamicRange",
            "Method": "New_DSHP",
            "reps": reps, "p": p,
            "F1_or_ExactEmpty": float(df_2a["New_DSHP_F1"].mean()),
            "SD_primary": float(df_2a["New_DSHP_F1"].std(ddof=1)),
            "Missed_or_FP": float(df_2a["New_DSHP_FN"].mean()),
            "Extra_metric_name": "FP_mean",
            "Extra_metric_val": float(df_2a["New_DSHP_FP"].mean()),
        },
        {
            "Scenario": "2A_WideDynamicRange",
            "Method": "Old_EntryGap",
            "reps": reps, "p": p,
            "F1_or_ExactEmpty": float(df_2a["Old_EntryGap_F1"].mean()),
            "SD_primary": float(df_2a["Old_EntryGap_F1"].std(ddof=1)),
            "Missed_or_FP": float(df_2a["Old_EntryGap_FN"].mean()),
            "Extra_metric_name": "FP_mean",
            "Extra_metric_val": float(df_2a["Old_EntryGap_FP"].mean()),
        },
        {
            "Scenario": "2B_ProportionalScaling_EmptySg",
            "Method": "New_DSHP",
            "reps": reps, "p": p,
            "F1_or_ExactEmpty": float(df_2b["New_DSHP_ExactEmpty"].mean()),
            "SD_primary": float(df_2b["New_DSHP_ExactEmpty"].std(ddof=1)),
            "Missed_or_FP": float(df_2b["New_DSHP_Sg_size"].mean()),
            "Extra_metric_name": "Avg_Superset_Rejected",
            "Extra_metric_val": float(df_2b["New_DSHP_Superset_size"].mean()),
        },
        {
            "Scenario": "2B_ProportionalScaling_EmptySg",
            "Method": "Old_SVD",
            "reps": reps, "p": p,
            "F1_or_ExactEmpty": float(df_2b["Old_SVD_ExactEmpty"].mean()),
            "SD_primary": float(df_2b["Old_SVD_ExactEmpty"].std(ddof=1)),
            "Missed_or_FP": float(df_2b["Old_SVD_Sg_size"].mean()),
            "Extra_metric_name": "Avg_Superset_Rejected",
            "Extra_metric_val": 0.0,
        },
    ])
    return df_2a, df_2b, df_summary


# ==============================================================================
# STRESS TEST 3: Unequal n_k + Approximate Equality Phase Transition
# ==============================================================================
def _worker_st3(task: Tuple[int, int, float, np.random.SeedSequence]) -> dict:
    idx_t, r, tau, ss = task
    rng = np.random.default_rng(ss)
    L_chol = _G_L_CHOL
    n_vec = _G_PARAMS["n_vec"]
    K = _G_PARAMS["K"]
    w_vec = _G_PARAMS["w_vec"]
    p = _G_PARAMS["p"]
    u_profile = _G_PARAMS["u_profile"]
    seed = _G_PARAMS["seed"]

    X_list, y_list, beta_0_trues = [], [], []
    for k in range(K):
        nk = int(n_vec[k])
        Xk = rng.standard_normal((nk, p)) @ L_chol.T
        bk = np.zeros(p)
        bk[0] = 1.10 + tau * u_profile[k]
        bk[1] = 1.00
        bk[2] = -1.00
        bk[3 + (k % 5)] = 0.85 * (1 if k % 2 == 0 else -1)
        yk = Xk @ bk + rng.standard_normal(nk)
        X_list.append(Xk)
        y_list.append(yk)
        beta_0_trues.append(bk[0])

    beta_0_arr = np.array(beta_0_trues)
    res = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=seed + idx_t * 10000 + r).fit(X_list, y_list)
    in_sg = int(0 in res.S_g_hat)

    dshp_b0 = np.array([bk_hat[0] for bk_hat in res.beta_k_hats])
    mse_dshp = float(np.sum(w_vec * ((dshp_b0 - beta_0_arr) ** 2)))

    if 0 in res.local_theta_tilde:
        loc_b0 = res.local_theta_tilde[0]
        mse_local = float(np.sum(w_vec * ((loc_b0 - beta_0_arr) ** 2)))
    else:
        mse_local = np.nan

    if in_sg:
        pos0 = int(np.flatnonzero(res.S_g_hat == 0)[0])
        lo, hi = res.ci_ind[pos0]
        cov_bar = float(lo <= 1.10 <= hi)
        ci_len_0 = float(hi - lo)
    else:
        cov_bar = np.nan
        ci_len_0 = np.nan

    return {
        "tau_N": float(tau),
        "rep": r,
        "retained": float(in_sg),
        "dshp_coord0_mse": mse_dshp,
        "local_coord0_mse": mse_local,
        "pooled_ci_cov": cov_bar,
        "pooled_ci_len": ci_len_0,
        "Q_stat_0": float(res.Q_stats[0]) if 0 in res.Q_stats else np.nan,
    }


def run_stress_test_3_parallel(
    reps: int = 500,
    p: int = 250,
    tau_grid: Sequence[float] = (0.0, 0.015, 0.04, 0.08, 0.14, 0.24),
    seed: int = 202603,
    n_workers: int = 32,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    global _G_L_CHOL, _G_PARAMS
    n_vec = np.array([110, 130, 150, 175, 200, 220, 245, 270, 300, 330, 355, 380], dtype=int)
    K = int(n_vec.size)
    N = int(np.sum(n_vec))
    w_vec = n_vec / float(N)

    raw_u = np.linspace(-1.0, 1.0, K)
    raw_u = raw_u - np.sum(w_vec * raw_u)
    u_profile = raw_u / np.sqrt(np.sum(w_vec * (raw_u ** 2)))

    _G_L_CHOL = make_ar1_chol(p, rho=0.3)
    _G_PARAMS = {
        "n_vec": n_vec, "K": K, "w_vec": w_vec, "p": p,
        "u_profile": u_profile, "seed": seed,
    }

    tasks = []
    for idx_t, tau in enumerate(tau_grid):
        ss_list = np.random.SeedSequence(seed + idx_t * 100000).spawn(reps)
        for r in range(reps):
            tasks.append((idx_t, r, float(tau), ss_list[r]))

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        rows = pool.map(_worker_st3, tasks)

    raw_df = pd.DataFrame(rows)
    sum_rows = []
    for tau in tau_grid:
        sub = raw_df[np.isclose(raw_df["tau_N"], float(tau))]
        loc_vals = sub["local_coord0_mse"].dropna()
        cov_vals = sub["pooled_ci_cov"].dropna()
        sum_rows.append({
            "tau_N": float(tau),
            "reps": reps,
            "pool_retention_prob": float(sub["retained"].mean()),
            "dshp_coord0_mse_mean": float(sub["dshp_coord0_mse"].mean()),
            "dshp_coord0_mse_se": float(sub["dshp_coord0_mse"].std(ddof=1) / np.sqrt(len(sub))),
            "local_coord0_mse_mean": float(loc_vals.mean()) if len(loc_vals) > 0 else np.nan,
            "local_coord0_mse_se": float(loc_vals.std(ddof=1) / np.sqrt(len(loc_vals))) if len(loc_vals) > 1 else np.nan,
            "n_retained": int(len(cov_vals)),
            "pooled_ci_cov_when_retained": float(cov_vals.mean()) if len(cov_vals) > 0 else np.nan,
            "Q_stat_0_mean": float(sub["Q_stat_0"].dropna().mean()) if len(sub["Q_stat_0"].dropna()) > 0 else np.nan,
        })
    return raw_df, pd.DataFrame(sum_rows)


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    n_workers = 32
    t_all = time.time()
    timings = {}

    print("=" * 80)
    print("[0/4] Proposition 1 Exact Algebraic FWL Schur Identity (100 random seeds)")
    print("=" * 80)
    t0 = time.time()
    df_prop1 = run_prop1_multiseed(n_seeds=100, start_seed=42)
    df_prop1.to_csv(os.path.join(DATA_DIR, "prop1_verification_100seeds.csv"), index=False)
    timings["prop1_sec"] = time.time() - t0
    for col in [c for c in df_prop1.columns if c != "seed"]:
        print(f"  {col:28s}: max={df_prop1[col].max():.3e}, median={df_prop1[col].median():.3e}")
        assert df_prop1[col].max() < 1e-12

    print("\n" + "=" * 80)
    print("[1A/4] Stress Test 1 (p=300, R=500, 32 workers)")
    print("=" * 80)
    t0 = time.time()
    raw_st1_300, sum_st1_300 = run_stress_test_1_parallel(reps=500, p=300, n_workers=n_workers)
    raw_st1_300.to_csv(os.path.join(DATA_DIR, "stress_test_1_p300_raw.csv"), index=False)
    sum_st1_300.to_csv(os.path.join(DATA_DIR, "stress_test_1_p300_summary.csv"), index=False)
    timings["st1_p300_sec"] = time.time() - t0
    print(sum_st1_300.to_string(index=False))
    print(f"  Elapsed: {timings['st1_p300_sec']:.1f}s")

    print("\n" + "=" * 80)
    print("[1B/4] Stress Test 1 Full Paper Dimension (p=1000, R=500, 32 workers)")
    print("=" * 80)
    t0 = time.time()
    raw_st1_1000, sum_st1_1000 = run_stress_test_1_parallel(reps=500, p=1000, n_workers=n_workers)
    raw_st1_1000.to_csv(os.path.join(DATA_DIR, "stress_test_1_p1000_raw.csv"), index=False)
    sum_st1_1000.to_csv(os.path.join(DATA_DIR, "stress_test_1_p1000_summary.csv"), index=False)
    timings["st1_p1000_sec"] = time.time() - t0
    print(sum_st1_1000.to_string(index=False))
    print(f"  Elapsed: {timings['st1_p1000_sec']:.1f}s")

    print("\n" + "=" * 80)
    print("[2/4] Stress Test 2 (2A Wide Dynamic Range + 2B Proportional Scaling, p=300, R=500)")
    print("=" * 80)
    t0 = time.time()
    raw_st2a, raw_st2b, sum_st2 = run_stress_test_2_parallel(reps=500, p=300, n_workers=n_workers)
    raw_st2a.to_csv(os.path.join(DATA_DIR, "stress_test_2a_raw.csv"), index=False)
    raw_st2b.to_csv(os.path.join(DATA_DIR, "stress_test_2b_raw.csv"), index=False)
    sum_st2.to_csv(os.path.join(DATA_DIR, "stress_test_2_summary.csv"), index=False)
    timings["st2_sec"] = time.time() - t0
    print(sum_st2.to_string(index=False))
    print(f"  Elapsed: {timings['st2_sec']:.1f}s")

    print("\n" + "=" * 80)
    print("[3/4] Stress Test 3 (Unequal n_k + Approximate Equality Phase Transition, p=250, R=500 per tau)")
    print("=" * 80)
    t0 = time.time()
    raw_st3, sum_st3 = run_stress_test_3_parallel(reps=500, p=250, n_workers=n_workers)
    raw_st3.to_csv(os.path.join(DATA_DIR, "stress_test_3_raw.csv"), index=False)
    sum_st3.to_csv(os.path.join(DATA_DIR, "stress_test_3_summary.csv"), index=False)
    timings["st3_sec"] = time.time() - t0
    print(sum_st3.to_string(index=False))
    print(f"  Elapsed: {timings['st3_sec']:.1f}s")

    timings["total_sec"] = time.time() - t_all
    with open(os.path.join(DATA_DIR, "stress_timings.json"), "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)
    print(f"\nALL STRESS TESTS COMPLETED in {timings['total_sec']:.1f}s!")


if __name__ == "__main__":
    main()
