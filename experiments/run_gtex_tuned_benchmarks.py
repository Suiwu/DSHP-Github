#!/usr/bin/env python3
"""
Supplementary Experiment S4: Real GTEx Tuning, Full 8-Method Leakage-Free MOFA Benchmark,
and GTEx Demo RAB3A Sign-Flip Rejection Sweep:
  - S4A: Raw GTEx training-only SVD factor sensitivity (n_factors in {0, 1, 2, 3, 5, 10}, S=50)
         explaining p>>n out-of-sample projection overfitting vs MOFA.
  - S4B: Real GTEx MOFA Full 8-Method Donor-Grouped Leakage-Free Benchmark (S=100):
         New_DSHP_BIC, New_DSHP_GIC, Old_DSHP(alg), Local_ABESS, Local_LassoCV, Pooled_LassoCV, RME, MOLAR.
  - S4C: GTEx Demo RAB3A Sign-Flip Signal-Strength Sweep (gamma in {1.0, 1.5, 2.0, 2.5}, R=50 each)
         verifying 100% Cochran's Q rejection of sign-flipping RAB3A once it enters S_g_superset.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from typing import Dict, List, Set, Tuple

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
from scipy import stats
from sklearn.linear_model import LassoCV

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NEW_CODE_DIR = os.path.join(ROOT_DIR, "dshp")
OLD_CODE_DIR = os.path.join(ROOT_DIR, "baselines")
GTEX_DIR = os.environ.get("DSHP_GTEX_DIR", os.path.join(ROOT_DIR, "external_data", "GTEx"))
DATA_DIR = os.path.join(ROOT_DIR, "results")
sys.path.insert(0, NEW_CODE_DIR)
sys.path.insert(0, OLD_CODE_DIR)

from dshp_core import DSHP, fit_abess_gic
from dshp_gtex_pipeline import (
    GTEX_10_TISSUES_DEFAULT,
    LeakageFreeTissuePreprocessor,
    extract_gtex_donor_id,
    load_screened_gtex_dir,
)
from Code.alg import DSHP_algorithm
from Code.base1 import MOLAR, RME

_G_RAW_MATS: List[np.ndarray] = []
_G_DONOR_LISTS: List[List[str]] = []
_G_RESP_IDX: int = 0


# ==============================================================================
# S4A: Raw GTEx n_factors Sensitivity (S=50 donor-grouped splits)
# ==============================================================================
def _worker_s4a(task: Tuple[int, int, Set[str]]) -> dict | None:
    nf, s_idx, tr_set = task
    raw_mats = _G_RAW_MATS
    donor_lists = _G_DONOR_LISTS
    resp_idx = _G_RESP_IDX
    K = len(raw_mats)

    Xtr, ytr, Xte, yte = [], [], [], []
    for k in range(K):
        is_tr = np.array([d in tr_set for d in donor_lists[k]], dtype=bool)
        if is_tr.sum() < 25 or (~is_tr).sum() < 5:
            return None
        prep = LeakageFreeTissuePreprocessor(n_factors=nf)
        x1, y1 = prep.fit_transform(raw_mats[k][is_tr], resp_col_idx=resp_idx)
        x2, y2 = prep.transform(raw_mats[k][~is_tr], resp_col_idx=resp_idx)
        Xtr.append(x1); ytr.append(y1); Xte.append(x2); yte.append(y2)

    w = np.array([x.shape[0] for x in Xte], dtype=float)
    w /= w.sum()
    p_cur = Xtr[0].shape[1]

    fd_bic = DSHP(r_max=2, ic_type="bic", random_state=2026 + s_idx).fit(Xtr, ytr)
    mse_bic = float(sum(w[k] * np.mean((yte[k] - Xte[k] @ fd_bic.beta_k_hats[k]) ** 2) for k in range(K)))

    fd_gic = DSHP(r_max=2, ic_type="gic", random_state=2026 + s_idx).fit(Xtr, ytr)
    mse_gic = float(sum(w[k] * np.mean((yte[k] - Xte[k] @ fd_gic.beta_k_hats[k]) ** 2) for k in range(K)))

    mse_loc = float(sum(
        w[k] * np.mean((yte[k] - Xte[k] @ fit_abess_gic(Xtr[k], ytr[k], p_cur * K)[0]) ** 2)
        for k in range(K)
    ))
    return {
        "n_factors": nf, "split": s_idx,
        "Sg_bic": int(fd_bic.S_g_hat.size), "Sg_gic": int(fd_gic.S_g_hat.size),
        "MSE_DSHP_BIC": mse_bic, "MSE_DSHP_GIC": mse_gic, "MSE_Local_ABESS": mse_loc,
    }


# ==============================================================================
# S4B: Real GTEx MOFA Full 8-Method Donor-Grouped Benchmark (S=100)
# ==============================================================================
def _worker_s4b(task: Tuple[int, Set[str]]) -> dict | None:
    s_idx, tr_set = task
    raw_mats = _G_RAW_MATS
    donor_lists = _G_DONOR_LISTS
    resp_idx = _G_RESP_IDX
    K = len(raw_mats)

    Xtr, ytr, Xte, yte = [], [], [], []
    for k in range(K):
        is_tr = np.array([d in tr_set for d in donor_lists[k]], dtype=bool)
        if is_tr.sum() < 25 or (~is_tr).sum() < 5:
            return None
        prep = LeakageFreeTissuePreprocessor(n_factors=0)
        x1, y1 = prep.fit_transform(raw_mats[k][is_tr], resp_col_idx=resp_idx)
        x2, y2 = prep.transform(raw_mats[k][~is_tr], resp_col_idx=resp_idx)
        Xtr.append(x1); ytr.append(y1); Xte.append(x2); yte.append(y2)

    w = np.array([x.shape[0] for x in Xte], dtype=float)
    w /= w.sum()
    p_cur = Xtr[0].shape[1]

    def _eval(betas):
        mse = float(sum(w[k] * np.mean((yte[k] - Xte[k] @ betas[k]) ** 2) for k in range(K)))
        nnz = float(np.mean([int(np.sum(np.abs(b) > 1e-8)) for b in betas]))
        return mse, nnz

    out = {"split": s_idx}

    # 1. New DSHP (BIC)
    fd_bic = DSHP(r_max=2, ic_type="bic", random_state=2026 + s_idx).fit(Xtr, ytr)
    out["MSE_New_DSHP_BIC"], out["NNZ_New_DSHP_BIC"] = _eval(fd_bic.beta_k_hats)

    # 2. New DSHP (GIC)
    fd_gic = DSHP(r_max=2, ic_type="gic", random_state=2026 + s_idx).fit(Xtr, ytr)
    out["MSE_New_DSHP_GIC"], out["NNZ_New_DSHP_GIC"] = _eval(fd_gic.beta_k_hats)

    # 3. Local ABESS
    b_loc_ab = [fit_abess_gic(Xtr[k], ytr[k], p_cur * K)[0] for k in range(K)]
    out["MSE_Local_ABESS"], out["NNZ_Local_ABESS"] = _eval(b_loc_ab)

    # 4. Local Lasso (5-fold CV over high-dim log grid bracketing CV optimum)
    grid_loc = np.geomspace(0.50, 0.02, 16)
    b_loc_l = []
    for k in range(K):
        m = LassoCV(cv=5, fit_intercept=False, alphas=grid_loc, max_iter=1500, tol=1e-3)
        m.fit(Xtr[k], ytr[k])
        b_loc_l.append(m.coef_)
    out["MSE_Local_LassoCV"], out["NNZ_Local_LassoCV"] = _eval(b_loc_l)

    # 5. Pooled Lasso (5-fold CV over high-dim log grid bracketing CV optimum)
    grid_pool = np.geomspace(0.45, 0.015, 16)
    Xp = np.vstack(Xtr); yp = np.concatenate(ytr)
    mp_l = LassoCV(cv=5, fit_intercept=False, alphas=grid_pool, max_iter=1500, tol=1e-3)
    mp_l.fit(Xp, yp)
    out["MSE_Pooled_LassoCV"], out["NNZ_Pooled_LassoCV"] = _eval([mp_l.coef_] * K)

    # 6. RME & 7. MOLAR (using standard high-dim lam scale matching code/Real Data/GTEx)
    b_rme = RME(Xtr, ytr, lam1=0.10, lam2=0.10)
    out["MSE_RME"], out["NNZ_RME"] = _eval(b_rme)

    b_molar = MOLAR(Xtr, ytr, lam_1=0.10, lam_2=0.10)
    out["MSE_MOLAR"], out["NNZ_MOLAR"] = _eval(b_molar)

    # 8. Old DSHP (code/Real Data/GTEx/GTEx.ipynb settings: global_num=4, scad, scope='all')
    old_res = DSHP_algorithm(
        Xtr, ytr, alpha_local=0.05, alpha_d=0.05, init="lasso",
        structure_method="global_num", global_num=4,
        heterogeneity_method="scad", scope="all", proj="local", verbose=False,
    )
    out["MSE_Old_DSHP"], out["NNZ_Old_DSHP"] = _eval(old_res["beta_final_list"])
    return out


# ==============================================================================
# S4C: GTEx Demo RAB3A Sign-Flip Rejection Sweep (gamma in {1.0, 1.5, 2.0, 2.5}, R=50)
# ==============================================================================
def _worker_s4c(task: Tuple[float, int, np.random.SeedSequence]) -> dict:
    gamma, r, ss = task
    rng = np.random.default_rng(ss)
    p_predictors = 240
    n_donors_pool = 550
    donor_pool = [f"GTEX-{11000 + d:05d}-001-SM-DEMO" for d in range(n_donors_pool)]
    donor_latent_noise = {extract_gtex_donor_id(b): rng.normal(scale=0.55) for b in donor_pool}
    donor_latent_x = {extract_gtex_donor_id(b): rng.normal(scale=0.45, size=3) for b in donor_pool}

    X_list, y_list, donor_lists = [], [], []
    for k, (t_name, nk) in enumerate(GTEX_10_TISSUES_DEFAULT):
        sampled = rng.choice(donor_pool, size=nk, replace=False).tolist()
        d_ids = [extract_gtex_donor_id(b) for b in sampled]
        Xk = rng.normal(size=(nk, p_predictors))
        for i_row, did in enumerate(d_ids):
            Xk[i_row, :3] += donor_latent_x[did]
        for j in range(1, p_predictors):
            Xk[:, j] = 0.25 * Xk[:, j - 1] + np.sqrt(1.0 - 0.25 ** 2) * Xk[:, j]
        beta_k = np.zeros(p_predictors)
        beta_k[0] = 0.24; beta_k[1] = 0.19; beta_k[2] = 0.21
        if t_name == "Heart - Atrial Appendage":
            beta_k[3] = +0.34 * gamma
        elif t_name == "Heart - Left Ventricle":
            beta_k[3] = +0.03 * gamma
        else:
            beta_k[3] = -0.15 * gamma
        beta_k[4 + 2 * k] = 0.26
        beta_k[4 + 2 * k + 1] = -0.22
        eps_k = np.array([donor_latent_noise[did] for did in d_ids]) + rng.normal(scale=0.75, size=nk)
        yk = Xk @ beta_k + eps_k

        # Standardize within tissue
        Xk = (Xk - Xk.mean(axis=0)) / np.maximum(Xk.std(axis=0, ddof=1), 1e-8)
        yk = (yk - yk.mean()) / max(yk.std(ddof=1), 1e-8)
        X_list.append(Xk); y_list.append(yk); donor_lists.append(d_ids)

    res = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=2026 + r).fit(X_list, y_list, donor_ids_list=donor_lists)
    rab3a_in_superset = int(3 in res.S_g_superset)
    rab3a_in_sg = int(3 in res.S_g_hat)
    rab3a_in_u = int(3 in res.U_hat)
    common_exact = int(set(res.S_g_hat.tolist()) == {0, 1, 2})
    se_infl = float(np.mean(res.se_clu / np.maximum(res.se_ind, 1e-12))) if res.S_g_hat.size > 0 else np.nan
    return {
        "rab3a_scale": gamma, "rep": r,
        "rab3a_in_superset": rab3a_in_superset,
        "rab3a_rejected_into_U": rab3a_in_u,
        "rab3a_falsely_in_Sg": rab3a_in_sg,
        "common_3genes_exact": common_exact,
        "rab3a_Q": float(res.Q_stats[3]) if 3 in res.Q_stats else np.nan,
        "mean_SE_inflation": se_infl,
    }


def main() -> None:
    global _G_RAW_MATS, _G_DONOR_LISTS, _G_RESP_IDX
    skip_s4a = "--skip-s4a" in sys.argv
    os.makedirs(DATA_DIR, exist_ok=True)
    n_workers = 32
    ctx = mp.get_context("fork")
    timings = {}

    # --- S4A ---
    if not skip_s4a:
        print("=" * 80)
        print("[S4A] Raw GTEx Training-Only SVD Factor Sensitivity (n_factors in {0,1,2,3,5,10}, S=50)")
        print("=" * 80)
        t0 = time.time()
        tissues_r, mats_r, donors_r, genes_r, resp_r = load_screened_gtex_dir(GTEX_DIR, response_gene="GNG7", use_mofa=False)
        all_d = sorted({d for dl in donors_r for d in dl})
        rng = np.random.default_rng(2026 + 100)
        splits_50 = []
        for s_idx in range(50):
            perm = rng.permutation(all_d)
            splits_50.append((s_idx, set(perm[:int(round(0.80 * len(all_d)))].tolist())))

        _G_RAW_MATS = mats_r
        _G_DONOR_LISTS = donors_r
        _G_RESP_IDX = resp_r

        tasks_4a = [(nf, s_idx, tr_set) for nf in (0, 1, 2, 3, 5, 10) for (s_idx, tr_set) in splits_50]
        with ctx.Pool(processes=n_workers) as pool:
            rows_4a = [r for r in pool.map(_worker_s4a, tasks_4a) if r is not None]
        df_4a_raw = pd.DataFrame(rows_4a)
        df_4a_sum = df_4a_raw.groupby("n_factors").agg(
            splits=("split", "count"),
            Sg_bic_mean=("Sg_bic", "mean"),
            DSHP_BIC_mean=("MSE_DSHP_BIC", "mean"),
            DSHP_BIC_median=("MSE_DSHP_BIC", "median"),
            DSHP_BIC_p90=("MSE_DSHP_BIC", lambda x: np.quantile(x, 0.90)),
            DSHP_GIC_mean=("MSE_DSHP_GIC", "mean"),
            DSHP_GIC_median=("MSE_DSHP_GIC", "median"),
            Local_ABESS_mean=("MSE_Local_ABESS", "mean"),
            Local_ABESS_median=("MSE_Local_ABESS", "median"),
        ).reset_index()
        df_4a_raw.to_csv(os.path.join(DATA_DIR, "exp_s4a_gtex_nfactors_raw.csv"), index=False)
        df_4a_sum.to_csv(os.path.join(DATA_DIR, "exp_s4a_gtex_nfactors_summary.csv"), index=False)
        timings["s4a_sec"] = time.time() - t0
        print(df_4a_sum.to_string(index=False))
        print(f"  Elapsed: {timings['s4a_sec']:.1f}s")
    else:
        print("[S4A] Skipped (--skip-s4a; already persisted in gemini/data/exp_s4a_gtex_nfactors_*.csv)")

    # --- S4B ---
    print("\n" + "=" * 80)
    print("[S4B] Real GTEx MOFA Full 8-Method Donor-Grouped Benchmark (S=100 splits)")
    print("=" * 80)
    t0 = time.time()
    tissues_m, mats_m, donors_m, genes_m, resp_m = load_screened_gtex_dir(GTEX_DIR, response_gene="GNG7", use_mofa=True)
    all_dm = sorted({d for dl in donors_m for d in dl})
    rng_m = np.random.default_rng(2026 + 100)
    tasks_4b = []
    for s_idx in range(100):
        perm = rng_m.permutation(all_dm)
        tasks_4b.append((s_idx, set(perm[:int(round(0.80 * len(all_dm)))].tolist())))

    _G_RAW_MATS = mats_m
    _G_DONOR_LISTS = donors_m
    _G_RESP_IDX = resp_m

    with ctx.Pool(processes=n_workers) as pool:
        rows_4b = [r for r in pool.map(_worker_s4b, tasks_4b) if r is not None]
    df_4b_raw = pd.DataFrame(rows_4b).sort_values("split").reset_index(drop=True)
    df_4b_raw.to_csv(os.path.join(DATA_DIR, "exp_s4b_gtex_mofa_8methods_raw.csv"), index=False)

    methods_4b = ["New_DSHP_BIC", "New_DSHP_GIC", "Local_ABESS", "Local_LassoCV", "Pooled_LassoCV", "RME", "MOLAR", "Old_DSHP"]
    ref = df_4b_raw["MSE_New_DSHP_BIC"].values
    sum_4b = []
    for m in methods_4b:
        vals = df_4b_raw[f"MSE_{m}"].values
        nnz = df_4b_raw[f"NNZ_{m}"].values
        diff = ref - vals
        wp = float(stats.wilcoxon(diff).pvalue) if np.any(np.abs(diff) > 1e-15) else np.nan
        sum_4b.append({
            "Method": m,
            "splits": len(vals),
            "Test_MSE_mean": float(np.mean(vals)),
            "Test_MSE_sd": float(np.std(vals, ddof=1)),
            "Test_MSE_median": float(np.median(vals)),
            "Avg_Selected_Genes": float(np.mean(nnz)),
            "Diff_DSHP_BIC_minus_Method": float(np.mean(diff)),
            "DSHP_BIC_WinRate": float(np.mean(diff < 0)),
            "Wilcoxon_p_vs_DSHP_BIC": wp,
        })
    df_4b_sum = pd.DataFrame(sum_4b)
    df_4b_sum.to_csv(os.path.join(DATA_DIR, "exp_s4b_gtex_mofa_8methods_summary.csv"), index=False)
    timings["s4b_sec"] = time.time() - t0
    print(df_4b_sum.to_string(index=False))
    print(f"  Elapsed: {timings['s4b_sec']:.1f}s")

    # --- S4C ---
    print("\n" + "=" * 80)
    print("[S4C] GTEx Demo RAB3A Sign-Flip Rejection Sweep (gamma in {1.0, 1.5, 2.0, 2.5}, R=50)")
    print("=" * 80)
    t0 = time.time()
    tasks_4c = []
    for idx_g, g in enumerate((1.0, 1.5, 2.0, 2.5)):
        ss_list = np.random.SeedSequence(71000 + idx_g * 1000).spawn(50)
        for r in range(50):
            tasks_4c.append((g, r, ss_list[r]))
    with ctx.Pool(processes=n_workers) as pool:
        rows_4c = pool.map(_worker_s4c, tasks_4c)
    df_4c_raw = pd.DataFrame(rows_4c)
    df_4c_sum = df_4c_raw.groupby("rab3a_scale").agg(
        reps=("rep", "count"),
        RAB3A_Enter_Superset_Rate=("rab3a_in_superset", "mean"),
        RAB3A_Rejected_into_U_Rate=("rab3a_rejected_into_U", "mean"),
        RAB3A_False_Inclusion_Rate=("rab3a_falsely_in_Sg", "mean"),
        Common_3Genes_Exact_Rate=("common_3genes_exact", "mean"),
        RAB3A_Q_mean_when_entered=("rab3a_Q", "mean"),
        Mean_SE_Inflation=("mean_SE_inflation", "mean"),
    ).reset_index()
    df_4c_raw.to_csv(os.path.join(DATA_DIR, "exp_s4c_rab3a_sweep_raw.csv"), index=False)
    df_4c_sum.to_csv(os.path.join(DATA_DIR, "exp_s4c_rab3a_sweep_summary.csv"), index=False)
    timings["s4c_sec"] = time.time() - t0
    print(df_4c_sum.to_string(index=False))
    print(f"  Elapsed: {timings['s4c_sec']:.1f}s")

    with open(os.path.join(DATA_DIR, "exp_s4_timings.json"), "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)
    print("\nEXP S4 COMPLETED!")


if __name__ == "__main__":
    main()
