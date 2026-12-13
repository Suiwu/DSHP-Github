#!/usr/bin/env python3
"""
Phase 3 Track A (Task 1 — Exp C1, P0):
Raw Unadjusted GTEx Stage-4 Shrinkage/Robust Refinement x Common Raw Input Scale
x Additive Extreme-Tail (|y_std| > 5) Decomposition.

Imports core modules strictly from dshp/
and enforces single-threaded BLAS across 100 multiprocessing workers.

Datasets (5 configurations x S=100 donor-grouped 80/20 splits, exact seed=2126):
  - screened_f0, screened_f1, screened_f3, screened_f5 (N=2,287, D=506, p=5,999)
  - top10_f3 (N=3,026, D=545, p=5,999)

Methods (8 total; DSHP variants share identical Stages 1-3b with abess_mode='warm'
and strictly enforce delta_{k, S_g_hat} == 0):
  1. DSHP_S4_L0GIC       : Native Stage-4 L0-GIC
  2. DSHP_S4_LassoCV     : 3-fold CV Lasso on complement S_g_hat^c
  3. DSHP_S4_ElasticNetCV: 3-fold CV ElasticNet (l1_ratio in {0.2, 0.5, 0.8}) on S_g_hat^c
  4. DSHP_S4_RidgeCV     : Exact dual Gram LOOCV/GCV Ridge (25 log-spaced alphas in [1, 1e5]) on S_g_hat^c
  5. DSHP_S4_HuberCV_L2  : Exact Representer-Theorem 3-fold CV L2-Huber (alpha in geomspace(10, 1e4, 6)) on S_g_hat^c
  6. Local_ElasticNetCV  : Per-tissue 3-fold CV ElasticNet baseline
  7. Pooled_Lasso_Fixed  : Fixed-lambda Pooled Lasso (lam = 1.2 * sqrt(log(p) / N_train))
  8. Pooled_LassoCV      : 3-fold CV Pooled Lasso

Outputs:
  - results/exp_c1_gtex_raw_stage4_raw.csv
  - results/exp_c1_gtex_raw_stage4_summary.csv
  - results/exp_c1_gtex_raw_stage4_tail.csv
"""

from __future__ import annotations

import argparse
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
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[env_var] = "1"

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LassoCV, RidgeCV
from sklearn.model_selection import KFold

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UNIFIED_DIR = os.path.join(ROOT_DIR, "dshp")
GTEX_DIR = os.environ.get("DSHP_GTEX_DIR", os.path.join(ROOT_DIR, "external_data", "GTEx"))
DATA_DIR = os.path.join(ROOT_DIR, "results")
sys.path.insert(0, UNIFIED_DIR)

from dshp_core import DSHP, _soft_threshold_lasso
from dshp_gtex_pipeline import (
    LeakageFreeTissuePreprocessor,
    load_real_ucsc_xena_gtex,
    load_screened_gtex_dir,
)

METHODS = [
    "DSHP_S4_L0GIC",
    "DSHP_S4_LassoCV",
    "DSHP_S4_ElasticNetCV",
    "DSHP_S4_RidgeCV",
    "DSHP_S4_HuberCV_L2",
    "Local_ElasticNetCV",
    "Pooled_Lasso_Fixed",
    "Pooled_LassoCV",
]

L1_GRID = np.geomspace(0.60, 0.03, 12)
RIDGE_GRID = np.geomspace(1.0, 1.0e5, 25)
HUBER_GRID = np.geomspace(10.0, 1.0e4, 6)
N_WORKERS = 100


def _representer_basis(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Representer-Theorem reduction for strictly L2-regularized objectives when p >> n:
    Returns (X_red [n x r], V [p x r]) with V^T V = I_r and X_red @ V^T == X to machine precision,
    so ||V z||_2 == ||z||_2 and minimizing L(y, X w) + alpha ||w||_2^2 in R^p is 100% identical
    to minimizing L(y, X_red z) + alpha ||z||_2^2 in R^r (r <= n).
    """
    G = X @ X.T
    eigvals, U = np.linalg.eigh(G)
    max_ev = float(eigvals[-1]) if eigvals.size > 0 else 0.0
    if max_ev <= 1e-18:
        return np.zeros((X.shape[0], 0), dtype=float), np.zeros((X.shape[1], 0), dtype=float)
    pos = eigvals > (1e-12 * max(1.0, max_ev))
    s_vals = np.sqrt(eigvals[pos])
    U_pos = U[:, pos]
    V = X.T @ (U_pos / s_vals[np.newaxis, :])
    X_red = U_pos * s_vals[np.newaxis, :]
    return X_red, V


def _fit_huber_l2_cv(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """
    3-fold CV L2-penalized HuberRegressor (fit_intercept=False, max_iter=300)
    over alpha in geomspace(10, 1e4, 6), accelerated identically via exact Representer basis.
    """
    n, p = X.shape
    if p == 0 or float(np.dot(y, y)) <= 1e-15:
        return np.zeros(p, dtype=float)

    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
    cv_losses = np.zeros(HUBER_GRID.size, dtype=float)
    eps_h = 1.35

    for tr_idx, val_idx in kf.split(X):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        X_red_tr, V_tr = _representer_basis(X_tr)
        if X_red_tr.shape[1] == 0:
            continue
        X_red_val = X_val @ V_tr
        for idx_a, alpha_val in enumerate(HUBER_GRID):
            try:
                m = HuberRegressor(alpha=float(alpha_val), epsilon=eps_h, fit_intercept=False, max_iter=300)
                m.fit(X_red_tr, y_tr)
                err = np.abs(y_val - X_red_val @ m.coef_)
                # Evaluate validation Huber loss (robust to single validation outlier)
                loss = np.where(err <= eps_h, 0.5 * (err ** 2), eps_h * (err - 0.5 * eps_h))
                cv_losses[idx_a] += float(np.mean(loss))
            except Exception:
                cv_losses[idx_a] += 1e18

    best_alpha = float(HUBER_GRID[int(np.argmin(cv_losses))])
    X_red_full, V_full = _representer_basis(X)
    if X_red_full.shape[1] == 0:
        return np.zeros(p, dtype=float)
    try:
        m_full = HuberRegressor(alpha=best_alpha, epsilon=eps_h, fit_intercept=False, max_iter=300)
        m_full.fit(X_red_full, y)
        return V_full @ np.asarray(m_full.coef_, dtype=float)
    except Exception:
        # Fallback to exact L2 Ridge at best_alpha if L-BFGS fails on extreme fold
        z_ridge = np.linalg.solve(
            X_red_full.T @ X_red_full + best_alpha * np.eye(X_red_full.shape[1]),
            X_red_full.T @ y,
        )
        return V_full @ z_ridge


def _fit_ridge_cv_dual(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact LOOCV/GCV RidgeCV via Representer basis over geomspace(1, 1e5, 25)."""
    n, p = X.shape
    if p == 0 or float(np.dot(y, y)) <= 1e-15:
        return np.zeros(p, dtype=float)
    X_red, V = _representer_basis(X)
    if X_red.shape[1] == 0:
        return np.zeros(p, dtype=float)
    rc = RidgeCV(alphas=RIDGE_GRID, fit_intercept=False)
    rc.fit(X_red, y)
    return V @ np.asarray(rc.coef_, dtype=float)


def nadeau_bengio_stats(lhs: np.ndarray, rhs: np.ndarray, ratio: float = 0.25) -> Dict[str, float]:
    diff = np.asarray(lhs, dtype=float) - np.asarray(rhs, dtype=float)
    S = int(diff.size)
    m_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if S > 1 else np.nan
    med_d = float(np.median(diff))
    wins = int(np.sum(diff < -1e-10))
    ties = int(np.sum(np.abs(diff) <= 1e-10))
    losses = int(np.sum(diff > 1e-10))
    if S < 2 or sd_d <= 1e-15 or np.isnan(sd_d):
        nb_se = 0.0 if sd_d <= 1e-15 else np.nan
        nb_t = 0.0 if sd_d <= 1e-15 else np.nan
        nb_p = 1.0 if sd_d <= 1e-15 else np.nan
    else:
        nb_se = float(np.sqrt((1.0 / float(S) + ratio) * (sd_d ** 2)))
        nb_t = float(m_d / nb_se)
        nb_p = float(2.0 * stats.t.sf(abs(nb_t), df=S - 1))
    return {
        "diff_mean": m_d,
        "diff_median": med_d,
        "nb_se": nb_se,
        "nb_t": nb_t,
        "nb_p": nb_p,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


# Shared read-only datasets across forked workers (Linux COW)
_G_DATASETS: Dict[str, Tuple[List[np.ndarray], List[List[str]], int]] = {}


def _worker_c1(task: Tuple[str, str, int, int, Set[str]]) -> List[dict] | None:
    cfg_name, ds_key, nf, s_idx, tr_set = task
    raw_mats, donor_lists, resp_idx = _G_DATASETS[ds_key]
    K = len(raw_mats)

    Xtr, ytr, Xte, yte, scales = [], [], [], [], []
    for k in range(K):
        is_tr = np.array([d in tr_set for d in donor_lists[k]], dtype=bool)
        if np.sum(is_tr) < 25 or np.sum(~is_tr) < 5:
            return None
        prep = LeakageFreeTissuePreprocessor(n_factors=nf)
        x1, y1 = prep.fit_transform(raw_mats[k][is_tr], resp_col_idx=resp_idx)
        x2, y2 = prep.transform(raw_mats[k][~is_tr], resp_col_idx=resp_idx)
        scale_k = float(prep.sd_raw_[resp_idx]) * float(prep.y_sd_)
        Xtr.append(x1)
        ytr.append(y1)
        Xte.append(x2)
        yte.append(y2)
        scales.append(scale_k)

    p = Xtr[0].shape[1]
    N_te_split = int(sum(y.shape[0] for y in yte))
    tail_masks = [np.abs(y) > 5.0 for y in yte]
    n_tail_split = int(sum(int(np.sum(m)) for m in tail_masks))
    max_abs_y_std = float(max(float(np.max(np.abs(y))) for y in yte))

    zero_sse_std = float(sum(float(np.sum(y ** 2)) for y in yte))
    zero_sse_inp = float(sum((scales[k] ** 2) * float(np.sum(yte[k] ** 2)) for k in range(K)))
    zero_mse_std = zero_sse_std / float(N_te_split)
    zero_mse_inp = zero_sse_inp / float(N_te_split)

    # 1. Shared Stages 1-3b via Unified DSHP (abess_mode="warm")
    fit_base = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=2026 + s_idx, abess_mode="warm").fit(Xtr, ytr)
    S_g_hat = fit_base.S_g_hat
    beta_g = fit_base.beta_g_hat
    sg_size = int(S_g_hat.size)

    mask_c = np.ones(p, dtype=bool)
    if sg_size > 0:
        mask_c[S_g_hat] = False
    idx_c = np.flatnonzero(mask_c)

    betas_by_method: Dict[str, List[np.ndarray]] = {
        "DSHP_S4_L0GIC": fit_base.beta_k_hats,
        "DSHP_S4_LassoCV": [],
        "DSHP_S4_ElasticNetCV": [],
        "DSHP_S4_RidgeCV": [],
        "DSHP_S4_HuberCV_L2": [],
        "Local_ElasticNetCV": [],
    }

    for k in range(K):
        rk = ytr[k] - (Xtr[k][:, S_g_hat] @ beta_g[S_g_hat] if sg_size > 0 else 0.0)
        Xc = Xtr[k][:, idx_c]

        # Stage-4 LassoCV
        ml = LassoCV(
            alphas=L1_GRID, cv=3, fit_intercept=False, max_iter=1000, tol=2e-3, random_state=2026 + s_idx + k
        ).fit(Xc, rk)
        dk = np.zeros(p, dtype=float)
        dk[idx_c] = ml.coef_
        betas_by_method["DSHP_S4_LassoCV"].append(beta_g + dk)

        # Stage-4 ElasticNetCV
        me = ElasticNetCV(
            l1_ratio=[0.2, 0.5, 0.8], alphas=L1_GRID, cv=3, fit_intercept=False,
            max_iter=1000, tol=2e-3, random_state=2026 + s_idx + k,
        ).fit(Xc, rk)
        dk_en = np.zeros(p, dtype=float)
        dk_en[idx_c] = me.coef_
        betas_by_method["DSHP_S4_ElasticNetCV"].append(beta_g + dk_en)

        # Stage-4 RidgeCV (exact dual LOOCV/GCV)
        w_ridge = _fit_ridge_cv_dual(Xc, rk)
        dk = np.zeros(p, dtype=float)
        dk[idx_c] = w_ridge
        betas_by_method["DSHP_S4_RidgeCV"].append(beta_g + dk)

        # Stage-4 HuberCV-L2 (exact Representer 3-fold CV)
        w_huber = _fit_huber_l2_cv(Xc, rk, seed=2026 + s_idx * 17 + k)
        dk = np.zeros(p, dtype=float)
        dk[idx_c] = w_huber
        betas_by_method["DSHP_S4_HuberCV_L2"].append(beta_g + dk)

        # Local ElasticNetCV baseline (exact reuse when sg_size == 0 since Xc == Xtr[k] and rk == ytr[k])
        if sg_size == 0:
            betas_by_method["Local_ElasticNetCV"].append(dk_en.copy())
        else:
            me_loc = ElasticNetCV(
                l1_ratio=[0.2, 0.5, 0.8], alphas=L1_GRID, cv=3, fit_intercept=False,
                max_iter=1000, tol=2e-3, random_state=2026 + s_idx + k,
            ).fit(Xtr[k], ytr[k])
            betas_by_method["Local_ElasticNetCV"].append(np.asarray(me_loc.coef_, dtype=float))

    # Pooled baselines
    X_pool = np.vstack(Xtr)
    y_pool = np.concatenate(ytr)
    lam_fixed = 1.2 * np.sqrt(np.log(max(p, 3)) / float(X_pool.shape[0]))
    b_pool_fixed = _soft_threshold_lasso(X_pool, y_pool, lam=lam_fixed)
    betas_by_method["Pooled_Lasso_Fixed"] = [b_pool_fixed] * K

    mp_cv = LassoCV(
        alphas=L1_GRID, cv=3, fit_intercept=False, max_iter=1000, tol=2e-3, random_state=2026 + s_idx
    ).fit(X_pool, y_pool)
    betas_by_method["Pooled_LassoCV"] = [np.asarray(mp_cv.coef_, dtype=float)] * K

    rows = []
    for m_name in METHODS:
        betas = betas_by_method[m_name]
        # Verify strict decomposition consistency on DSHP variants
        if m_name.startswith("DSHP_") and sg_size > 0:
            spread = float(np.max(np.ptp(np.vstack(betas)[:, S_g_hat], axis=0)))
            assert spread < 1e-13, f"Decomposition consistency violated on {m_name}: {spread}"

        sse_std_tot, sse_std_tail, sse_std_norm = 0.0, 0.0, 0.0
        sse_inp_tot, sse_inp_tail, sse_inp_norm = 0.0, 0.0, 0.0
        sae_std_tot, sae_inp_tot = 0.0, 0.0
        max_pred_std = 0.0

        for k in range(K):
            yhat_k = Xte[k] @ betas[k]
            if yhat_k.size > 0:
                max_pred_std = max(max_pred_std, float(np.max(np.abs(yhat_k))))
            e_std = yte[k] - yhat_k
            e_inp = scales[k] * e_std
            tm = tail_masks[k]

            sq_std = e_std ** 2
            sq_inp = e_inp ** 2

            sse_std_tot += float(np.sum(sq_std))
            sse_std_tail += float(np.sum(sq_std[tm]))
            sse_std_norm += float(np.sum(sq_std[~tm]))

            sse_inp_tot += float(np.sum(sq_inp))
            sse_inp_tail += float(np.sum(sq_inp[tm]))
            sse_inp_norm += float(np.sum(sq_inp[~tm]))

            sae_std_tot += float(np.sum(np.abs(e_std)))
            sae_inp_tot += float(np.sum(np.abs(e_inp)))

        nnz_avg = float(np.mean([int(np.sum(np.abs(b) > 1e-6)) for b in betas]))
        rows.append({
            "config": cfg_name,
            "n_factors": nf,
            "split": s_idx,
            "method": m_name,
            "n_te": N_te_split,
            "n_tail": n_tail_split,
            "max_abs_y_std": max_abs_y_std,
            "sg_size": sg_size,
            "nnz_avg": nnz_avg,
            "max_pred_std": max_pred_std,
            "zero_mse_std": zero_mse_std,
            "zero_mse_inp": zero_mse_inp,
            "mse_std": sse_std_tot / float(N_te_split),
            "mse_std_tail_part": sse_std_tail / float(N_te_split),
            "mse_std_norm_part": sse_std_norm / float(N_te_split),
            "mae_std": sae_std_tot / float(N_te_split),
            "mse_inp": sse_inp_tot / float(N_te_split),
            "mse_inp_tail_part": sse_inp_tail / float(N_te_split),
            "mse_inp_norm_part": sse_inp_norm / float(N_te_split),
            "mae_inp": sae_inp_tot / float(N_te_split),
            "sse_std_tot": sse_std_tot,
            "sse_std_tail": sse_std_tail,
            "sse_inp_tot": sse_inp_tot,
            "sse_inp_tail": sse_inp_tail,
        })
    return rows


def main() -> None:
    global _G_DATASETS
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-one", action="store_true", help="Benchmark 1 split of screened_f0 and exit.")
    parser.add_argument("--workers", type=int, default=N_WORKERS, help="Number of single-threaded workers.")
    args = parser.parse_args()
    n_workers = int(args.workers)
    t_start = time.time()

    # Load datasets once
    print("[Exp C1] Loading Screened GTEx (variance >= 75, top 10 tissues)...", flush=True)
    t_scr, mats_scr, donors_scr, genes_scr, resp_scr = load_screened_gtex_dir(
        GTEX_DIR, response_gene="GNG7", use_mofa=False
    )
    print(f"  Screened: K={len(t_scr)}, N={sum(m.shape[0] for m in mats_scr)}, D={len({d for dl in donors_scr for d in dl})}", flush=True)

    if args.smoke_one:
        _G_DATASETS = {"scr": (mats_scr, donors_scr, resp_scr)}
        all_unique_d = sorted({d for dl in donors_scr for d in dl})
        rng = np.random.default_rng(2026 + 100)
        perm = rng.permutation(all_unique_d)
        n_tr_d = int(round(0.80 * len(all_unique_d)))
        t0 = time.time()
        res_one = _worker_c1(("screened_f0", "scr", 0, 0, set(perm[:n_tr_d].tolist())))
        dt = time.time() - t0
        print(f"[Smoke] screened_f0 split 0 finished in {dt:.2f}s (rows={len(res_one) if res_one else 0})", flush=True)
        return

    print("[Exp C1] Loading Top-10 Sample-Count GTEx (load_real_ucsc_xena_gtex CSV mode)...", flush=True)
    t_top, mats_top, donors_top, genes_top, resp_top = load_real_ucsc_xena_gtex(
        os.path.join(GTEX_DIR, "genetype_screened.csv"),
        os.path.join(GTEX_DIR, "phenotype_aligned.csv"),
        response_gene="ENSG00000176533.12",
    )
    print(f"  Top-10  : K={len(t_top)}, N={sum(m.shape[0] for m in mats_top)}, D={len({d for dl in donors_top for d in dl})}", flush=True)

    _G_DATASETS = {
        "scr": (mats_scr, donors_scr, resp_scr),
        "top": (mats_top, donors_top, resp_top),
    }

    configs = [
        ("screened_f0", "scr", donors_scr, 0),
        ("screened_f1", "scr", donors_scr, 1),
        ("screened_f3", "scr", donors_scr, 3),
        ("screened_f5", "scr", donors_scr, 5),
        ("top10_f3",    "top", donors_top, 3),
    ]

    all_tasks: List[Tuple[str, str, int, int, Set[str]]] = []
    for cfg_name, ds_key, donors, nf in configs:
        all_unique_d = sorted({d for dl in donors for d in dl})
        rng = np.random.default_rng(2026 + 100)  # Exact seed 2126 per configuration
        for s_idx in range(100):
            perm = rng.permutation(all_unique_d)
            n_tr_d = int(round(0.80 * len(all_unique_d)))
            all_tasks.append((cfg_name, ds_key, nf, s_idx, set(perm[:n_tr_d].tolist())))

    t_pool = time.time()
    print(
        f"\n[Exp C1] Dispatching all {len(all_tasks)} tasks (5 configs x 100 splits) across {n_workers} single-threaded workers...",
        flush=True,
    )
    ctx = mp.get_context("fork")
    all_raw_rows: List[dict] = []
    with ctx.Pool(processes=n_workers) as pool:
        for done_cnt, res in enumerate(pool.imap_unordered(_worker_c1, all_tasks, chunksize=1), start=1):
            if res is not None:
                all_raw_rows.extend(res)
            if done_cnt % 50 == 0 or done_cnt == len(all_tasks):
                print(
                    f"  [Progress] {done_cnt}/{len(all_tasks)} splits completed ({time.time() - t_pool:.1f}s pool elapsed)",
                    flush=True,
                )

    raw_df_tmp = pd.DataFrame(all_raw_rows)
    for cfg_name, _, _, nf in configs:
        df_c = raw_df_tmp[raw_df_tmp["config"] == cfg_name]
        n_valid = df_c["split"].nunique()
        print(f"\n  Summary {cfg_name} ({n_valid} valid splits):", flush=True)
        for m in ("DSHP_S4_L0GIC", "DSHP_S4_ElasticNetCV", "DSHP_S4_RidgeCV", "DSHP_S4_HuberCV_L2", "Pooled_Lasso_Fixed", "Pooled_LassoCV"):
            sub_m = df_c[df_c["method"] == m]
            print(
                f"    {m:22s} | Input MSE={sub_m['mse_inp'].mean():.4f} (Med {sub_m['mse_inp'].median():.4f}, MAE {sub_m['mae_inp'].mean():.4f}) "
                f"| Std MSE={sub_m['mse_std'].mean():.4f} (TailPart {sub_m['mse_std_tail_part'].mean():.4f})",
                flush=True,
            )

    raw_df = pd.DataFrame(all_raw_rows).sort_values(["config", "split", "method"]).reset_index(drop=True)
    # Exact additive identity assertion
    assert np.max(np.abs((raw_df["mse_std_tail_part"] + raw_df["mse_std_norm_part"]) - raw_df["mse_std"])) < 1e-12
    assert np.max(np.abs((raw_df["mse_inp_tail_part"] + raw_df["mse_inp_norm_part"]) - raw_df["mse_inp"])) < 1e-12

    raw_path = os.path.join(DATA_DIR, "exp_c1_gtex_raw_stage4_raw.csv")
    raw_df.to_csv(raw_path, index=False)

    # Build Summary Table & Tail Additive Contrast Table
    summary_rows: List[dict] = []
    tail_rows: List[dict] = []

    for cfg_name, _, _, nf in configs:
        df_cfg = raw_df[raw_df["config"] == cfg_name]
        piv_inp = df_cfg.pivot(index="split", columns="method", values="mse_inp")
        piv_std = df_cfg.pivot(index="split", columns="method", values="mse_std")
        piv_inp_tail = df_cfg.pivot(index="split", columns="method", values="mse_inp_tail_part")
        piv_inp_norm = df_cfg.pivot(index="split", columns="method", values="mse_inp_norm_part")
        piv_std_tail = df_cfg.pivot(index="split", columns="method", values="mse_std_tail_part")
        piv_std_norm = df_cfg.pivot(index="split", columns="method", values="mse_std_norm_part")

        ref_fixed_inp = piv_inp["Pooled_Lasso_Fixed"].values
        ref_cv_inp = piv_inp["Pooled_LassoCV"].values
        ref_fixed_std = piv_std["Pooled_Lasso_Fixed"].values

        for m_name in METHODS:
            sub = df_cfg[df_cfg["method"] == m_name].sort_values("split")
            v_inp = sub["mse_inp"].values
            v_std = sub["mse_std"].values

            nb_vs_fixed_inp = nadeau_bengio_stats(v_inp, ref_fixed_inp)
            nb_vs_cv_inp = nadeau_bengio_stats(v_inp, ref_cv_inp)
            nb_vs_fixed_std = nadeau_bengio_stats(v_std, ref_fixed_std)

            summary_rows.append({
                "Config": cfg_name,
                "n_factors": nf,
                "Method": m_name,
                "Splits": len(sub),
                "Avg_Sg_Size": float(sub["sg_size"].mean()),
                "Avg_NNZ": float(sub["nnz_avg"].mean()),
                "ZeroPred_Inp_MSE": float(sub["zero_mse_inp"].mean()),
                "Inp_MSE_Mean": float(np.mean(v_inp)),
                "Inp_MSE_SD": float(np.std(v_inp, ddof=1)),
                "Inp_MSE_Median": float(np.median(v_inp)),
                "Inp_MSE_P95": float(np.quantile(v_inp, 0.95)),
                "Inp_MAE_Mean": float(sub["mae_inp"].mean()),
                "Inp_Diff_vs_PoolFixed": nb_vs_fixed_inp["diff_mean"],
                "Inp_NB_t_vs_PoolFixed": nb_vs_fixed_inp["nb_t"],
                "Inp_NB_p_vs_PoolFixed": nb_vs_fixed_inp["nb_p"],
                "Inp_Wins_vs_PoolFixed": nb_vs_fixed_inp["wins"],
                "Inp_Diff_vs_PoolCV": nb_vs_cv_inp["diff_mean"],
                "Inp_NB_t_vs_PoolCV": nb_vs_cv_inp["nb_t"],
                "Inp_NB_p_vs_PoolCV": nb_vs_cv_inp["nb_p"],
                "Inp_Wins_vs_PoolCV": nb_vs_cv_inp["wins"],
                "ZeroPred_Std_MSE": float(sub["zero_mse_std"].mean()),
                "Std_MSE_Mean": float(np.mean(v_std)),
                "Std_MSE_SD": float(np.std(v_std, ddof=1)),
                "Std_MSE_Median": float(np.median(v_std)),
                "Std_MSE_P95": float(np.quantile(v_std, 0.95)),
                "Std_MAE_Mean": float(sub["mae_std"].mean()),
                "Std_Diff_vs_PoolFixed": nb_vs_fixed_std["diff_mean"],
                "Std_NB_t_vs_PoolFixed": nb_vs_fixed_std["nb_t"],
                "Std_NB_p_vs_PoolFixed": nb_vs_fixed_std["nb_p"],
                "Std_Wins_vs_PoolFixed": nb_vs_fixed_std["wins"],
            })

            tot_n_te = int(sub["n_te"].sum())
            tot_n_tail = int(sub["n_tail"].sum())
            tot_sse_std = float(sub["sse_std_tot"].sum())
            tot_sse_std_tail = float(sub["sse_std_tail"].sum())
            tot_sse_inp = float(sub["sse_inp_tot"].sum())
            tot_sse_inp_tail = float(sub["sse_inp_tail"].sum())

            tail_rows.append({
                "Config": cfg_name,
                "n_factors": nf,
                "Method": m_name,
                "Total_Test_Rows": tot_n_te,
                "Extreme_Rows_gt5": tot_n_tail,
                "Extreme_Row_Share": float(tot_n_tail / max(tot_n_te, 1)),
                "Splits_With_Extreme": int((sub["n_tail"] > 0).sum()),
                "Max_Abs_Pred_Std": float(sub["max_pred_std"].max()),
                "Std_MSE_Total": float(sub["mse_std"].mean()),
                "Std_MSE_Tail_Contrib": float(sub["mse_std_tail_part"].mean()),
                "Std_MSE_Normal_Contrib": float(sub["mse_std_norm_part"].mean()),
                "Std_Tail_SSE_Share": float(tot_sse_std_tail / max(tot_sse_std, 1e-15)),
                "Std_Excess_vs_PoolFixed_Total": float(np.mean(piv_std[m_name] - piv_std["Pooled_Lasso_Fixed"])),
                "Std_Excess_vs_PoolFixed_Tail": float(np.mean(piv_std_tail[m_name] - piv_std_tail["Pooled_Lasso_Fixed"])),
                "Std_Excess_vs_PoolFixed_Normal": float(np.mean(piv_std_norm[m_name] - piv_std_norm["Pooled_Lasso_Fixed"])),
                "Inp_MSE_Total": float(sub["mse_inp"].mean()),
                "Inp_MSE_Tail_Contrib": float(sub["mse_inp_tail_part"].mean()),
                "Inp_MSE_Normal_Contrib": float(sub["mse_inp_norm_part"].mean()),
                "Inp_Tail_SSE_Share": float(tot_sse_inp_tail / max(tot_sse_inp, 1e-15)),
                "Inp_Excess_vs_PoolFixed_Total": float(np.mean(piv_inp[m_name] - piv_inp["Pooled_Lasso_Fixed"])),
                "Inp_Excess_vs_PoolFixed_Tail": float(np.mean(piv_inp_tail[m_name] - piv_inp_tail["Pooled_Lasso_Fixed"])),
                "Inp_Excess_vs_PoolFixed_Normal": float(np.mean(piv_inp_norm[m_name] - piv_inp_norm["Pooled_Lasso_Fixed"])),
                "Inp_Excess_vs_PoolCV_Total": float(np.mean(piv_inp[m_name] - piv_inp["Pooled_LassoCV"])),
                "Inp_Excess_vs_PoolCV_Tail": float(np.mean(piv_inp_tail[m_name] - piv_inp_tail["Pooled_LassoCV"])),
                "Inp_Excess_vs_PoolCV_Normal": float(np.mean(piv_inp_norm[m_name] - piv_inp_norm["Pooled_LassoCV"])),
            })

    sum_df = pd.DataFrame(summary_rows)
    tail_df = pd.DataFrame(tail_rows)

    # Verify exact additive excess decomposition
    assert np.max(np.abs(
        (tail_df["Inp_Excess_vs_PoolFixed_Tail"] + tail_df["Inp_Excess_vs_PoolFixed_Normal"])
        - tail_df["Inp_Excess_vs_PoolFixed_Total"]
    )) < 1e-12

    sum_path = os.path.join(DATA_DIR, "exp_c1_gtex_raw_stage4_summary.csv")
    tail_path = os.path.join(DATA_DIR, "exp_c1_gtex_raw_stage4_tail.csv")
    sum_df.to_csv(sum_path, index=False)
    tail_df.to_csv(tail_path, index=False)

    print(f"\n[Exp C1] ALL 5 CONFIGS COMPLETED in {time.time() - t_start:.1f}s!")
    print(f"Wrote {raw_path} ({len(raw_df)} rows)")
    print(f"Wrote {sum_path} ({len(sum_df)} rows)")
    print(f"Wrote {tail_path} ({len(tail_df)} rows)")


if __name__ == "__main__":
    main()
