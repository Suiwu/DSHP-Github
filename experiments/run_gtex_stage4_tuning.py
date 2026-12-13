#!/usr/bin/env python3
"""
Supplementary Experiment S4D:
Directly motivated by Exp S4B (where ultra-sparse Stage-4 L0-GIC selected ~6.4 genes on
dense polygenic p=5999 GTEx MOFA data with MSE=0.558 vs shrinkage baselines ~0.378-0.395):

Keep New_DSHP Stages 1-3b (tuning-free common support selection, strict delta_{k, S_g_hat}=0
decomposition consistency, and valid donor-clustered FWL inference) UNCHANGED, and compare
Stage-4 heterogeneous refinement variants across the EXACT SAME S=100 donor-grouped GTEx MOFA splits:
  1. New_DSHP_Stage4_GIC (original ultra-sparse L0-GIC)
  2. New_DSHP_Stage4_BIC (local BIC penalty log(n_k) on complement)
  3. New_DSHP_Stage4_LassoCV (5-fold CV Lasso on complement S_g_hat^c)
  4. New_DSHP_Stage4_SCAD (SCAD-LLA on complement S_g_hat^c, referencing code/Code/alg.py)
  5. New_DSHP_Stage4_RidgeLasso (Stage-4 ElasticNet/Lasso with moderate fixed lam=0.08 on S_g_hat^c)
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
import warnings
from typing import List, Set, Tuple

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
from sklearn.linear_model import ElasticNetCV, Lasso, LassoCV

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NEW_CODE_DIR = os.path.join(ROOT_DIR, "dshp")
OLD_CODE_DIR = os.path.join(ROOT_DIR, "baselines")
GTEX_DIR = os.environ.get("DSHP_GTEX_DIR", os.path.join(ROOT_DIR, "external_data", "GTEx"))
DATA_DIR = os.path.join(ROOT_DIR, "results")
sys.path.insert(0, NEW_CODE_DIR)
sys.path.insert(0, OLD_CODE_DIR)

from dshp_core import DSHP, fit_abess_gic
from dshp_gtex_pipeline import LeakageFreeTissuePreprocessor, load_screened_gtex_dir
from Code.alg import solve_scad_lla

_G_RAW_MATS: List[np.ndarray] = []
_G_DONOR_LISTS: List[List[str]] = []
_G_RESP_IDX: int = 0


def _worker_s4d(task: Tuple[int, Set[str]]) -> dict | None:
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
    p = Xtr[0].shape[1]

    # Shared Stages 1-3b via New_DSHP (strict common-part beta_g_hat on S_g_hat)
    fit_base = DSHP(r_max=2, ic_type="bic", random_state=2026 + s_idx).fit(Xtr, ytr)
    S_g_hat = fit_base.S_g_hat
    beta_g = fit_base.beta_g_hat
    mask_c = np.ones(p, dtype=bool)
    if S_g_hat.size > 0:
        mask_c[S_g_hat] = False
    idx_c = np.flatnonzero(mask_c)

    def _eval(betas):
        mse = float(sum(w[k] * np.mean((yte[k] - Xte[k] @ betas[k]) ** 2) for k in range(K)))
        nnz = float(np.mean([int(np.sum(np.abs(b) > 1e-8)) for b in betas]))
        return mse, nnz

    out = {"split": s_idx, "S_g_hat_size": int(S_g_hat.size)}
    # 1) Original Stage-4 L0-GIC
    out["MSE_S4_GIC"], out["NNZ_S4_GIC"] = _eval(fit_base.beta_k_hats)

    # 2) Stage-4 lighter local-p L0-GIC (p_global_scale = p instead of p*K)
    betas_p, betas_lcv, betas_enet, betas_scad = [], [], [], []
    grid_l = np.geomspace(0.50, 0.02, 16)
    for k in range(K):
        rk = ytr[k] - (Xtr[k][:, S_g_hat] @ beta_g[S_g_hat] if S_g_hat.size > 0 else 0.0)
        Xc = Xtr[k][:, idx_c]

        # Variant A: Stage-4 L0 with local p scale (not p*K)
        d_sub, _ = fit_abess_gic(Xc, rk, p_global_scale=p, s_max=min(35, Xtr[k].shape[0] // 5))
        dk = np.zeros(p); dk[idx_c] = d_sub
        betas_p.append(beta_g + dk)

        # Variant B: Stage-4 LassoCV on complement
        ml = LassoCV(cv=5, fit_intercept=False, alphas=grid_l, max_iter=1500, tol=1e-3).fit(Xc, rk)
        dk = np.zeros(p); dk[idx_c] = ml.coef_
        betas_lcv.append(beta_g + dk)

        # Variant C: Stage-4 ElasticNetCV (l1_ratio=0.5) on complement
        me = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=5, fit_intercept=False, alphas=grid_l, max_iter=1500, tol=1e-3).fit(Xc, rk)
        dk = np.zeros(p); dk[idx_c] = me.coef_
        betas_enet.append(beta_g + dk)

        # Variant D: Stage-4 SCAD-LLA (alpha_d=0.05) on complement (matching code/Code/alg.py)
        d_scad = solve_scad_lla(Xc, rk, lambda_val=0.05, a=3.7, max_iter=10)
        dk = np.zeros(p); dk[idx_c] = d_scad
        betas_scad.append(beta_g + dk)

    out["MSE_S4_L0_localp"], out["NNZ_S4_L0_localp"] = _eval(betas_p)
    out["MSE_S4_LassoCV"], out["NNZ_S4_LassoCV"] = _eval(betas_lcv)
    out["MSE_S4_ElasticNetCV"], out["NNZ_S4_ElasticNetCV"] = _eval(betas_enet)
    out["MSE_S4_SCAD"], out["NNZ_S4_SCAD"] = _eval(betas_scad)
    return out


def main() -> None:
    global _G_RAW_MATS, _G_DONOR_LISTS, _G_RESP_IDX
    t0 = time.time()
    tissues, mats, donors, genes, resp = load_screened_gtex_dir(GTEX_DIR, response_gene="GNG7", use_mofa=True)
    all_d = sorted({d for dl in donors for d in dl})
    rng = np.random.default_rng(2026 + 100)
    tasks = []
    for s_idx in range(100):
        perm = rng.permutation(all_d)
        tasks.append((s_idx, set(perm[:int(round(0.80 * len(all_d)))].tolist())))

    _G_RAW_MATS = mats
    _G_DONOR_LISTS = donors
    _G_RESP_IDX = resp

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=32) as pool:
        rows = [r for r in pool.map(_worker_s4d, tasks) if r is not None]

    df_raw = pd.DataFrame(rows).sort_values("split").reset_index(drop=True)
    df_raw.to_csv(os.path.join(DATA_DIR, "exp_s4d_gtex_stage4_tuning_raw.csv"), index=False)

    # Compare directly against S4B baselines on the exact same 100 splits!
    df_s4b = pd.read_csv(os.path.join(DATA_DIR, "exp_s4b_gtex_mofa_8methods_raw.csv"))
    ref_loc = df_s4b["MSE_Local_LassoCV"].values
    ref_rme = df_s4b["MSE_RME"].values

    variants = ["S4_GIC", "S4_L0_localp", "S4_LassoCV", "S4_ElasticNetCV", "S4_SCAD"]
    sum_rows = []
    for v in variants:
        vals = df_raw[f"MSE_{v}"].values
        nnz = df_raw[f"NNZ_{v}"].values
        diff_loc = vals - ref_loc
        diff_rme = vals - ref_rme
        sum_rows.append({
            "Variant": f"New_DSHP_{v}",
            "splits": len(vals),
            "Test_MSE_mean": float(np.mean(vals)),
            "Test_MSE_sd": float(np.std(vals, ddof=1)),
            "Test_MSE_median": float(np.median(vals)),
            "Avg_Selected_Genes": float(np.mean(nnz)),
            "Diff_vs_LocalLassoCV": float(np.mean(diff_loc)),
            "Wilcoxon_p_vs_LocalLassoCV": float(stats.wilcoxon(diff_loc).pvalue),
            "Diff_vs_RME": float(np.mean(diff_rme)),
            "Wilcoxon_p_vs_RME": float(stats.wilcoxon(diff_rme).pvalue),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(DATA_DIR, "exp_s4d_gtex_stage4_tuning_summary.csv"), index=False)
    print(f"=== [S4D] Real GTEx MOFA Stage-4 Tuning (S=100, elapsed={time.time()-t0:.1f}s) ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
