#!/usr/bin/env python3
"""
Full-scale parallel execution of GTEx 10-Tissue pipelines (S=100 donor-grouped
80/20 splits each) from dshp_code_new/dshp_gtex_pipeline.py:
  1. Synthetic 10-tissue overlapping-donor Demo (N=2,287, D=548, p=240, n_factors=0, S=100)
  2. Real GTEx MOFA-adjusted (code/Real Data/GTEx, genetype_screened_tidle.csv, N=2,287, D=506, p=5,999, n_factors=0, S=100)
  3. Real GTEx Raw + Leakage-Free Training-Only SVD (code/Real Data/GTEx, genetype_screened.csv, N=2,287, D=506, p=5,999, n_factors=3, S=100)

All algorithm settings, preprocessing, donor-grouped splitting, and RNG sequences
strictly match dshp_code_new/dshp_gtex_pipeline.py.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Set, Tuple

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
from scipy import stats

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CODE_DIR = os.path.join(ROOT_DIR, "dshp")
GTEX_DIR = os.environ.get("DSHP_GTEX_DIR", os.path.join(ROOT_DIR, "external_data", "GTEx"))
DATA_DIR = os.path.join(ROOT_DIR, "results")
sys.path.insert(0, CODE_DIR)

from dshp_core import DSHP, _soft_threshold_lasso, fit_abess_gic
from dshp_gtex_pipeline import (
    LeakageFreeTissuePreprocessor,
    generate_synthetic_gtex_10tissues_demo,
    load_screened_gtex_dir,
)

KNOWN_ENSEMBL_SYMBOLS = {
    "ENSG00000161267.11": "BDH1",
    "ENSG00000028277.20": "POU2F2",
    "ENSG00000105649.9": "RAB3A",
    "ENSG00000259291.2": "ZNF710-AS1",
    "ENSG00000176533.12": "GNG7",
    "ENSG00000128739.20": "SNRPN",
    "ENSG00000005379.15": "TSPOAP1",
}

# Fork-shared read-only dataset state
_G_RAW_MATS: List[np.ndarray] = []
_G_DONOR_LISTS: List[List[str]] = []
_G_RESP_IDX: int = 0
_G_N_FACTORS: int = 0
_G_SEED: int = 2026


def _worker_split(task: Tuple[int, Set[str]]) -> dict | None:
    s_idx, train_donor_set = task
    raw_mats = _G_RAW_MATS
    donor_lists = _G_DONOR_LISTS
    resp_col_idx = _G_RESP_IDX
    n_factors = _G_N_FACTORS
    seed = _G_SEED
    K = len(raw_mats)

    X_tr_list, y_tr_list, X_te_list, y_te_list = [], [], [], []
    for k in range(K):
        is_tr = np.array([d in train_donor_set for d in donor_lists[k]], dtype=bool)
        is_te = ~is_tr
        if np.sum(is_tr) < 25 or np.sum(is_te) < 5:
            return None
        prep_k = LeakageFreeTissuePreprocessor(n_factors=n_factors)
        X_tr_k, y_tr_k = prep_k.fit_transform(raw_mats[k][is_tr], resp_col_idx=resp_col_idx)
        X_te_k, y_te_k = prep_k.transform(raw_mats[k][is_te], resp_col_idx=resp_col_idx)
        X_tr_list.append(X_tr_k)
        y_tr_list.append(y_tr_k)
        X_te_list.append(X_te_k)
        y_te_list.append(y_te_k)

    n_te_vec = np.array([Xt.shape[0] for Xt in X_te_list], dtype=float)
    w_te = n_te_vec / np.sum(n_te_vec)

    # 1) DSHP
    fit_d = DSHP(r_max=2, ic_type="bic", random_state=seed + s_idx).fit(X_tr_list, y_tr_list)
    mse_dshp_per_t = [float(np.mean((y_te_list[k] - X_te_list[k] @ fit_d.beta_k_hats[k]) ** 2)) for k in range(K)]
    mse_dshp = float(np.sum(w_te * np.array(mse_dshp_per_t)))

    # 2) Local ABESS-GIC
    p_cur = X_tr_list[0].shape[1]
    mse_loc_per_t = []
    for k in range(K):
        bk_loc, _ = fit_abess_gic(X_tr_list[k], y_tr_list[k], p_global_scale=p_cur * K)
        mse_loc_per_t.append(float(np.mean((y_te_list[k] - X_te_list[k] @ bk_loc) ** 2)))
    mse_loc_abess = float(np.sum(w_te * np.array(mse_loc_per_t)))

    # 3) Pooled Lasso
    X_pool = np.vstack(X_tr_list)
    y_pool = np.concatenate(y_tr_list)
    lam_pool = 1.2 * np.sqrt(np.log(max(p_cur, 3)) / float(X_pool.shape[0]))
    b_pool = _soft_threshold_lasso(X_pool, y_pool, lam=lam_pool)
    mse_pool_per_t = [float(np.mean((y_te_list[k] - X_te_list[k] @ b_pool) ** 2)) for k in range(K)]
    mse_pooled = float(np.sum(w_te * np.array(mse_pool_per_t)))

    rec = {
        "split": s_idx,
        "S_g_superset_size": int(fit_d.S_g_superset.size),
        "S_g_hat_size": int(fit_d.S_g_hat.size),
        "U_hat_size": int(fit_d.U_hat.size),
        "MSE_DSHP": mse_dshp,
        "MSE_Local_ABESS": mse_loc_abess,
        "MSE_Pooled_Lasso": mse_pooled,
        "Diff_vs_Local": mse_dshp - mse_loc_abess,
        "Diff_vs_Pooled": mse_dshp - mse_pooled,
    }
    for k in range(K):
        rec[f"MSE_DSHP_t{k}"] = mse_dshp_per_t[k]
        rec[f"MSE_Local_t{k}"] = mse_loc_per_t[k]
        rec[f"MSE_Pooled_t{k}"] = mse_pool_per_t[k]
    return rec


def run_single_gtex_pipeline(
    tag: str,
    tissue_names: List[str],
    raw_mats: List[np.ndarray],
    donor_lists: List[List[str]],
    gene_names: List[str],
    resp_col_idx: int,
    n_factors: int,
    n_splits: int = 100,
    seed: int = 2026,
    n_workers: int = 32,
) -> dict:
    global _G_RAW_MATS, _G_DONOR_LISTS, _G_RESP_IDX, _G_N_FACTORS, _G_SEED
    t0 = time.time()
    K = len(tissue_names)
    pred_names = [g for idx, g in enumerate(gene_names) if idx != resp_col_idx]
    unique_d = len({d for dl in donor_lists for d in dl})
    total_n = sum(m.shape[0] for m in raw_mats)
    print(f"\n{'=' * 80}")
    print(f"[{tag}] K={K}, N={total_n}, D={unique_d}, p={len(pred_names)}, n_factors={n_factors}, S={n_splits}")
    print("=" * 80)

    # 1. Full-sample fit + donor-clustered inference
    X_full, y_full = [], []
    for k in range(K):
        prep = LeakageFreeTissuePreprocessor(n_factors=n_factors)
        Xk, yk = prep.fit_transform(raw_mats[k], resp_col_idx=resp_col_idx)
        X_full.append(Xk)
        y_full.append(yk)

    res = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=seed).fit(
        X_full, y_full, donor_ids_list=donor_lists, hash_donors=True
    )

    # Verify algebraic decomposition consistency
    coef_mat = np.vstack(res.beta_k_hats)
    max_common_spread = float(np.max(np.ptp(coef_mat[:, res.S_g_hat], axis=0))) if res.S_g_hat.size > 0 else 0.0
    assert max_common_spread < 1e-14

    inf_rows = []
    for pos, j_coord in enumerate(res.S_g_hat):
        g_name = pred_names[int(j_coord)]
        se_i = float(res.se_ind[pos])
        se_c = float(res.se_clu[pos])
        inf_rows.append({
            "Gene": g_name,
            "Symbol": KNOWN_ENSEMBL_SYMBOLS.get(g_name, g_name),
            "Pooled_Beta": float(res.beta_g_hat[j_coord]),
            "Indep_HC1_SE": se_i,
            "Donor_Clustered_SE": se_c,
            "SE_Inflation_Ratio": se_c / max(se_i, 1e-12),
            "Indep_95_CI_Low": float(res.ci_ind[pos, 0]),
            "Indep_95_CI_High": float(res.ci_ind[pos, 1]),
            "Clustered_95_CI_Low": float(res.ci_clu[pos, 0]),
            "Clustered_95_CI_High": float(res.ci_clu[pos, 1]),
            "Clustered_95_SCB_Low": float(res.scb_clu[pos, 0]),
            "Clustered_95_SCB_High": float(res.scb_clu[pos, 1]),
            "Cochran_Q": float(res.Q_stats[int(j_coord)]),
            "Cochran_Q_pval": float(res.Q_pvals[int(j_coord)]),
        })
    df_inf = pd.DataFrame(inf_rows)

    audit_rows = []
    forest_rows = []
    for j_coord in res.S_g_superset:
        jc = int(j_coord)
        g_name = pred_names[jc]
        sym = KNOWN_ENSEMBL_SYMBOLS.get(g_name, g_name)
        cls = "Common (S_g_hat)" if jc in res.S_g_hat else "Rejected Heterogeneous (U_hat)"
        audit_rows.append({
            "Gene": g_name,
            "Symbol": sym,
            "Classification": cls,
            "Cochran_Q": float(res.Q_stats[jc]),
            "Cochran_Q_pval": float(res.Q_pvals[jc]),
            "IVW_Z_stat": float(res.Z_stats[jc]),
            "Min_Tissue_Theta": float(np.min(res.local_theta_tilde[jc])),
            "Max_Tissue_Theta": float(np.max(res.local_theta_tilde[jc])),
        })
        for k, t_name in enumerate(tissue_names):
            forest_rows.append({
                "Gene": g_name,
                "Symbol": sym,
                "Classification": cls,
                "Tissue": t_name,
                "n_k": int(raw_mats[k].shape[0]),
                "theta_tilde": float(res.local_theta_tilde[jc][k]),
                "se_tilde": float(res.local_se_tilde[jc][k]),
            })
    df_audit = pd.DataFrame(audit_rows)
    df_forest = pd.DataFrame(forest_rows)

    active_any = np.flatnonzero(np.max(np.abs(coef_mat), axis=0) > 1e-8)
    df_heat = pd.DataFrame(
        coef_mat[:, active_any],
        index=tissue_names,
        columns=[KNOWN_ENSEMBL_SYMBOLS.get(pred_names[j], pred_names[j]) for j in active_any],
    )

    df_inf.to_csv(os.path.join(DATA_DIR, f"gtex_{tag}_inference_table.csv"), index=False)
    df_audit.to_csv(os.path.join(DATA_DIR, f"gtex_{tag}_superset_audit.csv"), index=False)
    df_forest.to_csv(os.path.join(DATA_DIR, f"gtex_{tag}_forest_thetas.csv"), index=False)
    df_heat.to_csv(os.path.join(DATA_DIR, f"gtex_{tag}_heatmap_matrix.csv"))

    print("\nSuperset Audit:")
    print(df_audit.to_string(index=False))
    print("\nCommon-Gene Inference Table:")
    print(df_inf.to_string(index=False))

    # 2. Parallel Donor-Grouped 80/20 Splits (exact RNG split sequence matching dshp_gtex_pipeline.py)
    all_unique_donors = sorted({d for d_list in donor_lists for d in d_list})
    n_donors = len(all_unique_donors)
    rng = np.random.default_rng(seed + 100)
    tasks = []
    for s_idx in range(n_splits):
        perm_donors = rng.permutation(all_unique_donors)
        n_train_d = int(round(0.80 * n_donors))
        train_donor_set = set(perm_donors[:n_train_d].tolist())
        tasks.append((s_idx, train_donor_set))

    _G_RAW_MATS = raw_mats
    _G_DONOR_LISTS = donor_lists
    _G_RESP_IDX = resp_col_idx
    _G_N_FACTORS = n_factors
    _G_SEED = seed

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        split_results = [r for r in pool.map(_worker_split, tasks) if r is not None]

    df_splits = pd.DataFrame(split_results).sort_values("split").reset_index(drop=True)
    df_splits.to_csv(os.path.join(DATA_DIR, f"gtex_{tag}_paired_splits_{n_splits}.csv"), index=False)

    # Per-tissue MSE summary across S splits
    tissue_mse_rows = []
    for k, t_name in enumerate(tissue_names):
        tissue_mse_rows.append({
            "Tissue": t_name,
            "n_k": int(raw_mats[k].shape[0]),
            "DSHP_MSE_mean": float(df_splits[f"MSE_DSHP_t{k}"].mean()),
            "DSHP_MSE_sd": float(df_splits[f"MSE_DSHP_t{k}"].std(ddof=1)),
            "DSHP_MSE_median": float(df_splits[f"MSE_DSHP_t{k}"].median()),
            "Local_ABESS_MSE_mean": float(df_splits[f"MSE_Local_t{k}"].mean()),
            "Local_ABESS_MSE_sd": float(df_splits[f"MSE_Local_t{k}"].std(ddof=1)),
            "Local_ABESS_MSE_median": float(df_splits[f"MSE_Local_t{k}"].median()),
            "Pooled_Lasso_MSE_mean": float(df_splits[f"MSE_Pooled_t{k}"].mean()),
            "Pooled_Lasso_MSE_sd": float(df_splits[f"MSE_Pooled_t{k}"].std(ddof=1)),
            "Pooled_Lasso_MSE_median": float(df_splits[f"MSE_Pooled_t{k}"].median()),
        })
    df_tissue_mse = pd.DataFrame(tissue_mse_rows)
    df_tissue_mse.to_csv(os.path.join(DATA_DIR, f"gtex_{tag}_tissue_mse_summary.csv"), index=False)

    def _safe_wilcoxon(arr: np.ndarray) -> float:
        if arr.size < 5 or np.all(np.abs(arr) <= 1e-15):
            return float("nan")
        return float(stats.wilcoxon(arr).pvalue)

    w_loc_p = _safe_wilcoxon(df_splits["Diff_vs_Local"].values)
    w_pool_p = _safe_wilcoxon(df_splits["Diff_vs_Pooled"].values)
    elapsed = time.time() - t0

    summary = {
        "tag": tag,
        "K": K, "N": total_n, "D_unique_donors": unique_d, "p": len(pred_names),
        "n_factors": n_factors, "S_valid_splits": int(len(df_splits)),
        "full_sample_S_g_superset": int(res.S_g_superset.size),
        "full_sample_S_g_hat": int(res.S_g_hat.size),
        "full_sample_U_hat": int(res.U_hat.size),
        "max_common_spread": max_common_spread,
        "MSE_DSHP_mean": float(df_splits["MSE_DSHP"].mean()),
        "MSE_DSHP_sd": float(df_splits["MSE_DSHP"].std(ddof=1)),
        "MSE_DSHP_median": float(df_splits["MSE_DSHP"].median()),
        "MSE_Local_ABESS_mean": float(df_splits["MSE_Local_ABESS"].mean()),
        "MSE_Local_ABESS_sd": float(df_splits["MSE_Local_ABESS"].std(ddof=1)),
        "MSE_Local_ABESS_median": float(df_splits["MSE_Local_ABESS"].median()),
        "MSE_Pooled_Lasso_mean": float(df_splits["MSE_Pooled_Lasso"].mean()),
        "MSE_Pooled_Lasso_sd": float(df_splits["MSE_Pooled_Lasso"].std(ddof=1)),
        "MSE_Pooled_Lasso_median": float(df_splits["MSE_Pooled_Lasso"].median()),
        "Diff_vs_Local_mean": float(df_splits["Diff_vs_Local"].mean()),
        "Diff_vs_Local_se": float(df_splits["Diff_vs_Local"].sem()),
        "Diff_vs_Local_median": float(df_splits["Diff_vs_Local"].median()),
        "WinRate_vs_Local": float((df_splits["Diff_vs_Local"] < 0).mean()),
        "Wilcoxon_p_vs_Local": w_loc_p,
        "Diff_vs_Pooled_mean": float(df_splits["Diff_vs_Pooled"].mean()),
        "Diff_vs_Pooled_se": float(df_splits["Diff_vs_Pooled"].sem()),
        "Diff_vs_Pooled_median": float(df_splits["Diff_vs_Pooled"].median()),
        "WinRate_vs_Pooled": float((df_splits["Diff_vs_Pooled"] < 0).mean()),
        "Wilcoxon_p_vs_Pooled": w_pool_p,
        "elapsed_sec": elapsed,
    }

    print(f"\nDonor-Grouped 80/20 Split Summary (S={len(df_splits)} splits, elapsed={elapsed:.1f}s):")
    print(f"  DSHP         : mean={summary['MSE_DSHP_mean']:.4f} (SD {summary['MSE_DSHP_sd']:.4f}), median={summary['MSE_DSHP_median']:.4f}")
    print(f"  Local ABESS  : mean={summary['MSE_Local_ABESS_mean']:.4f} | Diff={summary['Diff_vs_Local_mean']:+.4f} (SE {summary['Diff_vs_Local_se']:.4f}, win={summary['WinRate_vs_Local']*100:.1f}%, Wilcoxon p={w_loc_p:.3e})")
    print(f"  Pooled Lasso : mean={summary['MSE_Pooled_Lasso_mean']:.4f} | Diff={summary['Diff_vs_Pooled_mean']:+.4f} (SE {summary['Diff_vs_Pooled_se']:.4f}, win={summary['WinRate_vs_Pooled']*100:.1f}%, Wilcoxon p={w_pool_p:.3e})")
    return summary


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    n_workers = 32
    summaries = {}

    # 1. GTEx Synthetic Demo (S=100)
    tissues, mats, donors, genes, resp_idx = generate_synthetic_gtex_10tissues_demo()
    summaries["demo"] = run_single_gtex_pipeline(
        "demo", tissues, mats, donors, genes, resp_idx,
        n_factors=0, n_splits=100, seed=2026, n_workers=n_workers
    )

    # 2. Real GTEx MOFA-adjusted (S=100)
    tissues_m, mats_m, donors_m, genes_m, resp_idx_m = load_screened_gtex_dir(
        GTEX_DIR, response_gene="GNG7", use_mofa=True
    )
    summaries["real_mofa"] = run_single_gtex_pipeline(
        "real_mofa", tissues_m, mats_m, donors_m, genes_m, resp_idx_m,
        n_factors=0, n_splits=100, seed=2026, n_workers=n_workers
    )

    # 3. Real GTEx Raw + Leakage-Free Training-Only SVD (n_factors=3, S=100)
    tissues_r, mats_r, donors_r, genes_r, resp_idx_r = load_screened_gtex_dir(
        GTEX_DIR, response_gene="GNG7", use_mofa=False
    )
    summaries["real_raw_svd3"] = run_single_gtex_pipeline(
        "real_raw_svd3", tissues_r, mats_r, donors_r, genes_r, resp_idx_r,
        n_factors=3, n_splits=100, seed=2026, n_workers=n_workers
    )

    with open(os.path.join(DATA_DIR, "gtex_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print("\nALL GTEX PIPELINES COMPLETED!")


if __name__ == "__main__":
    main()
