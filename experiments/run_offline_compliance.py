#!/usr/bin/env python3
"""
Phase 3 Track A (Task 3): Offline Statistical Compliance Recalculation.

Computes Nadeau-Bengio (2003) overlap-corrected paired t-statistics and two-sided
p-values (variance correction factor = 1/S + n_test/n_train = 1/S + 0.20/0.80),
alongside Mean, SD, Median, P90, P95, Win/Tie/Loss counts, and paired differences
for all existing 100-split donor-grouped GTEx experiments in gemini/data/:
  1. gtex_demo_paired_splits_100.csv
  2. gtex_real_mofa_paired_splits_100.csv
  3. gtex_real_raw_svd3_paired_splits_100.csv
  4. exp_s4b_gtex_mofa_8methods_raw.csv
  5. exp_s4d_gtex_stage4_tuning_raw.csv (paired against S4B & native DSHP)

Output: results/offline_compliance_summary.csv
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "results")


def nadeau_bengio_paired_test(
    lhs: np.ndarray,
    rhs: np.ndarray,
    test_train_ratio: float = 0.20 / 0.80,
) -> Dict[str, float]:
    """
    Nadeau & Bengio (2003, Machine Learning) corrected resampled t-test for
    repeated random train/test splits (80/20 donor-grouped splits -> ratio = 0.25).
    Diff is defined as (lhs - rhs), so negative diff means lhs has lower MSE.
    """
    lhs = np.asarray(lhs, dtype=float)
    rhs = np.asarray(rhs, dtype=float)
    diff = lhs - rhs
    S = int(diff.size)
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if S > 1 else np.nan
    med_diff = float(np.median(diff))

    wins = int(np.sum(diff < -1e-10))
    ties = int(np.sum(np.abs(diff) <= 1e-10))
    losses = int(np.sum(diff > 1e-10))

    if S < 2 or sd_diff <= 1e-15 or np.isnan(sd_diff):
        nb_se = 0.0 if sd_diff <= 1e-15 else np.nan
        nb_t = 0.0 if sd_diff <= 1e-15 else np.nan
        nb_p = 1.0 if sd_diff <= 1e-15 else np.nan
    else:
        # Nadeau-Bengio variance estimator: (1/S + n_te / n_tr) * s_diff^2
        nb_var = (1.0 / float(S) + float(test_train_ratio)) * (sd_diff ** 2)
        nb_se = float(np.sqrt(nb_var))
        nb_t = float(mean_diff / nb_se)
        nb_p = float(2.0 * stats.t.sf(abs(nb_t), df=S - 1))

    # Reference unadjusted Wilcoxon p-value (flagged as unadjusted for overlap)
    if S >= 5 and np.any(np.abs(diff) > 1e-15):
        wilcoxon_p = float(stats.wilcoxon(diff).pvalue)
    else:
        wilcoxon_p = np.nan

    return {
        "S": S,
        "diff_mean": mean_diff,
        "diff_sd": sd_diff,
        "diff_median": med_diff,
        "nb_se": nb_se,
        "nb_t_stat": nb_t,
        "nb_p_val": nb_p,
        "unadj_wilcoxon_p": wilcoxon_p,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def summarize_method(
    dataset: str,
    method: str,
    vals: np.ndarray,
    ref_name: str,
    ref_vals: np.ndarray,
    nnz_vals: np.ndarray | None = None,
) -> Dict[str, object]:
    vals = np.asarray(vals, dtype=float)
    nb = nadeau_bengio_paired_test(vals, ref_vals)
    t_crit = float(stats.t.ppf(0.975, df=max(nb["S"] - 1, 1)))
    return {
        "Dataset": dataset,
        "Method": method,
        "Ref_Baseline": ref_name,
        "Splits": nb["S"],
        "MSE_Mean": float(np.mean(vals)),
        "MSE_SD": float(np.std(vals, ddof=1)),
        "MSE_Median": float(np.median(vals)),
        "MSE_P90": float(np.quantile(vals, 0.90)),
        "MSE_P95": float(np.quantile(vals, 0.95)),
        "Avg_NNZ": float(np.mean(nnz_vals)) if nnz_vals is not None else np.nan,
        "Diff_Mean_vs_Ref": nb["diff_mean"],
        "Diff_Median_vs_Ref": nb["diff_median"],
        "NB_Corrected_SE": nb["nb_se"],
        "NB_95CI_Low": nb["diff_mean"] - t_crit * nb["nb_se"] if np.isfinite(nb["nb_se"]) else np.nan,
        "NB_95CI_High": nb["diff_mean"] + t_crit * nb["nb_se"] if np.isfinite(nb["nb_se"]) else np.nan,
        "NB_t_stat": nb["nb_t_stat"],
        "NB_p_val": nb["nb_p_val"],
        "Unadjusted_Wilcoxon_p": nb["unadj_wilcoxon_p"],
        "Wins_vs_Ref": nb["wins"],
        "Ties_vs_Ref": nb["ties"],
        "Losses_vs_Ref": nb["losses"],
    }


def main() -> None:
    rows: List[Dict[str, object]] = []

    # 1. Basic 3-pipeline 100-split files from report.md
    basic_files: List[Tuple[str, str]] = [
        ("GTEx_Demo_f0", "gtex_demo_paired_splits_100.csv"),
        ("GTEx_Real_MOFA_f0", "gtex_real_mofa_paired_splits_100.csv"),
        ("GTEx_Real_Raw_SVD3", "gtex_real_raw_svd3_paired_splits_100.csv"),
    ]
    for tag, fname in basic_files:
        df = pd.read_csv(os.path.join(DATA_DIR, fname)).sort_values("split")
        for ref_label, ref_col in [
            ("Local_ABESS", "MSE_Local_ABESS"),
            ("Pooled_Lasso_Fixed", "MSE_Pooled_Lasso"),
        ]:
            rows.append(summarize_method(tag, "New_DSHP_BIC", df["MSE_DSHP"].values, ref_label, df[ref_col].values))
        # Also record baseline standalone summaries against Pooled_Lasso_Fixed
        rows.append(summarize_method(tag, "Local_ABESS", df["MSE_Local_ABESS"].values, "Pooled_Lasso_Fixed", df["MSE_Pooled_Lasso"].values))
        rows.append(summarize_method(tag, "Pooled_Lasso_Fixed", df["MSE_Pooled_Lasso"].values, "Pooled_Lasso_Fixed", df["MSE_Pooled_Lasso"].values))

    # 2. Exp S4B & S4D combined on Real GTEx MOFA (exact same 100 splits)
    df_s4b = pd.read_csv(os.path.join(DATA_DIR, "exp_s4b_gtex_mofa_8methods_raw.csv")).sort_values("split")
    df_s4d = pd.read_csv(os.path.join(DATA_DIR, "exp_s4d_gtex_stage4_tuning_raw.csv")).sort_values("split")
    assert np.array_equal(df_s4b["split"].values, df_s4d["split"].values)

    s4b_methods = [
        ("New_DSHP_BIC (S4=L0-GIC)", "MSE_New_DSHP_BIC", "NNZ_New_DSHP_BIC"),
        ("New_DSHP_GIC (S4=L0-GIC)", "MSE_New_DSHP_GIC", "NNZ_New_DSHP_GIC"),
        ("Local_ABESS", "MSE_Local_ABESS", "NNZ_Local_ABESS"),
        ("Local_LassoCV", "MSE_Local_LassoCV", "NNZ_Local_LassoCV"),
        ("Pooled_LassoCV", "MSE_Pooled_LassoCV", "NNZ_Pooled_LassoCV"),
        ("RME", "MSE_RME", "NNZ_RME"),
        ("MOLAR", "MSE_MOLAR", "NNZ_MOLAR"),
        ("Old_DSHP_SCAD", "MSE_Old_DSHP", "NNZ_Old_DSHP"),
    ]
    s4d_methods = [
        ("New_DSHP_S4_L0_localp", "MSE_S4_L0_localp", "NNZ_S4_L0_localp"),
        ("New_DSHP_S4_LassoCV", "MSE_S4_LassoCV", "NNZ_S4_LassoCV"),
        ("New_DSHP_S4_ElasticNetCV", "MSE_S4_ElasticNetCV", "NNZ_S4_ElasticNetCV"),
        ("New_DSHP_S4_SCAD", "MSE_S4_SCAD", "NNZ_S4_SCAD"),
    ]

    for ref_name, ref_vals in [
        ("RME", df_s4b["MSE_RME"].values),
        ("Local_LassoCV", df_s4b["MSE_Local_LassoCV"].values),
        ("Pooled_LassoCV", df_s4b["MSE_Pooled_LassoCV"].values),
    ]:
        for m_label, mse_col, nnz_col in s4b_methods:
            rows.append(
                summarize_method(
                    "Exp_S4BD_GTEx_MOFA",
                    m_label,
                    df_s4b[mse_col].values,
                    ref_name,
                    ref_vals,
                    df_s4b[nnz_col].values,
                )
            )
        for m_label, mse_col, nnz_col in s4d_methods:
            rows.append(
                summarize_method(
                    "Exp_S4BD_GTEx_MOFA",
                    m_label,
                    df_s4d[mse_col].values,
                    ref_name,
                    ref_vals,
                    df_s4d[nnz_col].values,
                )
            )

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(DATA_DIR, "offline_compliance_summary.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out_df)} rows).")
    print("\n--- Key Nadeau-Bengio Compliance Check (GTEx Base & S4D ElasticNetCV) ---")
    sub = out_df[
        (out_df["Dataset"].isin(["GTEx_Demo_f0", "GTEx_Real_MOFA_f0", "GTEx_Real_Raw_SVD3"]) & (out_df["Method"] == "New_DSHP_BIC"))
        | ((out_df["Dataset"] == "Exp_S4BD_GTEx_MOFA") & (out_df["Method"] == "New_DSHP_S4_ElasticNetCV"))
    ]
    cols = ["Dataset", "Method", "Ref_Baseline", "MSE_Mean", "MSE_Median", "MSE_P95", "Diff_Mean_vs_Ref", "NB_t_stat", "NB_p_val", "Unadjusted_Wilcoxon_p", "Wins_vs_Ref"]
    print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
