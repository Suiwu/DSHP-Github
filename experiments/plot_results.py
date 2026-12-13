#!/usr/bin/env python3
"""
Generate publication-quality figures in gemini/figures/ from the saved CSV/JSON
outputs in gemini/data/.
"""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(ROOT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})

COLORS = {
    "New_DSHP": "#1f77b4",
    "Old_DSHP_SVD": "#d62728",
    "Oracle": "#2ca02c",
    "Local_ABESS": "#ff7f0e",
    "Pooled_Lasso": "#9467bd",
    "R_DSHP": "#17becf",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig1_stress_test_1() -> None:
    sum300 = pd.read_csv(os.path.join(DATA_DIR, "stress_test_1_p300_summary.csv")).set_index("Method")
    sum1000 = pd.read_csv(os.path.join(DATA_DIR, "stress_test_1_p1000_summary.csv")).set_index("Method")
    raw1000 = pd.read_csv(os.path.join(DATA_DIR, "stress_test_1_p1000_raw.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    methods = ["New_DSHP", "Old_DSHP_SVD", "Oracle"]
    labels = ["New DSHP", "Old DSHP\n(SVD+Gap)", "Oracle"]

    # Panel A: Support F1 and Exact Recovery (p=300 vs p=1000)
    ax = axes[0]
    x = np.arange(len(methods))
    w = 0.27
    b1 = ax.bar(x - w, [sum300.loc[m, "Sg_F1_mean"] for m in methods], w, label="F1 (p=300)", color="#1f77b4")
    b2 = ax.bar(x, [sum1000.loc[m, "Sg_F1_mean"] for m in methods], w, label="F1 (p=1000)", color="#4c9bd6")
    b3 = ax.bar(x + w, [sum1000.loc[m, "Exact_Sg_Recovery_Rate"] for m in methods], w, label="Exact Recovery (p=1000)", color="#2ca02c")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.30)
    ax.set_ylabel("Score / Rate")
    ax.set_title("(A) Common Support Recovery (R=500)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper center", ncol=2)

    # Panel B: Estimation Error Boxplot at p=1000
    ax = axes[1]
    data_full = [raw1000.loc[raw1000["method"] == m, "full_l2"].values for m in methods]
    data_comm = [raw1000.loc[raw1000["method"] == m, "comm_l2"].values for m in methods]
    pos_f = np.arange(len(methods)) - 0.18
    pos_c = np.arange(len(methods)) + 0.18
    bp1 = ax.boxplot(data_full, positions=pos_f, widths=0.30, patch_artist=True,
                     boxprops=dict(facecolor="#6baed6", alpha=0.85), medianprops=dict(color="black", lw=1.4),
                     flierprops=dict(marker="o", markersize=2.5, alpha=0.35))
    bp2 = ax.boxplot(data_comm, positions=pos_c, widths=0.30, patch_artist=True,
                     boxprops=dict(facecolor="#fd8d3c", alpha=0.85), medianprops=dict(color="black", lw=1.4),
                     flierprops=dict(marker="o", markersize=2.5, alpha=0.35))
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Relative L2 Error (p=1000)")
    ax.set_title("(B) Estimation Error Distribution (R=500, p=1000)")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Full-Parameter L2", "Common-Parameter L2"], frameon=False, fontsize=8.5, loc="upper left")

    # Panel C: 95% CI & SCB Coverage Calibration
    ax = axes[2]
    x_c = np.arange(len(methods))
    w_c = 0.25
    marg300 = [sum300.loc[m, "Cov_95_Marg"] for m in methods]
    marg1000 = [sum1000.loc[m, "Cov_95_Marg"] for m in methods]
    scb1000 = [sum1000.loc[m, "Cov_95_SCB"] if not np.isnan(sum1000.loc[m, "Cov_95_SCB"]) else 0.0 for m in methods]
    c1 = ax.bar(x_c - w_c, marg300, w_c, label="95% Marg CP (p=300)", color="#1f77b4")
    c2 = ax.bar(x_c, marg1000, w_c, label="95% Marg CP (p=1000)", color="#2ca02c")
    c3 = ax.bar(x_c + w_c, scb1000, w_c, label="95% SCB CP (p=1000)", color="#9467bd")
    ax.axhline(0.95, color="#333333", linestyle="--", lw=1.3, label="Nominal 0.95")
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    for idx_b, bar in enumerate(c3):
        h = bar.get_height()
        txt = f"{h:.3f}" if idx_b == 0 else "N/A"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, txt, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_c)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.30)
    ax.set_ylabel("Empirical Coverage Probability")
    ax.set_title("(C) 95% Wald CI & SCB Calibration (R=500)")
    ax.legend(frameon=False, fontsize=7.8, loc="upper center", ncol=2)

    fig.suptitle("Stress Test 1: 100% Same-Sign Heterogeneous Interference + Heteroskedasticity (R=500)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig1_stress_test_1")


def plot_fig2_stress_test_2() -> None:
    df_sum = pd.read_csv(os.path.join(DATA_DIR, "stress_test_2_summary.csv"))
    s2a = df_sum[df_sum["Scenario"] == "2A_WideDynamicRange"].set_index("Method")
    s2b = df_sum[df_sum["Scenario"] == "2B_ProportionalScaling_EmptySg"].set_index("Method")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: 2A Wide Dynamic Range
    ax = axes[0]
    m_a = ["New_DSHP", "Old_EntryGap"]
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2, [s2a.loc[m, "F1_or_ExactEmpty"] for m in m_a], w, color="#1f77b4", label="Common Support F1")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, [s2a.loc[m, "Missed_or_FP"] for m in m_a], w, color="#d62728", alpha=0.85, label="Missed True Signals (FN)")
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.4f}", ha="center", fontsize=9, fontweight="bold", color="#1f77b4")
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, f"{bar.get_height():.2f}", ha="center", fontsize=9, fontweight="bold", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(["New DSHP", "Old DSHP (Entry-gap)"])
    ax.set_ylim(0, 1.18)
    ax2.set_ylim(0, 3.8)
    ax.set_ylabel("Support F1 Score", color="#1f77b4")
    ax2.set_ylabel("Avg Missed Common Signals (out of 4)", color="#d62728")
    ax.set_title("(A) Scenario 2A: Wide Dynamic Range (3.0, 0.8, -0.8, 0.8)")

    # Panel B: 2B Proportional Scaling (Empty Sg)
    ax = axes[1]
    m_b = ["New_DSHP", "Old_SVD"]
    b1 = ax.bar(x - w / 2, [s2b.loc[m, "F1_or_ExactEmpty"] for m in m_b], w, color="#2ca02c", label="Exact Empty-Support Rate")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, [s2b.loc[m, "Missed_or_FP"] for m in m_b], w, color="#ff7f0e", alpha=0.85, label="Avg False Positives")
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.4f}", ha="center", fontsize=9, fontweight="bold", color="#2ca02c")
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, f"{bar.get_height():.2f}", ha="center", fontsize=9, fontweight="bold", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(["New DSHP", "Old DSHP (SVD)"])
    ax.set_ylim(0, 1.18)
    ax2.set_ylim(0, 3.8)
    ax.set_ylabel("Exact Empty-Support Rate", color="#2ca02c")
    ax2.set_ylabel("Avg False Positives in S_g_hat", color="#ff7f0e")
    ax.set_title("(B) Scenario 2B: Proportional Scaling (True S_g* = Empty)")

    fig.suptitle("Stress Test 2: Dynamic-Range Immunity & Empty-Support Detection (R=500, p=300)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig2_stress_test_2")


def plot_fig3_stress_test_3() -> None:
    df3 = pd.read_csv(os.path.join(DATA_DIR, "stress_test_3_summary.csv"))
    tau = df3["tau_N"].values

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # Panel A: Retention curve
    ax = axes[0]
    ax.plot(tau, df3["pool_retention_prob"], "o-", color="#1f77b4", lw=2.2, ms=7)
    for idx_pt, (x_v, y_v) in enumerate(zip(tau, df3["pool_retention_prob"])):
        dy = -16 if idx_pt == 1 else 8
        ax.annotate(f"{y_v:.3f}", (x_v, y_v), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.5)
    ax.set_ylim(-0.06, 1.16)
    ax.set_xlabel(r"Perturbation Radius $\tau_N$")
    ax.set_ylabel(r"Pooling Retention Probability $P(0 \in \widehat{S}_g)$")
    ax.set_title("(A) Variational Phase Transition (R=500/point)")

    # Panel B: DSHP MSE vs Local MSE
    ax = axes[1]
    ax.errorbar(tau, df3["dshp_coord0_mse_mean"], yerr=1.96 * df3["dshp_coord0_mse_se"],
                fmt="o-", color="#1f77b4", lw=2.2, ms=6.5, capsize=3.5, label="DSHP Adaptive MSE")
    ax.errorbar(tau, df3["local_coord0_mse_mean"], yerr=1.96 * df3["local_coord0_mse_se"],
                fmt="s--", color="#d62728", lw=2.0, ms=6, capsize=3.5, label="Local FWL Unpooled MSE")
    ax.set_xlabel(r"Perturbation Radius $\tau_N$")
    ax.set_ylabel("Weighted MSE on Coordinate 0")
    ax.set_title("(B) Adaptive Bias-Variance Trade-off (±1.96 SE)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # Panel C: Conditional 95% Coverage + Cochran's Q
    ax = axes[2]
    valid = df3["pooled_ci_cov_when_retained"].notna()
    ax.plot(tau[valid], df3.loc[valid, "pooled_ci_cov_when_retained"], "D-", color="#2ca02c", lw=2.2, ms=6.5, label="95% CI Coverage | Retained")
    ax.axhline(0.95, color="#333333", linestyle="--", lw=1.2, label="Nominal 0.95")
    ax.set_ylim(0.5, 1.05)
    ax.set_xlabel(r"Perturbation Radius $\tau_N$")
    ax.set_ylabel("95% CI Coverage (When Pooled)", color="#2ca02c")
    ax2 = ax.twinx()
    ax2.plot(tau, df3["Q_stat_0_mean"], "^:", color="#9467bd", lw=1.8, ms=6, label="Mean Cochran's Q")
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.set_ylabel("Mean Cochran's Q Statistic", color="#9467bd")
    ax.set_title("(C) Pooled CI Coverage & Cochran's Q")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.2, loc="center left", bbox_to_anchor=(0.01, 0.56))

    fig.suptitle("Stress Test 3: Unequal Sample Sizes (n_k in [110, 380]) & Approximate-Equality Phase Transition (R=500)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig3_stress_test_3_phase_transition")


def plot_fig4_gtex_results() -> None:
    inf_demo = pd.read_csv(os.path.join(DATA_DIR, "gtex_demo_inference_table.csv"))
    inf_real = pd.read_csv(os.path.join(DATA_DIR, "gtex_real_raw_svd3_inference_table.csv"))
    sp_demo = pd.read_csv(os.path.join(DATA_DIR, "gtex_demo_paired_splits_100.csv"))
    sp_mofa = pd.read_csv(os.path.join(DATA_DIR, "gtex_real_mofa_paired_splits_100.csv"))
    t_mofa = pd.read_csv(os.path.join(DATA_DIR, "gtex_real_mofa_tissue_mse_summary.csv"))

    with open(os.path.join(DATA_DIR, "gtex_summary.json"), "r", encoding="utf-8") as f:
        gsum = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel A: Real GTEx Common-Gene Donor-Clustered vs Independent CI & SCB
    ax = axes[0]
    y_pos = np.arange(len(inf_real))[::-1]
    for i, row in inf_real.iterrows():
        yp = y_pos[i]
        # SCB (wide thin)
        ax.hlines(yp, row["Clustered_95_SCB_Low"], row["Clustered_95_SCB_High"], color="#9467bd", lw=2.0, alpha=0.75, label="95% Clustered SCB" if i == 0 else "")
        # Clustered 95% CI (medium)
        ax.hlines(yp, row["Clustered_95_CI_Low"], row["Clustered_95_CI_High"], color="#1f77b4", lw=4.2, label="95% Clustered Wald CI" if i == 0 else "")
        # Independent HC1 95% CI (inner markers)
        ax.plot([row["Indep_95_CI_Low"], row["Indep_95_CI_High"]], [yp, yp], "|", color="#ff7f0e", ms=10, mew=2.0, label="95% Indep HC1 CI ends" if i == 0 else "")
        ax.plot(row["Pooled_Beta"], yp, "o", color="#111111", ms=6, zorder=5)
    ax.axvline(0, color="#666666", linestyle="--", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['Symbol']}\n({r['SE_Inflation_Ratio']:.2f}x SE)" for _, r in inf_real.iterrows()], fontsize=9)
    ax.set_xlabel("Pooled Common Effect Estimate (Beta_g)")
    ax.set_title("(A) Real GTEx (SVD3): Common-Gene 95% CI & SCB")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # Panel B: Paired 80/20 Split Test MSE (S=100) for Demo & Real MOFA
    ax = axes[1]
    groups = [
        ("Demo\n(p=240)", sp_demo, gsum["demo"]),
        ("Real GTEx\n(MOFA, p=5999)", sp_mofa, gsum["real_mofa"]),
    ]
    offsets = [-0.24, 0.0, 0.24]
    cols_m = ["MSE_DSHP", "MSE_Local_ABESS", "MSE_Pooled_Lasso"]
    m_colors = [COLORS["New_DSHP"], COLORS["Local_ABESS"], COLORS["Pooled_Lasso"]]
    m_labels = ["DSHP", "Local ABESS", "Pooled Lasso"]
    for g_idx, (g_label, df_sp, meta) in enumerate(groups):
        for m_idx, (col, clr) in enumerate(zip(cols_m, m_colors)):
            pos = g_idx + offsets[m_idx]
            bp = ax.boxplot([df_sp[col].values], positions=[pos], widths=0.20, patch_artist=True,
                            boxprops=dict(facecolor=clr, alpha=0.82),
                            medianprops=dict(color="black", lw=1.4),
                            flierprops=dict(marker="o", markersize=2.5, alpha=0.4))
    # Legend proxies
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, alpha=0.82, label=l) for c, l in zip(m_colors, m_labels)]
    ax.set_xticks([0, 1])
    ax.set_xticklabels([
        f"GTEx Demo (S=100)\np_loc={gsum['demo']['Wilcoxon_p_vs_Local']:.1e}\np_pool={gsum['demo']['Wilcoxon_p_vs_Pooled']:.1e}",
        f"Real GTEx MOFA (S=100)\np_loc={gsum['real_mofa']['Wilcoxon_p_vs_Local']:.1e}\np_pool={gsum['real_mofa']['Wilcoxon_p_vs_Pooled']:.1e}",
    ], fontsize=8.8)
    ax.set_ylabel("Donor-Grouped Test MSE")
    ax.set_title("(B) 100-Split Test MSE Distribution")
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper right")

    # Panel C: Real GTEx MOFA Per-Tissue Mean Test MSE (S=100)
    ax = axes[2]
    y_t = np.arange(len(t_mofa))
    h_bar = 0.26
    ax.barh(y_t - h_bar, t_mofa["DSHP_MSE_mean"], h_bar, color=COLORS["New_DSHP"], label="DSHP")
    ax.barh(y_t, t_mofa["Local_ABESS_MSE_mean"], h_bar, color=COLORS["Local_ABESS"], label="Local ABESS")
    ax.barh(y_t + h_bar, t_mofa["Pooled_Lasso_MSE_mean"], h_bar, color=COLORS["Pooled_Lasso"], label="Pooled Lasso")
    ax.set_yticks(y_t)
    short_names = [t.replace("Esophagus - ", "Esoph. ").replace("Heart - ", "Heart ").replace("Artery - ", "Art. ").replace("Nerve - ", "Nerve ") for t in t_mofa["Tissue"]]
    ax.set_yticklabels(short_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Mean Test MSE across S=100 Splits")
    ax.set_title("(C) Real GTEx MOFA: Per-Tissue Test MSE")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right", bbox_to_anchor=(1.01, 0.99))

    fig.suptitle("GTEx 10-Tissue Multi-Center Experiments (N=2,287, Donor-Grouped S=100 Splits)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig4_gtex_results")


def plot_fig5_prop1_and_r() -> None:
    p1_py = pd.read_csv(os.path.join(DATA_DIR, "prop1_verification_100seeds.csv"))
    p1_r = pd.read_csv(os.path.join(DATA_DIR, "r_prop1_verification_20seeds.csv"))
    sum_py = pd.read_csv(os.path.join(DATA_DIR, "stress_test_1_p300_summary.csv")).set_index("Method").loc["New_DSHP"]
    sum_r = pd.read_csv(os.path.join(DATA_DIR, "r_stress_test_1_summary.csv")).iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.5))

    # Panel A: Proposition 1 max errors on log10 scale
    ax = axes[0]
    cols = ["max_diff_Sigma_agg", "max_diff_g_agg", "max_diff_beta_g", "max_diff_Omega_HC1", "max_diff_Omega_Clustered"]
    short_c = ["Sigma_agg", "g_agg", "beta_g", "Omega_HC1", "Omega_Clu"]
    x = np.arange(len(cols))
    w = 0.34
    py_max = [max(float(p1_py[c].max()), 1e-17) for c in cols]
    r_max = [max(float(p1_r[c].max()), 1e-17) for c in cols]
    ax.bar(x - w / 2, py_max, w, color="#1f77b4", label="Python (max over 100 seeds)")
    ax.bar(x + w / 2, r_max, w, color="#17becf", label="R (max over 20 seeds)")
    ax.axhline(1e-12, color="#d62728", linestyle="--", lw=1.3, label="Verification Threshold (1e-12)")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e-10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_c, rotation=15)
    ax.set_ylabel("Max Absolute Algebraic Discrepancy")
    ax.set_title("(A) Proposition 1 Exact FWL Schur Identity")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel B: Python vs R Stress Test 1 Metrics
    ax = axes[1]
    metric_names = ["Sg F1", "Exact Sg", "95% Marg CP", "95% SCB CP", "Full L2", "Comm L2"]
    py_vals = [sum_py["Sg_F1_mean"], sum_py["Exact_Sg_Recovery_Rate"], sum_py["Cov_95_Marg"], sum_py["Cov_95_SCB"], sum_py["Full_L2_mean"], sum_py["Comm_L2_mean"]]
    r_vals = [sum_r["Sg_F1_mean"], sum_r["Exact_Sg_Rate"], sum_r["Cov_95_Marg"], sum_r["Cov_95_SCB"], sum_r["Full_L2_mean"], sum_r["Comm_L2_mean"]]
    x2 = np.arange(len(metric_names))
    w2 = 0.36
    b1 = ax.bar(x2 - w2 / 2, py_vals, w2, color="#1f77b4", label="Python DSHP (R=500, p=300)")
    b2 = ax.bar(x2 + w2 / 2, r_vals, w2, color="#17becf", label="R DSHP (R=100, p=200)")
    for b_idx, bars in enumerate((b1, b2)):
        dx = -0.03 if b_idx == 0 else 0.03
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x2)
    ax.set_xticklabels(metric_names, rotation=15)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Metric Value")
    ax.set_title("(B) Python vs. R DSHP Stress Test 1 Comparison")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.suptitle("Cross-Language Algebraic Identity & Monte Carlo Verification (Python vs. R)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig5_prop1_and_r_verification")


def main() -> None:
    plot_fig1_stress_test_1()
    plot_fig2_stress_test_2()
    plot_fig3_stress_test_3()
    plot_fig4_gtex_results()
    plot_fig5_prop1_and_r()
    print("All 5 figures generated cleanly in gemini/figures/!")


if __name__ == "__main__":
    main()
