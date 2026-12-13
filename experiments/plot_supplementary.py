#!/usr/bin/env python3
"""
Generate supplementary publication-quality figures (fig6 - fig10) in gemini/figures/
from the Exp S1, S2, S3, and S4 CSV outputs in gemini/data/.
"""

from __future__ import annotations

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
    "font.size": 10.0,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})

METHOD_STYLE = {
    "Oracle":        {"color": "#2ca02c", "marker": "s", "ls": "--", "label": "Oracle"},
    "New_DSHP_BIC":  {"color": "#1f77b4", "marker": "o", "ls": "-",  "label": "New DSHP (BIC)"},
    "New_DSHP_GIC":  {"color": "#17becf", "marker": "D", "ls": "-",  "label": "New DSHP (GIC)"},
    "Old_DSHP":      {"color": "#d62728", "marker": "^", "ls": "-.", "label": "Old DSHP (SVD)"},
    "MOLAR":         {"color": "#ff7f0e", "marker": "v", "ls": ":",  "label": "MOLAR"},
    "RME":           {"color": "#9467bd", "marker": "P", "ls": ":",  "label": "RME"},
    "PerFL_RSR":     {"color": "#8c564b", "marker": "X", "ls": ":",  "label": "PerFL-RSR"},
    "LocalLasso":    {"color": "#7f7f7f", "marker": "<", "ls": "--", "label": "Local Lasso"},
    "PooledLasso":   {"color": "#e377c2", "marker": ">", "ls": "--", "label": "Pooled Lasso"},
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig6_ablation_and_phase() -> None:
    s1 = pd.read_csv(os.path.join(DATA_DIR, "exp_s1_ablation_p1000_summary.csv"))
    s2 = pd.read_csv(os.path.join(DATA_DIR, "exp_s2_phase_bic_gic_summary.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    # Panel A: S1 Exact Recovery & FP
    ax = axes[0, 0]
    y = np.arange(len(s1))
    short_cfg = [c.replace(" (default)", "\n(default)").replace("_", " ") for c in s1["Config"]]
    colors_bar = ["#17becf" if "GIC" in c else "#1f77b4" for c in s1["Config"]]
    bars = ax.barh(y, s1["Exact_Recovery"], height=0.58, color=colors_bar, alpha=0.88)
    for bar, fp_v, f1_v in zip(bars, s1["FP_mean"], s1["Sg_F1_mean"]):
        w_val = bar.get_width()
        ax.text(w_val + 0.015, bar.get_y() + bar.get_height() / 2,
                f"{w_val*100:.1f}% (FP={fp_v:.3f}, F1={f1_v:.3f})", va="center", fontsize=8.3)
    ax.set_yticks(y)
    ax.set_yticklabels(short_cfg, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.55)
    ax.set_xlabel("Exact Common Support Recovery Rate")
    ax.set_title("(A) Exp S1: Support Recovery Ablation (p=1000, R=200)")

    # Panel B: S1 95% Marginal & SCB Coverage
    ax = axes[0, 1]
    h = 0.34
    ax.barh(y - h / 2, s1["Cov_95_Marg"], height=h, color="#1f77b4", label="95% Marginal CI Coverage")
    ax.barh(y + h / 2, s1["Cov_95_SCB"], height=h, color="#9467bd", label="95% SCB Coverage")
    ax.axvline(0.95, color="#333333", linestyle="--", lw=1.4, label="Nominal 0.95")
    for idx_r, row in s1.iterrows():
        ax.text(row["Cov_95_Marg"] + 0.004, idx_r - h / 2, f"{row['Cov_95_Marg']:.3f}", va="center", fontsize=8.0)
        ax.text(row["Cov_95_SCB"] + 0.004, idx_r + h / 2, f"{row['Cov_95_SCB']:.3f}", va="center", fontsize=8.0)
    ax.set_yticks(y)
    ax.set_yticklabels(short_cfg, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0.86, 1.07)
    ax.set_xlabel("Empirical Coverage Probability")
    ax.set_title("(B) Exp S1: HC1 vs HC0 & BIC vs GIC Calibration (p=1000)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right", bbox_to_anchor=(1.01, 0.99))

    # Panel C: S2 Phase Transition Retention Curve (BIC vs GIC)
    ax = axes[1, 0]
    for ic, clr, mk, lbl in (("bic", "#1f77b4", "o", "DSHP (BIC: psi_N = log N)"),
                              ("gic", "#d62728", "s", "DSHP (GIC: psi_N = log N log log N)")):
        sub = s2[s2["ic_type"] == ic]
        ax.plot(sub["tau_N"], sub["pool_retention_prob"], marker=mk, color=clr, lw=2.2, ms=6.5, label=lbl)
    ax.axhline(0.5, color="#666666", linestyle=":", lw=1.2)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel(r"Perturbation Radius $\tau_N$")
    ax.set_ylabel(r"Pooling Retention Probability $P(0 \in \widehat{S}_g)$")
    ax.set_title("(C) Exp S2: Fine Phase-Transition Curve (R=300/point)")
    ax.legend(frameon=False, fontsize=9.0, loc="lower left")

    # Panel D: S2 Adaptive MSE Curve (BIC vs GIC vs Local FWL)
    ax = axes[1, 1]
    sub_bic = s2[s2["ic_type"] == "bic"]
    sub_gic = s2[s2["ic_type"] == "gic"]
    ax.errorbar(sub_bic["tau_N"], sub_bic["dshp_coord0_mse_mean"], yerr=1.96 * sub_bic["dshp_coord0_mse_se"],
                fmt="o-", color="#1f77b4", lw=2.0, ms=5.5, capsize=3, label="DSHP (BIC)")
    ax.errorbar(sub_gic["tau_N"], sub_gic["dshp_coord0_mse_mean"], yerr=1.96 * sub_gic["dshp_coord0_mse_se"],
                fmt="s-", color="#d62728", lw=2.0, ms=5.5, capsize=3, label="DSHP (GIC)")
    ax.plot(sub_bic["tau_N"], sub_bic["local_coord0_mse_mean"], "^--", color="#2ca02c", lw=1.8, ms=5.5, label="Local FWL Unpooled")
    ax.set_xlabel(r"Perturbation Radius $\tau_N$")
    ax.set_ylabel("Weighted MSE on Coordinate 0")
    ax.set_title("(D) Exp S2: BIC vs GIC Bias-Variance Trade-off (±1.96 SE)")
    ax.legend(frameon=False, fontsize=9.0, loc="upper left")

    fig.suptitle("Supplementary Exps S1 & S2: Hyperparameter Ablation (p=1000) & Fine Phase-Transition Analysis", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig6_ablation_and_phase")


def plot_fig7_heterogeneity() -> None:
    df = pd.read_csv(os.path.join(DATA_DIR, "exp_s3a_heterogeneity_summary.csv"))
    methods_all = ["Oracle", "New_DSHP_BIC", "New_DSHP_GIC", "Old_DSHP", "MOLAR", "RME", "PerFL_RSR", "LocalLasso", "PooledLasso"]
    methods_sg = ["Oracle", "New_DSHP_BIC", "New_DSHP_GIC", "Old_DSHP"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    # Top-Left: Full L2 vs pi_het
    ax = axes[0, 0]
    sub_pi = df[df["sweep"] == "pi_het"]
    for m in methods_all:
        sm = sub_pi[sub_pi["method"] == m].sort_values("param_val")
        st = METHOD_STYLE[m]
        ax.plot(sm["param_val"], sm["full_l2_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.0, ms=6, label=st["label"])
    ax.set_xlabel(r"Heterogeneous Prevalence $\pi_{\mathrm{het}}$ ($s_d = 20$)")
    ax.set_ylabel("Relative Full-Parameter L2 Error")
    ax.set_title("(A) Full L2 Error vs Heterogeneity Prevalence")
    ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper left")

    # Top-Right: Full L2 vs s_d
    ax = axes[0, 1]
    sub_sd = df[df["sweep"] == "s_d"]
    for m in methods_all:
        sm = sub_sd[sub_sd["method"] == m].sort_values("param_val")
        st = METHOD_STYLE[m]
        ax.plot(sm["param_val"], sm["full_l2_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.0, ms=6, label=st["label"])
    ax.set_xlabel(r"Heterogeneous Support Size $s_d$ ($\pi_{\mathrm{het}} = 0.3$)")
    ax.set_ylabel("Relative Full-Parameter L2 Error")
    ax.set_title("(B) Full L2 Error vs Heterogeneous Support Size")

    # Bottom-Left: Global Parameter L2 Error vs pi_het
    ax = axes[1, 0]
    methods_glob = ["Oracle", "New_DSHP_BIC", "New_DSHP_GIC", "Old_DSHP", "MOLAR", "RME", "LocalLasso", "PooledLasso"]
    for m in methods_glob:
        sm = sub_pi[sub_pi["method"] == m].sort_values("param_val")
        st = METHOD_STYLE[m]
        ax.plot(sm["param_val"], sm["global_l2_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.0, ms=6.0, label=st["label"])
    ax.set_xlabel(r"Heterogeneous Prevalence $\pi_{\mathrm{het}}$ ($s_d = 20$)")
    ax.set_ylabel("Relative Common-Parameter L2 Error")
    ax.set_title("(C) Common-Parameter Estimation Error vs Prevalence")
    ax.legend(frameon=False, fontsize=8.0, ncol=2, loc="upper left")

    # Bottom-Right: Full Support F1 vs s_d
    ax = axes[1, 1]
    for m in methods_all:
        sm = sub_sd[sub_sd["method"] == m].sort_values("param_val")
        st = METHOD_STYLE[m]
        ax.plot(sm["param_val"], sm["supp_f1_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.0, ms=6, label=st["label"])
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(r"Heterogeneous Support Size $s_d$ ($\pi_{\mathrm{het}} = 0.3$)")
    ax.set_ylabel("Per-Node Full Support F1")
    ax.set_title("(D) Full Support Selection F1 vs s_d")

    fig.suptitle("Exp S3A: 9-Method Heterogeneity Stress Benchmark (K=20, n_k=200, p=500, R=50)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig7_exp_s3a_heterogeneity")


def plot_fig8_scalability() -> None:
    df = pd.read_csv(os.path.join(DATA_DIR, "exp_s3b_scaling_summary.csv"))
    methods_plot = ["Oracle", "New_DSHP_BIC", "New_DSHP_GIC", "Old_DSHP", "MOLAR", "RME", "LocalLasso", "PooledLasso"]
    axes_spec = [
        ("p", "Ambient Dimension p (K=15, n_k=220)"),
        ("K", "Number of Centers K (n_k=200, p=500)"),
        ("n_k", "Local Sample Size n_k (K=15, p=500)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6))

    for col_i, (axis_key, xlabel) in enumerate(axes_spec):
        sub = df[df["axis"] == axis_key]
        # Top row: Full L2 Error
        ax = axes[0, col_i]
        for m in methods_plot:
            sm = sub[sub["method"] == m].sort_values("param_val")
            st = METHOD_STYLE[m]
            ax.plot(sm["param_val"], sm["full_l2_mean"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.0, ms=6, label=st["label"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Relative Full-Parameter L2 Error")
        ax.set_title(f"({chr(65 + col_i)}) Estimation Error vs {axis_key}")
        if col_i == 0:
            ax.legend(frameon=False, fontsize=7.6, ncol=2, loc="center left", bbox_to_anchor=(0.01, 0.72))

        # Bottom row: New DSHP 95% CI & SCB Coverage + CI Length
        ax_b = axes[1, col_i]
        ax_r = ax_b.twinx()
        for m, clr, mk, lbl_m in (("New_DSHP_BIC", "#1f77b4", "o", "BIC"), ("New_DSHP_GIC", "#17becf", "D", "GIC")):
            sm = sub[sub["method"] == m].sort_values("param_val")
            ax_b.plot(sm["param_val"], sm["cov_marg_mean"], marker=mk, color=clr, lw=2.0, ms=6, label=f"{lbl_m} Marg CP")
            ax_b.plot(sm["param_val"], sm["cov_scb_mean"], marker=mk, color=clr, ls="--", lw=1.6, ms=5, alpha=0.85, label=f"{lbl_m} SCB CP")
            if m == "New_DSHP_BIC":
                ax_r.plot(sm["param_val"], sm["ci_len_mean"], "s:", color="#d62728", lw=1.8, ms=5.5, label="95% CI Width")
        ax_b.axhline(0.95, color="#333333", linestyle=":", lw=1.2)
        ax_b.set_ylim(0.75, 1.05)
        ax_b.set_xlabel(xlabel)
        ax_b.set_ylabel("Empirical Coverage Probability")
        ax_r.set_ylabel("Mean 95% Wald CI Width", color="#d62728")
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        ax_b.set_title(f"({chr(68 + col_i)}) Inference Calibration & CI Width vs {axis_key}")
        if col_i == 0:
            l1, lb1 = ax_b.get_legend_handles_labels()
            l2, lb2 = ax_r.get_legend_handles_labels()
            ax_b.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=7.5, loc="lower left")

    fig.suptitle("Exp S3B: High-Dimensional Scalability (p, K, n_k) & sqrt(N) Inference Calibration (R=50)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig8_exp_s3b_scalability")


def plot_fig9_noise_robustness() -> None:
    df = pd.read_csv(os.path.join(DATA_DIR, "exp_s3c_noise_summary.csv"))
    noise_order = ["gaussian", "heteroskedastic", "t5", "t3", "contam5", "contam10"]
    noise_labels = ["Gaussian\nN(0,1)", "Hetero-\nskedastic", "Student-t\n(df=5)", "Student-t\n(df=3)", "Contam.\n10% N(0,5²)", "Contam.\n10% N(0,10²)"]
    methods_bar = ["Oracle", "New_DSHP_BIC", "New_DSHP_GIC", "Old_DSHP", "MOLAR", "RME", "LocalLasso", "PooledLasso"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Panel A: Full L2 Error across 6 noise types
    ax = axes[0]
    x = np.arange(len(noise_order))
    n_m = len(methods_bar)
    w = 0.82 / n_m
    for idx_m, m in enumerate(methods_bar):
        sub = df[df["method"] == m].set_index("noise_type").loc[noise_order]
        st = METHOD_STYLE[m]
        offset = (idx_m - (n_m - 1) / 2.0) * w
        ax.bar(x + offset, sub["full_l2_mean"], width=w, color=st["color"], alpha=0.88, label=st["label"])
    ax.set_xticks(x)
    ax.set_xticklabels(noise_labels, fontsize=8.8)
    ax.set_ylabel("Relative Full-Parameter L2 Error")
    ax.set_title("(A) Estimation Error Under Heavy-Tailed & Contaminated Noise (R=100)")
    ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper left")

    # Panel B: New DSHP HC1 Inference Coverage & Sg_F1 across noise types
    ax = axes[1]
    sub_bic = df[df["method"] == "New_DSHP_BIC"].set_index("noise_type").loc[noise_order]
    sub_gic = df[df["method"] == "New_DSHP_GIC"].set_index("noise_type").loc[noise_order]
    ax.plot(x, sub_bic["sg_f1_mean"], "o-", color="#2ca02c", lw=2.2, ms=6.5, label="BIC Sg_F1")
    ax.plot(x, sub_gic["sg_f1_mean"], "s--", color="#17becf", lw=2.0, ms=6, label="GIC Sg_F1")
    ax.plot(x, sub_bic["cov_marg_mean"], "D-", color="#1f77b4", lw=2.2, ms=6.5, label="BIC 95% Marg CP")
    ax.plot(x, sub_bic["cov_scb_mean"], "^-", color="#9467bd", lw=2.0, ms=6.5, label="BIC 95% SCB CP")
    ax.axhline(0.95, color="#333333", linestyle="--", lw=1.2, label="Nominal 0.95")
    for xi, cp_v in enumerate(sub_bic["cov_marg_mean"]):
        ax.text(xi, cp_v - 0.045, f"{cp_v:.3f}", ha="center", fontsize=8.0, color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(noise_labels, fontsize=8.8)
    ax.set_ylim(0.55, 1.06)
    ax.set_ylabel("Support F1 / Empirical Coverage")
    ax.set_title("(B) New DSHP Support Recovery & HC1 Inference Robustness (R=100)")
    ax.legend(frameon=False, fontsize=8.4, loc="lower left")

    fig.suptitle("Exp S3C: Robustness to Heteroskedasticity, Heavy Tails (t5/t3), and Outliers (K=20, n_k=200, p=300)", fontsize=13.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig9_exp_s3c_noise_robustness")


def plot_fig10_gtex_deep() -> None:
    s4a = pd.read_csv(os.path.join(DATA_DIR, "exp_s4a_gtex_nfactors_summary.csv"))
    s4b_raw = pd.read_csv(os.path.join(DATA_DIR, "exp_s4b_gtex_mofa_8methods_raw.csv"))
    s4b_sum = pd.read_csv(os.path.join(DATA_DIR, "exp_s4b_gtex_mofa_8methods_summary.csv"))
    s4c = pd.read_csv(os.path.join(DATA_DIR, "exp_s4c_rab3a_sweep_summary.csv"))
    s4d_raw = pd.read_csv(os.path.join(DATA_DIR, "exp_s4d_gtex_stage4_tuning_raw.csv"))
    s4d_sum = pd.read_csv(os.path.join(DATA_DIR, "exp_s4d_gtex_stage4_tuning_summary.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4))

    # Panel A: S4A Raw GTEx n_factors overfitting curve vs MOFA
    ax = axes[0]
    nf = s4a["n_factors"].values
    ax.plot(nf, s4a["DSHP_BIC_mean"], "o-", color="#1f77b4", lw=2.2, ms=6.5, label="DSHP-BIC Mean MSE")
    ax.plot(nf, s4a["DSHP_BIC_median"], "o--", color="#1f77b4", lw=1.6, ms=5.5, alpha=0.75, label="DSHP-BIC Median MSE")
    ax.plot(nf, s4a["Local_ABESS_mean"], "s-", color="#ff7f0e", lw=2.0, ms=6, label="Local ABESS Mean MSE")
    mofa_enet = float(s4d_sum.loc[s4d_sum["Variant"] == "New_DSHP_S4_ElasticNetCV", "Test_MSE_mean"].iloc[0])
    mofa_gic = float(s4b_sum.loc[s4b_sum["Method"] == "New_DSHP_BIC", "Test_MSE_mean"].iloc[0])
    ax.axhline(mofa_gic, color="#2ca02c", linestyle=":", lw=1.8, label=f"MOFA + DSHP-GIC ({mofa_gic:.3f})")
    ax.axhline(mofa_enet, color="#d62728", linestyle="-.", lw=1.8, label=f"MOFA + DSHP-S4-ENet ({mofa_enet:.3f})")
    ax.set_xlabel("Within-Tissue Training SVD Factors (n_factors)")
    ax.set_ylabel("Donor-Grouped Test MSE (S=50)")
    ax.set_title("(A) Exp S4A: p>>n SVD Overfitting vs MOFA")
    ax.legend(frameon=False, fontsize=7.9, loc="upper left")

    # Panel B: S4B + S4D Real GTEx MOFA 10-Variant Benchmark (S=100)
    ax = axes[1]
    s4b_idx = s4b_sum.set_index("Method")
    s4d_idx = s4d_sum.set_index("Variant")
    items = [
        ("New DSHP\n+S4-ENet", s4d_raw["MSE_S4_ElasticNetCV"].values, s4d_idx.loc["New_DSHP_S4_ElasticNetCV", "Avg_Selected_Genes"], "#2ca02c"),
        ("New DSHP\n+S4-Lasso", s4d_raw["MSE_S4_LassoCV"].values, s4d_idx.loc["New_DSHP_S4_LassoCV", "Avg_Selected_Genes"], "#1f77b4"),
        ("RME", s4b_raw["MSE_RME"].values, s4b_idx.loc["RME", "Avg_Selected_Genes"], "#8c564b"),
        ("MOLAR", s4b_raw["MSE_MOLAR"].values, s4b_idx.loc["MOLAR", "Avg_Selected_Genes"], "#e377c2"),
        ("Local\nLassoCV", s4b_raw["MSE_Local_LassoCV"].values, s4b_idx.loc["Local_LassoCV", "Avg_Selected_Genes"], "#7f7f7f"),
        ("Old\nDSHP", s4b_raw["MSE_Old_DSHP"].values, s4b_idx.loc["Old_DSHP", "Avg_Selected_Genes"], "#d62728"),
        ("Pooled\nLassoCV", s4b_raw["MSE_Pooled_LassoCV"].values, s4b_idx.loc["Pooled_LassoCV", "Avg_Selected_Genes"], "#9467bd"),
        ("New DSHP\n+S4-GIC", s4b_raw["MSE_New_DSHP_BIC"].values, s4b_idx.loc["New_DSHP_BIC", "Avg_Selected_Genes"], "#17becf"),
        ("Local\nABESS", s4b_raw["MSE_Local_ABESS"].values, s4b_idx.loc["Local_ABESS", "Avg_Selected_Genes"], "#ff7f0e"),
    ]
    box_data = [it[1] for it in items]
    bp = ax.boxplot(box_data, patch_artist=True, widths=0.58,
                    medianprops=dict(color="black", lw=1.4),
                    flierprops=dict(marker="o", markersize=2.5, alpha=0.38))
    for patch, it in zip(bp["boxes"], items):
        patch.set_facecolor(it[3])
        patch.set_alpha(0.84)
    ax.set_ylim(0.24, 0.72)
    for idx_m, it in enumerate(items, start=1):
        mu = float(np.mean(it[1]))
        nnz = float(it[2])
        ax.text(idx_m, 0.246, f"{mu:.3f}\n({nnz:.0f}g)", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(range(1, len(items) + 1))
    ax.set_xticklabels([it[0] for it in items], fontsize=7.2)
    ax.set_ylabel("Donor-Grouped Test MSE (S=100)")
    ax.set_title("(B) Exp S4B/S4D: Real GTEx MOFA (S=100, Mean & Sparsity)")

    # Panel C: S4C RAB3A Sign-Flip Rejection Sweep
    ax = axes[2]
    g = s4c["rab3a_scale"].values
    ax.plot(g, s4c["RAB3A_Enter_Superset_Rate"], "o-", color="#9467bd", lw=2.2, ms=6.5, label="RAB3A Enters Stage-2 Superset")
    ax.plot(g, s4c["RAB3A_Rejected_into_U_Rate"], "s--", color="#2ca02c", lw=2.2, ms=6.5, label="RAB3A Rejected into U_hat")
    ax.plot(g, s4c["RAB3A_False_Inclusion_Rate"], "^-", color="#d62728", lw=2.2, ms=6.5, label="RAB3A Falsely in S_g_hat")
    ax.plot(g, s4c["Common_3Genes_Exact_Rate"], "D:", color="#1f77b4", lw=2.0, ms=6.0, label="Exact 3 True Common Genes")
    ax.set_ylim(-0.06, 1.15)
    ax.set_xticks(g)
    ax.set_xlabel(r"RAB3A Signal Multiplier $\gamma$")
    ax.set_ylabel("Rate across R=50 Replications")
    ax.set_title("(C) Exp S4C: Sign-Flip Gene (RAB3A) Rejection")
    ax.legend(frameon=False, fontsize=8.0, loc="center right")

    fig.suptitle("Exp S4: Deep GTEx Factor Sensitivity, Stage-4 Polygenic Tuning Benchmark & Sign-Flip Rejection", fontsize=13.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig10_exp_s4_gtex_deep")


def main() -> None:
    plot_fig6_ablation_and_phase()
    plot_fig7_heterogeneity()
    plot_fig8_scalability()
    plot_fig9_noise_robustness()
    plot_fig10_gtex_deep()
    print("All 5 supplementary figures (fig6 - fig10) generated cleanly in gemini/figures/!")


if __name__ == "__main__":
    main()
