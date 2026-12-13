#!/usr/bin/env python3
"""
Generate publication-grade figures (fig11..fig15) for the Codex-Gemini Consensus
Supplementary Experiments (Exp C1..C5), polished for zero text/legend overlap.
Outputs both PNG (300 DPI) and PDF into figures/.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "legend.fontsize": 8.4,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
})

GENE_MAP = {
    "ENSG00000005379.15": "TSPOAP1",
    "ENSG00000128739.20": "SNRPN",
    "ENSG00000028277.20": "POU2F2",
    "ENSG00000259291.2": "ZNF710-AS1",
    "ENSG00000161267.11": "BDH1",
    "ENSG00000074370.17": "CDIPT",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png & .pdf")


def plot_fig11_exp_c1() -> None:
    df_s = pd.read_csv(DATA / "exp_c1_gtex_raw_stage4_summary.csv")
    df_t = pd.read_csv(DATA / "exp_c1_gtex_raw_stage4_tail.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.2))
    plt.subplots_adjust(wspace=0.38)

    # Panel A: Common Raw Input-Unit MSE across 5 configs
    ax = axes[0]
    cfgs = ["screened_f0", "screened_f1", "screened_f3", "screened_f5", "top10_f3"]
    cfg_labels = ["Scr\nf=0", "Scr\nf=1", "Scr\nf=3", "Scr\nf=5", "Top10\nf=3"]
    methods = [
        ("DSHP_S4_L0GIC", "DSHP (L0-GIC)", "#D55E00"),
        ("DSHP_S4_ElasticNetCV", "DSHP (ENetCV)", "#0072B2"),
        ("DSHP_S4_HuberCV_L2", "DSHP (Huber-L2)", "#009E73"),
        ("Local_ElasticNetCV", "Local ENetCV", "#CC79A7"),
        ("Pooled_Lasso_Fixed", "Pooled (Fixed)", "#7F7F7F"),
        ("Pooled_LassoCV", "Pooled (CV)", "#222222"),
    ]
    x = np.arange(len(cfgs))
    w = 0.13
    for i, (mkey, mlab, col) in enumerate(methods):
        vals = [float(df_s[(df_s["Config"] == c) & (df_s["Method"] == mkey)]["Inp_MSE_Mean"].iloc[0]) for c in cfgs]
        ax.bar(x + (i - 2.5) * w, vals, width=w, label=mlab, color=col, alpha=0.9, edgecolor="white", linewidth=0.5)
        if mkey == "DSHP_S4_HuberCV_L2":
            x_star = x[-1] + (i - 2.5) * w
            ax.annotate(f"0.187* (Best!\nNB p=0.0024)", xy=(x_star, vals[-1]),
                        xytext=(3.55, 0.305),
                        arrowprops=dict(arrowstyle="->", color="#006B4E", lw=1.2),
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#006B4E",
                        bbox=dict(boxstyle="round,pad=0.25", fc="#EEF8F3", ec="#009E73", alpha=0.95))
    ax.set_xticks(x)
    ax.set_xticklabels(cfg_labels)
    ax.set_ylabel("Test MSE (Common Raw Input Units)")
    ax.set_title("(A) Raw Input-Unit MSE Across GTEx Configs")
    ax.set_ylim(0, 0.44)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.5, columnspacing=0.8)

    # Panel B: Additive Tail vs Normal Decomposition on screened_f3 (Input Scale)
    ax = axes[1]
    sub_t = df_t[df_t["Config"] == "screened_f3"].copy()
    m_order = [
        ("DSHP_S4_L0GIC", "DSHP L0-GIC"),
        ("DSHP_S4_LassoCV", "DSHP LassoCV"),
        ("DSHP_S4_ElasticNetCV", "DSHP ENetCV"),
        ("DSHP_S4_RidgeCV", "DSHP RidgeCV"),
        ("DSHP_S4_HuberCV_L2", "DSHP Huber-L2"),
        ("Local_ElasticNetCV", "Local ENetCV"),
        ("Pooled_Lasso_Fixed", "Pooled Fixed"),
        ("Pooled_LassoCV", "Pooled CV"),
    ]
    y_pos = np.arange(len(m_order))
    norm_vals = [float(sub_t[sub_t["Method"] == m]["Inp_MSE_Normal_Contrib"].iloc[0]) for m, _ in m_order]
    tail_vals = [float(sub_t[sub_t["Method"] == m]["Inp_MSE_Tail_Contrib"].iloc[0]) for m, _ in m_order]

    ax.barh(y_pos, norm_vals, height=0.60, color="#2B7BBA", label="Normal rows (99.59%, |y_std|<=5)")
    ax.barh(y_pos, tail_vals, left=norm_vals, height=0.60, color="#E66101", label="Extreme bursts (0.41%, |y_std|>5)")
    for idx, (nv, tv) in enumerate(zip(norm_vals, tail_vals)):
        ax.text(nv / 2, idx, f"{nv:.3f}", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        ax.text(nv + tv + 0.006, idx, f"tot={nv+tv:.3f}", ha="left", va="center", color="#222222", fontsize=8.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in m_order], fontsize=8.5)
    ax.set_ylim(len(m_order) + 0.85, -0.6)
    ax.set_xlim(0, 0.395)
    ax.set_xlabel("Additive Input-Unit MSE Contribution")
    ax.set_title("(B) Screened f=3: Normal vs Extreme Tail Split")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.9)

    # Panel C: Resolving Exp S4A Scale Artifact
    ax = axes[2]
    f_vals = [0, 1, 3, 5]
    f_cfgs = [f"screened_f{f}" for f in f_vals]
    std_l0 = [float(df_s[(df_s["Config"] == c) & (df_s["Method"] == "DSHP_S4_L0GIC")]["Std_MSE_Mean"].iloc[0]) for c in f_cfgs]
    std_hb = [float(df_s[(df_s["Config"] == c) & (df_s["Method"] == "DSHP_S4_HuberCV_L2")]["Std_MSE_Mean"].iloc[0]) for c in f_cfgs]
    norm_hb = [float(df_t[(df_t["Config"] == c) & (df_t["Method"] == "DSHP_S4_HuberCV_L2")]["Inp_MSE_Normal_Contrib"].iloc[0]) for c in f_cfgs]
    norm_pool = [float(df_t[(df_t["Config"] == c) & (df_t["Method"] == "Pooled_Lasso_Fixed")]["Inp_MSE_Normal_Contrib"].iloc[0]) for c in f_cfgs]
    zero_inp = [float(df_s[(df_s["Config"] == c) & (df_s["Method"] == "DSHP_S4_L0GIC")]["ZeroPred_Inp_MSE"].iloc[0]) for c in f_cfgs]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    l1, = ax.plot(f_vals, norm_hb, "o-", color="#009E73", lw=2.3, ms=6.2, label="DSHP Huber-L2 Normal Inp (L)")
    l2, = ax.plot(f_vals, norm_pool, "s--", color="#444444", lw=1.9, ms=5.5, label="Pooled Fixed Normal Inp (L)")
    l3, = ax.plot(f_vals, zero_inp, "^:", color="#888888", lw=1.6, ms=5.5, label="Zero-Gene Baseline Inp (L)")
    l4, = ax2.plot(f_vals, std_l0, "D-", color="#D55E00", lw=2.1, ms=5.8, label="DSHP L0-GIC Std MSE (R)")
    l5, = ax2.plot(f_vals, std_hb, "v--", color="#E69F00", lw=1.8, ms=5.5, label="DSHP Huber-L2 Std MSE (R)")

    ax.set_xticks(f_vals)
    ax.set_xlabel("Within-Tissue SVD Factors (n_factors)")
    ax.set_ylabel("Raw Input-Unit MSE (Left Axis)", color="#006B4E")
    ax2.set_ylabel("Re-Standardized MSE (Right Axis)", color="#B84A00")
    ax.set_ylim(0, 0.92)
    ax2.set_ylim(0, 2.75)
    ax.set_title("(C) Correcting Exp S4A: Scale Artifact vs Reality")
    lines = [l1, l2, l3, l4, l5]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", ncol=1, fontsize=7.5, frameon=True, framealpha=0.94)

    fig.suptitle("Exp C1: Raw Unadjusted GTEx Stage-4 Refinement, Common Input Units & Additive Tail Forensics (S = 100 Splits)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    save_fig(fig, "fig11_exp_c1_raw_gtex_scale_tail")


def plot_fig12_exp_c2() -> None:
    df_s = pd.read_csv(DATA / "exp_c2_abess_path_ablation_summary.csv")
    df_g = pd.read_csv(DATA / "exp_c2_abess_path_ablation_genes.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18.8, 5.1))
    plt.subplots_adjust(wspace=0.50)

    gtex_ds = ["GTEx_Screened_f3", "GTEx_Top10_f3", "GTEx_MOFA_f0"]
    gtex_lbls = ["Screened f=3\n(N=2287)", "Top-10 f=3\n(N=3026)", "MOFA f=0\n(N=2287)"]
    modes = [("warm", "Warm (default)", "#0072B2"), ("cold_single", "Cold-Single (=Codex)", "#E69F00"), ("best_of_two", "Best-of-Two (min GIC)", "#009E73")]

    # Panel A
    ax = axes[0]
    x = np.arange(len(gtex_ds))
    w = 0.25
    for i, (m, lab, col) in enumerate(modes):
        means = [float(df_s[(df_s["dataset"] == d) & (df_s["abess_mode"] == m)]["dshp_mse_std_mean"].iloc[0]) for d in gtex_ds]
        meds = [float(df_s[(df_s["dataset"] == d) & (df_s["abess_mode"] == m)]["dshp_mse_std_median"].iloc[0]) for d in gtex_ds]
        xpos = x + (i - 1) * w
        ax.bar(xpos, means, width=w, color=col, alpha=0.88, label=lab, edgecolor="white")
        ax.scatter(xpos, meds, color="#111111", marker="D", s=24, zorder=5, label="Median" if i == 0 else None)
        for xp, mv in zip(xpos, means):
            ax.text(xp, mv + 0.03, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(gtex_lbls)
    ax.set_ylabel("Test MSE (Standardized Scale)")
    ax.set_ylim(0, 1.88)
    ax.set_title("(A) GTEx Prediction MSE by ABESS Path")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.9)
    ax.text(0.03, 0.96, "All cold/best vs warm\ndiffs non-significant:\nNB p in [0.497, 0.817]",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5F7FA", ec="#888888", alpha=0.94))

    # Panel B
    ax = axes[1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    for i, (m, lab, col) in enumerate(modes):
        jacc = [float(df_s[(df_s["dataset"] == d) & (df_s["abess_mode"] == m)]["split_mean_jaccard_vs_full"].iloc[0]) for d in gtex_ds]
        t_sec = [float(df_s[(df_s["dataset"] == d) & (df_s["abess_mode"] == m)]["split_fit_time_mean_sec"].iloc[0]) for d in gtex_ds]
        xpos = x + (i - 1) * w
        ax.bar(xpos, jacc, width=w, color=col, alpha=0.85, label=f"{lab}", edgecolor="white")
        ax2.plot(xpos, t_sec, "o--", color="#222222" if i == 0 else ("#8B4513" if i == 1 else "#004D40"),
                 lw=1.4, ms=5.0, alpha=0.88)
        for xp, jv in zip(xpos, jacc):
            ax.text(xp, jv + 0.015, f"{jv:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(gtex_lbls)
    ax.set_ylabel("Mean Jaccard vs Full-Sample S_g (Bars)")
    ax2.set_ylabel("Mean Fit Time / Split (s, Dots)", color="#333333", labelpad=6)
    ax.set_ylim(0, 0.88)
    ax2.set_ylim(0, 15.0)
    ax.set_title("(B) Support Stability (Bars) vs Runtime (Dots)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel C
    ax = axes[2]
    rows_spec = [
        ("GTEx_Screened_f3", "ENSG00000005379.15", "Scr: TSPOAP1"),
        ("GTEx_Screened_f3", "ENSG00000128739.20", "Scr: SNRPN"),
        ("GTEx_Screened_f3", "ENSG00000028277.20", "Scr: POU2F2"),
        ("GTEx_Screened_f3", "ENSG00000259291.2",  "Scr: ZNF710-AS1"),
        ("GTEx_Top10_f3",    "ENSG00000161267.11", "Top10: BDH1"),
        ("GTEx_Top10_f3",    "ENSG00000005379.15", "Top10: TSPOAP1"),
        ("GTEx_Top10_f3",    "ENSG00000074370.17", "Top10: CDIPT"),
        ("GTEx_MOFA_f0",     "ENSG00000128739.20", "MOFA: SNRPN"),
    ]
    mat = np.zeros((len(rows_spec), 3))
    in_full = np.zeros((len(rows_spec), 3), dtype=int)
    for r_i, (ds, gid, _) in enumerate(rows_spec):
        for c_i, (m, _, _) in enumerate(modes):
            hit = df_g[(df_g["dataset"] == ds) & (df_g["abess_mode"] == m) & (df_g["gene"] == gid)]
            if len(hit) > 0:
                mat[r_i, c_i] = float(hit["split_freq"].iloc[0]) * 100.0
                in_full[r_i, c_i] = int(hit["in_full_sg"].iloc[0])
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.grid(False)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["warm", "cold_single", "best_of_two"])
    ax.set_yticks(np.arange(len(rows_spec)))
    ax.set_yticklabels([lbl for _, _, lbl in rows_spec], fontsize=8.4)
    for r_i in range(len(rows_spec)):
        for c_i in range(3):
            v = mat[r_i, c_i]
            star = "*" if in_full[r_i, c_i] == 1 else ""
            txt_col = "white" if v > 55 else "#111111"
            ax.text(c_i, r_i, f"{v:.0f}%{star}", ha="center", va="center", color=txt_col, fontsize=8.4, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("100-Split Selection Freq (%)")
    ax.set_title("(C) Gene Re-Selection Freq (* = in Full S_g)")

    fig.suptitle("Exp C2: Single-Factor ABESS Path Ablation Inside Unified Core (ST1 200/200 Identical; GTEx S = 100 Splits)",
                 fontsize=12.4, fontweight="bold", y=1.02)
    save_fig(fig, "fig12_exp_c2_abess_paths")


def plot_fig13_exp_c3() -> None:
    df = pd.read_csv(DATA / "exp_c3_donor_clustered_cov_and_qclu_summary.csv")
    df_r = pd.read_csv(DATA / "exp_c3_donor_clustered_cov_and_qclu_real_diag.csv")
    sub = df[df["mode"] == "forced_T"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(18.8, 5.1))
    plt.subplots_adjust(wspace=0.48)

    x = np.arange(len(sub))
    xlabs = ["L0\n(0, 0)", "L1\n(0.55, 0.45)", "L2\n(1.0, 0.8)", "L3\n(1.5, 1.0)"]

    # Panel A
    ax = axes[0]
    ax.axhline(95.0, color="#333333", ls=":", lw=1.4, label="Nominal 95%")
    ax.plot(x, sub["oracle012_ind_ci_cov_cond"] * 100, "o--", color="#D55E00", lw=2.1, ms=6.2, label="Indep HC1 95% CI")
    ax.plot(x, sub["oracle012_clu_ci_cov_cond"] * 100, "o-", color="#0072B2", lw=2.3, ms=6.2, label="Donor-Clustered 95% CI")
    ax.plot(x, sub["oracle012_ind_scb_cov_cond"] * 100, "s--", color="#E69F00", lw=2.1, ms=5.8, label="Indep HC1 95% SCB")
    ax.plot(x, sub["oracle012_clu_scb_cov_cond"] * 100, "s-", color="#009E73", lw=2.3, ms=5.8, label="Donor-Clustered 95% SCB")
    for xi, ci_c, scb_i in zip(x, sub["oracle012_clu_ci_cov_cond"]*100, sub["oracle012_ind_scb_cov_cond"]*100):
        ax.annotate(f"{ci_c:.1f}%", (xi, ci_c), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.0, color="#0072B2", fontweight="bold")
        if xi >= 2:
            ax.annotate(f"{scb_i:.1f}%", (xi, scb_i), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8.0, color="#B86B00", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabs)
    ax.set_xlabel(r"Donor Correlation Level ($\sigma_{\mathrm{donor},\varepsilon},\, \sigma_{\mathrm{donor},X}$)")
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_ylim(63, 102)
    ax.set_title("(A) Unrescaled True 95% CI & SCB Coverage")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel B
    ax = axes[1]
    w = 0.20
    ax.bar(x - 1.5*w, sub["null_z_ind_bic"] * 100, width=w, color="#D55E00", alpha=0.88, label="Null {24,25} BIC FP: Indep")
    ax.bar(x - 0.5*w, sub["null_z_clu_bic"] * 100, width=w, color="#0072B2", alpha=0.88, label="Null {24,25} BIC FP: Q_clu/Z_clu")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x + 0.8*w, sub["rab_pass_ind_cond"] * 100, "D--", color="#CC79A7", lw=2.1, ms=6.0, label="RAB3A False-Merge: Indep (R)")
    ax2.plot(x + 0.8*w, sub["rab_pass_clu_cond"] * 100, "D-", color="#009E73", lw=2.3, ms=6.0, label="RAB3A False-Merge: Q_clu/Z_clu (R)")
    for xi, n_i, n_c in zip(x, sub["null_z_ind_bic"]*100, sub["null_z_clu_bic"]*100):
        if xi >= 2:
            ax.text(xi - 1.5*w, n_i + 0.22, f"{n_i:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#A04000", fontweight="bold")
            ax.text(xi - 0.5*w, n_c + 0.22, f"{n_c:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#005288", fontweight="bold")
    ax2.annotate("67.0% -> 33.5%\n(halved!)", xy=(3 + 0.8*w, 33.5), xytext=(1.95, 22),
                 arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.2), fontsize=8.0, color="#006B4E", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabs)
    ax.set_xlabel(r"Donor Correlation Level ($\sigma_{\mathrm{donor},\varepsilon},\, \sigma_{\mathrm{donor},X}$)")
    ax.set_ylabel("Pure-Null {24,25} BIC FP Rate (%)", color="#005288")
    ax2.set_ylabel("RAB3A False-Merge Rate (%)", color="#006B4E", labelpad=6)
    ax.set_ylim(0, 13.5)
    ax2.set_ylim(10, 102)
    ax.set_title("(B) Zero-Extra-Round Hotelling-F (Q_clu, Z_clu)")
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.4)

    # Panel C
    ax = axes[2]
    df_r["label"] = df_r.apply(lambda r: f"{'Scr' if r['dataset']=='screened_f3' else 'MOFA'}: {GENE_MAP.get(r['gene'], r['gene'])}", axis=1)
    y_pos = np.arange(len(df_r))
    z_thresh = float(np.sqrt(df_r["psi_N"].iloc[0]))
    h = 0.34
    ax.axvline(z_thresh, color="#D55E00", ls="--", lw=1.6, label=f"BIC |Z| thresh = {z_thresh:.2f}")
    ax.barh(y_pos - h/2, df_r["Z_ind"], height=h, color="#8DA0CB", label="Indep |Z| (HC1)")
    ax.barh(y_pos + h/2, df_r["Z_clu"], height=h, color="#0072B2", label="Clustered |Z_clu| (0-round)")
    for i, r in df_r.iterrows():
        status = "REJECTED!" if r["decision_clu"] != "Common (S_g_hat)" else "Retained"
        col = "#C0392B" if status == "REJECTED!" else "#006B4E"
        ax.text(max(r["Z_ind"], r["Z_clu"]) + 0.14, i, f"{status} (p_Q={r['p_Q_clu']:.1e})",
                va="center", ha="left", fontsize=7.9, fontweight="bold" if status == "REJECTED!" else "normal", color=col)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_r["label"], fontsize=8.5)
    ax.set_ylim(len(df_r) + 0.75, -0.6)
    ax.set_xlim(0, 8.6)
    ax.set_xlabel("|Z| Statistic (BIC requires |Z| > 2.78)")
    ax.set_title("(C) Real GTEx: TSPOAP1 Auto-Rejected by Z_clu")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.suptitle("Exp C3: Overlapping-Donor Coverage Calibration (R = 200) & Zero-Extra-Round Hotelling-F Gating",
                 fontsize=12.4, fontweight="bold", y=1.02)
    save_fig(fig, "fig13_exp_c3_donor_clustered_qclu")


def plot_fig14_exp_c4() -> None:
    df = pd.read_csv(DATA / "exp_c4_high_corr_mitigation_summary.csv")
    rhos = [0.4, 0.6, 0.7, 0.8]
    variants = [
        ("Default", "Default DSHP", "#7F7F7F", "o--"),
        ("S1_LocalP_c4", "S1: Local-p + c_max=4", "#E69F00", "s-"),
        ("S3b_Q0.5_r1", "S3b: Q<=0.5(K-1)logN + r=1", "#0072B2", "^-"),
        ("Combined_LocalPc4_Q0.5_r1", "Combined (S1 + S3b)", "#009E73", "D-"),
        ("S1_ElasticNet_Warmup", "S1: ElasticNet Warmup", "#D55E00", "x:"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))
    plt.subplots_adjust(wspace=0.28)

    # Panel A
    ax = axes[0]
    for vk, vlab, col, fmt in variants:
        vals = [float(df[(df["rho"] == r) & (df["Variant"] == vk)]["Exact_Recovery_Rate"].iloc[0]) * 100 for r in rhos]
        ax.plot(rhos, vals, fmt, color=col, lw=2.3, ms=6.8, label=vlab)
    ax.annotate("16% -> 100%\n(rho=0.70)", xy=(0.70, 100.5), xytext=(0.54, 106),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.3), fontsize=8.1, color="#006B4E", fontweight="bold", ha="center")
    ax.annotate("0% -> 63%\n(rho=0.80)", xy=(0.798, 63), xytext=(0.64, 58),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.3), fontsize=8.1, color="#006B4E", fontweight="bold", ha="center")
    ax.set_xticks(rhos)
    ax.set_xlabel(r"AR(1) Feature Correlation $\rho$")
    ax.set_ylabel("Exact Common Support Recovery (%)")
    ax.set_ylim(-5, 118)
    ax.set_title("(A) Exact Common Recovery Across High Correlation")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel B
    ax = axes[1]
    for vk, vlab, col, fmt in variants:
        vals = [float(df[(df["rho"] == r) & (df["Variant"] == vk)]["Comm_L2_mean"].iloc[0]) for r in rhos]
        ax.plot(rhos, vals, fmt, color=col, lw=2.2, ms=6.5, label=vlab)
    ora = [float(df[(df["rho"] == r) & (df["Variant"] == "Oracle")]["Comm_L2_mean"].iloc[0]) for r in rhos]
    ax.plot(rhos, ora, "k-", lw=1.8, alpha=0.85, label="Oracle")
    ax.set_xticks(rhos)
    ax.set_xlabel(r"AR(1) Feature Correlation $\rho$")
    ax.set_ylabel(r"Common Vector Relative $L_2$ Error")
    ax.set_ylim(0, 1.18)
    ax.set_title("(B) Common Estimation Error vs Oracle")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel C
    ax = axes[2]
    ax.axhline(95.0, color="#333333", ls=":", lw=1.4, label="Nominal 95%")
    for vk, vlab, col, fmt in variants:
        vals = [float(df[(df["rho"] == r) & (df["Variant"] == vk)]["Cov_95_Marg"].iloc[0]) * 100 for r in rhos]
        ax.plot(rhos, vals, fmt, color=col, lw=2.2, ms=6.5, label=vlab)
    ax.annotate("ElasticNet S1 breaks\nFWL coverage (11.3%)\neven at rho=0.40!",
                xy=(0.40, 11.25), xytext=(0.45, 28),
                arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.3),
                fontsize=8.1, color="#A03000", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFF3EE", ec="#D55E00", alpha=0.94))
    ax.set_xticks(rhos)
    ax.set_xlabel(r"AR(1) Feature Correlation $\rho$")
    ax.set_ylabel("95% Marginal Coverage (%)")
    ax.set_ylim(-3, 105)
    ax.set_title("(C) Coverage Preservation & ElasticNet Counterexample")
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.57), frameon=True, framealpha=0.94, fontsize=7.6)

    fig.suptitle(r"Exp C4: Two-Stage High-Correlation Mitigation Ablation (ST1, K=15, $n_k$=220, p=300, R=100 Paired)",
                 fontsize=12.4, fontweight="bold", y=1.02)
    save_fig(fig, "fig14_exp_c4_high_corr_mitigation")


def plot_fig15_exp_c5() -> None:
    df = pd.read_csv(DATA / "exp_c5_risk_structure_duality_summary.csv")
    strats = [
        ("DSHP_BIC", "DSHP-BIC (Structure)", "#D55E00", "o-"),
        ("DSHP_RiskAIC_Asym", "DSHP-RiskAIC (Asym Q<=2(K-1))", "#0072B2", "s-"),
        ("DSHP_DL_EB_Soft", "DSHP-DL-EB-Soft (0-Round EB)", "#009E73", "D-"),
        ("Local_FWL", "Local FWL Baseline", "#333333", "--"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))
    plt.subplots_adjust(wspace=0.28)

    # Panel A
    ax = axes[0]
    for sk, lab, col, fmt in strats:
        s = df[df["strategy"] == sk].sort_values("tau")
        ax.plot(s["tau"], s["coord0_mse"] * 1e3, fmt, color=col, lw=2.2, ms=4.8, label=lab)
        ax.fill_between(s["tau"], s["coord0_mse_ci_lo"] * 1e3, s["coord0_mse_ci_hi"] * 1e3, color=col, alpha=0.14)
    ax.axvline(0.06738, color="#666666", ls=":", lw=1.3)
    ax.text(0.070, 13.8, r"$\hat\tau_{\mathrm{MSE}}^*=0.067$", fontsize=8.3, color="#444444")
    ax.annotate("BIC peak: 3.94x Local\n(19.53e-3 @ tau=0.16)", xy=(0.163, 19.6), xytext=(0.197, 21.6),
                arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2), fontsize=7.8, color="#A03800", fontweight="bold", ha="center")
    ax.annotate("DL-EB strictly <= Local\neverywhere (max 0.971x!)", xy=(0.16, 4.55), xytext=(0.115, 0.8),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.2), fontsize=8.0, color="#006B4E", fontweight="bold")
    ax.set_xlabel(r"Approximate-Equality Perturbation Radius $\tau$")
    ax.set_ylabel(r"Coord-0 Weighted MSE ($\times 10^{-3}$)")
    ax.set_xlim(-0.01, 0.258)
    ax.set_ylim(0, 26.0)
    ax.set_title("(A) Coord-0 Risk Envelope (20 Paired Points, R=200)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel B
    ax = axes[1]
    for sk, lab, col, fmt in strats[:3]:
        s = df[df["strategy"] == sk].sort_values("tau")
        lbl_b = "DL-EB Effective Pool Weight (1 - lam)" if sk == "DSHP_DL_EB_Soft" else lab
        ax.plot(s["tau"], s["pool_retention_prob"] * 100, fmt, color=col, lw=2.2, ms=4.8, label=lbl_b)
        ax.fill_between(s["tau"], s["pool_retention_ci_lo"] * 100, s["pool_retention_ci_hi"] * 100, color=col, alpha=0.14)
    ax.axhline(50.0, color="#666666", ls=":", lw=1.2)
    ax.axvline(0.06425, color="#0072B2", ls=":", lw=1.2)
    ax.axvline(0.17100, color="#D55E00", ls=":", lw=1.2)
    ax.text(0.067, 86, r"RiskAIC $\tau_{50}=0.064$", fontsize=8.2, color="#005288")
    ax.text(0.174, 54, r"BIC $\tau_{50}=0.171$", fontsize=8.2, color="#A03800")
    ax.set_xlabel(r"Perturbation Radius $\tau$")
    ax.set_ylabel("Pooling Probability / Effective Weight (%)")
    ax.set_ylim(-4, 106)
    ax.set_title("(B) Pooling Transition Alignment")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel C
    ax = axes[2]
    for sk, lab, col, fmt in strats:
        s = df[df["strategy"] == sk].sort_values("tau")
        ax.plot(s["tau"], s["full_l2"], fmt, color=col, lw=2.2, ms=4.8, label=lab)
        ax.fill_between(s["tau"], s["full_l2_ci_lo"], s["full_l2_ci_hi"], color=col, alpha=0.13)
    ax.set_xlabel(r"Perturbation Radius $\tau$")
    ax.set_ylabel(r"Full-Vector Relative $L_2$ Error")
    ax.set_ylim(0.038, 0.106)
    ax.set_title("(C) Full-Parameter L2 & Risk-Structure Pareto")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.7)
    box_txt = (
        "Grid-Avg Coord-0 MSE | tau=0 Exact:\n"
        "• BIC:     9.07e-3   | Exact 100.0%\n"
        "• RiskAIC: 4.33e-3   | Exact  89.5%\n"
        "• DL-EB:   3.79e-3   | I_eb  100.0%\n"
        "• Local:   4.95e-3   | (No pooling)"
    )
    ax.text(0.03, 0.97, box_txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.7, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FB", ec="#888888", alpha=0.95))

    fig.suptitle(r"Exp C5: Zero-Extra-Round Risk-Structure Duality on Stress Test 3 (K=12, N=2865, R=200 Paired Trajectories)",
                 fontsize=12.4, fontweight="bold", y=1.02)
    save_fig(fig, "fig15_exp_c5_risk_structure_duality")


if __name__ == "__main__":
    plot_fig11_exp_c1()
    plot_fig12_exp_c2()
    plot_fig13_exp_c3()
    plot_fig14_exp_c4()
    plot_fig15_exp_c5()
    print("ALL 5 POLISHED CONSENSUS FIGURES GENERATED SUCCESSFULLY!")
