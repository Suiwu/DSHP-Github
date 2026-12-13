"""
dshp_gtex_pipeline.py
End-to-End GTEx 10-Tissue Multi-Center Pipeline for Reconstructed DSHP:
  1. Extracts unique Donor IDs from UCSC Xena GTEx sample barcodes ("GTEX-XXXXX-...")
     and applies salted SHA-256 alliance tokens for cross-tissue clustering without raw data sharing.
  2. Fits SVD adjustment and standardization on training rows of each 80/20
     donor-grouped split (upstream gene/tissue screening or pre-fitted MOFA precede the split).
  3. Produces:
       - Table 3: Full-sample Common-Gene Inference Table with Independent HC1 SE,
                  Donor-Clustered Sandwich SE, 95% Wald CI, 95% Simultaneous Confidence Band (SCB),
                  and Cochran's Q p-values.
       - Superset audit with local coefficient ranges and the decision for each candidate.
       - Strictly Decomposition-Consistent Coefficient Matrix (\hat{\delta}_{k, \widehat{S}_g} == 0),
         eliminating the Figure 5 inconsistency in the earlier draft.
       - Paired Donor-Grouped 80/20 Split Prediction Summary with paired standard errors
         and Wilcoxon signed-rank p-values.

Usage:
  Real UCSC Xena data:
    python dshp_gtex_pipeline.py --expr-tsv gtex_RSEM_gene_tpm.tsv --meta-tsv GTEx_phenotype.tsv --response GNG7 --splits 100
  Self-contained 10-tissue overlapping-donor verification demo:
    python dshp_gtex_pipeline.py --demo --splits 20
"""

from __future__ import annotations
import argparse
import os
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy import stats

try:
    from .dshp_core import DSHP, _soft_threshold_lasso, fit_abess_gic
except ImportError:
    from dshp_core import DSHP, _soft_threshold_lasso, fit_abess_gic


GTEX_10_TISSUES_DEFAULT = [
    ("Lung", 288),
    ("Thyroid", 279),
    ("Nerve - Tibial", 278),
    ("Esophagus - Mucosa", 273),
    ("Esophagus - Muscularis", 245),
    ("Artery - Aorta", 206),
    ("Heart - Left Ventricle", 201),
    ("Heart - Atrial Appendage", 175),
    ("Stomach", 175),
    ("Pancreas", 167),
]


def extract_gtex_donor_id(sample_barcode: str) -> str:
    """
    Parse UCSC Xena / GTEx barcode (e.g., 'GTEX-1117F-0226-SM-5GZZ7')
    into unique donor identifier 'GTEX-1117F'.
    """
    parts = str(sample_barcode).strip().split("-")
    if len(parts) >= 2 and parts[0].upper() == "GTEX":
        return f"{parts[0].upper()}-{parts[1]}"
    return str(sample_barcode).strip()


class LeakageFreeTissuePreprocessor:
    """
    Fits latent technical/sample-level factors (SVD/MOFA proxy explaining >= var_threshold
    or fixed n_factors) and feature/response standardization STRICTLY on training rows,
    then transforms both training and test rows without test-set leakage.
    """

    def __init__(self, n_factors: int = 5):
        self.n_factors = int(n_factors)
        self.mean_raw_: Optional[np.ndarray] = None
        self.sd_raw_: Optional[np.ndarray] = None
        self.loadings_: Optional[np.ndarray] = None   # (p_all x r) right singular vectors
        self.x_mean_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self.y_mean_: float = 0.0
        self.y_sd_: float = 1.0

    def fit_transform(self, expr_train: np.ndarray, resp_col_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        n, p_all = expr_train.shape
        self.mean_raw_ = expr_train.mean(axis=0)
        self.sd_raw_ = np.maximum(expr_train.std(axis=0, ddof=1), 1e-8)
        Z = (expr_train - self.mean_raw_) / self.sd_raw_

        r = min(self.n_factors, max(0, min(n - 3, p_all - 2)))
        if r > 0:
            # Extract latent factors strictly from PREDICTORS so response signal is not regressed out
            pred_mask = np.ones(p_all, dtype=bool)
            pred_mask[resp_col_idx] = False
            Z_pred = Z[:, pred_mask]
            _, _, Vt = np.linalg.svd(Z_pred, full_matrices=False)
            self.loadings_ = Vt[:r, :].T  # (p_all - 1) x r
            F_train = Z_pred @ self.loadings_  # n x r factor scores
            # Regress out latent technical factors from predictors & response using training OLS
            FtF_inv = np.linalg.pinv(F_train.T @ F_train)
            self.gamma_Z_ = FtF_inv @ (F_train.T @ Z)  # r x p_all
            Z_adj = Z - F_train @ self.gamma_Z_
        else:
            self.loadings_ = None
            self.gamma_Z_ = None
            Z_adj = Z

        y_raw = Z_adj[:, resp_col_idx]
        X_raw = np.delete(Z_adj, resp_col_idx, axis=1)

        self.y_mean_ = float(y_raw.mean())
        self.y_sd_ = max(float(y_raw.std(ddof=1)), 1e-8)
        self.x_mean_ = X_raw.mean(axis=0)
        self.x_sd_ = np.maximum(X_raw.std(axis=0, ddof=1), 1e-8)

        X_std = (X_raw - self.x_mean_) / self.x_sd_
        y_std = (y_raw - self.y_mean_) / self.y_sd_
        return X_std, y_std

    def transform(self, expr_test: np.ndarray, resp_col_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        Z = (expr_test - self.mean_raw_) / self.sd_raw_
        if self.loadings_ is not None and self.gamma_Z_ is not None:
            pred_mask = np.ones(expr_test.shape[1], dtype=bool)
            pred_mask[resp_col_idx] = False
            F_test = Z[:, pred_mask] @ self.loadings_
            Z_adj = Z - F_test @ self.gamma_Z_
        else:
            Z_adj = Z
        y_raw = Z_adj[:, resp_col_idx]
        X_raw = np.delete(Z_adj, resp_col_idx, axis=1)
        X_std = (X_raw - self.x_mean_) / self.x_sd_
        y_std = (y_raw - self.y_mean_) / self.y_sd_
        return X_std, y_std


def load_real_ucsc_xena_gtex(
    expr_tsv: str,
    meta_tsv: str,
    response_gene: str = "GNG7",
    top_genes: int = 6000,
    top_k_tissues: int = 10,
) -> Tuple[List[str], List[np.ndarray], List[List[str]], List[str], int]:
    """
    Load UCSC Xena expression TSV (genes x samples) or the reference project's
    screened expression CSV (samples x genes) and corresponding phenotype table,
    retain top_genes highest-expressed transcripts (ensuring response_gene is included),
    and return per-tissue raw expression matrices + donor IDs.
    """
    meta = pd.read_csv(meta_tsv, sep="," if str(meta_tsv).lower().endswith(".csv") else "\t")
    # Auto-detect sample and tissue columns in UCSC Xena GTEx phenotype file
    sample_col = next((c for c in meta.columns if c.lower() in ("sample", "sample_id", "_sample_id")), None)
    tissue_col = next((c for c in meta.columns if "site" in c.lower() or "tissue" in c.lower()), None)
    if sample_col is None or tissue_col is None:
        raise ValueError("Phenotype table needs a sample ID column and a site/tissue column.")

    if str(expr_tsv).lower().endswith(".csv"):
        expr = pd.read_csv(expr_tsv, index_col=0).T
    else:
        expr = pd.read_csv(expr_tsv, sep="\t", index_col=0)
    common_samples = [s for s in meta[sample_col] if s in expr.columns]
    if not common_samples:
        raise ValueError("No matching sample IDs in expression and phenotype tables.")
    if len(set(common_samples)) != len(common_samples) or not expr.columns.is_unique:
        raise ValueError("Sample IDs must be unique in the aligned data.")
    if not expr.index.is_unique:
        raise ValueError("Expression gene IDs must be unique.")
    meta = meta[meta[sample_col].isin(common_samples)].copy()
    expr = expr[common_samples]

    # Filter top expressed genes while guaranteeing response_gene is retained
    gene_means = expr.mean(axis=1)
    top_idx = gene_means.nlargest(top_genes).index.tolist()
    if response_gene not in top_idx:
        if response_gene not in expr.index:
            raise ValueError(f"Response gene {response_gene} not found in expression matrix.")
        top_idx[-1] = response_gene
    expr_sub = expr.loc[top_idx]
    gene_names = expr_sub.index.tolist()
    resp_col_idx = gene_names.index(response_gene)

    # Select top_k_tissues by sample count
    tissue_counts = meta[tissue_col].value_counts()
    selected_tissues = tissue_counts.head(top_k_tissues).index.tolist()

    tissue_names, raw_mats, donor_lists = [], [], []
    for t_name in selected_tissues:
        s_ids = meta.loc[meta[tissue_col] == t_name, sample_col].tolist()
        mat_t = expr_sub[s_ids].T.values.astype(float)
        d_ids = [extract_gtex_donor_id(sid) for sid in s_ids]
        tissue_names.append(str(t_name))
        raw_mats.append(mat_t)
        donor_lists.append(d_ids)

    return tissue_names, raw_mats, donor_lists, gene_names, resp_col_idx


def load_screened_gtex_dir(
    gtex_dir: str,
    response_gene: str = "GNG7",
    use_mofa: bool = False,
    variance_threshold: float = 75.0,
    top_k_tissues: int = 10,
) -> Tuple[List[str], List[np.ndarray], List[List[str]], List[str], int]:
    """
    Load the screened GTEx CSV files produced in `code/Real Data/GTEx/`
    (genetype_screened.csv, optional genetype_screened_tidle.csv,
    phenotype_aligned.csv, and variance.csv).
    """
    gene_path = os.path.join(gtex_dir, "genetype_screened.csv")
    pheno_path = os.path.join(gtex_dir, "phenotype_aligned.csv")
    var_path = os.path.join(gtex_dir, "variance.csv")

    gene = pd.read_csv(gene_path, index_col=0)
    if use_mofa:
        tidle_path = os.path.join(gtex_dir, "genetype_screened_tidle.csv")
        gene_tidle = pd.read_csv(tidle_path, index_col=0)
        gene_tidle.columns = gene.columns
        gene_tidle.index = gene.index
        gene = gene_tidle

    pheno = pd.read_csv(pheno_path, index_col=0)
    var = pd.read_csv(var_path, index_col=0)
    var.columns = ["MOFA Variance"]

    sample_col = next(c for c in pheno.columns if c.lower() in ("sample", "sample_id", "_sample_id"))
    tissue_col = next(c for c in pheno.columns if "site" in c.lower() or "tissue" in c.lower())

    tissues_accepted = var["MOFA Variance"][var["MOFA Variance"] >= variance_threshold].index
    tissue_counts = (
        pheno.loc[pheno[tissue_col].isin(tissues_accepted), tissue_col]
        .value_counts()
        .sort_values(ascending=False)
        .head(top_k_tissues)
    )
    selected_tissues = tissue_counts.index.tolist()

    gene_names = gene.columns.tolist()
    if response_gene in gene_names:
        resp_col_idx = gene_names.index(response_gene)
    elif response_gene.upper() == "GNG7" and "ENSG00000176533.12" in gene_names:
        resp_col_idx = gene_names.index("ENSG00000176533.12")
    else:
        raise ValueError(f"Response gene {response_gene} not found in {gene_path}.")

    tissue_names, raw_mats, donor_lists = [], [], []
    expr_vals = gene.values.astype(float)
    for t_name in selected_tissues:
        mask = (pheno[tissue_col] == t_name).values
        mat_t = expr_vals[mask]
        if "_patient" in pheno.columns:
            d_ids = pheno.loc[mask, "_patient"].astype(str).tolist()
        else:
            d_ids = [extract_gtex_donor_id(sid) for sid in pheno.loc[mask, sample_col].tolist()]
        tissue_names.append(str(t_name))
        raw_mats.append(mat_t)
        donor_lists.append(d_ids)

    return tissue_names, raw_mats, donor_lists, gene_names, resp_col_idx


def generate_synthetic_gtex_10tissues_demo(
    p_predictors: int = 240,
    n_donors_pool: int = 550,
    seed: int = 202605,
) -> Tuple[List[str], List[np.ndarray], List[List[str]], List[str], int]:
    """
    Self-contained 10-tissue overlapping-donor dataset mirroring GTEx sample sizes
    (N = 2,287 across 10 tissues from a pool of 550 donors by default):
      - True raw coefficients across all tissues: BDH1 (+0.24), POU2F2 (+0.19), ZNF710-AS1 (+0.21)
      - Sign-flipping gene RAB3A: +0.34 in Heart - Atrial Appendage, +0.03 in Left Ventricle,
        and -0.15 in the other 8 tissues. Stage 2 may screen this predictor out.
      - Tissue-specific regulatory genes + shared donor-level random effect inducing
        positive cross-tissue correlation within the same donor.
    """
    rng = np.random.default_rng(seed)
    donor_pool = [f"GTEX-{11000 + d:05d}-001-SM-DEMO" for d in range(n_donors_pool)]
    # Donor-level random intercept/noise component shared across tissues of the same donor
    donor_latent_noise = {extract_gtex_donor_id(b): rng.normal(scale=0.55) for b in donor_pool}
    donor_latent_x = {extract_gtex_donor_id(b): rng.normal(scale=0.45, size=3) for b in donor_pool}

    gene_names = ["GNG7", "BDH1", "POU2F2", "ZNF710-AS1", "RAB3A"] + [
        f"GENE_{j:04d}" for j in range(4, p_predictors)
    ]
    resp_col_idx = 0

    tissue_names, raw_mats, donor_lists = [], [], []
    for k, (t_name, nk) in enumerate(GTEX_10_TISSUES_DEFAULT):
        sampled_barcodes = rng.choice(donor_pool, size=nk, replace=False).tolist()
        d_ids = [extract_gtex_donor_id(b) for b in sampled_barcodes]

        Xk = rng.normal(size=(nk, p_predictors))
        # Inject cross-tissue donor correlation on common genes so Clustered SE > Independent HC1 SE
        for i_row, did in enumerate(d_ids):
            Xk[i_row, :3] += donor_latent_x[did]
        # Moderate local AR(1)-like correlation
        for j in range(1, p_predictors):
            Xk[:, j] = 0.25 * Xk[:, j - 1] + np.sqrt(1.0 - 0.25 ** 2) * Xk[:, j]

        beta_k = np.zeros(p_predictors)
        # 3 genuinely equal cross-tissue associations
        beta_k[0] = 0.24   # BDH1
        beta_k[1] = 0.19   # POU2F2
        beta_k[2] = 0.21   # ZNF710-AS1

        # RAB3A (predictor index 3): sign flip in Heart - Atrial Appendage!
        if t_name == "Heart - Atrial Appendage":
            beta_k[3] = +0.34
        elif t_name == "Heart - Left Ventricle":
            beta_k[3] = +0.03
        else:
            beta_k[3] = -0.15

        # Tissue-specific sparse genes
        beta_k[4 + 2 * k] = 0.26
        beta_k[4 + 2 * k + 1] = -0.22

        eps_k = np.array([donor_latent_noise[did] for did in d_ids]) + rng.normal(scale=0.75, size=nk)
        yk = Xk @ beta_k + eps_k

        # Pack [y, X] into raw expression matrix (resp_col_idx = 0)
        mat_t = np.column_stack([yk, Xk])
        tissue_names.append(t_name)
        raw_mats.append(mat_t)
        donor_lists.append(d_ids)

    return tissue_names, raw_mats, donor_lists, gene_names, resp_col_idx


def run_gtex_full_and_cv(
    tissue_names: List[str],
    raw_mats: List[np.ndarray],
    donor_lists: List[List[str]],
    gene_names: List[str],
    resp_col_idx: int,
    n_factors: int = 0,
    n_splits: int = 20,
    seed: int = 2026,
    abess_mode: str = "warm",
) -> Dict[str, pd.DataFrame]:
    K = len(tissue_names)
    pred_names = [g for idx, g in enumerate(gene_names) if idx != resp_col_idx]

    # 1. Full-sample leakage-free within-tissue preprocessing & DSHP donor-clustered inference
    X_full, y_full = [], []
    for k in range(K):
        prep = LeakageFreeTissuePreprocessor(n_factors=n_factors)
        Xk, yk = prep.fit_transform(raw_mats[k], resp_col_idx=resp_col_idx)
        X_full.append(Xk)
        y_full.append(yk)

    dshp_model = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=seed, abess_mode=abess_mode)
    res = dshp_model.fit(X_full, y_full, donor_ids_list=donor_lists, hash_donors=True)

    # Build Table 3: Common-Gene Inference Table (Independent HC1 vs. Donor-Clustered SE)
    inf_rows = []
    for pos, j_coord in enumerate(res.S_g_hat):
        g_name = pred_names[int(j_coord)]
        b_est = float(res.beta_g_hat[j_coord])
        se_i = float(res.se_ind[pos])
        se_c = float(res.se_clu[pos])
        inf_rows.append({
            "Gene": g_name,
            "Pooled_Beta": b_est,
            "Indep_HC1_SE": se_i,
            "Donor_Clustered_SE": se_c,
            "SE_Inflation_Ratio": se_c / max(se_i, 1e-12),
            "Clustered_95_CI_Low": float(res.ci_clu[pos, 0]),
            "Clustered_95_CI_High": float(res.ci_clu[pos, 1]),
            "Clustered_95_SCB_Low": float(res.scb_clu[pos, 0]),
            "Clustered_95_SCB_High": float(res.scb_clu[pos, 1]),
            "Cochran_Q": float(res.Q_stats[int(j_coord)]),
            "Cochran_Q_pval": float(res.Q_pvals[int(j_coord)]),
        })
    df_inference = pd.DataFrame(inf_rows)

    # Build Superset Screening Audit Table (only for coordinates that passed screening)
    audit_rows = []
    for j_coord in res.S_g_superset:
        jc = int(j_coord)
        audit_rows.append({
            "Gene": pred_names[jc],
            "Classification": "Common (S_g_hat)" if jc in res.S_g_hat else "Not retained (U_hat)",
            "Cochran_Q": float(res.Q_stats[jc]),
            "Cochran_Q_pval": float(res.Q_pvals[jc]),
            "IVW_Z_stat": float(res.Z_stats[jc]),
            "Min_Tissue_Theta": float(np.min(res.local_theta_tilde[jc])),
            "Max_Tissue_Theta": float(np.max(res.local_theta_tilde[jc])),
        })
    df_superset_audit = pd.DataFrame(audit_rows)

    # Verify strict algebraic support consistency: delta_{k, S_g_hat} == 0 across all 10 tissues
    coef_mat = np.vstack(res.beta_k_hats)  # K x p
    if res.S_g_hat.size > 0:
        max_common_spread = float(np.max(np.ptp(coef_mat[:, res.S_g_hat], axis=0)))
        assert max_common_spread < 1e-14, f"Violation of delta_{{k,S_g}} = 0: {max_common_spread}"

    active_any = np.flatnonzero(np.max(np.abs(coef_mat), axis=0) > 1e-8)
    df_heatmap = pd.DataFrame(
        coef_mat[:, active_any],
        index=tissue_names,
        columns=[pred_names[j] for j in active_any],
    )

    # 2. Donor-Grouped 80/20 Repeated Train/Test Splits with Paired Contrasts
    all_unique_donors = sorted({d for d_list in donor_lists for d in d_list})
    n_donors = len(all_unique_donors)
    rng = np.random.default_rng(seed + 100)

    split_records = []
    for s_idx in range(n_splits):
        perm_donors = rng.permutation(all_unique_donors)
        n_train_d = int(round(0.80 * n_donors))
        train_donor_set = set(perm_donors[:n_train_d].tolist())

        X_tr_list, y_tr_list, d_tr_list = [], [], []
        X_te_list, y_te_list = [], []

        for k in range(K):
            is_tr = np.array([d in train_donor_set for d in donor_lists[k]], dtype=bool)
            is_te = ~is_tr
            if np.sum(is_tr) < 25 or np.sum(is_te) < 5:
                continue
            prep_k = LeakageFreeTissuePreprocessor(n_factors=n_factors)
            X_tr_k, y_tr_k = prep_k.fit_transform(raw_mats[k][is_tr], resp_col_idx=resp_col_idx)
            X_te_k, y_te_k = prep_k.transform(raw_mats[k][is_te], resp_col_idx=resp_col_idx)
            X_tr_list.append(X_tr_k)
            y_tr_list.append(y_tr_k)
            d_tr_list.append([d for d, flag in zip(donor_lists[k], is_tr) if flag])
            X_te_list.append(X_te_k)
            y_te_list.append(y_te_k)

        if len(X_tr_list) < K:
            continue

        n_te_vec = np.array([Xt.shape[0] for Xt in X_te_list], dtype=float)
        w_te = n_te_vec / np.sum(n_te_vec)

        # Fit DSHP
        fit_d = DSHP(r_max=2, ic_type="bic", random_state=seed + s_idx, abess_mode=abess_mode).fit(X_tr_list, y_tr_list)
        mse_dshp = float(np.sum([
            w_te[k] * np.mean((y_te_list[k] - X_te_list[k] @ fit_d.beta_k_hats[k]) ** 2)
            for k in range(K)
        ]))

        # Fit Local ABESS-GIC baseline
        p_cur = X_tr_list[0].shape[1]
        mse_loc_abess = 0.0
        for k in range(K):
            bk_loc, _ = fit_abess_gic(X_tr_list[k], y_tr_list[k], p_global_scale=p_cur * K, abess_mode=abess_mode)
            mse_loc_abess += w_te[k] * float(np.mean((y_te_list[k] - X_te_list[k] @ bk_loc) ** 2))

        # Fit Pooled Lasso baseline
        X_pool = np.vstack(X_tr_list)
        y_pool = np.concatenate(y_tr_list)
        lam_pool = 1.2 * np.sqrt(np.log(max(p_cur, 3)) / float(X_pool.shape[0]))
        b_pool = _soft_threshold_lasso(X_pool, y_pool, lam=lam_pool)
        mse_pooled = float(np.sum([
            w_te[k] * np.mean((y_te_list[k] - X_te_list[k] @ b_pool) ** 2)
            for k in range(K)
        ]))

        split_records.append({
            "split": s_idx,
            "MSE_DSHP": mse_dshp,
            "MSE_Local_ABESS": mse_loc_abess,
            "MSE_Pooled_Lasso": mse_pooled,
            "Diff_vs_Local": mse_dshp - mse_loc_abess,
            "Diff_vs_Pooled": mse_dshp - mse_pooled,
        })

    df_splits = pd.DataFrame(split_records)
    return {
        "inference_table": df_inference,
        "superset_audit": df_superset_audit,
        "heatmap_matrix": df_heatmap,
        "paired_splits": df_splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GTEx 10-Tissue Donor-Clustered DSHP Pipeline.")
    parser.add_argument("--demo", action="store_true", help="Run self-contained 10-tissue overlapping-donor demo.")
    parser.add_argument("--expr-tsv", type=str, default="", help="Path to UCSC Xena expression TSV.")
    parser.add_argument("--meta-tsv", type=str, default="", help="Path to UCSC Xena sample phenotype TSV.")
    parser.add_argument("--gtex-dir", type=str, default="", help="Path to local screened GTEx CSV directory (e.g., ../code/Real Data/GTEx).")
    parser.add_argument("--use-mofa", action="store_true", help="With --gtex-dir, load MOFA-adjusted genetype_screened_tidle.csv (sets n_factors=0).")
    parser.add_argument("--response", type=str, default="GNG7", help="Response gene symbol or Ensembl ID.")
    parser.add_argument("--factors", type=int, default=3, help="Number of training-only latent factors to adjust.")
    parser.add_argument("--splits", type=int, default=15, help="Number of donor-grouped 80/20 splits (use 100 for paper).")
    parser.add_argument("--abess-mode", type=str, default="warm", choices=["warm", "cold_single", "best_of_two"],
                        help="C++ abess path mode.")
    args = parser.parse_args()
    if not args.gtex_dir and not args.demo and bool(args.expr_tsv) != bool(args.meta_tsv):
        parser.error("Real data via --expr-tsv/--meta-tsv require both flags.")

    if args.gtex_dir:
        tissues, mats, donors, genes, resp_idx = load_screened_gtex_dir(
            args.gtex_dir, response_gene=args.response, use_mofa=args.use_mofa
        )
        n_fac = 0 if args.use_mofa else args.factors
    elif args.demo or not args.expr_tsv:
        print("Running GTEx 10-Tissue Overlapping-Donor Pipeline in Verification Demo Mode...")
        tissues, mats, donors, genes, resp_idx = generate_synthetic_gtex_10tissues_demo()
        n_fac = 0
    else:
        tissues, mats, donors, genes, resp_idx = load_real_ucsc_xena_gtex(
            args.expr_tsv, args.meta_tsv, response_gene=args.response
        )
        n_fac = args.factors

    unique_d = len({d for dl in donors for d in dl})
    total_n = sum(m.shape[0] for m in mats)
    print(f"Loaded K = {len(tissues)} tissues, N = {total_n} total samples across D = {unique_d} unique donors.")

    out = run_gtex_full_and_cv(
        tissues, mats, donors, genes, resp_idx, n_factors=n_fac, n_splits=args.splits, abess_mode=args.abess_mode
    )

    print("\n[1] Stage 2 -> Stage 3b Superset Homogeneity Audit:")
    print(out["superset_audit"].to_string(index=False))

    print("\n[2] Table 3: Common-Gene Inference (Independent HC1 SE vs. Donor-Clustered Sandwich SE):")
    print(out["inference_table"].to_string(index=False))

    df_sp = out["paired_splits"]
    if not df_sp.empty:
        def _safe_wilcoxon(vals: pd.Series) -> float:
            arr = np.asarray(vals, dtype=float)
            if arr.size < 5 or np.all(np.abs(arr) <= 1e-15):
                return np.nan
            return float(stats.wilcoxon(arr).pvalue)

        w_loc_p = _safe_wilcoxon(df_sp["Diff_vs_Local"])
        w_pool_p = _safe_wilcoxon(df_sp["Diff_vs_Pooled"])
        print(f"\n[3] Donor-Grouped 80/20 Split Summary (S = {len(df_sp)} paired splits):")
        print(f"  DSHP Mean Test MSE         : {df_sp['MSE_DSHP'].mean():.4f} (SD {df_sp['MSE_DSHP'].std():.4f})")
        print(f"  Local ABESS Mean Test MSE  : {df_sp['MSE_Local_ABESS'].mean():.4f} "
              f"| Paired Diff = {df_sp['Diff_vs_Local'].mean():+.4f} (SE {df_sp['Diff_vs_Local'].sem():.4f}, Wilcoxon p = {w_loc_p:.3e})")
        print(f"  Pooled Lasso Mean Test MSE : {df_sp['MSE_Pooled_Lasso'].mean():.4f} "
              f"| Paired Diff = {df_sp['Diff_vs_Pooled'].mean():+.4f} (SE {df_sp['Diff_vs_Pooled'].sem():.4f}, Wilcoxon p = {w_pool_p:.3e})")


if __name__ == "__main__":
    main()
