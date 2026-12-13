#!/usr/bin/env python3
"""
Exp C3: Unrescaled Overlapping-Donor Coverage Calibration & Zero-Extra-Communication Q_clu / Z_clu Verification
  1. Synthetic 10-tissue overlapping-donor DGP (K=10, N=2287, 550 donor pool, p=240):
     - NO within-tissue y_sd standardization (mean-centering only), keeping exact true
       coefficients beta_g^* = (0.24, 0.19, 0.21) on cols 0, 1, 2 invariant across noise regimes.
     - Injects 6-D donor_latent_x strictly into cols = [0, 1, 2, 3, 24, 25]
       (0..2 true common; 3 sign-flipping RAB3A; 24, 25 pure null probes; strictly avoiding
       tissue-specific active cols 4..23).
     - Sweeps (sigma_donor_eps, sigma_donor_x) in {(0.0,0.0), (0.55,0.45), (1.0,0.8), (1.5,1.0)}
       with R = 200 independent replications per level.
     - Evaluates BOTH natural end-to-end DSHP and forced-candidate (T union {0,1,2,3,24,25})
       Stage 3a-3b calibration for:
         (a) Indep_HC1_CI/SCB vs Donor_Clustered_CI/SCB empirical 95% coverage & width
         (b) Independent (Q, Z) vs zero-extra-communication Hotelling-F (Q_clu, Z_clu) on
             common genes {0,1,2}, heterogeneous RAB3A {3}, and pure zeros {24,25}.
  2. Real GTEx full-sample diagnostic on screened_f3 (with 56 within-tissue dup donor rows)
     and mofa_f0 comparing (Q_ind, Z_ind) vs (Q_clu, Z_clu) across all Stage 2 candidates.

Uses strictly dshp/ and 16 worker processes.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import time
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_DIR = PKG_ROOT / "dshp"
sys.path.insert(0, str(UNIFIED_DIR))

from dshp_core import (  # noqa: E402
    DSHP,
    _safe_solve,
    fit_abess_gic,
    hash_donor_id,
    residualize_against_nuisance,
)
from dshp_gtex_pipeline import (  # noqa: E402
    GTEX_10_TISSUES_DEFAULT,
    LeakageFreeTissuePreprocessor,
    extract_gtex_donor_id,
    load_screened_gtex_dir,
)

GTEX_DATA_DIR = Path(os.environ.get("DSHP_GTEX_DIR", str(PKG_ROOT / "external_data" / "GTEx")))
OUT_DATA_DIR = PKG_ROOT / "results"
OUT_LOG_DIR = PKG_ROOT / "logs"
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)

P_PRED = 240
N_DONORS_POOL = 550
INJECT_COLS = np.array([0, 1, 2, 3, 24, 25], dtype=int)
TRUE_COMMON_COLS = np.array([0, 1, 2], dtype=int)
TRUE_COMMON_BETA = np.array([0.24, 0.19, 0.21], dtype=float)
RAB3A_COL = 3
NULL_PROBE_COLS = np.array([24, 25], dtype=int)
FORCE_COLS = np.array([0, 1, 2, 3, 24, 25], dtype=int)

LEVELS = [
    ("L0_indep", 0.0, 0.0),
    ("L1_mod", 0.55, 0.45),
    ("L2_high", 1.0, 0.8),
    ("L3_vhigh", 1.5, 1.0),
]
R_REPS = 200
N_WORKERS = 16
BASE_SEED = 20260303


def generate_unrescaled_10tissue_data(
    sigma_donor_eps: float,
    sigma_donor_x: float,
    seed: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[List[str]]]:
    """
    Generate 10-tissue overlapping-donor dataset WITHOUT y_sd / x_sd rescaling
    (mean-centering only so beta_k^* = (0.24, 0.19, 0.21) is exact and invariant).
    Injects 6-D donor_latent_x strictly on cols [0, 1, 2, 3, 24, 25] AFTER AR(1)
    correlation so local genes [4..23] remain uncontaminated.
    """
    rng = np.random.default_rng(seed)
    donor_pool = [f"GTEX-{11000 + d:05d}-001-SM-C3" for d in range(N_DONORS_POOL)]
    donor_ids_pool = [extract_gtex_donor_id(b) for b in donor_pool]

    if sigma_donor_eps > 0.0:
        donor_latent_noise = {did: float(rng.normal(scale=sigma_donor_eps)) for did in donor_ids_pool}
    else:
        donor_latent_noise = {did: 0.0 for did in donor_ids_pool}

    if sigma_donor_x > 0.0:
        donor_latent_x = {did: rng.normal(scale=sigma_donor_x, size=INJECT_COLS.size) for did in donor_ids_pool}
    else:
        donor_latent_x = {did: np.zeros(INJECT_COLS.size, dtype=float) for did in donor_ids_pool}

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    donor_lists: List[List[str]] = []

    for k, (t_name, nk) in enumerate(GTEX_10_TISSUES_DEFAULT):
        sampled_ids = rng.choice(donor_ids_pool, size=nk, replace=False).tolist()
        Xk = rng.normal(size=(nk, P_PRED))
        # Moderate local AR(1) correlation FIRST
        ar_s = np.sqrt(1.0 - 0.25 ** 2)
        for j in range(1, P_PRED):
            Xk[:, j] = 0.25 * Xk[:, j - 1] + ar_s * Xk[:, j]
        # Inject 6-D donor latent X strictly into [0, 1, 2, 3, 24, 25]
        if sigma_donor_x > 0.0:
            latent_mat = np.vstack([donor_latent_x[did] for did in sampled_ids])
            Xk[:, INJECT_COLS] += latent_mat

        beta_k = np.zeros(P_PRED, dtype=float)
        beta_k[0] = 0.24
        beta_k[1] = 0.19
        beta_k[2] = 0.21
        if t_name == "Heart - Atrial Appendage":
            beta_k[3] = +0.34
        elif t_name == "Heart - Left Ventricle":
            beta_k[3] = +0.03
        else:
            beta_k[3] = -0.15
        beta_k[4 + 2 * k] = 0.26
        beta_k[4 + 2 * k + 1] = -0.22
        # cols 24, 25 strictly zero across all tissues

        eps_k = np.array([donor_latent_noise[did] for did in sampled_ids], dtype=float) + rng.normal(scale=0.75, size=nk)
        yk = Xk @ beta_k + eps_k

        # Mean-center ONLY (NO division by y_sd or x_sd!)
        Xk = Xk - Xk.mean(axis=0, keepdims=True)
        yk = yk - float(yk.mean())

        X_list.append(Xk)
        y_list.append(yk)
        donor_lists.append(sampled_ids)

    return X_list, y_list, donor_lists


def compute_stage3_ind_and_clu(
    X_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    donor_ids_list: Sequence[Sequence[str]],
    supp_inits: Sequence[np.ndarray],
    S_g_superset: np.ndarray,
    alpha: float = 0.05,
    scb_boot_draws: int = 4000,
    seed: int = 2026,
    abess_mode: str = "warm",
) -> Dict[str, object]:
    """
    Execute Stage 3a + Stage 3b on a given candidate superset S_g_superset,
    computing BOTH:
      - Standard independent (Q_ind, Z_ind) gate + Schur complement HC1 & Donor-Clustered CI/SCB
      - Zero-extra-communication Hotelling-F Donor-Clustered (Q_clu, Z_clu) gate using ONLY
        Round 2 uploaded donor scores psi_{k,d} and H_k = Sigma_tilde_k.
    """
    K = len(X_list)
    p = X_list[0].shape[1]
    n_vec = np.array([Xk.shape[0] for Xk in X_list], dtype=int)
    N = int(np.sum(n_vec))
    w_vec = n_vec / float(N)
    p_global_scale = p * K
    psi_N = float(np.log(max(N, 3)))
    m_tilde = int(S_g_superset.size)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    if m_tilde == 0:
        return {
            "m_tilde": 0,
            "S_g_superset": S_g_superset,
            "per_coord": {},
            "ind_inf": None,
            "clu_inf": None,
            "oracle_inf": None,
        }

    g_tilde_list: List[np.ndarray] = []
    Sigma_tilde_list: List[np.ndarray] = []
    Omega_tilde_list: List[np.ndarray] = []
    Sigma_pinv_list: List[np.ndarray] = []
    theta_tilde_mat = np.zeros((K, m_tilde), dtype=float)
    var_tilde_mat = np.zeros((K, m_tilde), dtype=float)
    donor_scores_by_center: List[Dict[str, np.ndarray]] = []

    mask_comp = np.ones(p, dtype=bool)
    mask_comp[S_g_superset] = False
    comp_indices = np.flatnonzero(mask_comp)

    all_tokens_set = set()
    for k in range(K):
        Xk = X_list[k]
        yk = y_list[k]
        nk = int(n_vec[k])

        S_k_Y = np.setdiff1d(supp_inits[k], S_g_superset, assume_unique=True)
        S_k_X_union = set()
        if comp_indices.size > 0:
            X_comp = Xk[:, comp_indices]
            s_max_x = min(comp_indices.size, max(2, min(20, nk // 8)))
            for m_coord in S_g_superset:
                _, supp_local_x = fit_abess_gic(
                    X_comp,
                    Xk[:, m_coord],
                    p_global_scale=p_global_scale,
                    s_max=s_max_x,
                    c_max=2,
                    abess_mode=abess_mode,
                )
                for idx_c in supp_local_x:
                    S_k_X_union.add(int(comp_indices[idx_c]))

        S_k_DS = np.array(sorted(set(S_k_Y.tolist()).union(S_k_X_union)), dtype=int)
        max_nuis = max(0, nk - m_tilde - max(10, nk // 5))
        if S_k_DS.size > max_nuis:
            scores_nuis = np.abs(Xk[:, S_k_DS].T @ yk) / np.maximum(
                np.linalg.norm(Xk[:, S_k_DS], axis=0), 1e-12
            )
            in_y = np.isin(S_k_DS, S_k_Y).astype(float) * 1e6
            keep_ord = np.argsort(-(in_y + scores_nuis))[:max_nuis]
            S_k_DS = np.sort(S_k_DS[keep_ord])

        X_nuis = Xk[:, S_k_DS] if S_k_DS.size > 0 else None
        X_tilde_k, y_tilde_k = residualize_against_nuisance(Xk[:, S_g_superset], yk, X_nuis)

        g_tilde_k = (X_tilde_k.T @ y_tilde_k) / float(nk)
        Sigma_tilde_k = (X_tilde_k.T @ X_tilde_k) / float(nk)
        theta_tilde_k = (
            np.linalg.solve(Sigma_tilde_k + 1e-12 * np.eye(m_tilde), g_tilde_k)
            if np.linalg.cond(Sigma_tilde_k) > 1e12
            else np.linalg.solve(Sigma_tilde_k, g_tilde_k)
        )
        e_tilde_k = y_tilde_k - X_tilde_k @ theta_tilde_k
        df_k = max(1, nk - int(S_k_DS.size) - m_tilde)
        hc_factor = float(nk) / float(df_k)
        weighted_X = X_tilde_k * (e_tilde_k[:, np.newaxis] ** 2)
        Omega_tilde_k = hc_factor * (X_tilde_k.T @ weighted_X) / float(nk)

        Sigma_inv_k = np.linalg.pinv(Sigma_tilde_k)
        cov_theta_k = (Sigma_inv_k @ Omega_tilde_k @ Sigma_inv_k) / float(nk)

        g_tilde_list.append(g_tilde_k)
        Sigma_tilde_list.append(Sigma_tilde_k)
        Omega_tilde_list.append(Omega_tilde_k)
        Sigma_pinv_list.append(Sigma_inv_k)
        theta_tilde_mat[k, :] = theta_tilde_k
        var_tilde_mat[k, :] = np.maximum(np.diag(cov_theta_k), 1e-14)

        d_dict: Dict[str, np.ndarray] = {}
        sqrt_hc = np.sqrt(hc_factor)
        row_scores = sqrt_hc * X_tilde_k * e_tilde_k[:, np.newaxis]
        for i_row, raw_id in enumerate(donor_ids_list[k]):
            token = hash_donor_id(str(raw_id))
            all_tokens_set.add(token)
            if token in d_dict:
                d_dict[token] = d_dict[token] + row_scores[i_row]
            else:
                d_dict[token] = row_scores[i_row].copy()
        donor_scores_by_center.append(d_dict)

    # Assemble donor influence tensor Phi[d, k, m_pos] = (1/n_k) * (H_k^+ @ psi_{k,d})[m_pos]
    all_tokens = sorted(all_tokens_set)
    token_to_idx = {tok: idx for idx, tok in enumerate(all_tokens)}
    D = len(all_tokens)
    Phi = np.zeros((D, K, m_tilde), dtype=float)
    for k in range(K):
        H_inv_div_n = Sigma_pinv_list[k] / float(n_vec[k])
        for tok, psi_kd in donor_scores_by_center[k].items():
            Phi[token_to_idx[tok], k, :] = H_inv_div_n @ psi_kd

    per_coord: Dict[int, Dict[str, float]] = {}
    keep_ind_pos: List[int] = []
    keep_clu_pos: List[int] = []
    ones_K = np.ones(K, dtype=float)

    for m_pos in range(m_tilde):
        coord = int(S_g_superset[m_pos])
        t_vec = theta_tilde_mat[:, m_pos]
        v_vec = var_tilde_mat[:, m_pos]

        # 1) Standard Independent (Q_ind, Z_ind)
        w_ivw = 1.0 / v_vec
        w_sum = float(np.sum(w_ivw))
        t_bar_ind = float(np.sum(w_ivw * t_vec) / w_sum)
        Q_ind = float(np.sum(w_ivw * ((t_vec - t_bar_ind) ** 2)))
        Z_ind = float(t_bar_ind * np.sqrt(w_sum))
        p_Q_ind = float(stats.chi2.sf(Q_ind, df=K - 1))
        p_Z_ind = float(2.0 * stats.norm.sf(abs(Z_ind)))
        pass_ind = (Q_ind <= (K - 1) * psi_N) and ((Z_ind ** 2) > psi_N)
        if pass_ind:
            keep_ind_pos.append(m_pos)

        # 2) Zero-extra-communication Hotelling-F Donor-Clustered (Q_clu, Z_clu)
        Phi_j = Phi[:, :, m_pos]  # D x K
        if D > 2 * K:
            Sig_theta = (float(D) / float(D - 1)) * (Phi_j.T @ Phi_j)  # K x K PSD
            diag_sig = np.maximum(np.diag(Sig_theta), 1e-14)
            Sig_reg = Sig_theta + 1e-4 * np.diag(diag_sig)
            W = _safe_solve(Sig_reg, np.eye(K))
            W = 0.5 * (W + W.T)
            W_ones = W @ ones_K
            denom_W = float(ones_K @ W_ones)
            t_bar_gls = float((W_ones @ t_vec) / denom_W)
            diff_t = t_vec - t_bar_gls * ones_K
            T2_quad = float(diff_t @ (W @ diff_t))
            hotelling_scale = float(D - K + 1) / float(D - 1)
            Q_clu = max(0.0, hotelling_scale * T2_quad)
            Z_clu = float(t_bar_gls * np.sqrt(max(denom_W, 1e-16)))
            F_stat_clu = Q_clu / float(K - 1)
            p_Q_clu = float(stats.f.sf(F_stat_clu, dfn=K - 1, dfd=D - K + 1))
            p_Z_clu = float(2.0 * stats.t.sf(abs(Z_clu), df=D - 1))
            se_clu_bar = float(1.0 / np.sqrt(max(denom_W, 1e-16)))
            # Average off-diagonal correlation of Sigma_theta
            sd_sig = np.sqrt(diag_sig)
            corr_sig = Sig_theta / np.outer(sd_sig, sd_sig)
            off_mask = ~np.eye(K, dtype=bool)
            avg_off_corr = float(np.mean(corr_sig[off_mask]))
        else:
            Q_clu, Z_clu, p_Q_clu, p_Z_clu = Q_ind, Z_ind, p_Q_ind, p_Z_ind
            F_stat_clu = Q_clu / float(K - 1)
            se_clu_bar = float(1.0 / np.sqrt(w_sum))
            avg_off_corr = 0.0

        pass_clu = (Q_clu <= (K - 1) * psi_N) and ((Z_clu ** 2) > psi_N)
        if pass_clu:
            keep_clu_pos.append(m_pos)

        per_coord[coord] = {
            "Q_ind": Q_ind,
            "p_Q_ind": p_Q_ind,
            "Z_ind": Z_ind,
            "p_Z_ind": p_Z_ind,
            "pass_ind": float(pass_ind),
            "Q_clu": Q_clu,
            "F_stat_clu": F_stat_clu,
            "p_Q_clu": p_Q_clu,
            "Z_clu": Z_clu,
            "p_Z_clu": p_Z_clu,
            "pass_clu": float(pass_clu),
            "se_ind_bar": float(1.0 / np.sqrt(w_sum)),
            "se_clu_bar": se_clu_bar,
            "se_ratio_bar": se_clu_bar * float(np.sqrt(w_sum)),
            "avg_offdiag_corr": avg_off_corr,
            "D_unique": float(D),
        }

    # Helper to compute exact Schur complement Indep HC1 and Donor-Clustered CI & SCB for a selected subset I1
    def _schur_inference(keep_positions: List[int], seed_offset: int) -> Dict[str, object]:
        I1 = np.array(keep_positions, dtype=int)
        I2 = np.array([m for m in range(m_tilde) if m not in keep_positions], dtype=int)
        S_g_hat = S_g_superset[I1]
        s_g = int(S_g_hat.size)
        if s_g == 0:
            return {"S_g_hat": S_g_hat, "beta_sub": np.empty(0), "ci_ind": np.empty((0, 2)),
                    "ci_clu": np.empty((0, 2)), "scb_ind": np.empty((0, 2)), "scb_clu": np.empty((0, 2)),
                    "se_ind": np.empty(0), "se_clu": np.empty(0)}

        Sigma_agg = np.zeros((s_g, s_g), dtype=float)
        g_agg = np.zeros(s_g, dtype=float)
        Omega_ind = np.zeros((s_g, s_g), dtype=float)
        L_list = []
        for k in range(K):
            Sig_k = Sigma_tilde_list[k]
            L_k = np.zeros((m_tilde, s_g), dtype=float)
            L_k[I1, :] = np.eye(s_g, dtype=float)
            if I2.size > 0:
                L_k[I2, :] = -_safe_solve(Sig_k[np.ix_(I2, I2)], Sig_k[np.ix_(I2, I1)])
            L_list.append(L_k)
            Sigma_agg += w_vec[k] * (L_k.T @ Sig_k @ L_k)
            g_agg += w_vec[k] * (L_k.T @ g_tilde_list[k])
            Omega_ind += w_vec[k] * (L_k.T @ Omega_tilde_list[k] @ L_k)

        Sigma_agg_inv = _safe_solve(Sigma_agg, np.eye(s_g))
        beta_sub = Sigma_agg_inv @ g_agg
        cov_ind = (Sigma_agg_inv @ Omega_ind @ Sigma_agg_inv) / float(N)
        se_ind = np.sqrt(np.maximum(np.diag(cov_ind), 1e-16))
        ci_ind = np.column_stack([beta_sub - z_crit * se_ind, beta_sub + z_crit * se_ind])

        agg_scores: Dict[str, np.ndarray] = {}
        for k in range(K):
            Lk_T = L_list[k].T
            for tok, psi_dk in donor_scores_by_center[k].items():
                psi_hat = Lk_T @ psi_dk
                if tok in agg_scores:
                    agg_scores[tok] = agg_scores[tok] + psi_hat
                else:
                    agg_scores[tok] = psi_hat
        D_loc = len(agg_scores)
        Omega_clu = np.zeros((s_g, s_g), dtype=float)
        for psi_d in agg_scores.values():
            Omega_clu += np.outer(psi_d, psi_d)
        Omega_clu = (float(D_loc) / max(float(D_loc - 1), 1.0)) * Omega_clu / float(N)
        cov_clu = (Sigma_agg_inv @ Omega_clu @ Sigma_agg_inv) / float(N)
        se_clu = np.sqrt(np.maximum(np.diag(cov_clu), 1e-16))
        ci_clu = np.column_stack([beta_sub - z_crit * se_clu, beta_sub + z_crit * se_clu])

        dshp_helper = DSHP(alpha=alpha, scb_boot_draws=scb_boot_draws)
        rng_scb = np.random.default_rng(seed + seed_offset)
        _, scb_ind = dshp_helper._compute_scb(beta_sub, cov_ind, rng_scb)
        _, scb_clu = dshp_helper._compute_scb(beta_sub, cov_clu, rng_scb)

        return {
            "S_g_hat": S_g_hat,
            "beta_sub": beta_sub,
            "se_ind": se_ind,
            "se_clu": se_clu,
            "ci_ind": ci_ind,
            "ci_clu": ci_clu,
            "scb_ind": scb_ind,
            "scb_clu": scb_clu,
        }

    # Compute inference under:
    # (1) standard DSHP gate (keep_ind_pos),
    # (2) clustered gate (keep_clu_pos), and
    # (3) oracle-subset {0, 1, 2} (when all three are in S_g_superset) for pure CI/SCB calibration.
    ind_inf = _schur_inference(keep_ind_pos, seed_offset=11)
    clu_inf = _schur_inference(keep_clu_pos, seed_offset=23)
    oracle_pos = [int(np.flatnonzero(S_g_superset == c)[0]) for c in TRUE_COMMON_COLS if c in S_g_superset]
    oracle_inf = _schur_inference(oracle_pos, seed_offset=37) if len(oracle_pos) == 3 else None

    return {
        "m_tilde": m_tilde,
        "S_g_superset": S_g_superset,
        "per_coord": per_coord,
        "ind_inf": ind_inf,
        "clu_inf": clu_inf,
        "oracle_inf": oracle_inf,
    }


def _stage1_2_only(X_list: Sequence[np.ndarray], y_list: Sequence[np.ndarray], abess_mode: str = "warm") -> Tuple[List[np.ndarray], np.ndarray]:
    """Run Stage 1 + Stage 2 identically to DSHP.fit()."""
    K = len(X_list)
    p = X_list[0].shape[1]
    n_vec = np.array([Xk.shape[0] for Xk in X_list], dtype=int)
    N = int(np.sum(n_vec))
    w_vec = n_vec / float(N)
    n_min = int(np.min(n_vec))
    p_global_scale = p * K
    m_g_max = min(50, max(5, n_min // 4))

    supp_inits: List[np.ndarray] = []
    V_mat = np.zeros((p, K), dtype=float)
    for k in range(K):
        s_max_k = min(p, max(2, min(35, int(n_vec[k]) // 5)))
        bk, sk = fit_abess_gic(
            X_list[k], y_list[k], p_global_scale=p_global_scale,
            s_max=s_max_k, c_max=2, abess_mode=abess_mode
        )
        supp_inits.append(sk)
        nk_norm = float(np.linalg.norm(bk))
        if nk_norm > 1e-12:
            V_mat[:, k] = bk / nk_norm

    sqrt_w = np.sqrt(w_vec)
    A_w = V_mat * sqrt_w[np.newaxis, :]
    consensus_vec = A_w @ sqrt_w
    q_scores = consensus_vec ** 2
    A_perp = A_w - np.outer(consensus_vec, sqrt_w)
    U_perp, s_perp, _ = np.linalg.svd(A_perp, full_matrices=False)
    noise_floor = np.sqrt(np.log(max(p_global_scale, 3)) / max(n_min, 1))
    if s_perp.size > 0 and s_perp[0] > noise_floor:
        q_scores = q_scores + (s_perp[0] ** 2) * (U_perp[:, 0] ** 2)

    active_counts = np.sum(np.abs(V_mat) > 1e-12, axis=1)
    eligible = np.flatnonzero((q_scores > (1.0 / p)) & (active_counts >= 2))
    if eligible.size > m_g_max:
        top_order = np.argsort(-q_scores[eligible])[:m_g_max]
        S_g_superset = np.sort(eligible[top_order])
    else:
        S_g_superset = np.sort(eligible)
    return supp_inits, S_g_superset


def _extract_cov_metrics(inf: Optional[Dict[str, object]]) -> Dict[str, float]:
    """Compute conditional & unconditional coverage/width on TRUE_COMMON_COLS = [0,1,2]."""
    if inf is None or inf["S_g_hat"].size == 0:
        return {
            "n_common_found": 0.0,
            "all3_found": 0.0,
            "ind_ci_cov_cond": np.nan, "clu_ci_cov_cond": np.nan,
            "ind_ci_cov_uncond": 0.0, "clu_ci_cov_uncond": 0.0,
            "ind_scb_cov_cond": np.nan, "clu_scb_cov_cond": np.nan,
            "ind_scb_cov_uncond": 0.0, "clu_scb_cov_uncond": 0.0,
            "ind_ci_width": np.nan, "clu_ci_width": np.nan,
            "ind_scb_width": np.nan, "clu_scb_width": np.nan,
            "se_inflation_ratio": np.nan,
        }
    Sg = inf["S_g_hat"]
    found_pos = []
    ind_ok_c, clu_ok_c = [], []
    ind_w, clu_w, ind_sw, clu_sw, se_rat = [], [], [], [], []
    ind_scb_all = True
    clu_scb_all = True
    for j_idx, col in enumerate(TRUE_COMMON_COLS):
        pos = np.flatnonzero(Sg == col)
        b_true = TRUE_COMMON_BETA[j_idx]
        if pos.size == 1:
            p0 = int(pos[0])
            found_pos.append(p0)
            ind_ok_c.append(float(inf["ci_ind"][p0, 0] <= b_true <= inf["ci_ind"][p0, 1]))
            clu_ok_c.append(float(inf["ci_clu"][p0, 0] <= b_true <= inf["ci_clu"][p0, 1]))
            ind_w.append(float(inf["ci_ind"][p0, 1] - inf["ci_ind"][p0, 0]))
            clu_w.append(float(inf["ci_clu"][p0, 1] - inf["ci_clu"][p0, 0]))
            ind_sw.append(float(inf["scb_ind"][p0, 1] - inf["scb_ind"][p0, 0]))
            clu_sw.append(float(inf["scb_clu"][p0, 1] - inf["scb_clu"][p0, 0]))
            se_rat.append(float(inf["se_clu"][p0] / max(inf["se_ind"][p0], 1e-12)))
            if not (inf["scb_ind"][p0, 0] <= b_true <= inf["scb_ind"][p0, 1]):
                ind_scb_all = False
            if not (inf["scb_clu"][p0, 0] <= b_true <= inf["scb_clu"][p0, 1]):
                clu_scb_all = False
        else:
            ind_scb_all = False
            clu_scb_all = False

    n_found = len(found_pos)
    all3 = (n_found == 3)
    return {
        "n_common_found": float(n_found),
        "all3_found": float(all3),
        "ind_ci_cov_cond": float(np.mean(ind_ok_c)) if n_found > 0 else np.nan,
        "clu_ci_cov_cond": float(np.mean(clu_ok_c)) if n_found > 0 else np.nan,
        "ind_ci_cov_uncond": float(np.sum(ind_ok_c) / 3.0),
        "clu_ci_cov_uncond": float(np.sum(clu_ok_c) / 3.0),
        "ind_scb_cov_cond": float(ind_scb_all) if all3 else np.nan,
        "clu_scb_cov_cond": float(clu_scb_all) if all3 else np.nan,
        "ind_scb_cov_uncond": float(ind_scb_all),
        "clu_scb_cov_uncond": float(clu_scb_all),
        "ind_ci_width": float(np.mean(ind_w)) if ind_w else np.nan,
        "clu_ci_width": float(np.mean(clu_w)) if clu_w else np.nan,
        "ind_scb_width": float(np.mean(ind_sw)) if ind_sw else np.nan,
        "clu_scb_width": float(np.mean(clu_sw)) if clu_sw else np.nan,
        "se_inflation_ratio": float(np.mean(se_rat)) if se_rat else np.nan,
    }


def _run_one_task(task: Tuple[int, str, float, float, int]) -> List[Dict[str, object]]:
    level_idx, level_name, sig_eps, sig_x, rep_idx = task
    seed = BASE_SEED + level_idx * 100000 + rep_idx * 31
    X_list, y_list, donor_lists = generate_unrescaled_10tissue_data(sig_eps, sig_x, seed=seed)
    supp_inits, S_nat = _stage1_2_only(X_list, y_list)
    S_forced = np.sort(np.unique(np.concatenate([S_nat, FORCE_COLS])))

    out_nat = compute_stage3_ind_and_clu(X_list, y_list, donor_lists, supp_inits, S_nat, seed=seed + 1)
    out_frc = compute_stage3_ind_and_clu(X_list, y_list, donor_lists, supp_inits, S_forced, seed=seed + 2)

    rows: List[Dict[str, object]] = []
    for mode_name, out in [("natural", out_nat), ("forced_T", out_frc)]:
        pc = out["per_coord"]
        cov_ind_gate = _extract_cov_metrics(out["ind_inf"])
        cov_clu_gate = _extract_cov_metrics(out["clu_inf"])
        cov_oracle = _extract_cov_metrics(out["oracle_inf"])

        # Common genes {0, 1, 2}
        comm_screened = [c for c in TRUE_COMMON_COLS if c in pc]
        comm_pass_ind = np.mean([pc[c]["pass_ind"] if c in pc else 0.0 for c in TRUE_COMMON_COLS])
        comm_pass_clu = np.mean([pc[c]["pass_clu"] if c in pc else 0.0 for c in TRUE_COMMON_COLS])
        comm_q_ind_mean = float(np.mean([pc[c]["Q_ind"] for c in comm_screened])) if comm_screened else np.nan
        comm_q_clu_mean = float(np.mean([pc[c]["Q_clu"] for c in comm_screened])) if comm_screened else np.nan
        comm_q_ind_rej05 = float(np.mean([pc[c]["p_Q_ind"] < 0.05 for c in comm_screened])) if comm_screened else np.nan
        comm_q_clu_rej05 = float(np.mean([pc[c]["p_Q_clu"] < 0.05 for c in comm_screened])) if comm_screened else np.nan
        comm_offdiag_corr = float(np.mean([pc[c]["avg_offdiag_corr"] for c in comm_screened])) if comm_screened else np.nan

        # RAB3A (col 3)
        rab_in_T = float(RAB3A_COL in pc)
        rab_pass_ind = pc[RAB3A_COL]["pass_ind"] if RAB3A_COL in pc else 0.0
        rab_pass_clu = pc[RAB3A_COL]["pass_clu"] if RAB3A_COL in pc else 0.0
        rab_pass_ind_cond = pc[RAB3A_COL]["pass_ind"] if RAB3A_COL in pc else np.nan
        rab_pass_clu_cond = pc[RAB3A_COL]["pass_clu"] if RAB3A_COL in pc else np.nan
        rab_q_ind = pc[RAB3A_COL]["Q_ind"] if RAB3A_COL in pc else np.nan
        rab_q_clu = pc[RAB3A_COL]["Q_clu"] if RAB3A_COL in pc else np.nan
        rab_q_ind_rej05 = float(pc[RAB3A_COL]["p_Q_ind"] < 0.05) if RAB3A_COL in pc else np.nan
        rab_q_clu_rej05 = float(pc[RAB3A_COL]["p_Q_clu"] < 0.05) if RAB3A_COL in pc else np.nan

        # Pure null probes {24, 25}
        null_in_T = [c for c in NULL_PROBE_COLS if c in pc]
        null_in_T_rate = float(len(null_in_T) / len(NULL_PROBE_COLS))
        null_pass_ind_all = float(np.mean([pc[c]["pass_ind"] if c in pc else 0.0 for c in NULL_PROBE_COLS]))
        null_pass_clu_all = float(np.mean([pc[c]["pass_clu"] if c in pc else 0.0 for c in NULL_PROBE_COLS]))
        if null_in_T:
            null_z_ind_rej05 = float(np.mean([pc[c]["p_Z_ind"] < 0.05 for c in null_in_T]))
            null_z_clu_rej05 = float(np.mean([pc[c]["p_Z_clu"] < 0.05 for c in null_in_T]))
            null_z_ind_bic = float(np.mean([(pc[c]["Z_ind"] ** 2) > np.log(2287) for c in null_in_T]))
            null_z_clu_bic = float(np.mean([(pc[c]["Z_clu"] ** 2) > np.log(2287) for c in null_in_T]))
            null_q_ind_rej05 = float(np.mean([pc[c]["p_Q_ind"] < 0.05 for c in null_in_T]))
            null_q_clu_rej05 = float(np.mean([pc[c]["p_Q_clu"] < 0.05 for c in null_in_T]))
            null_z2_ind_mean = float(np.mean([pc[c]["Z_ind"] ** 2 for c in null_in_T]))
            null_z2_clu_mean = float(np.mean([pc[c]["Z_clu"] ** 2 for c in null_in_T]))
            null_q_ind_mean = float(np.mean([pc[c]["Q_ind"] for c in null_in_T]))
            null_q_clu_mean = float(np.mean([pc[c]["Q_clu"] for c in null_in_T]))
            null_f_clu_mean = float(np.mean([pc[c]["F_stat_clu"] for c in null_in_T]))
            null_offdiag_corr = float(np.mean([pc[c]["avg_offdiag_corr"] for c in null_in_T]))
        else:
            null_z_ind_rej05 = null_z_clu_rej05 = null_z_ind_bic = null_z_clu_bic = np.nan
            null_q_ind_rej05 = null_q_clu_rej05 = null_z2_ind_mean = null_z2_clu_mean = np.nan
            null_q_ind_mean = null_q_clu_mean = null_f_clu_mean = null_offdiag_corr = np.nan

        row = {
            "level": level_name,
            "sigma_donor_eps": sig_eps,
            "sigma_donor_x": sig_x,
            "rep": rep_idx,
            "mode": mode_name,
            "m_tilde": int(out["m_tilde"]),
            "comm_screened_frac": float(len(comm_screened) / 3.0),
            "comm_pass_ind": float(comm_pass_ind),
            "comm_pass_clu": float(comm_pass_clu),
            "comm_q_ind_mean": comm_q_ind_mean,
            "comm_q_clu_mean": comm_q_clu_mean,
            "comm_q_ind_rej05": comm_q_ind_rej05,
            "comm_q_clu_rej05": comm_q_clu_rej05,
            "comm_offdiag_corr": comm_offdiag_corr,
            "rab_in_T": rab_in_T,
            "rab_pass_ind_uncond": rab_pass_ind,
            "rab_pass_clu_uncond": rab_pass_clu,
            "rab_pass_ind_cond": rab_pass_ind_cond,
            "rab_pass_clu_cond": rab_pass_clu_cond,
            "rab_q_ind": rab_q_ind,
            "rab_q_clu": rab_q_clu,
            "rab_q_ind_rej05": rab_q_ind_rej05,
            "rab_q_clu_rej05": rab_q_clu_rej05,
            "null_in_T_rate": null_in_T_rate,
            "null_pass_ind_uncond": null_pass_ind_all,
            "null_pass_clu_uncond": null_pass_clu_all,
            "null_z_ind_rej05": null_z_ind_rej05,
            "null_z_clu_rej05": null_z_clu_rej05,
            "null_z_ind_bic": null_z_ind_bic,
            "null_z_clu_bic": null_z_clu_bic,
            "null_q_ind_rej05": null_q_ind_rej05,
            "null_q_clu_rej05": null_q_clu_rej05,
            "null_z2_ind_mean": null_z2_ind_mean,
            "null_z2_clu_mean": null_z2_clu_mean,
            "null_q_ind_mean": null_q_ind_mean,
            "null_q_clu_mean": null_q_clu_mean,
            "null_f_clu_mean": null_f_clu_mean,
            "null_offdiag_corr": null_offdiag_corr,
        }
        for pref, cdict in [("indgate_", cov_ind_gate), ("clugate_", cov_clu_gate), ("oracle012_", cov_oracle)]:
            for k_m, v_m in cdict.items():
                row[pref + k_m] = v_m
        rows.append(row)
    return rows


def run_real_gtex_diagnostic() -> pd.DataFrame:
    """Run real GTEx full-sample (screened_f3 and mofa_f0) (Q_ind, Z_ind) vs (Q_clu, Z_clu) audit."""
    diag_rows: List[Dict[str, object]] = []
    for ds_name, use_mofa, n_fac in [("screened_f3", False, 3), ("mofa_f0", True, 0)]:
        tissues, mats, donors, genes, resp_idx = load_screened_gtex_dir(
            str(GTEX_DATA_DIR), response_gene="GNG7", use_mofa=use_mofa
        )
        pred_names = [g for idx, g in enumerate(genes) if idx != resp_idx]
        X_full, y_full = [], []
        dup_rows_total = 0
        for k in range(len(tissues)):
            prep = LeakageFreeTissuePreprocessor(n_factors=n_fac)
            Xk, yk = prep.fit_transform(mats[k], resp_col_idx=resp_idx)
            X_full.append(Xk)
            y_full.append(yk)
            dup_rows_total += len(donors[k]) - len(set(donors[k]))

        supp_inits, S_sup = _stage1_2_only(X_full, y_full, abess_mode="warm")
        out = compute_stage3_ind_and_clu(X_full, y_full, donors, supp_inits, S_sup, seed=2026, abess_mode="warm")
        N_tot = sum(x.shape[0] for x in X_full)
        K_t = len(tissues)
        psi_N = float(np.log(N_tot))

        for j_coord in S_sup:
            jc = int(j_coord)
            st = out["per_coord"][jc]
            diag_rows.append({
                "dataset": ds_name,
                "N_total": N_tot,
                "K_tissues": K_t,
                "D_unique_donors": int(st["D_unique"]),
                "within_tissue_dup_rows": dup_rows_total,
                "psi_N": psi_N,
                "Q_bic_thresh": (K_t - 1) * psi_N,
                "gene_idx": jc,
                "gene": pred_names[jc],
                "Q_ind": st["Q_ind"],
                "p_Q_ind": st["p_Q_ind"],
                "Z_ind": st["Z_ind"],
                "p_Z_ind": st["p_Z_ind"],
                "decision_ind": "Common (S_g_hat)" if st["pass_ind"] > 0.5 else "Not retained (U_hat)",
                "Q_clu": st["Q_clu"],
                "F_stat_clu": st["F_stat_clu"],
                "p_Q_clu": st["p_Q_clu"],
                "Z_clu": st["Z_clu"],
                "p_Z_clu": st["p_Z_clu"],
                "decision_clu": "Common (S_g_hat)" if st["pass_clu"] > 0.5 else "Not retained (U_hat)",
                "se_ind_bar": st["se_ind_bar"],
                "se_clu_bar": st["se_clu_bar"],
                "se_ratio_bar": st["se_ratio_bar"],
                "avg_offdiag_corr": st["avg_offdiag_corr"],
            })
    return pd.DataFrame(diag_rows)


def main() -> None:
    t0 = time.monotonic()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    # 1) Real GTEx full-sample diagnostic first (fast & validates compute_stage3_ind_and_clu against DSHP.fit)
    log("Running real GTEx full-sample (screened_f3, mofa_f0) Q_clu / Z_clu diagnostic...")
    df_real = run_real_gtex_diagnostic()
    real_path = OUT_DATA_DIR / "exp_c3_donor_clustered_cov_and_qclu_real_diag.csv"
    df_real.to_csv(real_path, index=False)
    log(f"Real GTEx diagnostic saved ({len(df_real)} candidate rows) in {time.monotonic() - t0:.1f}s:")
    log(df_real[["dataset", "gene", "Q_ind", "p_Q_ind", "Z_ind", "decision_ind",
                 "Q_clu", "p_Q_clu", "Z_clu", "decision_clu", "se_ratio_bar", "avg_offdiag_corr"]].to_string(index=False))

    # 2) Synthetic 4-level sweep x R=200
    tasks = [
        (li, lname, seps, sx, rep)
        for li, (lname, seps, sx) in enumerate(LEVELS)
        for rep in range(R_REPS)
    ]
    log(f"\nStarting Exp C3 synthetic sweep: {len(LEVELS)} levels x R={R_REPS} = {len(tasks)} runs across {N_WORKERS} workers...")
    t_sim = time.monotonic()
    all_rows: List[Dict[str, object]] = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for done_i, res_rows in enumerate(pool.imap_unordered(_run_one_task, tasks), 1):
            all_rows.extend(res_rows)
            if done_i % 100 == 0 or done_i == len(tasks):
                log(f"  Completed {done_i}/{len(tasks)} runs ({time.monotonic() - t_sim:.1f}s)")

    df_raw = pd.DataFrame(all_rows).sort_values(["level", "mode", "rep"]).reset_index(drop=True)
    raw_path = OUT_DATA_DIR / "exp_c3_donor_clustered_cov_and_qclu_raw.csv"
    df_raw.to_csv(raw_path, index=False)

    # Aggregate summary by (level, sigma_donor_eps, sigma_donor_x, mode)
    num_cols = [c for c in df_raw.columns if c not in ("level", "sigma_donor_eps", "sigma_donor_x", "rep", "mode")]
    sum_rows: List[Dict[str, object]] = []
    for (lname, seps, sx, mode_name), grp in df_raw.groupby(["level", "sigma_donor_eps", "sigma_donor_x", "mode"], sort=True):
        srow: Dict[str, object] = {
            "level": lname,
            "sigma_donor_eps": seps,
            "sigma_donor_x": sx,
            "mode": mode_name,
            "R": len(grp),
        }
        for col in num_cols:
            vals = grp[col].dropna().values
            srow[col] = float(np.mean(vals)) if vals.size > 0 else np.nan
            if col in ("indgate_ind_ci_cov_cond", "indgate_clu_ci_cov_cond", "indgate_ind_scb_cov_cond",
                       "indgate_clu_scb_cov_cond", "rab_pass_ind_cond", "null_z_ind_rej05"):
                srow[col + "_n"] = int(vals.size)
        sum_rows.append(srow)

    df_sum = pd.DataFrame(sum_rows)
    sum_path = OUT_DATA_DIR / "exp_c3_donor_clustered_cov_and_qclu_summary.csv"
    df_sum.to_csv(sum_path, index=False)

    log("\n=== Exp C3 Summary: Coverage Calibration (Oracle {0,1,2} & Natural Ind-Gate) ===")
    cols_cov = [
        "level", "mode", "comm_screened_frac",
        "oracle012_ind_ci_cov_cond", "oracle012_clu_ci_cov_cond",
        "oracle012_ind_scb_cov_cond", "oracle012_clu_scb_cov_cond",
        "oracle012_se_inflation_ratio",
        "indgate_ind_ci_cov_cond", "indgate_clu_ci_cov_cond",
        "indgate_ind_scb_cov_cond", "indgate_clu_scb_cov_cond",
    ]
    log(df_sum[cols_cov].round(4).to_string(index=False))

    log("\n=== Exp C3 Summary: Zero-Extra-Comm (Q_clu, Z_clu) vs Indep (Q, Z) ===")
    cols_qz = [
        "level", "mode",
        "comm_pass_ind", "comm_pass_clu", "comm_q_ind_rej05", "comm_q_clu_rej05", "comm_offdiag_corr",
        "rab_in_T", "rab_pass_ind_cond", "rab_pass_clu_cond", "rab_q_ind", "rab_q_clu",
        "null_in_T_rate", "null_z_ind_rej05", "null_z_clu_rej05", "null_z_ind_bic", "null_z_clu_bic",
        "null_q_ind_rej05", "null_q_clu_rej05", "null_z2_ind_mean", "null_z2_clu_mean", "null_f_clu_mean",
    ]
    log(df_sum[cols_qz].round(4).to_string(index=False))

    log(f"\nSaved raw: {raw_path} ({len(df_raw)} rows)")
    log(f"Saved summary: {sum_path} ({len(df_sum)} rows)")
    log(f"Saved real_diag: {real_path} ({len(df_real)} rows)")
    log(f"Total elapsed: {time.monotonic() - t0:.1f}s")

    (OUT_LOG_DIR / "exp_c3.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
