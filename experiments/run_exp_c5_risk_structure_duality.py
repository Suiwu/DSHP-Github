#!/usr/bin/env python3
"""
Exp C5: Stress Test 3 Risk-Structure Duality Experiment
Compares 4 strategies on the 20-point paired-trajectory perturbation grid
(K=12, N=2865, p=250, rho=0.3, tau in [0.0, 0.24], R=200 trajectories):
  1. DSHP_BIC          : Default three-state BIC (Q <= (K-1)*log N and Z^2 > log N)
  2. DSHP_RiskAIC_Asym : Asymmetric Risk-AIC (Q <= 2*(K-1) and Z^2 > log N)
  3. DSHP_DL_EB_Soft   : Unequal-n_k DerSimonian-Laird Empirical Bayes soft pooling
                         (zero extra communication + Stage 4 local L0-GIC refinement)
  4. Local_FWL         : Unpooled local FWL benchmark on coordinate 0 (Stage 1 ABESS for Full_L2)

Uses strictly dshp/ and 16 worker processes with
single-threaded BLAS per worker.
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
from typing import Dict, List, Tuple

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
    residualize_against_nuisance,
)
from dshp_stress_tests import make_ar1_chol  # noqa: E402

OUT_DATA_DIR = PKG_ROOT / "results"
OUT_LOG_DIR = PKG_ROOT / "logs"
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)

N_VEC = np.array([110, 130, 150, 175, 200, 220, 245, 270, 300, 330, 355, 380], dtype=int)
K = int(N_VEC.size)
N_TOTAL = int(np.sum(N_VEC))
W_VEC = N_VEC / float(N_TOTAL)
P_DIM = 250
RHO = 0.3
R_REPS = 200
BASE_SEED = 20260505
N_WORKERS = 16
BOOT_DRAWS = 5000

# Exact 20-point grid aligned with Codex observed_tau_dense
TAU_GRID = np.array([
    0.00, 0.04, 0.05, 0.06, 0.065, 0.07, 0.075, 0.08, 0.10, 0.12,
    0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20, 0.21, 0.22, 0.24,
], dtype=float)

# Construct zero-weighted-mean, unit-weighted-variance perturbation profile
_raw_u = np.linspace(-1.0, 1.0, K)
_raw_u = _raw_u - np.sum(W_VEC * _raw_u)
U_PROFILE = _raw_u / np.sqrt(np.sum(W_VEC * (_raw_u ** 2)))
L_CHOL = make_ar1_chol(P_DIM, rho=RHO)


def _stage1_to_3a(
    X_list: List[np.ndarray],
    y_list: List[np.ndarray],
    r_max: int = 2,
    c_max: int = 2,
    hc_type: str = "HC1",
    abess_mode: str = "warm",
) -> Dict[str, object]:
    """Run shared Stages 1, 2, and 3a identically to DSHP.fit()."""
    p = X_list[0].shape[1]
    n_vec = np.array([Xk.shape[0] for Xk in X_list], dtype=int)
    N = int(np.sum(n_vec))
    w_vec = n_vec / float(N)
    n_min = int(np.min(n_vec))
    p_global_scale = p * K
    m_g_max = min(50, max(5, n_min // 4))

    # Stage 1
    beta_inits: List[np.ndarray] = []
    supp_inits: List[np.ndarray] = []
    V_mat = np.zeros((p, K), dtype=float)
    for k in range(K):
        s_max_k = min(p, max(2, min(35, int(n_vec[k]) // 5)))
        bk, sk = fit_abess_gic(
            X_list[k],
            y_list[k],
            p_global_scale=p_global_scale,
            s_max=s_max_k,
            c_max=c_max,
            abess_mode=abess_mode,
        )
        beta_inits.append(bk)
        supp_inits.append(sk)
        nk_norm = float(np.linalg.norm(bk))
        if nk_norm > 1e-12:
            V_mat[:, k] = bk / nk_norm

    # Stage 2
    sqrt_w = np.sqrt(w_vec)
    A_w = V_mat * sqrt_w[np.newaxis, :]
    consensus_vec = A_w @ sqrt_w
    q_scores = consensus_vec ** 2
    if r_max > 1 and K > 2:
        A_perp = A_w - np.outer(consensus_vec, sqrt_w)
        U_perp, s_perp, _ = np.linalg.svd(A_perp, full_matrices=False)
        noise_floor = np.sqrt(np.log(max(p_global_scale, 3)) / max(n_min, 1))
        for ell in range(min(r_max - 1, s_perp.size)):
            if s_perp[ell] > noise_floor:
                q_scores = q_scores + (s_perp[ell] ** 2) * (U_perp[:, ell] ** 2)

    active_counts = np.sum(np.abs(V_mat) > 1e-12, axis=1)
    eligible = np.flatnonzero((q_scores > (1.0 / p)) & (active_counts >= 2))
    if eligible.size > m_g_max:
        top_order = np.argsort(-q_scores[eligible])[:m_g_max]
        S_g_superset = np.sort(eligible[top_order])
    else:
        S_g_superset = np.sort(eligible)
    m_tilde = int(S_g_superset.size)

    if m_tilde == 0:
        return {
            "S_g_superset": S_g_superset,
            "beta_inits": beta_inits,
            "active_counts": active_counts,
            "m_tilde": 0,
        }

    # Stage 3a
    g_tilde_list: List[np.ndarray] = []
    Sigma_tilde_list: List[np.ndarray] = []
    Omega_tilde_list: List[np.ndarray] = []
    theta_tilde_mat = np.zeros((K, m_tilde), dtype=float)
    var_tilde_mat = np.zeros((K, m_tilde), dtype=float)

    mask_comp = np.ones(p, dtype=bool)
    mask_comp[S_g_superset] = False
    comp_indices = np.flatnonzero(mask_comp)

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
                    c_max=c_max,
                    abess_mode=abess_mode,
                )
                for idx_in_comp in supp_local_x:
                    S_k_X_union.add(int(comp_indices[idx_in_comp]))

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
        hc_factor = (float(nk) / float(df_k)) if hc_type == "HC1" else 1.0
        weighted_X = X_tilde_k * (e_tilde_k[:, np.newaxis] ** 2)
        Omega_tilde_k = hc_factor * (X_tilde_k.T @ weighted_X) / float(nk)

        Sigma_inv_k = np.linalg.pinv(Sigma_tilde_k)
        cov_theta_k = (Sigma_inv_k @ Omega_tilde_k @ Sigma_inv_k) / float(nk)

        g_tilde_list.append(g_tilde_k)
        Sigma_tilde_list.append(Sigma_tilde_k)
        Omega_tilde_list.append(Omega_tilde_k)
        theta_tilde_mat[k, :] = theta_tilde_k
        var_tilde_mat[k, :] = np.maximum(np.diag(cov_theta_k), 1e-14)

    # Coordinate-wise Q, Z
    Q_vec = np.zeros(m_tilde, dtype=float)
    Z_vec = np.zeros(m_tilde, dtype=float)
    for m_pos in range(m_tilde):
        w_ivw = 1.0 / var_tilde_mat[:, m_pos]
        w_sum = float(np.sum(w_ivw))
        theta_bar = float(np.sum(w_ivw * theta_tilde_mat[:, m_pos]) / w_sum)
        Q_vec[m_pos] = float(np.sum(w_ivw * ((theta_tilde_mat[:, m_pos] - theta_bar) ** 2)))
        Z_vec[m_pos] = float(theta_bar * np.sqrt(w_sum))

    return {
        "S_g_superset": S_g_superset,
        "beta_inits": beta_inits,
        "active_counts": active_counts,
        "m_tilde": m_tilde,
        "g_tilde_list": g_tilde_list,
        "Sigma_tilde_list": Sigma_tilde_list,
        "Omega_tilde_list": Omega_tilde_list,
        "theta_tilde_mat": theta_tilde_mat,
        "var_tilde_mat": var_tilde_mat,
        "Q_vec": Q_vec,
        "Z_vec": Z_vec,
    }


def _stage3b_4_hard_gate(
    X_list: List[np.ndarray],
    y_list: List[np.ndarray],
    s3a: Dict[str, object],
    q_thresh: float,
    z2_thresh: float,
    abess_mode: str = "warm",
) -> Dict[str, object]:
    """Run hard-gating Stage 3b Schur complement + Stage 4 L0-GIC refinement."""
    p = X_list[0].shape[1]
    p_global_scale = p * K
    S_g_superset = s3a["S_g_superset"]
    m_tilde = s3a["m_tilde"]
    z_crit = float(stats.norm.ppf(0.975))

    if m_tilde == 0:
        return {
            "S_g_hat": np.empty(0, dtype=int),
            "beta_k_hats": [b.copy() for b in s3a["beta_inits"]],
            "ci_coord0": None,
        }

    Q_vec = s3a["Q_vec"]
    Z_vec = s3a["Z_vec"]
    keep_pos = [m for m in range(m_tilde) if (Q_vec[m] <= q_thresh) and ((Z_vec[m] ** 2) > z2_thresh)]
    drop_pos = [m for m in range(m_tilde) if m not in keep_pos]
    I1 = np.array(keep_pos, dtype=int)
    I2 = np.array(drop_pos, dtype=int)
    S_g_hat = S_g_superset[I1]
    s_g_hat = int(S_g_hat.size)

    beta_g_hat = np.zeros(p, dtype=float)
    ci_coord0 = None

    if s_g_hat > 0:
        Sigma_agg = np.zeros((s_g_hat, s_g_hat), dtype=float)
        g_agg = np.zeros(s_g_hat, dtype=float)
        Omega_ind = np.zeros((s_g_hat, s_g_hat), dtype=float)
        for k in range(K):
            Sig_k = s3a["Sigma_tilde_list"][k]
            gk = s3a["g_tilde_list"][k]
            Omg_k = s3a["Omega_tilde_list"][k]
            L_k = np.zeros((m_tilde, s_g_hat), dtype=float)
            L_k[I1, :] = np.eye(s_g_hat, dtype=float)
            if I2.size > 0:
                L_k[I2, :] = -_safe_solve(Sig_k[np.ix_(I2, I2)], Sig_k[np.ix_(I2, I1)])
            Sigma_agg += W_VEC[k] * (L_k.T @ Sig_k @ L_k)
            g_agg += W_VEC[k] * (L_k.T @ gk)
            Omega_ind += W_VEC[k] * (L_k.T @ Omg_k @ L_k)

        Sigma_agg_inv = _safe_solve(Sigma_agg, np.eye(s_g_hat))
        beta_g_sub = Sigma_agg_inv @ g_agg
        beta_g_hat[S_g_hat] = beta_g_sub
        cov_ind = (Sigma_agg_inv @ Omega_ind @ Sigma_agg_inv) / float(N_TOTAL)
        se_ind = np.sqrt(np.maximum(np.diag(cov_ind), 1e-16))
        pos0 = np.flatnonzero(S_g_hat == 0)
        if pos0.size == 1:
            idx0 = int(pos0[0])
            ci_coord0 = (float(beta_g_sub[idx0] - z_crit * se_ind[idx0]),
                         float(beta_g_sub[idx0] + z_crit * se_ind[idx0]))

    # Stage 4
    mask_delta = np.ones(p, dtype=bool)
    if s_g_hat > 0:
        mask_delta[S_g_hat] = False
    delta_cand_idx = np.flatnonzero(mask_delta)

    beta_k_hats: List[np.ndarray] = []
    for k in range(K):
        Xk = X_list[k]
        yk = y_list[k]
        resid_g_k = yk - (Xk[:, S_g_hat] @ beta_g_hat[S_g_hat] if s_g_hat > 0 else 0.0)
        delta_k = np.zeros(p, dtype=float)
        if delta_cand_idx.size > 0:
            s_max_d = min(delta_cand_idx.size, max(2, min(35, int(N_VEC[k]) // 5)))
            delta_sub, _ = fit_abess_gic(
                Xk[:, delta_cand_idx],
                resid_g_k,
                p_global_scale=p_global_scale,
                s_max=s_max_d,
                c_max=2,
                abess_mode=abess_mode,
            )
            delta_k[delta_cand_idx] = delta_sub
        beta_k_hats.append(beta_g_hat + delta_k)

    return {
        "S_g_hat": S_g_hat,
        "beta_k_hats": beta_k_hats,
        "ci_coord0": ci_coord0,
    }


def _stage3b_4_dl_eb_soft(
    X_list: List[np.ndarray],
    y_list: List[np.ndarray],
    s3a: Dict[str, object],
    psi_N: float,
    abess_mode: str = "warm",
) -> Dict[str, object]:
    """
    Zero-extra-communication DerSimonian-Laird Empirical Bayes soft pooling for unequal n_k:
      - Selects coordinates entering the EB common/soft-common pool I_eb:
        Z_m^2 > psi_N AND (Q_m <= (K-1)*psi_N OR active_counts >= K/2)
        (excludes pure zero noise and sparse few-center deviations, which go to I_drop -> Stage 4).
      - Applies exact FWL Schur complement to partial out I_drop from every center's
        Stage 3a summaries (zero extra communication).
      - Computes DerSimonian-Laird tau_hat_j^2, random-effects mean beta_{g,j}^{RE},
        and center-specific shrinkage lambda_{kj} = tau_hat_j^2 / (v_{kj} + tau_hat_j^2).
        When tau_hat_j^2 == 0 for coordinates in I_eb, collapses to exact fixed-effect pooling.
      - Runs Stage 4 local L0-GIC on complement of I_eb against center residual y_k - X_k[:, I_eb] @ beta_{k, I_eb}^{EB}.
    """
    p = X_list[0].shape[1]
    p_global_scale = p * K
    S_g_superset = s3a["S_g_superset"]
    m_tilde = s3a["m_tilde"]
    active_counts = s3a["active_counts"]
    z_crit = float(stats.norm.ppf(0.975))

    if m_tilde == 0:
        return {
            "I_eb": np.empty(0, dtype=int),
            "beta_k_hats": [b.copy() for b in s3a["beta_inits"]],
            "ci_coord0": None,
            "eff_pool_weight_0": 0.0,
            "exact_zero_tau_0": 0.0,
            "tau_hat_0": np.nan,
        }

    Q_vec = s3a["Q_vec"]
    Z_vec = s3a["Z_vec"]
    keep_pos = [
        m for m in range(m_tilde)
        if ((Z_vec[m] ** 2) > psi_N)
        and ((Q_vec[m] <= (K - 1) * psi_N) or (active_counts[int(S_g_superset[m])] >= (K // 2)))
    ]
    drop_pos = [m for m in range(m_tilde) if m not in keep_pos]
    I_eb_pos = np.array(keep_pos, dtype=int)
    I_drop_pos = np.array(drop_pos, dtype=int)
    I_eb = S_g_superset[I_eb_pos]
    s_eb = int(I_eb.size)

    if s_eb == 0:
        return {
            "I_eb": I_eb,
            "beta_k_hats": [b.copy() for b in s3a["beta_inits"]],
            "ci_coord0": None,
            "eff_pool_weight_0": 0.0,
            "exact_zero_tau_0": 0.0,
            "tau_hat_0": np.nan,
        }

    # Partial out I_drop via exact Schur complement on every center (zero extra comm)
    theta_eb = np.zeros((K, s_eb), dtype=float)
    var_eb = np.zeros((K, s_eb), dtype=float)
    Sigma_agg = np.zeros((s_eb, s_eb), dtype=float)
    g_agg = np.zeros(s_eb, dtype=float)
    Omega_ind = np.zeros((s_eb, s_eb), dtype=float)

    for k in range(K):
        Sig_k = s3a["Sigma_tilde_list"][k]
        gk = s3a["g_tilde_list"][k]
        Omg_k = s3a["Omega_tilde_list"][k]
        L_k = np.zeros((m_tilde, s_eb), dtype=float)
        L_k[I_eb_pos, :] = np.eye(s_eb, dtype=float)
        if I_drop_pos.size > 0:
            L_k[I_drop_pos, :] = -_safe_solve(Sig_k[np.ix_(I_drop_pos, I_drop_pos)],
                                              Sig_k[np.ix_(I_drop_pos, I_eb_pos)])
        Sig_12 = L_k.T @ Sig_k @ L_k
        g_12 = L_k.T @ gk
        Omg_12 = L_k.T @ Omg_k @ L_k

        Sigma_agg += W_VEC[k] * Sig_12
        g_agg += W_VEC[k] * g_12
        Omega_ind += W_VEC[k] * Omg_12

        Sig_12_inv = _safe_solve(Sig_12, np.eye(s_eb))
        theta_eb[k, :] = Sig_12_inv @ g_12
        cov_k = (Sig_12_inv @ Omg_12 @ Sig_12_inv) / float(N_VEC[k])
        var_eb[k, :] = np.maximum(np.diag(cov_k), 1e-14)

    # Exact Schur FE vector (used when tau_hat == 0 for coordinate, maintaining multivariate efficiency)
    Sigma_agg_inv = _safe_solve(Sigma_agg, np.eye(s_eb))
    beta_schur_fe = Sigma_agg_inv @ g_agg
    cov_schur_fe = (Sigma_agg_inv @ Omega_ind @ Sigma_agg_inv) / float(N_TOTAL)
    se_schur_fe = np.sqrt(np.maximum(np.diag(cov_schur_fe), 1e-16))

    beta_k_eb = np.zeros((K, s_eb), dtype=float)
    ci_coord0 = None
    eff_pool_weight_0 = 0.0
    exact_zero_tau_0 = 0.0
    tau_hat_0 = np.nan

    for j_loc in range(s_eb):
        coord = int(I_eb[j_loc])
        v_k = var_eb[:, j_loc]
        a_k = 1.0 / v_k
        a_sum = float(np.sum(a_k))
        theta_fe = float(np.sum(a_k * theta_eb[:, j_loc]) / a_sum)
        Q_j = float(np.sum(a_k * ((theta_eb[:, j_loc] - theta_fe) ** 2)))
        C_j = float(a_sum - np.sum(a_k ** 2) / a_sum)
        tau2_hat = max(0.0, (Q_j - float(K - 1)) / max(C_j, 1e-12))

        if tau2_hat <= 0.0:
            # Pure pooling limit: exact multivariate Schur FE estimate
            beta_k_eb[:, j_loc] = beta_schur_fe[j_loc]
            if coord == 0:
                eff_pool_weight_0 = 1.0
                exact_zero_tau_0 = 1.0
                tau_hat_0 = 0.0
                ci_coord0 = (float(beta_schur_fe[j_loc] - z_crit * se_schur_fe[j_loc]),
                             float(beta_schur_fe[j_loc] + z_crit * se_schur_fe[j_loc]))
        else:
            a_re = 1.0 / (v_k + tau2_hat)
            a_re_sum = float(np.sum(a_re))
            beta_re = float(np.sum(a_re * theta_eb[:, j_loc]) / a_re_sum)
            lam_k = tau2_hat / (v_k + tau2_hat)  # center-specific shrinkage toward local
            beta_k_eb[:, j_loc] = (1.0 - lam_k) * beta_re + lam_k * theta_eb[:, j_loc]
            if coord == 0:
                eff_pool_weight_0 = float(np.sum(W_VEC * (1.0 - lam_k)))
                exact_zero_tau_0 = 0.0
                tau_hat_0 = float(np.sqrt(tau2_hat))
                se_re = float(np.sqrt(1.0 / a_re_sum))
                ci_coord0 = (float(beta_re - z_crit * se_re), float(beta_re + z_crit * se_re))

    # Stage 4 on complement of I_eb
    mask_delta = np.ones(p, dtype=bool)
    mask_delta[I_eb] = False
    delta_cand_idx = np.flatnonzero(mask_delta)

    beta_k_hats: List[np.ndarray] = []
    for k in range(K):
        Xk = X_list[k]
        yk = y_list[k]
        resid_k = yk - Xk[:, I_eb] @ beta_k_eb[k, :]
        bk_full = np.zeros(p, dtype=float)
        bk_full[I_eb] = beta_k_eb[k, :]
        if delta_cand_idx.size > 0:
            s_max_d = min(delta_cand_idx.size, max(2, min(35, int(N_VEC[k]) // 5)))
            delta_sub, _ = fit_abess_gic(
                Xk[:, delta_cand_idx],
                resid_k,
                p_global_scale=p_global_scale,
                s_max=s_max_d,
                c_max=2,
                abess_mode=abess_mode,
            )
            bk_full[delta_cand_idx] = delta_sub
        beta_k_hats.append(bk_full)

    return {
        "I_eb": I_eb,
        "beta_k_hats": beta_k_hats,
        "ci_coord0": ci_coord0,
        "eff_pool_weight_0": eff_pool_weight_0,
        "exact_zero_tau_0": exact_zero_tau_0,
        "tau_hat_0": tau_hat_0,
    }


def _eval_one_trajectory(rep_idx: int) -> List[Dict[str, object]]:
    """Simulate one fixed-design/noise trajectory across all 20 tau values."""
    rng = np.random.default_rng(BASE_SEED + rep_idx * 1009)
    X_list: List[np.ndarray] = []
    eps_list: List[np.ndarray] = []
    bk_base_list: List[np.ndarray] = []
    y_base_list: List[np.ndarray] = []

    for k in range(K):
        nk = int(N_VEC[k])
        Xk = rng.standard_normal((nk, P_DIM)) @ L_CHOL.T
        bk = np.zeros(P_DIM, dtype=float)
        bk[0] = 1.10
        bk[1] = 1.00
        bk[2] = -1.00
        bk[3 + (k % 5)] = 0.85 * (1.0 if k % 2 == 0 else -1.0)
        eps_k = rng.standard_normal(nk)
        X_list.append(Xk)
        eps_list.append(eps_k)
        bk_base_list.append(bk)
        y_base_list.append(Xk @ bk + eps_k)

    psi_N = float(np.log(N_TOTAL))
    true_012 = {0, 1, 2}
    rows: List[Dict[str, object]] = []

    for tau in TAU_GRID:
        y_list = [y_base_list[k] + (tau * U_PROFILE[k]) * X_list[k][:, 0] for k in range(K)]
        beta_k_trues = []
        beta_0_arr = np.zeros(K, dtype=float)
        for k in range(K):
            bt = bk_base_list[k].copy()
            bt[0] = 1.10 + tau * U_PROFILE[k]
            beta_k_trues.append(bt)
            beta_0_arr[k] = bt[0]
        denom_full = float(np.mean([np.linalg.norm(bt) for bt in beta_k_trues]))

        s3a = _stage1_to_3a(X_list, y_list)
        S_sup = s3a["S_g_superset"]
        pos0_sup = np.flatnonzero(S_sup == 0)
        q0_val = float(s3a["Q_vec"][int(pos0_sup[0])]) if pos0_sup.size == 1 else np.nan

        # 1) DSHP_BIC
        out_bic = _stage3b_4_hard_gate(X_list, y_list, s3a, q_thresh=(K - 1) * psi_N, z2_thresh=psi_N)
        b0_bic = np.array([bh[0] for bh in out_bic["beta_k_hats"]])
        in0_bic = float(0 in out_bic["S_g_hat"])
        cov_bic = (
            float(out_bic["ci_coord0"][0] <= 1.10 <= out_bic["ci_coord0"][1])
            if out_bic["ci_coord0"] is not None else np.nan
        )
        rows.append({
            "rep": rep_idx,
            "tau": float(tau),
            "strategy": "DSHP_BIC",
            "coord0_mse": float(np.sum(W_VEC * ((b0_bic - beta_0_arr) ** 2))),
            "full_l2": float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(out_bic["beta_k_hats"], beta_k_trues)]) / denom_full),
            "pool_retention": in0_bic,
            "exact_zero_tau": in0_bic,
            "exact_rec_012": float(set(out_bic["S_g_hat"].tolist()) == true_012),
            "cond_cov": cov_bic,
            "uncond_cov": cov_bic if not np.isnan(cov_bic) else 0.0,
            "Q_coord0": q0_val,
            "tau_hat_0": 0.0 if in0_bic == 1.0 else np.nan,
        })

        # 2) DSHP_RiskAIC_Asym
        out_aic = _stage3b_4_hard_gate(X_list, y_list, s3a, q_thresh=2.0 * (K - 1), z2_thresh=psi_N)
        b0_aic = np.array([bh[0] for bh in out_aic["beta_k_hats"]])
        in0_aic = float(0 in out_aic["S_g_hat"])
        cov_aic = (
            float(out_aic["ci_coord0"][0] <= 1.10 <= out_aic["ci_coord0"][1])
            if out_aic["ci_coord0"] is not None else np.nan
        )
        rows.append({
            "rep": rep_idx,
            "tau": float(tau),
            "strategy": "DSHP_RiskAIC_Asym",
            "coord0_mse": float(np.sum(W_VEC * ((b0_aic - beta_0_arr) ** 2))),
            "full_l2": float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(out_aic["beta_k_hats"], beta_k_trues)]) / denom_full),
            "pool_retention": in0_aic,
            "exact_zero_tau": in0_aic,
            "exact_rec_012": float(set(out_aic["S_g_hat"].tolist()) == true_012),
            "cond_cov": cov_aic,
            "uncond_cov": cov_aic if not np.isnan(cov_aic) else 0.0,
            "Q_coord0": q0_val,
            "tau_hat_0": 0.0 if in0_aic == 1.0 else np.nan,
        })

        # 3) DSHP_DL_EB_Soft
        out_eb = _stage3b_4_dl_eb_soft(X_list, y_list, s3a, psi_N=psi_N)
        b0_eb = np.array([bh[0] for bh in out_eb["beta_k_hats"]])
        cov_eb = (
            float(out_eb["ci_coord0"][0] <= 1.10 <= out_eb["ci_coord0"][1])
            if out_eb["ci_coord0"] is not None else np.nan
        )
        rows.append({
            "rep": rep_idx,
            "tau": float(tau),
            "strategy": "DSHP_DL_EB_Soft",
            "coord0_mse": float(np.sum(W_VEC * ((b0_eb - beta_0_arr) ** 2))),
            "full_l2": float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(out_eb["beta_k_hats"], beta_k_trues)]) / denom_full),
            "pool_retention": float(out_eb["eff_pool_weight_0"]),
            "exact_zero_tau": float(out_eb["exact_zero_tau_0"]),
            "exact_rec_012": float(set(out_eb["I_eb"].tolist()) == true_012),
            "cond_cov": cov_eb,
            "uncond_cov": cov_eb if not np.isnan(cov_eb) else 0.0,
            "Q_coord0": q0_val,
            "tau_hat_0": float(out_eb["tau_hat_0"]),
        })

        # 4) Local_FWL (Stage 3a local_theta_tilde[0] on coord 0; Stage 1 Local ABESS for Full_L2)
        if pos0_sup.size == 1:
            loc_b0 = s3a["theta_tilde_mat"][:, int(pos0_sup[0])]
        else:
            loc_b0 = np.array([bk[0] for bk in s3a["beta_inits"]])
        rows.append({
            "rep": rep_idx,
            "tau": float(tau),
            "strategy": "Local_FWL",
            "coord0_mse": float(np.sum(W_VEC * ((loc_b0 - beta_0_arr) ** 2))),
            "full_l2": float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(s3a["beta_inits"], beta_k_trues)]) / denom_full),
            "pool_retention": 0.0,
            "exact_zero_tau": 0.0,
            "exact_rec_012": np.nan,
            "cond_cov": np.nan,
            "uncond_cov": np.nan,
            "Q_coord0": q0_val,
            "tau_hat_0": np.nan,
        })

    return rows


def _linear_crossing(taus: np.ndarray, vals: np.ndarray, target: float = 0.0, direction: str = "up") -> float:
    """Find first crossing of vals through target along sorted taus."""
    for i in range(len(taus) - 1):
        v0, v1 = vals[i] - target, vals[i + 1] - target
        if direction == "up" and v0 <= 0.0 and v1 > 0.0:
            return float(taus[i] + (taus[i + 1] - taus[i]) * (-v0 / (v1 - v0)))
        if direction == "down" and v0 >= 0.0 and v1 < 0.0:
            return float(taus[i] + (taus[i + 1] - taus[i]) * (v0 / (v0 - v1)))
    return float("nan")


def main() -> None:
    t0 = time.monotonic()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    # Sanity check: verify shared _stage1_to_3a + _stage3b_4_hard_gate == DSHP.fit() to machine precision
    rng_chk = np.random.default_rng(12345)
    X_chk = [rng_chk.standard_normal((int(nk), P_DIM)) @ L_CHOL.T for nk in N_VEC]
    y_chk = []
    for k in range(K):
        bk = np.zeros(P_DIM)
        bk[0] = 1.10 + 0.14 * U_PROFILE[k]
        bk[1], bk[2] = 1.0, -1.0
        bk[3 + (k % 5)] = 0.85 * (1.0 if k % 2 == 0 else -1.0)
        y_chk.append(X_chk[k] @ bk + rng_chk.standard_normal(int(N_VEC[k])))
    ref = DSHP(r_max=2, ic_type="bic", hc_type="HC1", abess_mode="warm").fit(X_chk, y_chk)
    s3a_chk = _stage1_to_3a(X_chk, y_chk)
    bic_chk = _stage3b_4_hard_gate(X_chk, y_chk, s3a_chk, q_thresh=(K - 1) * np.log(N_TOTAL), z2_thresh=np.log(N_TOTAL))
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref.beta_k_hats, bic_chk["beta_k_hats"]))
    assert np.array_equal(ref.S_g_hat, bic_chk["S_g_hat"]) and max_diff < 1e-13, f"Mismatch: {max_diff}"
    log(f"[SANITY PASS] Shared Stage 1-3a + Hard BIC matches DSHP.fit() exactly (max_diff={max_diff:.3e}).")

    log(f"Starting Exp C5: R={R_REPS} paired trajectories x {len(TAU_GRID)} tau points across {N_WORKERS} workers...")
    all_rows: List[Dict[str, object]] = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for done_i, rep_rows in enumerate(pool.imap_unordered(_eval_one_trajectory, range(R_REPS)), 1):
            all_rows.extend(rep_rows)
            if done_i % 40 == 0 or done_i == R_REPS:
                log(f"  Completed {done_i}/{R_REPS} trajectories ({time.monotonic() - t0:.1f}s)")

    df_raw = pd.DataFrame(all_rows).sort_values(["strategy", "tau", "rep"]).reset_index(drop=True)
    raw_path = OUT_DATA_DIR / "exp_c5_risk_structure_duality_raw.csv"
    df_raw.to_csv(raw_path, index=False)

    # Paired trajectory Bootstrap (5,000 draws)
    rng_boot = np.random.default_rng(202699)
    boot_idx = rng_boot.integers(0, R_REPS, size=(BOOT_DRAWS, R_REPS))

    strategies = ["DSHP_BIC", "DSHP_RiskAIC_Asym", "DSHP_DL_EB_Soft", "Local_FWL"]
    piv_mse = {
        st: df_raw[df_raw["strategy"] == st].pivot(index="rep", columns="tau", values="coord0_mse").values
        for st in strategies
    }
    piv_l2 = {
        st: df_raw[df_raw["strategy"] == st].pivot(index="rep", columns="tau", values="full_l2").values
        for st in strategies
    }
    piv_ret = {
        st: df_raw[df_raw["strategy"] == st].pivot(index="rep", columns="tau", values="pool_retention").values
        for st in strategies
    }
    piv_z0 = {
        st: df_raw[df_raw["strategy"] == st].pivot(index="rep", columns="tau", values="exact_zero_tau").values
        for st in strategies
    }
    piv_rec = {
        st: df_raw[df_raw["strategy"] == st].pivot(index="rep", columns="tau", values="exact_rec_012").values
        for st in strategies
    }
    piv_ccov = {
        st: df_raw[df_raw["strategy"] == st].pivot(index="rep", columns="tau", values="cond_cov").values
        for st in strategies
    }
    piv_ucov = {
        st: df_raw[df_raw["strategy"] == st].pivot(index="rep", columns="tau", values="uncond_cov").values
        for st in strategies
    }

    loc_mse_mat = piv_mse["Local_FWL"]

    # Summary per (strategy, tau) with bootstrap 95% CIs
    summary_rows: List[Dict[str, object]] = []
    for st in strategies:
        mse_mat = piv_mse[st]
        l2_mat = piv_l2[st]
        ret_mat = piv_ret[st]
        z0_mat = piv_z0[st]
        rec_mat = piv_rec[st]
        ccov_mat = piv_ccov[st]
        ucov_mat = piv_ucov[st]
        diff_mat = mse_mat - loc_mse_mat

        # Vectorized bootstrap means: shape (BOOT_DRAWS, n_tau)
        b_mse = mse_mat[boot_idx].mean(axis=1)
        b_l2 = l2_mat[boot_idx].mean(axis=1)
        b_ret = ret_mat[boot_idx].mean(axis=1)
        b_diff = diff_mat[boot_idx].mean(axis=1)

        for ti, tau in enumerate(TAU_GRID):
            cc = ccov_mat[:, ti]
            cc_valid = cc[~np.isnan(cc)]
            cc_mean = float(np.mean(cc_valid)) if cc_valid.size > 0 else np.nan
            uc_mean = float(np.nanmean(ucov_mat[:, ti])) if not np.all(np.isnan(ucov_mat[:, ti])) else np.nan
            rec_mean = float(np.nanmean(rec_mat[:, ti])) if not np.all(np.isnan(rec_mat[:, ti])) else np.nan

            summary_rows.append({
                "strategy": st,
                "tau": float(tau),
                "R": R_REPS,
                "coord0_mse": float(mse_mat[:, ti].mean()),
                "coord0_mse_ci_lo": float(np.quantile(b_mse[:, ti], 0.025)),
                "coord0_mse_ci_hi": float(np.quantile(b_mse[:, ti], 0.975)),
                "diff_vs_local_mse": float(diff_mat[:, ti].mean()),
                "diff_vs_local_ci_lo": float(np.quantile(b_diff[:, ti], 0.025)),
                "diff_vs_local_ci_hi": float(np.quantile(b_diff[:, ti], 0.975)),
                "ratio_vs_local_mse": float(mse_mat[:, ti].mean() / loc_mse_mat[:, ti].mean()),
                "full_l2": float(l2_mat[:, ti].mean()),
                "full_l2_ci_lo": float(np.quantile(b_l2[:, ti], 0.025)),
                "full_l2_ci_hi": float(np.quantile(b_l2[:, ti], 0.975)),
                "pool_retention_prob": float(ret_mat[:, ti].mean()),
                "pool_retention_ci_lo": float(np.quantile(b_ret[:, ti], 0.025)),
                "pool_retention_ci_hi": float(np.quantile(b_ret[:, ti], 0.975)),
                "exact_zero_tau_prob": float(z0_mat[:, ti].mean()),
                "tau0_exact_rec_012": rec_mean,
                "cond_cov": cc_mean,
                "cond_cov_n": int(cc_valid.size),
                "uncond_cov": uc_mean,
            })

    df_sum = pd.DataFrame(summary_rows)

    # Crossing-point & peak-risk bootstrap summaries
    log("\n=== Exp C5 Key Turning Points & Risk Envelope (5,000-draw paired trajectory bootstrap) ===")
    crossing_notes: List[Dict[str, object]] = []
    for st in ["DSHP_BIC", "DSHP_RiskAIC_Asym", "DSHP_DL_EB_Soft"]:
        diff_mean = (piv_mse[st] - loc_mse_mat).mean(axis=0)
        ret_mean = piv_ret[st].mean(axis=0)
        tau_mse_pt = _linear_crossing(TAU_GRID, diff_mean, target=0.0, direction="up")
        tau_ret50_pt = _linear_crossing(TAU_GRID, ret_mean, target=0.5, direction="down")

        b_diff = (piv_mse[st] - loc_mse_mat)[boot_idx].mean(axis=1)
        b_ret = piv_ret[st][boot_idx].mean(axis=1)
        b_mse = piv_mse[st][boot_idx].mean(axis=1)
        b_loc = loc_mse_mat[boot_idx].mean(axis=1)

        tau_mse_draws = np.array([_linear_crossing(TAU_GRID, b_diff[d], 0.0, "up") for d in range(BOOT_DRAWS)])
        tau_ret_draws = np.array([_linear_crossing(TAU_GRID, b_ret[d], 0.5, "down") for d in range(BOOT_DRAWS)])
        peak_ratio_pt = float(np.max(piv_mse[st].mean(axis=0) / loc_mse_mat.mean(axis=0)))
        peak_tau_pt = float(TAU_GRID[int(np.argmax(piv_mse[st].mean(axis=0) / loc_mse_mat.mean(axis=0)))])
        peak_ratio_draws = np.max(b_mse / b_loc, axis=1)

        # Area/average MSE across all 20 tau points
        avg_mse_all = float(piv_mse[st].mean())
        avg_mse_draws = b_mse.mean(axis=1)

        valid_m = tau_mse_draws[~np.isnan(tau_mse_draws)]
        valid_r = tau_ret_draws[~np.isnan(tau_ret_draws)]

        log(
            f"  {st:18s} | tau_MSE* = {tau_mse_pt:.5f} "
            f"[{np.quantile(valid_m, 0.025) if valid_m.size else np.nan:.5f}, "
            f"{np.quantile(valid_m, 0.975) if valid_m.size else np.nan:.5f}] (valid={valid_m.size}/{BOOT_DRAWS}) "
            f"| tau_50%* = {tau_ret50_pt:.5f} "
            f"[{np.quantile(valid_r, 0.025) if valid_r.size else np.nan:.5f}, "
            f"{np.quantile(valid_r, 0.975) if valid_r.size else np.nan:.5f}] "
            f"| Peak MSE/Local = {peak_ratio_pt:.3f}x @ tau={peak_tau_pt:.3f} "
            f"[{np.quantile(peak_ratio_draws, 0.025):.3f}x, {np.quantile(peak_ratio_draws, 0.975):.3f}x] "
            f"| Grid-avg MSE = {avg_mse_all:.5f} [{np.quantile(avg_mse_draws, 0.025):.5f}, {np.quantile(avg_mse_draws, 0.975):.5f}]"
        )
        crossing_notes.append({
            "strategy": st,
            "tau_mse_star": tau_mse_pt,
            "tau_mse_ci_lo": float(np.quantile(valid_m, 0.025)) if valid_m.size else np.nan,
            "tau_mse_ci_hi": float(np.quantile(valid_m, 0.975)) if valid_m.size else np.nan,
            "tau_ret50_star": tau_ret50_pt,
            "tau_ret50_ci_lo": float(np.quantile(valid_r, 0.025)) if valid_r.size else np.nan,
            "tau_ret50_ci_hi": float(np.quantile(valid_r, 0.975)) if valid_r.size else np.nan,
            "peak_ratio_vs_local": peak_ratio_pt,
            "peak_tau": peak_tau_pt,
            "peak_ratio_ci_lo": float(np.quantile(peak_ratio_draws, 0.025)),
            "peak_ratio_ci_hi": float(np.quantile(peak_ratio_draws, 0.975)),
            "grid_avg_coord0_mse": avg_mse_all,
            "tau0_exact_rec_012": float(piv_rec[st][:, 0].mean()),
            "tau0_coord0_mse": float(piv_mse[st][:, 0].mean()),
            "tau0_full_l2": float(piv_l2[st][:, 0].mean()),
        })

    # Attach crossing metadata as extra columns on summary or print concise table
    cross_df = pd.DataFrame(crossing_notes)
    df_sum = df_sum.merge(
        cross_df[["strategy", "tau_mse_star", "tau_mse_ci_lo", "tau_mse_ci_hi",
                  "tau_ret50_star", "tau_ret50_ci_lo", "tau_ret50_ci_hi",
                  "peak_ratio_vs_local", "peak_tau", "grid_avg_coord0_mse"]],
        on="strategy",
        how="left",
    )
    sum_path = OUT_DATA_DIR / "exp_c5_risk_structure_duality_summary.csv"
    df_sum.to_csv(sum_path, index=False)

    log("\n=== Key Grid Slices (tau = 0.00, 0.06, 0.08, 0.12, 0.15, 0.17, 0.24) ===")
    sel = df_sum[df_sum["tau"].isin([0.0, 0.06, 0.08, 0.12, 0.15, 0.17, 0.24])]
    log(sel[["strategy", "tau", "coord0_mse", "ratio_vs_local_mse", "full_l2",
             "pool_retention_prob", "tau0_exact_rec_012", "cond_cov", "uncond_cov"]].to_string(index=False))

    log(f"\nSaved raw: {raw_path} ({len(df_raw)} rows)")
    log(f"Saved summary: {sum_path} ({len(df_sum)} rows)")
    log(f"Total elapsed: {time.monotonic() - t0:.1f}s")

    log_path = OUT_LOG_DIR / "exp_c5.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
