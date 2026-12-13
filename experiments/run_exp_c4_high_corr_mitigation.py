#!/usr/bin/env python3
"""
Phase 3 Track A (Task 2 — Exp C4):
Clean Mitigation Ablation for High-Collinearity Two-Stage Breakdown
(rho in {0.40, 0.60, 0.70, 0.80}, K=15, n_k=220, p=300, R=100 paired draws).

Imports core primitives strictly from dshp/
and enforces single-threaded BLAS per worker (16 workers).

Compares:
  1. Default                     : Native unified DSHP (Stage1 L0 p*K c=2, r_max=2, Q <= 1.0*(K-1)*log N)
  2. S1_LocalP_c4                : Stage 1 local penalty scale p + c_max=4 (mitigates rho=0.80 sign-cancellation miss)
  3. S1_ElasticNet_Warmup        : Stage 1 ElasticNetCV direction warm-up with S_k_Y capped at top-s_max_k by |coef|
  4. S3b_Q0.5_r1                 : r_max=1 + Stage 3b Q <= 0.5*(K-1)*log N (mitigates rho=0.60-0.70 VIF Q-shrinkage)
  5. Combined_LocalPc4_Q0.5_r1   : S1_LocalP_c4 + S3b_Q0.5_r1
  6. Combined_EN_Q0.5_r1         : S1_ElasticNet_Warmup + S3b_Q0.5_r1
  7. Oracle                      : Known-support FWL Oracle reference
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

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
from sklearn.linear_model import ElasticNetCV

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UNIFIED_DIR = os.path.join(ROOT_DIR, "dshp")
DATA_DIR = os.path.join(ROOT_DIR, "results")
sys.path.insert(0, UNIFIED_DIR)

from dshp_core import (
    DSHP,
    DSHPResult,
    _safe_solve,
    fit_abess_gic,
    fit_known_support_oracle,
    residualize_against_nuisance,
)
from dshp_stress_tests import make_ar1_chol, support_f1


def fit_dshp_custom(
    X_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    s1_mode: str = "l0_global",      # "l0_global" | "l0_localp_c4" | "enet_cv"
    r_max: int = 2,
    q_mult: float = 1.0,             # Q_m <= q_mult * (K - 1) * log(N)
    random_state: int = 2026,
    abess_mode: str = "warm",
) -> DSHPResult:
    """
    Exact unified DSHP pipeline with clean single-factor hooks for Stage 1 warm-up
    (s1_mode) and Stage 3b Q-threshold multiplier (q_mult).
    When s1_mode='l0_global', r_max=2, q_mult=1.0, output is bit-for-bit identical to DSHP.fit.
    """
    base_estimator = DSHP(
        r_max=r_max,
        c_max=2,
        ic_type="bic",
        hc_type="HC1",
        alpha=0.05,
        scb_boot_draws=4000,
        random_state=random_state,
        abess_mode=abess_mode,
    )
    K = len(X_list)
    p = X_list[0].shape[1]
    n_vec = np.array([Xk.shape[0] for Xk in X_list], dtype=int)
    N = int(np.sum(n_vec))
    w_vec = n_vec / float(N)
    n_min = int(np.min(n_vec))
    p_global_scale = p * K
    m_g_max = min(50, max(5, n_min // 4))

    # --- Stage 1: Direction warm-up ---
    beta_inits: List[np.ndarray] = []
    supp_inits: List[np.ndarray] = []
    V_mat = np.zeros((p, K), dtype=float)
    enet_alphas = np.geomspace(1.5, 0.02, 16)

    for k in range(K):
        s_max_k = min(p, max(2, min(35, n_vec[k] // 5)))
        if s1_mode == "l0_global":
            b_k, s_k = fit_abess_gic(
                X_list[k], y_list[k], p_global_scale=p_global_scale,
                s_max=s_max_k, c_max=2, abess_mode=abess_mode,
            )
        elif s1_mode == "l0_localp_c4":
            b_k, s_k = fit_abess_gic(
                X_list[k], y_list[k], p_global_scale=p,
                s_max=s_max_k, c_max=4, abess_mode=abess_mode,
            )
        elif s1_mode == "enet_cv":
            en = ElasticNetCV(
                l1_ratio=[0.5, 0.8, 0.95],
                alphas=enet_alphas,
                cv=5,
                fit_intercept=False,
                max_iter=2000,
                tol=1e-3,
                random_state=random_state + k,
            )
            en.fit(X_list[k], y_list[k])
            b_k = np.asarray(en.coef_, dtype=float)
            nz = np.flatnonzero(np.abs(b_k) > 1e-8)
            if nz.size > s_max_k:
                top_ord = np.argsort(-np.abs(b_k[nz]))[:s_max_k]
                s_k = np.sort(nz[top_ord])
            else:
                s_k = np.sort(nz)
        else:
            raise ValueError(f"Unknown s1_mode: {s1_mode}")

        beta_inits.append(b_k)
        supp_inits.append(s_k)
        norm_k = float(np.linalg.norm(b_k))
        if norm_k > 1e-12:
            V_mat[:, k] = b_k / norm_k

    # --- Stage 2: Consensus-augmented weighted spectral superset ---
    sqrt_w = np.sqrt(w_vec)
    A_w = V_mat * sqrt_w[np.newaxis, :]
    consensus_vec = A_w @ sqrt_w
    q_scores = consensus_vec ** 2

    if r_max > 1 and K > 2:
        A_perp = A_w - np.outer(consensus_vec, sqrt_w)
        U_perp, s_perp, _ = np.linalg.svd(A_perp, full_matrices=False)
        noise_floor = np.sqrt(np.log(max(p_global_scale, 3)) / max(n_min, 1))
        n_extra = min(r_max - 1, s_perp.size)
        for ell in range(n_extra):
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
        z_marg = float(stats.norm.ppf(1.0 - base_estimator.alpha / 2.0))
        # Ensure fallback deviations use standard L0-GIC if s1_mode was enet_cv
        if s1_mode != "l0_global":
            fallback_betas = [
                fit_abess_gic(
                    X_list[k], y_list[k], p_global_scale=p_global_scale,
                    s_max=min(p, max(2, min(35, n_vec[k] // 5))), c_max=2, abess_mode=abess_mode
                )[0]
                for k in range(K)
            ]
        else:
            fallback_betas = [b.copy() for b in beta_inits]
        return DSHPResult(
            S_g_superset=S_g_superset,
            S_g_hat=np.empty(0, dtype=int),
            U_hat=np.empty(0, dtype=int),
            beta_g_hat=np.zeros(p, dtype=float),
            delta_hats=[b.copy() for b in fallback_betas],
            beta_k_hats=[b.copy() for b in fallback_betas],
            cov_ind=np.empty((0, 0), dtype=float),
            se_ind=np.empty(0, dtype=float),
            ci_ind=np.empty((0, 2), dtype=float),
            scb_crit_ind=z_marg,
            scb_ind=np.empty((0, 2), dtype=float),
        )

    # --- Stage 3a: Double-Selection FWL & HC1 Sandwich ---
    g_tilde_list: List[np.ndarray] = []
    Sigma_tilde_list: List[np.ndarray] = []
    Omega_tilde_list: List[np.ndarray] = []
    theta_tilde_mat = np.zeros((K, m_tilde), dtype=float)
    var_tilde_mat = np.zeros((K, m_tilde), dtype=float)
    nuisance_supports_ds: List[np.ndarray] = []

    mask_comp = np.ones(p, dtype=bool)
    mask_comp[S_g_superset] = False
    comp_indices = np.flatnonzero(mask_comp)

    for k in range(K):
        Xk = X_list[k]
        yk = y_list[k]
        nk = n_vec[k]
        S_k_Y = np.setdiff1d(supp_inits[k], S_g_superset, assume_unique=True)

        S_k_X_union = set()
        if comp_indices.size > 0:
            X_comp = Xk[:, comp_indices]
            s_max_x = min(comp_indices.size, max(2, min(20, nk // 8)))
            for m_coord in S_g_superset:
                _, supp_local_x = fit_abess_gic(
                    X_comp, Xk[:, m_coord], p_global_scale=p_global_scale,
                    s_max=s_max_x, c_max=2, abess_mode=abess_mode,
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

        nuisance_supports_ds.append(S_k_DS)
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
        theta_tilde_mat[k, :] = theta_tilde_k
        var_tilde_mat[k, :] = np.maximum(np.diag(cov_theta_k), 1e-14)

    # --- Stage 3b: Q / Z Gate & Exact FWL Schur Complement ---
    psi_N = np.log(max(N, 3))
    q_thresh = float(q_mult) * (K - 1) * psi_N

    Q_stats: Dict[int, float] = {}
    Q_pvals: Dict[int, float] = {}
    Z_stats: Dict[int, float] = {}
    local_theta_dict: Dict[int, np.ndarray] = {}
    local_se_dict: Dict[int, np.ndarray] = {}
    keep_local_pos: List[int] = []
    drop_local_pos: List[int] = []

    for m_pos in range(m_tilde):
        coord = int(S_g_superset[m_pos])
        w_ivw = 1.0 / var_tilde_mat[:, m_pos]
        w_sum = float(np.sum(w_ivw))
        theta_bar = float(np.sum(w_ivw * theta_tilde_mat[:, m_pos]) / w_sum)
        Q_m = float(np.sum(w_ivw * ((theta_tilde_mat[:, m_pos] - theta_bar) ** 2)))
        Z_m = float(theta_bar * np.sqrt(w_sum))
        pval_q = float(stats.chi2.sf(Q_m, df=K - 1))

        Q_stats[coord] = Q_m
        Q_pvals[coord] = pval_q
        Z_stats[coord] = Z_m
        local_theta_dict[coord] = theta_tilde_mat[:, m_pos].copy()
        local_se_dict[coord] = np.sqrt(var_tilde_mat[:, m_pos])

        if (Q_m <= q_thresh) and ((Z_m ** 2) > psi_N):
            keep_local_pos.append(m_pos)
        else:
            drop_local_pos.append(m_pos)

    I1 = np.array(keep_local_pos, dtype=int)
    I2 = np.array(drop_local_pos, dtype=int)
    S_g_hat = S_g_superset[I1]
    U_hat = S_g_superset[I2]
    s_g_hat = int(S_g_hat.size)

    beta_g_hat = np.zeros(p, dtype=float)
    rng = np.random.default_rng(random_state)

    if s_g_hat > 0:
        Sigma_agg = np.zeros((s_g_hat, s_g_hat), dtype=float)
        g_agg = np.zeros(s_g_hat, dtype=float)
        Omega_ind = np.zeros((s_g_hat, s_g_hat), dtype=float)
        for k in range(K):
            Sig_k = Sigma_tilde_list[k]
            gk = g_tilde_list[k]
            Omg_k = Omega_tilde_list[k]
            L_k = np.zeros((m_tilde, s_g_hat), dtype=float)
            L_k[I1, :] = np.eye(s_g_hat, dtype=float)
            if I2.size > 0:
                Sig_22 = Sig_k[np.ix_(I2, I2)]
                Sig_21 = Sig_k[np.ix_(I2, I1)]
                L_k[I2, :] = -_safe_solve(Sig_22, Sig_21)
            Sigma_agg += w_vec[k] * (L_k.T @ Sig_k @ L_k)
            g_agg += w_vec[k] * (L_k.T @ gk)
            Omega_ind += w_vec[k] * (L_k.T @ Omg_k @ L_k)

        Sigma_agg_inv = _safe_solve(Sigma_agg, np.eye(s_g_hat))
        beta_g_sub = Sigma_agg_inv @ g_agg
        beta_g_hat[S_g_hat] = beta_g_sub

        cov_ind = (Sigma_agg_inv @ Omega_ind @ Sigma_agg_inv) / float(N)
        se_ind = np.sqrt(np.maximum(np.diag(cov_ind), 1e-16))
        z_crit = float(stats.norm.ppf(1.0 - base_estimator.alpha / 2.0))
        ci_ind = np.column_stack([beta_g_sub - z_crit * se_ind, beta_g_sub + z_crit * se_ind])
        scb_crit_ind, scb_ind = base_estimator._compute_scb(beta_g_sub, cov_ind, rng)
    else:
        cov_ind = np.empty((0, 0), dtype=float)
        se_ind = np.empty(0, dtype=float)
        ci_ind = np.empty((0, 2), dtype=float)
        scb_crit_ind = float(stats.norm.ppf(1.0 - base_estimator.alpha / 2.0))
        scb_ind = np.empty((0, 2), dtype=float)

    # --- Stage 4: Local Exact L0-GIC Deviation Refinement on S_g_hat^c ---
    mask_delta = np.ones(p, dtype=bool)
    if s_g_hat > 0:
        mask_delta[S_g_hat] = False
    delta_cand_idx = np.flatnonzero(mask_delta)

    delta_hats: List[np.ndarray] = []
    beta_k_hats: List[np.ndarray] = []
    for k in range(K):
        Xk = X_list[k]
        yk = y_list[k]
        resid_g_k = yk - (Xk[:, S_g_hat] @ beta_g_hat[S_g_hat] if s_g_hat > 0 else 0.0)
        delta_k = np.zeros(p, dtype=float)
        if delta_cand_idx.size > 0:
            s_max_d = min(delta_cand_idx.size, max(2, min(35, n_vec[k] // 5)))
            delta_sub, _ = fit_abess_gic(
                Xk[:, delta_cand_idx], resid_g_k, p_global_scale=p_global_scale,
                s_max=s_max_d, c_max=2, abess_mode=abess_mode,
            )
            delta_k[delta_cand_idx] = delta_sub
        delta_hats.append(delta_k)
        beta_k_hats.append(beta_g_hat + delta_k)

    return DSHPResult(
        S_g_superset=S_g_superset,
        S_g_hat=S_g_hat,
        U_hat=U_hat,
        beta_g_hat=beta_g_hat,
        delta_hats=delta_hats,
        beta_k_hats=beta_k_hats,
        cov_ind=cov_ind,
        se_ind=se_ind,
        ci_ind=ci_ind,
        scb_crit_ind=scb_crit_ind,
        scb_ind=scb_ind,
        Q_stats=Q_stats,
        Q_pvals=Q_pvals,
        Z_stats=Z_stats,
        local_theta_tilde=local_theta_dict,
        local_se_tilde=local_se_dict,
        nuisance_supports_ds=nuisance_supports_ds,
    )


# Shared worker globals for fork-based parallelism
_G_BASE_DRAWS: List[dict] = []
_G_CHOLS: Dict[float, np.ndarray] = {}
_G_CONST: dict = {}

VARIANTS = [
    ("Default",                   dict(s1_mode="l0_global",     r_max=2, q_mult=1.0)),
    ("S1_LocalP_c4",              dict(s1_mode="l0_localp_c4",  r_max=2, q_mult=1.0)),
    ("S1_ElasticNet_Warmup",      dict(s1_mode="enet_cv",       r_max=2, q_mult=1.0)),
    ("S3b_Q0.5_r1",               dict(s1_mode="l0_global",     r_max=1, q_mult=0.5)),
    ("Combined_LocalPc4_Q0.5_r1", dict(s1_mode="l0_localp_c4",  r_max=1, q_mult=0.5)),
    ("Combined_EN_Q0.5_r1",       dict(s1_mode="enet_cv",       r_max=1, q_mult=0.5)),
]


def _worker_c4(task: Tuple[float, int]) -> List[dict]:
    rho, r = task
    L_chol = _G_CHOLS[rho]
    draw = _G_BASE_DRAWS[r]
    K = _G_CONST["K"]
    p = _G_CONST["p"]
    seed = _G_CONST["seed"]
    S_g_true = _G_CONST["S_g_true"]
    beta_g_true = _G_CONST["beta_g_true"]
    adv_set = {4, 5, 6}
    sg_set = set(S_g_true.tolist())

    X_list, y_list, beta_k_trues, S_kd_trues = [], [], [], []
    for k in range(K):
        Xk = draw["Z_list"][k] @ L_chol.T
        beta_k = draw["beta_k_list"][k]
        sigma_k = 0.85 + 0.35 * (k / max(K - 1, 1))
        sd_vec = sigma_k * np.sqrt(1.0 + 0.6 * (Xk[:, 0] ** 2))
        yk = Xk @ beta_k + sd_vec * draw["eps_raw_list"][k]
        X_list.append(Xk)
        y_list.append(yk)
        beta_k_trues.append(beta_k)
        S_kd_trues.append(draw["S_kd_list"][k])

    denom_full = float(np.mean([np.linalg.norm(bk) for bk in beta_k_trues]))
    denom_comm = float(np.linalg.norm(beta_g_true))

    # Sanity check on r=0, rho=0.40: custom Default == native DSHP.fit bit-for-bit
    if r == 0 and abs(rho - 0.40) < 1e-9:
        ref_native = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=seed + r).fit(X_list, y_list)
        chk_def = fit_dshp_custom(X_list, y_list, random_state=seed + r, **VARIANTS[0][1])
        assert np.array_equal(ref_native.S_g_hat, chk_def.S_g_hat)
        assert np.max(np.abs(ref_native.beta_g_hat - chk_def.beta_g_hat)) < 1e-14

    out_rows: List[dict] = []
    for v_name, v_kw in VARIANTS:
        res = fit_dshp_custom(X_list, y_list, random_state=seed + r, **v_kw)
        f1, fp, fn = support_f1(res.S_g_hat, S_g_true)
        sup_set = set(res.S_g_superset.tolist())
        sg_hat_set = set(res.S_g_hat.tolist())
        cand_complete = float(sg_set.issubset(sup_set))
        adv_in_sup = len(adv_set.intersection(sup_set))
        adv_in_sg = len(adv_set.intersection(sg_hat_set))

        adv_ses = [float(np.mean(res.local_se_tilde[j])) for j in (4, 5, 6) if j in res.local_se_tilde]
        adv_qs = [float(res.Q_stats[j]) for j in (4, 5, 6) if j in res.Q_stats]

        full_l2 = float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(res.beta_k_hats, beta_k_trues)]) / denom_full)
        comm_l2 = float(np.linalg.norm(res.beta_g_hat - beta_g_true) / denom_comm)

        cov_flags, ci_lens = [], []
        scb_ok = True
        for j_true in S_g_true:
            pos = np.flatnonzero(res.S_g_hat == j_true)
            if pos.size == 1:
                idx_p = int(pos[0])
                lo, hi = res.ci_ind[idx_p]
                cov_flags.append(float(lo <= beta_g_true[j_true] <= hi))
                ci_lens.append(float(hi - lo))
                slo, shi = res.scb_ind[idx_p]
                if not (slo <= beta_g_true[j_true] <= shi):
                    scb_ok = False
            else:
                cov_flags.append(0.0)
                scb_ok = False

        out_rows.append({
            "rho": rho,
            "rep": r,
            "variant": v_name,
            "cand_complete": cand_complete,
            "superset_size": int(res.S_g_superset.size),
            "sg_size": int(res.S_g_hat.size),
            "adv_in_superset": adv_in_sup,
            "adv_in_sg": adv_in_sg,
            "adv_mean_local_se": float(np.mean(adv_ses)) if adv_ses else np.nan,
            "adv_mean_Q": float(np.mean(adv_qs)) if adv_qs else np.nan,
            "exact": float(fp == 0 and fn == 0),
            "f1": f1,
            "fp": fp,
            "fn": fn,
            "full_l2": full_l2,
            "comm_l2": comm_l2,
            "cov_marg": float(np.mean(cov_flags)),
            "ci_len_sum": float(np.sum(ci_lens)),
            "ci_len_cnt": len(ci_lens),
            "cov_scb": float(scb_ok),
        })

    # Oracle reference
    fit_or = fit_known_support_oracle(X_list, y_list, S_g_true, S_kd_trues)
    full_l2_or = float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(fit_or["beta_k_hats"], beta_k_trues)]) / denom_full)
    comm_l2_or = float(np.linalg.norm(fit_or["beta_g_hat"] - beta_g_true) / denom_comm)
    cov_or = [
        float(fit_or["ci"][i, 0] <= beta_g_true[j_true] <= fit_or["ci"][i, 1])
        for i, j_true in enumerate(S_g_true)
    ]
    ci_lens_or = (fit_or["ci"][:, 1] - fit_or["ci"][:, 0]).tolist()
    out_rows.append({
        "rho": rho,
        "rep": r,
        "variant": "Oracle",
        "cand_complete": 1.0,
        "superset_size": int(S_g_true.size),
        "sg_size": int(S_g_true.size),
        "adv_in_superset": 0,
        "adv_in_sg": 0,
        "adv_mean_local_se": np.nan,
        "adv_mean_Q": np.nan,
        "exact": 1.0,
        "f1": 1.0,
        "fp": 0,
        "fn": 0,
        "full_l2": full_l2_or,
        "comm_l2": comm_l2_or,
        "cov_marg": float(np.mean(cov_or)),
        "ci_len_sum": float(np.sum(ci_lens_or)),
        "ci_len_cnt": len(ci_lens_or),
        "cov_scb": np.nan,
    })
    return out_rows


def main() -> None:
    global _G_BASE_DRAWS, _G_CHOLS, _G_CONST
    t0 = time.time()
    K, n_per_center, p, reps, seed = 15, 220, 300, 100, 202601
    rhos = (0.40, 0.60, 0.70, 0.80)

    S_g_true = np.array([0, 1, 2, 3], dtype=int)
    beta_g_true = np.zeros(p)
    beta_g_true[S_g_true] = np.array([1.2, -1.0, 1.0, -0.9])
    adv_coords = np.array([4, 5, 6], dtype=int)
    adv_profiles = np.vstack([
        np.linspace(0.60, 1.80, K),
        np.linspace(1.75, 0.55, K),
        0.65 + 1.15 * ((np.arange(K) % 3) / 2.0),
    ])

    # Pre-generate sequential base draws matching Codex's paired correlation sensitivity RNG stream!
    rng = np.random.default_rng(seed)
    base_draws = []
    for r in range(reps):
        Z_list, beta_k_list, S_kd_list, eps_raw_list = [], [], [], []
        for k in range(K):
            Zk = rng.standard_normal((n_per_center, p))
            delta_k = np.zeros(p)
            delta_k[adv_coords] = adv_profiles[:, k]
            for j_extra in range(7, 15):
                if rng.uniform() < 0.30:
                    delta_k[j_extra] = rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.1)
            beta_k = beta_g_true + delta_k
            eps_raw = rng.normal(scale=1.0, size=n_per_center)
            Z_list.append(Zk)
            beta_k_list.append(beta_k)
            S_kd_list.append(np.flatnonzero(np.abs(delta_k) > 1e-12))
            eps_raw_list.append(eps_raw)
        base_draws.append({
            "Z_list": Z_list,
            "beta_k_list": beta_k_list,
            "S_kd_list": S_kd_list,
            "eps_raw_list": eps_raw_list,
        })

    _G_BASE_DRAWS = base_draws
    _G_CHOLS = {rho: make_ar1_chol(p, rho=rho) for rho in rhos}
    _G_CONST = {
        "K": K, "p": p, "seed": seed,
        "S_g_true": S_g_true, "beta_g_true": beta_g_true,
    }

    tasks = [(rho, r) for rho in rhos for r in range(reps)]
    print(f"[Exp C4] Running {len(tasks)} paired datasets x {len(VARIANTS)+1} methods across 16 workers...")
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=16) as pool:
        nested = pool.map(_worker_c4, tasks)

    raw_df = pd.DataFrame([row for sub in nested for row in sub]).sort_values(["rho", "rep", "variant"]).reset_index(drop=True)
    raw_path = os.path.join(DATA_DIR, "exp_c4_high_corr_mitigation_raw.csv")
    raw_df.to_csv(raw_path, index=False)

    variant_order = [v[0] for v in VARIANTS] + ["Oracle"]
    sum_rows = []
    for rho in rhos:
        for v_name in variant_order:
            sub = raw_df[(raw_df["rho"] == rho) & (raw_df["variant"] == v_name)]
            tot_ci = int(sub["ci_len_cnt"].sum())
            ci_len = float(sub["ci_len_sum"].sum() / tot_ci) if tot_ci > 0 else np.nan
            scb_vals = sub["cov_scb"].dropna()
            sum_rows.append({
                "rho": rho,
                "Variant": v_name,
                "reps": len(sub),
                "Cand_Complete_Rate": float(sub["cand_complete"].mean()),
                "Exact_Recovery_Rate": float(sub["exact"].mean()),
                "Sg_F1_mean": float(sub["f1"].mean()),
                "FP_mean": float(sub["fp"].mean()),
                "FN_mean": float(sub["fn"].mean()),
                "Adv_in_Sg_mean": float(sub["adv_in_sg"].mean()),
                "Adv_Local_SE_mean": float(sub["adv_mean_local_se"].mean()) if sub["adv_mean_local_se"].notna().any() else np.nan,
                "Adv_Q_mean": float(sub["adv_mean_Q"].mean()) if sub["adv_mean_Q"].notna().any() else np.nan,
                "Superset_Size_mean": float(sub["superset_size"].mean()),
                "Full_L2_mean": float(sub["full_l2"].mean()),
                "Full_L2_sd": float(sub["full_l2"].std(ddof=1)),
                "Comm_L2_mean": float(sub["comm_l2"].mean()),
                "Cov_95_Marg": float(sub["cov_marg"].mean()),
                "Cov_95_If_Selected": float((sub["cov_marg"] * 4.0).sum() / max(tot_ci, 1)) if tot_ci > 0 else np.nan,
                "CI_Len_mean": ci_len,
                "Cov_95_SCB": float(scb_vals.mean()) if len(scb_vals) > 0 else np.nan,
            })

    sum_df = pd.DataFrame(sum_rows)
    sum_path = os.path.join(DATA_DIR, "exp_c4_high_corr_mitigation_summary.csv")
    sum_df.to_csv(sum_path, index=False)

    print(f"\n[Exp C4] Completed in {time.time() - t0:.1f}s!")
    print(f"Saved raw ({len(raw_df)} rows) -> {raw_path}")
    print(f"Saved summary ({len(sum_df)} rows) -> {sum_path}\n")
    disp_cols = [
        "rho", "Variant", "Cand_Complete_Rate", "Exact_Recovery_Rate",
        "Sg_F1_mean", "FP_mean", "FN_mean", "Adv_in_Sg_mean",
        "Full_L2_mean", "Comm_L2_mean", "Cov_95_Marg", "Cov_95_SCB",
    ]
    print(sum_df[disp_cols].to_string(index=False))


if __name__ == "__main__":
    main()
