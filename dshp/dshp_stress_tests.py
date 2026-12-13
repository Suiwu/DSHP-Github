"""
dshp_stress_tests.py
Reproducible Methodological Stress Tests for Reconstructed DSHP (JASA T&M):
  - Stress Test 1: All-center positive heterogeneous interference (100% centers active,
                   beta_{k,j}^* in [0.55, 1.8]) + covariate-dependent heteroskedasticity
  - Stress Test 2: (a) Wide dynamic range common signals (3.0, 0.8, -0.8, 0.8) breaking Entry-gap
                   (b) Proportional scaling beta_k^* = c_k * beta_0 (empty true S_g^* = empty)
  - Stress Test 3: Unequal sample sizes n_k in [110, 380] + approximate equality phase transition
                   scanning perturbation radius tau_N across Theorem 4's three regimes

Usage:
  Full JASA paper run (R=500 or 1000):  python dshp_stress_tests.py --reps 500 --p 1000
  Fast verification run (R=20):         python dshp_stress_tests.py --reps 20 --p 300
"""

from __future__ import annotations
import argparse
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import linalg, stats

try:
    from .dshp_core import (
        DSHP,
        OldDSHP_SVD_EntryGap,
        fit_known_support_oracle,
        verify_fwl_schur_identity,
    )
except ImportError:
    from dshp_core import (
        DSHP,
        OldDSHP_SVD_EntryGap,
        fit_known_support_oracle,
        verify_fwl_schur_identity,
    )


def make_ar1_chol(p: int, rho: float = 0.5) -> np.ndarray:
    """Cholesky factor of Toeplitz AR(1) covariance matrix Sigma_{ij} = rho^{|i-j|}."""
    idx = np.arange(p)
    Sigma = rho ** np.abs(idx[:, None] - idx[None, :])
    return linalg.cholesky(Sigma, lower=True)


def support_f1(est_supp: np.ndarray, true_supp: np.ndarray) -> Tuple[float, int, int]:
    """Return (F1, false_positives, false_negatives). Convention: F1 = 1 when both are empty."""
    est_set = set(np.asarray(est_supp, dtype=int).tolist())
    true_set = set(np.asarray(true_supp, dtype=int).tolist())
    if len(est_set) == 0 and len(true_set) == 0:
        return 1.0, 0, 0
    tp = len(est_set.intersection(true_set))
    fp = len(est_set - true_set)
    fn = len(true_set - est_set)
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom if denom > 0 else 0.0), fp, fn


# ------------------------------------------------------------------------------
# Stress Test 1: All-Center Same-Sign Heterogeneous Interference + Heteroskedasticity
# ------------------------------------------------------------------------------
def run_stress_test_1(
    reps: int = 100,
    K: int = 15,
    n_per_center: int = 220,
    p: int = 400,
    rho: float = 0.4,
    heteroskedastic: bool = True,
    seed: int = 202601,
) -> Dict[str, Dict[str, float]]:
    """
    True common support S_g^* = {0, 1, 2, 3} with equal coefficients (1.2, -1.0, 1.0, -0.9).
    Adversarial same-sign heterogeneous block U_adv = {4, 5, 6}: active in 100% of centers,
    all strictly positive and spaced across [0.55, 1.8] (violating directional orthogonality).
    Additional sparse center-specific deviations on {7, ..., 14} (30% activation).
    Covariate-dependent heteroskedasticity: eps_{ik} ~ N(0, sigma_k^2 * (1 + 0.6 * x_{ik,0}^2)).
    """
    rng = np.random.default_rng(seed)
    L_chol = make_ar1_chol(p, rho=rho)

    S_g_true = np.array([0, 1, 2, 3], dtype=int)
    beta_g_true = np.zeros(p)
    beta_g_true[S_g_true] = np.array([1.2, -1.0, 1.0, -0.9])

    # Fixed adversarial all-positive heterogeneous grid across K centers
    adv_coords = np.array([4, 5, 6], dtype=int)
    adv_profiles = np.vstack([
        np.linspace(0.60, 1.80, K),
        np.linspace(1.75, 0.55, K),
        0.65 + 1.15 * ((np.arange(K) % 3) / 2.0),
    ])  # 3 x K, all positive, unequal across centers

    metrics = {
        m: {"f1": [], "fp": [], "fn": [], "full_l2": [], "comm_l2": [], "cov_marg": [], "ci_len": [], "cov_scb": []}
        for m in ("New_DSHP", "Old_DSHP_SVD", "Oracle")
    }

    for r in range(reps):
        X_list, y_list, beta_k_trues, S_kd_trues = [], [], [], []
        for k in range(K):
            Xk = rng.standard_normal((n_per_center, p)) @ L_chol.T
            delta_k = np.zeros(p)
            delta_k[adv_coords] = adv_profiles[:, k]
            # Extra sparse deviations
            for j_extra in range(7, 15):
                if rng.uniform() < 0.30:
                    delta_k[j_extra] = rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.1)
            beta_k = beta_g_true + delta_k
            sigma_k = 0.85 + 0.35 * (k / max(K - 1, 1))
            if heteroskedastic:
                sd_vec = sigma_k * np.sqrt(1.0 + 0.6 * (Xk[:, 0] ** 2))
            else:
                sd_vec = np.full(n_per_center, sigma_k)
            yk = Xk @ beta_k + rng.normal(scale=sd_vec)

            X_list.append(Xk)
            y_list.append(yk)
            beta_k_trues.append(beta_k)
            S_kd_trues.append(np.flatnonzero(np.abs(delta_k) > 1e-12))

        denom_full = np.mean([np.linalg.norm(bk) for bk in beta_k_trues])
        denom_comm = np.linalg.norm(beta_g_true)

        # 1) New DSHP (abess-GIC + Consensus Superset + Double-Selection + BIC/GIC Schur)
        fit_new = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=seed + r).fit(X_list, y_list)
        f1, fp, fn = support_f1(fit_new.S_g_hat, S_g_true)
        metrics["New_DSHP"]["f1"].append(f1)
        metrics["New_DSHP"]["fp"].append(fp)
        metrics["New_DSHP"]["fn"].append(fn)
        metrics["New_DSHP"]["full_l2"].append(
            np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(fit_new.beta_k_hats, beta_k_trues)]) / denom_full
        )
        metrics["New_DSHP"]["comm_l2"].append(np.linalg.norm(fit_new.beta_g_hat - beta_g_true) / denom_comm)

        # Marginal & simultaneous coverage over prespecified S_g_true (empty interval if missed -> not covered)
        cov_flags = []
        scb_all_ok = True
        for j_true in S_g_true:
            pos = np.flatnonzero(fit_new.S_g_hat == j_true)
            if pos.size == 1:
                idx_p = int(pos[0])
                lo, hi = fit_new.ci_ind[idx_p]
                ok = (lo <= beta_g_true[j_true] <= hi)
                cov_flags.append(float(ok))
                metrics["New_DSHP"]["ci_len"].append(float(hi - lo))
                slo, shi = fit_new.scb_ind[idx_p]
                if not (slo <= beta_g_true[j_true] <= shi):
                    scb_all_ok = False
            else:
                cov_flags.append(0.0)
                scb_all_ok = False
        metrics["New_DSHP"]["cov_marg"].append(float(np.mean(cov_flags)))
        metrics["New_DSHP"]["cov_scb"].append(float(scb_all_ok))

        # 2) Old DSHP (Lasso + Rank-1 SVD + Entry-gap)
        fit_old = OldDSHP_SVD_EntryGap(m_g_max=15).fit(X_list, y_list)
        f1_o, fp_o, fn_o = support_f1(fit_old["S_g_hat"], S_g_true)
        metrics["Old_DSHP_SVD"]["f1"].append(f1_o)
        metrics["Old_DSHP_SVD"]["fp"].append(fp_o)
        metrics["Old_DSHP_SVD"]["fn"].append(fn_o)
        metrics["Old_DSHP_SVD"]["full_l2"].append(
            np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(fit_old["beta_k_hats"], beta_k_trues)]) / denom_full
        )
        metrics["Old_DSHP_SVD"]["comm_l2"].append(np.linalg.norm(fit_old["beta_g_hat"] - beta_g_true) / denom_comm)
        cov_o = []
        for j_true in S_g_true:
            pos = np.flatnonzero(fit_old["S_g_hat"] == j_true)
            if pos.size == 1:
                lo, hi = fit_old["ci"][int(pos[0])]
                cov_o.append(float(lo <= beta_g_true[j_true] <= hi))
                metrics["Old_DSHP_SVD"]["ci_len"].append(float(hi - lo))
            else:
                cov_o.append(0.0)
        metrics["Old_DSHP_SVD"]["cov_marg"].append(float(np.mean(cov_o)))
        metrics["Old_DSHP_SVD"]["cov_scb"].append(np.nan)

        # 3) Known-Support Oracle
        fit_or = fit_known_support_oracle(X_list, y_list, S_g_true, S_kd_trues)
        metrics["Oracle"]["f1"].append(1.0)
        metrics["Oracle"]["fp"].append(0)
        metrics["Oracle"]["fn"].append(0)
        metrics["Oracle"]["full_l2"].append(
            np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(fit_or["beta_k_hats"], beta_k_trues)]) / denom_full
        )
        metrics["Oracle"]["comm_l2"].append(np.linalg.norm(fit_or["beta_g_hat"] - beta_g_true) / denom_comm)
        cov_or = [
            float(fit_or["ci"][i, 0] <= beta_g_true[j_true] <= fit_or["ci"][i, 1])
            for i, j_true in enumerate(S_g_true)
        ]
        metrics["Oracle"]["cov_marg"].append(float(np.mean(cov_or)))
        metrics["Oracle"]["ci_len"].extend((fit_or["ci"][:, 1] - fit_or["ci"][:, 0]).tolist())
        metrics["Oracle"]["cov_scb"].append(np.nan)

    return {
        m: {k: float(np.nanmean(v)) if not np.all(np.isnan(v)) else np.nan for k, v in d.items()}
        for m, d in metrics.items()
    }


# ------------------------------------------------------------------------------
# Stress Test 2: Wide Dynamic Range (3.0, 0.8, -0.8, 0.8) & Proportional Scaling (S_g^* = empty)
# ------------------------------------------------------------------------------
def run_stress_test_2(
    reps: int = 100,
    K: int = 12,
    n_per_center: int = 200,
    p: int = 300,
    rho: float = 0.35,
    seed: int = 202602,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    L_chol = make_ar1_chol(p, rho=rho)
    summary: Dict[str, Dict[str, float]] = {}

    # --- Scenario 2A: Wide internal dynamic range (3.0, 0.8, -0.8, 0.8) ---
    S_g_2a = np.array([0, 1, 2, 3], dtype=int)
    beta_g_2a = np.zeros(p)
    beta_g_2a[S_g_2a] = np.array([3.0, 0.8, -0.8, 0.8])

    rec_new_a, rec_old_a, fn_new_a, fn_old_a = [], [], [], []
    for r in range(reps):
        X_list, y_list = [], []
        for k in range(K):
            Xk = rng.standard_normal((n_per_center, p)) @ L_chol.T
            dk = np.zeros(p)
            dk[4 + (k % 6)] = rng.choice([-1.0, 1.0]) * 0.9
            yk = Xk @ (beta_g_2a + dk) + rng.standard_normal(n_per_center)
            X_list.append(Xk)
            y_list.append(yk)

        res_new = DSHP(r_max=2, ic_type="bic", random_state=seed + r).fit(X_list, y_list)
        res_old = OldDSHP_SVD_EntryGap(m_g_max=12).fit(X_list, y_list)
        f1_n, _, fn_n = support_f1(res_new.S_g_hat, S_g_2a)
        f1_o, _, fn_o = support_f1(res_old["S_g_hat"], S_g_2a)
        rec_new_a.append(f1_n)
        rec_old_a.append(f1_o)
        fn_new_a.append(fn_n)
        fn_old_a.append(fn_o)

    summary["2A_WideDynamicRange"] = {
        "New_DSHP_F1": float(np.mean(rec_new_a)),
        "New_DSHP_MissedSignals": float(np.mean(fn_new_a)),
        "Old_EntryGap_F1": float(np.mean(rec_old_a)),
        "Old_EntryGap_MissedSignals": float(np.mean(fn_old_a)),
    }

    # --- Scenario 2B: Proportional scaling beta_k^* = c_k * beta_0 (True S_g^* = empty) ---
    beta_base = np.zeros(p)
    beta_base[[0, 1, 2, 3]] = np.array([1.2, -1.0, 0.9, -1.1])
    scales = np.linspace(0.5, 2.5, K)  # Perfectly collinear directions, zero equal coordinates!

    fp_new_b, fp_old_b, empty_rate_new, empty_rate_old = [], [], [], []
    for r in range(reps):
        X_list, y_list = [], []
        for k in range(K):
            Xk = rng.standard_normal((n_per_center, p)) @ L_chol.T
            yk = Xk @ (scales[k] * beta_base) + rng.standard_normal(n_per_center)
            X_list.append(Xk)
            y_list.append(yk)

        res_new = DSHP(r_max=2, ic_type="bic", random_state=seed + 5000 + r).fit(X_list, y_list)
        res_old = OldDSHP_SVD_EntryGap(m_g_max=12).fit(X_list, y_list)
        fp_new_b.append(int(res_new.S_g_hat.size))
        fp_old_b.append(int(res_old["S_g_hat"].size))
        empty_rate_new.append(float(res_new.S_g_hat.size == 0))
        empty_rate_old.append(float(res_old["S_g_hat"].size == 0))

    summary["2B_ProportionalScaling_EmptySg"] = {
        "New_DSHP_ExactEmptyRate": float(np.mean(empty_rate_new)),
        "New_DSHP_FalsePositives": float(np.mean(fp_new_b)),
        "Old_SVD_ExactEmptyRate": float(np.mean(empty_rate_old)),
        "Old_SVD_FalsePositives": float(np.mean(fp_old_b)),
    }
    return summary


# ------------------------------------------------------------------------------
# Stress Test 3: Unequal Sample Sizes + Approximate Equality Phase-Transition Curve
# ------------------------------------------------------------------------------
def run_stress_test_3(
    reps: int = 60,
    p: int = 250,
    tau_grid: Sequence[float] = (0.0, 0.015, 0.04, 0.08, 0.14, 0.24),
    seed: int = 202603,
) -> List[Dict[str, float]]:
    """
    Unequal sample sizes n_k across K = 12 centers ranging from 110 to 380.
    Coordinate j = 0 undergoes approximate-equality perturbation:
        beta_{k,0}^* = bar_beta_0^* + tau * u_k,
    where sum_k w_k u_k = 0 and sum_k w_k u_k^2 = 1, so weighted radius is exactly tau.
    Coordinates {1, 2} are strictly equal (1.0, -1.0); sparse deviations sit on {3..7}.
    Tracks retention rate P(0 in S_g_hat), local vs. DSHP MSE on j=0,
    and 95% CI coverage on bar_beta_0^* across Theorem 4's three regimes.
    """
    rng = np.random.default_rng(seed)
    n_vec = np.array([110, 130, 150, 175, 200, 220, 245, 270, 300, 330, 355, 380], dtype=int)
    K = n_vec.size
    N = int(np.sum(n_vec))
    w_vec = n_vec / float(N)
    L_chol = make_ar1_chol(p, rho=0.3)

    # Construct zero-weighted-mean, unit-weighted-variance perturbation profile u in R^K
    raw_u = np.linspace(-1.0, 1.0, K)
    raw_u = raw_u - np.sum(w_vec * raw_u)
    u_profile = raw_u / np.sqrt(np.sum(w_vec * (raw_u ** 2)))

    curve_rows: List[Dict[str, float]] = []

    for idx_t, tau in enumerate(tau_grid):
        retain_0, mse_dshp_0, mse_local_0, cov_bar_0 = [], [], [], []
        for r in range(reps):
            X_list, y_list, beta_0_trues = [], [], []
            for k in range(K):
                nk = int(n_vec[k])
                Xk = rng.standard_normal((nk, p)) @ L_chol.T
                bk = np.zeros(p)
                bk[0] = 1.10 + tau * u_profile[k]
                bk[1] = 1.00
                bk[2] = -1.00
                bk[3 + (k % 5)] = 0.85 * (1 if k % 2 == 0 else -1)
                yk = Xk @ bk + rng.standard_normal(nk)
                X_list.append(Xk)
                y_list.append(yk)
                beta_0_trues.append(bk[0])

            beta_0_arr = np.array(beta_0_trues)
            res = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=seed + idx_t * 1000 + r).fit(X_list, y_list)
            in_sg = int(0 in res.S_g_hat)
            retain_0.append(float(in_sg))

            # DSHP weighted squared error on coordinate 0 across centers
            dshp_b0 = np.array([bk_hat[0] for bk_hat in res.beta_k_hats])
            mse_dshp_0.append(float(np.sum(w_vec * ((dshp_b0 - beta_0_arr) ** 2))))

            # Separate local OLS / abess error on coordinate 0
            if 0 in res.local_theta_tilde:
                loc_b0 = res.local_theta_tilde[0]
                mse_local_0.append(float(np.sum(w_vec * ((loc_b0 - beta_0_arr) ** 2))))

            if in_sg:
                pos0 = int(np.flatnonzero(res.S_g_hat == 0)[0])
                lo, hi = res.ci_ind[pos0]
                cov_bar_0.append(float(lo <= 1.10 <= hi))

        curve_rows.append({
            "tau_N": float(tau),
            "pool_retention_prob": float(np.mean(retain_0)),
            "dshp_coord0_mse": float(np.mean(mse_dshp_0)),
            "local_coord0_mse": float(np.mean(mse_local_0)) if mse_local_0 else np.nan,
            "pooled_ci_cov_when_retained": float(np.mean(cov_bar_0)) if cov_bar_0 else np.nan,
        })

    return curve_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DSHP Methodological Stress Tests for JASA T&M.")
    parser.add_argument("--reps", type=int, default=30, help="Monte Carlo replications (use 500 or 1000 for final paper).")
    parser.add_argument("--p", type=int, default=300, help="Ambient covariate dimension p (use 1000 for final paper).")
    args = parser.parse_args()

    print("=" * 78)
    print("STEP 0: Proposition 1 Exact Algebraic FWL Schur Identity Verification")
    print("=" * 78)
    for k_name, diff_val in verify_fwl_schur_identity().items():
        print(f"  {k_name:28s}: {diff_val:.3e}")

    print("\n" + "=" * 78)
    print(f"STRESS TEST 1: 100% Same-Sign Heterogeneous Interference + Heteroskedasticity (R={args.reps}, p={args.p})")
    print("=" * 78)
    st1 = run_stress_test_1(reps=args.reps, p=args.p)
    header = f"{'Method':15s} | {'Sg_F1':>6s} | {'FP':>5s} | {'FN':>5s} | {'Full_L2':>7s} | {'Comm_L2':>7s} | {'95%_CP':>6s} | {'CI_Len':>6s} | {'SCB_CP':>6s}"
    print(header)
    print("-" * len(header))
    for m_name, d in st1.items():
        scb_str = f"{d['cov_scb']:.3f}" if not np.isnan(d["cov_scb"]) else "  N/A "
        print(
            f"{m_name:15s} | {d['f1']:6.3f} | {d['fp']:5.2f} | {d['fn']:5.2f} | "
            f"{d['full_l2']:7.4f} | {d['comm_l2']:7.4f} | {d['cov_marg']:6.3f} | {d['ci_len']:6.4f} | {scb_str:>6s}"
        )

    print("\n" + "=" * 78)
    print(f"STRESS TEST 2: Wide Dynamic Range & Proportional Scaling Empty-Support (R={args.reps}, p={args.p})")
    print("=" * 78)
    st2 = run_stress_test_2(reps=args.reps, p=min(args.p, 300))
    for sub_name, sub_dict in st2.items():
        print(f"  [{sub_name}]")
        for k_metric, val in sub_dict.items():
            print(f"    {k_metric:32s}: {val:.4f}")

    print("\n" + "=" * 78)
    print(f"STRESS TEST 3: Unequal n_k + Approximate Equality Phase Transition (R={max(15, args.reps // 2)})")
    print("=" * 78)
    st3 = run_stress_test_3(reps=max(15, args.reps // 2), p=min(args.p, 250))
    print(f"{'tau_N':>7s} | {'P(0 in Sg_hat)':>14s} | {'DSHP_MSE_0':>11s} | {'Local_MSE_0':>11s} | {'95%_CP_if_pooled':>16s}")
    print("-" * 70)
    for row in st3:
        cp_str = f"{row['pooled_ci_cov_when_retained']:.3f}" if not np.isnan(row["pooled_ci_cov_when_retained"]) else "   --   "
        print(
            f"{row['tau_N']:7.3f} | {row['pool_retention_prob']:14.3f} | "
            f"{row['dshp_coord0_mse']:11.5f} | {row['local_coord0_mse']:11.5f} | {cp_str:>16s}"
        )


if __name__ == "__main__":
    main()
