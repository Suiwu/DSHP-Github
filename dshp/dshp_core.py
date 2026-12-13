"""
dshp_core.py
Core implementation of Distributed Sparse Heterogeneity Pursuit (DSHP):
  - Stage 1: Tuning-free exact L0 splicing (abess + distributed GIC) direction warm-up
  - Stage 2: Consensus-augmented sample-weighted spectral superset screening (zero spectral-gap)
  - Stage 3a: Sample-splitting-free local Double-Selection FWL & same-round HC1/Donor-score upload
  - Stage 3b: Three-state variational GIC/BIC homogeneity selection & exact FWL Schur complement
  - Stage 4: Local tuning-free exact L0-GIC heterogeneous deviation refinement

Also provides:
  - Donor-clustered sandwich covariance & Gaussian multiplier Simultaneous Confidence Band (SCB)
  - Finite-sample algebraic identity verification suite (Proposition 1)
  - Reference baselines: OldDSHP_SVD_EntryGap and fit_known_support_oracle
"""

from __future__ import annotations
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import linalg, stats

try:
    from abess.linear import LinearRegression as AbessLinearRegression
    HAS_ABESS_CPP = True
except Exception:
    HAS_ABESS_CPP = False

try:
    from sklearn.linear_model import Lasso as SklearnLasso
    HAS_SKLEARN_LASSO = True
except Exception:
    HAS_SKLEARN_LASSO = False


def _safe_solve(A: np.ndarray, B: np.ndarray, reg_eps: float = 1e-10) -> np.ndarray:
    """Solve A X = B exactly when well-conditioned, falling back to ridge/lstsq if singular."""
    if A.size == 0:
        return np.empty_like(B, dtype=float)
    try:
        if np.linalg.cond(A) <= 1e12:
            return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        pass
    d = A.shape[0]
    scale = max(1.0, float(np.trace(A)) / max(d, 1))
    try:
        return np.linalg.solve(A + (reg_eps * scale) * np.eye(d), B)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=None)[0]


# ------------------------------------------------------------------------------
# Tuning-free Exact L0 Splicing (abess C++ backend with pure-NumPy splicing fallback)
# ------------------------------------------------------------------------------
def _ols_fit_subset(X: np.ndarray, y: np.ndarray, support: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve OLS on X[:, support] via QR/lstsq and return (coef_sub, residual, rss)."""
    n = y.shape[0]
    if support.size == 0:
        return np.empty(0, dtype=float), y.copy(), float(np.dot(y, y))
    Xs = X[:, support]
    coef_sub, _, _, _ = np.linalg.lstsq(Xs, y, rcond=None)
    resid = y - Xs @ coef_sub
    rss = float(np.dot(resid, resid))
    return coef_sub, resid, rss


def splicing_l0_path_numpy(
    X: np.ndarray,
    y: np.ndarray,
    s_max: int,
    c_max: int = 2,
    max_iter: int = 25,
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """
    Pure-NumPy implementation of the polynomial-time ABESS splicing path
    (Zhu et al., 2020, PNAS) across support sizes s = 0, 1, ..., s_max.
    Returns list of (support_indices, full_beta_s, rss_s).
    """
    n, p = X.shape
    s_max = max(0, min(int(s_max), n - 2, p))

    # Column-normalize X to unit root-mean-square norm for scale-invariant sacrifices
    col_scales = np.sqrt(np.sum(X * X, axis=0) / max(n, 1))
    valid_cols = col_scales > 1e-12
    Xn = np.zeros_like(X, dtype=float)
    Xn[:, valid_cols] = X[:, valid_cols] / col_scales[valid_cols]

    results: List[Tuple[np.ndarray, np.ndarray, float]] = []
    # s = 0
    rss0 = float(np.dot(y, y))
    results.append((np.empty(0, dtype=int), np.zeros(p, dtype=float), rss0))
    if s_max == 0 or not np.any(valid_cols):
        return results

    active = np.empty(0, dtype=int)
    resid = y.copy()
    log_factor = np.log(max(p, 3)) * np.log(max(np.log(max(n, 3)), np.e))

    for s in range(1, min(s_max, int(valid_cols.sum())) + 1):
        # Forward warm-start addition of 1 coordinate with largest marginal correlation
        corr = np.abs(Xn.T @ resid) / n
        corr[~valid_cols] = -np.inf
        if active.size > 0:
            corr[active] = -np.inf
        add_idx = int(np.argmax(corr))
        active = np.sort(np.append(active, add_idx))
        coef_sub, resid, rss = _ols_fit_subset(Xn, y, active)

        # Threshold tau_s preventing cycling (Zhu et al., 2020)
        tau_s = 0.01 * s * log_factor / max(n, 1) * (rss / max(n, 1))

        for _ in range(max_iter):
            improved = False
            dual = (Xn.T @ resid) / n
            dual[~valid_cols] = 0.0
            dual[active] = 0.0

            # Backward sacrifice xi_j = 0.5 * beta_norm_j^2; forward sacrifice zeta_j = 0.5 * dual_j^2
            xi = 0.5 * (coef_sub ** 2)
            inactive_mask = valid_cols.copy()
            inactive_mask[active] = False
            inactive_idx = np.flatnonzero(inactive_mask)
            if inactive_idx.size == 0:
                break
            zeta_inactive = 0.5 * (dual[inactive_idx] ** 2)

            xi_order = np.argsort(xi)  # ascending (weakest active first)
            zeta_order = np.argsort(-zeta_inactive)  # descending (strongest inactive first)

            max_k_ex = min(c_max, s, inactive_idx.size)
            for k_ex in range(1, max_k_ex + 1):
                drop_local = xi_order[:k_ex]
                add_global = inactive_idx[zeta_order[:k_ex]]
                cand_active = np.sort(np.concatenate([np.delete(active, drop_local), add_global]))
                cand_coef, cand_resid, cand_rss = _ols_fit_subset(Xn, y, cand_active)
                if rss - cand_rss > tau_s:
                    active = cand_active
                    coef_sub = cand_coef
                    resid = cand_resid
                    rss = cand_rss
                    improved = True
                    break
            if not improved:
                break

        beta_full = np.zeros(p, dtype=float)
        # Re-fit on original unnormalized columns for exact numerical precision
        raw_coef, _, raw_rss = _ols_fit_subset(X, y, active)
        beta_full[active] = raw_coef
        results.append((active.copy(), beta_full, raw_rss))

    return results


def fit_abess_gic(
    X: np.ndarray,
    y: np.ndarray,
    p_global_scale: int,
    s_max: Optional[int] = None,
    c_max: int = 2,
    use_cpp_if_available: bool = True,
    center_intercept: bool = False,
    abess_mode: str = "warm",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve local exact L0 best-subset problem along s = 0, ..., s_max and select
    support size via the tuning-free distributed GIC:
        GIC_k(s) = n_k * log(RSS_k(s) / n_k) + s * log(p_global_scale) * log(log(n_k)).
    abess_mode controls the C++ abess path initialization:
      - "warm": single warm-started path (is_warm_start=True, fastest)
      - "cold_single": single cold-started path (is_warm_start=False, exact per-s cold equivalence)
      - "best_of_two": evaluate both warm and cold paths and keep strictly lower external OLS-GIC
    Returns (beta_hat, support_indices).
    """
    if abess_mode not in ("warm", "cold_single", "best_of_two"):
        raise ValueError("abess_mode must be 'warm', 'cold_single', or 'best_of_two'.")
    n, p = X.shape
    if s_max is None:
        s_max = min(p, max(1, min(35, n // 5)))
    else:
        s_max = min(p, max(1, min(int(s_max), n - 3)))

    if center_intercept:
        x_mean = X.mean(axis=0)
        y_mean = float(y.mean())
        Xc = X - x_mean
        yc = y - y_mean
    else:
        Xc = X
        yc = y

    penalty_per_param = np.log(max(p_global_scale, 3)) * np.log(max(np.log(max(n, 3)), np.e))

    rss0 = float(np.dot(yc, yc))
    best_beta = np.zeros(p, dtype=float)
    best_supp = np.empty(0, dtype=int)
    if rss0 <= 1e-15:
        return best_beta, best_supp
    best_gic = n * np.log(max(rss0 / n, 1e-15))

    col_scales = np.sqrt(np.sum(Xc * Xc, axis=0) / max(n, 1))
    valid_cols = np.flatnonzero(col_scales > 1e-12)
    p_valid = int(valid_cols.size)
    if p_valid == 0:
        return best_beta, best_supp
    s_max_v = min(s_max, p_valid)

    use_cpp_path = HAS_ABESS_CPP and use_cpp_if_available and p_valid >= 2 and n >= 16
    if use_cpp_path:
        # Evaluate C++ abess path across s = 1..s_max_v with exact distributed GIC
        # scaling (ic_coef maps abess's log(p_valid)*log(log(n)) to log(p_global_scale)*log(log(n))).
        # s = 0 is evaluated explicitly above because abess fits a nonzero intercept at support_size=0.
        try:
            ic_coef = float(penalty_per_param / (np.log(p_valid) * np.log(np.log(n))))
            X_valid = Xc[:, valid_cols]
            warm_flags = (
                (True,) if abess_mode == "warm"
                else (False,) if abess_mode == "cold_single"
                else (True, False)
            )
            for warm_flag in warm_flags:
                model = AbessLinearRegression(
                    support_size=list(range(1, s_max_v + 1)),
                    exchange_num=c_max,
                    fit_intercept=False,
                    ic_type="gic",
                    ic_coef=ic_coef,
                    is_warm_start=warm_flag,
                )
                model.fit(X_valid, yc)
                supp_local = np.flatnonzero(np.abs(model.coef_) > 1e-12)
                if supp_local.size > 0:
                    supp = valid_cols[supp_local]
                    coef_sub, _, rss = _ols_fit_subset(Xc, yc, supp)
                    gic_val = n * np.log(max(rss / n, 1e-15)) + supp.size * penalty_per_param
                    if gic_val < best_gic:
                        best_gic = gic_val
                        best_supp = supp
                        best_beta = np.zeros(p, dtype=float)
                        best_beta[supp] = coef_sub
        except Exception:
            use_cpp_path = False

    if not use_cpp_path:
        path = splicing_l0_path_numpy(Xc, yc, s_max=s_max, c_max=c_max)
        for supp, beta_s, rss in path:
            gic_val = n * np.log(max(rss / n, 1e-15)) + supp.size * penalty_per_param
            if gic_val < best_gic:
                best_gic = gic_val
                best_supp = supp
                best_beta = beta_s

    return best_beta, np.sort(best_supp)


# ------------------------------------------------------------------------------
# Helper for Donor ID Salted Hashing & Residualization
# ------------------------------------------------------------------------------
def hash_donor_id(donor_id: str, salt: str = "DSHP_CONSORTIUM_2026") -> str:
    """Create deterministic privacy-preserving alliance token for cross-center donor matching."""
    msg = f"{salt}::{donor_id}".encode("utf-8")
    return hashlib.sha256(msg).hexdigest()[:16]


def residualize_against_nuisance(
    X_target: np.ndarray,
    y: np.ndarray,
    X_nuisance: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute (I - P_{X_nuisance}) X_target and (I - P_{X_nuisance}) y via thin QR
    without forming an n x n projection matrix.
    """
    if X_nuisance is None or X_nuisance.shape[1] == 0:
        return X_target.copy(), y.copy()
    Q, R = np.linalg.qr(X_nuisance, mode="reduced")
    # Filter rank-deficient columns in Q if any
    diag_r = np.abs(np.diag(R)) if R.ndim == 2 and min(R.shape) > 0 else np.array([])
    if diag_r.size > 0:
        keep = diag_r > 1e-10 * max(1.0, float(np.max(diag_r)))
        if not np.all(keep):
            # With dependent columns, unpivoted QR can discard part of the column span.
            Q, R, _ = linalg.qr(X_nuisance, mode="economic", pivoting=True)
            Q = Q[:, np.abs(np.diag(R)) > 1e-10 * max(1.0, abs(R[0, 0]))]
    y_tilde = y - Q @ (Q.T @ y)
    if X_target.shape[1] == 0:
        return X_target.copy(), y_tilde
    X_tilde = X_target - Q @ (Q.T @ X_target)
    return X_tilde, y_tilde


# ------------------------------------------------------------------------------
# Data Structures for DSHP Outputs
# ------------------------------------------------------------------------------
@dataclass
class DSHPResult:
    S_g_superset: np.ndarray                  # Stage 2 candidate superset \widetilde{S}_g
    S_g_hat: np.ndarray                       # Stage 3b finalized common support \widehat{S}_g
    U_hat: np.ndarray                         # Stage 3b rejected pseudo-common set \widehat{U}
    beta_g_hat: np.ndarray                    # p-dim common coefficient vector
    delta_hats: List[np.ndarray]              # list of K p-dim heterogeneous deviation vectors
    beta_k_hats: List[np.ndarray]             # list of K p-dim full coefficient vectors
    cov_ind: np.ndarray                       # |S_g_hat| x |S_g_hat| HC1 independent-center covariance
    se_ind: np.ndarray                        # marginal HC1 SEs on S_g_hat
    cov_clu: Optional[np.ndarray] = None      # |S_g_hat| x |S_g_hat| donor-clustered covariance
    se_clu: Optional[np.ndarray] = None       # marginal donor-clustered SEs on S_g_hat
    ci_ind: Optional[np.ndarray] = None       # |S_g_hat| x 2 marginal (1-alpha) Wald intervals (HC1)
    ci_clu: Optional[np.ndarray] = None       # |S_g_hat| x 2 marginal (1-alpha) Wald intervals (Clustered)
    scb_crit_ind: Optional[float] = None      # Simultaneous confidence band critical value (HC1)
    scb_ind: Optional[np.ndarray] = None      # |S_g_hat| x 2 simultaneous band (HC1)
    scb_crit_clu: Optional[float] = None      # Simultaneous confidence band critical value (Clustered)
    scb_clu: Optional[np.ndarray] = None      # |S_g_hat| x 2 simultaneous band (Clustered)
    Q_stats: Dict[int, float] = field(default_factory=dict)
    Q_pvals: Dict[int, float] = field(default_factory=dict)
    Z_stats: Dict[int, float] = field(default_factory=dict)
    local_theta_tilde: Dict[int, np.ndarray] = field(default_factory=dict)
    local_se_tilde: Dict[int, np.ndarray] = field(default_factory=dict)
    nuisance_supports_ds: List[np.ndarray] = field(default_factory=list)


# ------------------------------------------------------------------------------
# Main DSHP Estimator Class (2-Round Exact FWL Schur Complement Architecture)
# ------------------------------------------------------------------------------
class DSHP:
    """
    Distributed Sparse Heterogeneity Pursuit (Finalized 2-Round Architecture):
      1. Stage 1: Local exact L0 splicing (abess + GIC) direction warm-up
      2. Stage 2: Consensus-augmented sample-weighted spectral superset screening
      3. Stage 3a: Local Double-Selection FWL & same-round HC1 sandwich / donor-score upload
      4. Stage 3b: Three-state variational GIC/BIC homogeneity test & exact FWL Schur complement
      5. Stage 4: Local exact L0-GIC heterogeneous deviation refinement on complement of S_g_hat
    """

    def __init__(
        self,
        r_max: int = 2,
        m_g_max: Optional[int] = None,
        s_max: Optional[int] = None,
        c_max: int = 2,
        ic_type: str = "bic",          # "bic" (psi_N = log N) or "gic" (psi_N = log N * log log N)
        hc_type: str = "HC1",          # "HC1" (df-corrected) or "HC0"
        alpha: float = 0.05,
        scb_boot_draws: int = 4000,
        random_state: int = 2026,
        abess_mode: str = "warm",
    ):
        self.r_max = int(r_max)
        self.m_g_max = m_g_max
        self.s_max = s_max
        self.c_max = int(c_max)
        if ic_type not in ("bic", "gic"):
            raise ValueError("ic_type must be 'bic' or 'gic'.")
        self.ic_type = ic_type
        if hc_type not in ("HC1", "HC0"):
            raise ValueError("hc_type must be 'HC1' or 'HC0'.")
        self.hc_type = hc_type
        self.alpha = float(alpha)
        self.scb_boot_draws = int(scb_boot_draws)
        self.random_state = int(random_state)
        if abess_mode not in ("warm", "cold_single", "best_of_two"):
            raise ValueError("abess_mode must be 'warm', 'cold_single', or 'best_of_two'.")
        self.abess_mode = abess_mode

    def _compute_scb(
        self,
        est: np.ndarray,
        cov: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[float, np.ndarray]:
        """Server-side zero-communication Gaussian multiplier simultaneous confidence band."""
        d = est.size
        z_marg = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
        if d == 0:
            return z_marg, np.empty((0, 2), dtype=float)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-16))
        if d == 1:
            band = np.column_stack([est - z_marg * se, est + z_marg * se])
            return z_marg, band
        corr = cov / np.outer(se, se)
        corr = 0.5 * (corr + corr.T)
        # Ensure positive semi-definiteness for multivariate normal draw
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 0.0)
        sqrt_corr = eigvecs @ np.diag(np.sqrt(eigvals))
        z_draws = rng.standard_normal((self.scb_boot_draws, d)) @ sqrt_corr.T
        max_abs = np.max(np.abs(z_draws), axis=1)
        crit = float(np.quantile(max_abs, 1.0 - self.alpha))
        crit = max(crit, z_marg)
        band = np.column_stack([est - crit * se, est + crit * se])
        return crit, band

    def fit(
        self,
        X_list: Sequence[np.ndarray],
        y_list: Sequence[np.ndarray],
        donor_ids_list: Optional[Sequence[Sequence[str]]] = None,
        hash_donors: bool = True,
    ) -> DSHPResult:
        K = len(X_list)
        if K < 2:
            raise ValueError("DSHP requires at least K >= 2 distributed centers.")
        p = X_list[0].shape[1]
        if len(y_list) != K or any(
            X.ndim != 2 or X.shape[1] != p or y.shape != (X.shape[0],)
            for X, y in zip(X_list, y_list)
        ):
            raise ValueError("Each center must supply X of shape (n_k, p) and y of shape (n_k,).")
        if donor_ids_list is not None and (
            len(donor_ids_list) != K
            or any(len(ids) != X.shape[0] for ids, X in zip(donor_ids_list, X_list))
        ):
            raise ValueError("donor_ids_list must contain one donor ID per row in each center.")
        n_vec = np.array([Xk.shape[0] for Xk in X_list], dtype=int)
        N = int(np.sum(n_vec))
        w_vec = n_vec / float(N)
        n_min = int(np.min(n_vec))
        p_global_scale = p * K

        m_g_max = self.m_g_max if self.m_g_max is not None else min(50, max(5, n_min // 4))

        # ======================================================================
        # ROUND 1 UPLOAD (Stage 1): Local Exact L0-GIC Warm-up & Direction Upload
        # ======================================================================
        beta_inits: List[np.ndarray] = []
        supp_inits: List[np.ndarray] = []
        V_mat = np.zeros((p, K), dtype=float)

        for k in range(K):
            s_max_k = self.s_max if self.s_max is not None else min(p, max(2, min(35, n_vec[k] // 5)))
            beta_k_init, supp_k_init = fit_abess_gic(
                X_list[k],
                y_list[k],
                p_global_scale=p_global_scale,
                s_max=s_max_k,
                c_max=self.c_max,
                abess_mode=self.abess_mode,
            )
            beta_inits.append(beta_k_init)
            supp_inits.append(supp_k_init)
            norm_k = float(np.linalg.norm(beta_k_init))
            if norm_k > 1e-12:
                V_mat[:, k] = beta_k_init / norm_k

        # ======================================================================
        # ROUND 1 BROADCAST (Stage 2): Consensus-Augmented Weighted Spectral Superset
        # ======================================================================
        sqrt_w = np.sqrt(w_vec)                       # unit vector \tilde{w} in R^K
        A_w = V_mat * sqrt_w[np.newaxis, :]           # [sqrt(w_1) v_1, ..., sqrt(w_K) v_K]

        # Consensus projection score (immune to heterogeneous singular-vector hijacking)
        consensus_vec = A_w @ sqrt_w                  # sum_k w_k v_k
        q_scores = consensus_vec ** 2

        # Orthogonal subspace singular directions up to r_max - 1 above noise threshold
        if self.r_max > 1 and K > 2:
            A_perp = A_w - np.outer(consensus_vec, sqrt_w)
            U_perp, s_perp, _ = np.linalg.svd(A_perp, full_matrices=False)
            # Noise floor calibrated to normalized direction perturbation
            noise_floor = np.sqrt(np.log(max(p_global_scale, 3)) / max(n_min, 1))
            n_extra = min(self.r_max - 1, s_perp.size)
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

        # Short-circuit if superset is empty
        if m_tilde == 0:
            z_marg = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
            return DSHPResult(
                S_g_superset=S_g_superset,
                S_g_hat=np.empty(0, dtype=int),
                U_hat=np.empty(0, dtype=int),
                beta_g_hat=np.zeros(p, dtype=float),
                delta_hats=[b.copy() for b in beta_inits],
                beta_k_hats=[b.copy() for b in beta_inits],
                cov_ind=np.empty((0, 0), dtype=float),
                se_ind=np.empty(0, dtype=float),
                cov_clu=np.empty((0, 0), dtype=float) if donor_ids_list is not None else None,
                se_clu=np.empty(0, dtype=float) if donor_ids_list is not None else None,
                ci_ind=np.empty((0, 2), dtype=float),
                ci_clu=np.empty((0, 2), dtype=float) if donor_ids_list is not None else None,
                scb_crit_ind=z_marg,
                scb_ind=np.empty((0, 2), dtype=float),
                scb_crit_clu=z_marg if donor_ids_list is not None else None,
                scb_clu=np.empty((0, 2), dtype=float) if donor_ids_list is not None else None,
            )

        # ======================================================================
        # ROUND 2 UPLOAD (Stage 3a): Local Double-Selection FWL & Same-Round Sandwich
        # ======================================================================
        g_tilde_list: List[np.ndarray] = []
        Sigma_tilde_list: List[np.ndarray] = []
        Omega_tilde_list: List[np.ndarray] = []
        theta_tilde_mat = np.zeros((K, m_tilde), dtype=float)
        var_tilde_mat = np.zeros((K, m_tilde), dtype=float)
        nuisance_supports_ds: List[np.ndarray] = []
        donor_scores_by_center: List[Dict[str, np.ndarray]] = []

        mask_comp = np.ones(p, dtype=bool)
        mask_comp[S_g_superset] = False
        comp_indices = np.flatnonzero(mask_comp)

        for k in range(K):
            Xk = X_list[k]
            yk = y_list[k]
            nk = n_vec[k]

            # 1) Outcome selection outside superset
            S_k_Y = np.setdiff1d(supp_inits[k], S_g_superset, assume_unique=True)

            # 2) Covariate selection for each candidate m in S_g_superset on X_{k, S_g_superset^c}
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
                        c_max=self.c_max,
                        abess_mode=self.abess_mode,
                    )
                    for idx_in_comp in supp_local_x:
                        S_k_X_union.add(int(comp_indices[idx_in_comp]))

            S_k_DS = np.array(sorted(set(S_k_Y.tolist()).union(S_k_X_union)), dtype=int)

            # Reserve max(10, nk // 5) residual degrees of freedom when feasible.
            max_nuis = max(0, nk - m_tilde - max(10, nk // 5))
            if S_k_DS.size > max_nuis:
                # Prioritize S_k_Y first, then strongest marginal correlations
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
            theta_tilde_k = np.linalg.solve(
                Sigma_tilde_k + 1e-12 * np.eye(m_tilde), g_tilde_k
            ) if np.linalg.cond(Sigma_tilde_k) > 1e12 else np.linalg.solve(Sigma_tilde_k, g_tilde_k)
            e_tilde_k = y_tilde_k - X_tilde_k @ theta_tilde_k

            df_k = max(1, nk - int(S_k_DS.size) - m_tilde)
            hc_factor = (float(nk) / float(df_k)) if self.hc_type == "HC1" else 1.0

            weighted_X = X_tilde_k * (e_tilde_k[:, np.newaxis] ** 2)
            Omega_tilde_k = hc_factor * (X_tilde_k.T @ weighted_X) / float(nk)

            Sigma_inv_k = np.linalg.pinv(Sigma_tilde_k)
            cov_theta_k = (Sigma_inv_k @ Omega_tilde_k @ Sigma_inv_k) / float(nk)

            g_tilde_list.append(g_tilde_k)
            Sigma_tilde_list.append(Sigma_tilde_k)
            Omega_tilde_list.append(Omega_tilde_k)
            theta_tilde_mat[k, :] = theta_tilde_k
            var_tilde_mat[k, :] = np.maximum(np.diag(cov_theta_k), 1e-14)

            if donor_ids_list is not None:
                d_dict: Dict[str, np.ndarray] = {}
                sqrt_hc = np.sqrt(hc_factor)
                row_scores = sqrt_hc * X_tilde_k * e_tilde_k[:, np.newaxis]
                for i_row, raw_id in enumerate(donor_ids_list[k]):
                    token = hash_donor_id(str(raw_id)) if hash_donors else str(raw_id)
                    if token in d_dict:
                        d_dict[token] = d_dict[token] + row_scores[i_row]
                    else:
                        d_dict[token] = row_scores[i_row].copy()
                donor_scores_by_center.append(d_dict)

        # ======================================================================
        # SERVER (Stage 3b): Three-State Variational GIC/BIC & Exact FWL Schur Complement
        # ======================================================================
        if self.ic_type == "gic":
            psi_N = np.log(max(N, 3)) * np.log(max(np.log(max(N, 3)), np.e))
        else:
            psi_N = np.log(max(N, 3))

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

            # Three-state variational model selection criterion:
            # M_1 (equal nonzero) beats M_0 (zero) iff Z_m^2 > psi_N,
            # and M_1 beats M_2 (unconstrained heterogeneous) iff Q_m <= (K - 1) * psi_N
            if (Q_m <= (K - 1) * psi_N) and ((Z_m ** 2) > psi_N):
                keep_local_pos.append(m_pos)
            else:
                drop_local_pos.append(m_pos)

        I1 = np.array(keep_local_pos, dtype=int)
        I2 = np.array(drop_local_pos, dtype=int)
        S_g_hat = S_g_superset[I1]
        U_hat = S_g_superset[I2]
        s_g_hat = int(S_g_hat.size)

        beta_g_hat = np.zeros(p, dtype=float)
        rng = np.random.default_rng(self.random_state)

        if s_g_hat > 0:
            Sigma_agg = np.zeros((s_g_hat, s_g_hat), dtype=float)
            g_agg = np.zeros(s_g_hat, dtype=float)
            Omega_ind = np.zeros((s_g_hat, s_g_hat), dtype=float)
            L_list: List[np.ndarray] = []

            for k in range(K):
                Sig_k = Sigma_tilde_list[k]
                gk = g_tilde_list[k]
                Omg_k = Omega_tilde_list[k]

                # Build exact FWL Schur complement transformation matrix L_k in R^{m_tilde x s_g_hat}
                L_k = np.zeros((m_tilde, s_g_hat), dtype=float)
                L_k[I1, :] = np.eye(s_g_hat, dtype=float)
                if I2.size > 0:
                    Sig_22 = Sig_k[np.ix_(I2, I2)]
                    Sig_21 = Sig_k[np.ix_(I2, I1)]
                    L_k[I2, :] = -_safe_solve(Sig_22, Sig_21)

                L_list.append(L_k)

                # Exact finite-sample FWL Schur complement summaries (Proposition 1)
                Sig_k_1given2 = L_k.T @ Sig_k @ L_k
                g_k_1given2 = L_k.T @ gk
                Omg_k_1given2 = L_k.T @ Omg_k @ L_k

                Sigma_agg += w_vec[k] * Sig_k_1given2
                g_agg += w_vec[k] * g_k_1given2
                Omega_ind += w_vec[k] * Omg_k_1given2

            Sigma_agg_inv = _safe_solve(Sigma_agg, np.eye(s_g_hat))
            beta_g_sub = Sigma_agg_inv @ g_agg
            beta_g_hat[S_g_hat] = beta_g_sub

            cov_ind = (Sigma_agg_inv @ Omega_ind @ Sigma_agg_inv) / float(N)
            se_ind = np.sqrt(np.maximum(np.diag(cov_ind), 1e-16))
            z_crit = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
            ci_ind = np.column_stack([beta_g_sub - z_crit * se_ind, beta_g_sub + z_crit * se_ind])
            scb_crit_ind, scb_ind = self._compute_scb(beta_g_sub, cov_ind, rng)

            # Optional Donor-Clustered Sandwich Covariance (zero extra communication via L_k^T)
            cov_clu = None
            se_clu = None
            ci_clu = None
            scb_crit_clu = None
            scb_clu = None
            if donor_ids_list is not None:
                agg_donor_scores: Dict[str, np.ndarray] = {}
                for k in range(K):
                    Lk_T = L_list[k].T
                    for token, psi_tilde_dk in donor_scores_by_center[k].items():
                        psi_hat_dk = Lk_T @ psi_tilde_dk
                        if token in agg_donor_scores:
                            agg_donor_scores[token] = agg_donor_scores[token] + psi_hat_dk
                        else:
                            agg_donor_scores[token] = psi_hat_dk
                D = len(agg_donor_scores)
                clu_df_factor = float(D) / max(float(D - 1), 1.0)
                Omega_clu = np.zeros((s_g_hat, s_g_hat), dtype=float)
                for psi_d in agg_donor_scores.values():
                    Omega_clu += np.outer(psi_d, psi_d)
                Omega_clu = clu_df_factor * Omega_clu / float(N)
                cov_clu = (Sigma_agg_inv @ Omega_clu @ Sigma_agg_inv) / float(N)
                se_clu = np.sqrt(np.maximum(np.diag(cov_clu), 1e-16))
                ci_clu = np.column_stack([beta_g_sub - z_crit * se_clu, beta_g_sub + z_crit * se_clu])
                scb_crit_clu, scb_clu = self._compute_scb(beta_g_sub, cov_clu, rng)
        else:
            cov_ind = np.empty((0, 0), dtype=float)
            se_ind = np.empty(0, dtype=float)
            ci_ind = np.empty((0, 2), dtype=float)
            scb_crit_ind = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
            scb_ind = np.empty((0, 2), dtype=float)
            cov_clu = np.empty((0, 0), dtype=float) if donor_ids_list is not None else None
            se_clu = np.empty(0, dtype=float) if donor_ids_list is not None else None
            ci_clu = np.empty((0, 2), dtype=float) if donor_ids_list is not None else None
            scb_crit_clu = scb_crit_ind if donor_ids_list is not None else None
            scb_clu = np.empty((0, 2), dtype=float) if donor_ids_list is not None else None

        # ======================================================================
        # STAGE 4 (Client Parallel): Local Tuning-Free L0-GIC Deviation Refinement
        # ======================================================================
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
                s_max_d = self.s_max if self.s_max is not None else min(
                    delta_cand_idx.size, max(2, min(35, n_vec[k] // 5))
                )
                delta_sub, _ = fit_abess_gic(
                    Xk[:, delta_cand_idx],
                    resid_g_k,
                    p_global_scale=p_global_scale,
                    s_max=s_max_d,
                    c_max=self.c_max,
                    abess_mode=self.abess_mode,
                )
                delta_k[delta_cand_idx] = delta_sub
            delta_hats.append(delta_k)
            # Disjoint support construction enforces delta_{k, S_g_hat} == 0 identically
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
            cov_clu=cov_clu,
            se_clu=se_clu,
            ci_ind=ci_ind,
            ci_clu=ci_clu,
            scb_crit_ind=scb_crit_ind,
            scb_ind=scb_ind,
            scb_crit_clu=scb_crit_clu,
            scb_clu=scb_clu,
            Q_stats=Q_stats,
            Q_pvals=Q_pvals,
            Z_stats=Z_stats,
            local_theta_tilde=local_theta_dict,
            local_se_tilde=local_se_dict,
            nuisance_supports_ds=nuisance_supports_ds,
        )


# ------------------------------------------------------------------------------
# Proposition 1 Unit Test: Finite-Sample 100% Algebraic FWL Schur Identity
# ------------------------------------------------------------------------------
def verify_fwl_schur_identity(seed: int = 42) -> Dict[str, float]:
    """
    Numerically verify Proposition 1:
    Server-side Schur complement reconstruction on Stage 3a summaries is
    100% algebraically identical (to machine precision ~1e-14) to re-running
    local FWL projection on S_{k,d}^{DS} U U_hat at every client.
    """
    rng = np.random.default_rng(seed)
    K, p = 5, 40
    n_vec = [120, 160, 210, 145, 190]
    N = sum(n_vec)

    S_tilde = np.array([1, 4, 9, 15, 22, 30], dtype=int)
    I1 = np.array([0, 2, 4], dtype=int)   # S_g_hat = [1, 9, 22]
    I2 = np.array([1, 3, 5], dtype=int)   # U_hat   = [4, 15, 30]
    S_g_hat = S_tilde[I1]
    U_hat = S_tilde[I2]

    X_list, y_list, S_ds_list, donors_list = [], [], [], []
    donor_pool = [f"GTEX-{1000 + d}" for d in range(260)]
    for k, nk in enumerate(n_vec):
        Xk = rng.normal(size=(nk, p))
        yk = Xk[:, 1] * 1.2 - Xk[:, 9] * 0.8 + Xk[:, 4] * (0.5 * (k + 1)) + rng.normal(scale=1.1, size=nk)
        # Stage 3a only selects nuisance variables outside S_tilde (see code 8.py).
        S_ds_k = np.array([2, 7, 11, 24 + k], dtype=int)
        assert not np.intersect1d(S_ds_k, S_tilde).size
        d_k = rng.choice(donor_pool, size=nk, replace=False).tolist()
        X_list.append(Xk)
        y_list.append(yk)
        S_ds_list.append(S_ds_k)
        donors_list.append(d_k)

    # Path A: 2-Round Server Schur Complement Reconstruction
    Sig_agg_A = np.zeros((3, 3))
    g_agg_A = np.zeros(3)
    Omg_ind_A = np.zeros((3, 3))
    donor_A: Dict[str, np.ndarray] = {}

    # Path B: Hypothetical 3-Round Client Re-projection onto S_{k,d}^{DS} U U_hat
    Sig_agg_B = np.zeros((3, 3))
    g_agg_B = np.zeros(3)
    Omg_ind_B = np.zeros((3, 3))
    donor_B: Dict[str, np.ndarray] = {}

    for k, nk in enumerate(n_vec):
        wk = nk / float(N)
        # --- Path A ---
        X_tilde, y_tilde = residualize_against_nuisance(X_list[k][:, S_tilde], y_list[k], X_list[k][:, S_ds_list[k]])
        Sig_tilde = (X_tilde.T @ X_tilde) / nk
        g_tilde = (X_tilde.T @ y_tilde) / nk
        theta_tilde = np.linalg.solve(Sig_tilde, g_tilde)
        e_tilde = y_tilde - X_tilde @ theta_tilde
        df_A = nk - S_ds_list[k].size - S_tilde.size
        hc_A = nk / float(df_A)
        Omg_tilde = hc_A * (X_tilde.T @ (X_tilde * (e_tilde[:, None] ** 2))) / nk

        L_k = np.zeros((S_tilde.size, S_g_hat.size))
        L_k[I1, :] = np.eye(S_g_hat.size)
        L_k[I2, :] = -np.linalg.solve(Sig_tilde[np.ix_(I2, I2)], Sig_tilde[np.ix_(I2, I1)])

        Sig_agg_A += wk * (L_k.T @ Sig_tilde @ L_k)
        g_agg_A += wk * (L_k.T @ g_tilde)
        Omg_ind_A += wk * (L_k.T @ Omg_tilde @ L_k)
        for i_row, did in enumerate(donors_list[k]):
            psi_tilde = np.sqrt(hc_A) * X_tilde[i_row] * e_tilde[i_row]
            donor_A[did] = donor_A.get(did, np.zeros(3)) + (L_k.T @ psi_tilde)

        # --- Path B (Direct local projection of S_{k,d}^{DS} U U_hat) ---
        S_check = np.union1d(S_ds_list[k], U_hat)
        X_check, y_check = residualize_against_nuisance(X_list[k][:, S_g_hat], y_list[k], X_list[k][:, S_check])
        Sig_check = (X_check.T @ X_check) / nk
        g_check = (X_check.T @ y_check) / nk
        theta_check = np.linalg.solve(Sig_check, g_check)
        e_check = y_check - X_check @ theta_check
        df_B = nk - S_check.size - S_g_hat.size
        hc_B = nk / float(df_B)
        Omg_check = hc_B * (X_check.T @ (X_check * (e_check[:, None] ** 2))) / nk

        Sig_agg_B += wk * Sig_check
        g_agg_B += wk * g_check
        Omg_ind_B += wk * Omg_check
        for i_row, did in enumerate(donors_list[k]):
            psi_check = np.sqrt(hc_B) * X_check[i_row] * e_check[i_row]
            donor_B[did] = donor_B.get(did, np.zeros(3)) + psi_check

    beta_A = np.linalg.solve(Sig_agg_A, g_agg_A)
    beta_B = np.linalg.solve(Sig_agg_B, g_agg_B)
    Omg_clu_A = sum(np.outer(v, v) for v in donor_A.values()) / N
    Omg_clu_B = sum(np.outer(v, v) for v in donor_B.values()) / N

    return {
        "max_diff_Sigma_agg": float(np.max(np.abs(Sig_agg_A - Sig_agg_B))),
        "max_diff_g_agg": float(np.max(np.abs(g_agg_A - g_agg_B))),
        "max_diff_beta_g": float(np.max(np.abs(beta_A - beta_B))),
        "max_diff_Omega_HC1": float(np.max(np.abs(Omg_ind_A - Omg_ind_B))),
        "max_diff_Omega_Clustered": float(np.max(np.abs(Omg_clu_A - Omg_clu_B))),
    }


# ------------------------------------------------------------------------------
# Reference Baselines for Methodological Stress Tests
# ------------------------------------------------------------------------------
def _soft_threshold_lasso(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 400, tol: float = 1e-6) -> np.ndarray:
    """Fast coordinate-descent Lasso solver minimizing (1/(2n))||y - Xb||_2^2 + lam ||b||_1."""
    n, p = X.shape
    if p == 0 or float(np.dot(y, y)) <= 1e-15:
        return np.zeros(p, dtype=float)
    if HAS_SKLEARN_LASSO and lam > 0.0:
        model = SklearnLasso(
            alpha=float(lam),
            fit_intercept=False,
            max_iter=max(int(max_iter), 10000),
            tol=float(tol),
        )
        model.fit(X, y)
        return np.asarray(model.coef_, dtype=float)
    col_norm_sq = np.sum(X * X, axis=0) / float(n)
    beta = np.zeros(p, dtype=float)
    r = y.copy()
    for _ in range(max_iter):
        max_change = 0.0
        for j in range(p):
            if col_norm_sq[j] < 1e-12:
                continue
            bj_old = beta[j]
            rho = (np.dot(X[:, j], r) / float(n)) + col_norm_sq[j] * bj_old
            if rho > lam:
                bj_new = (rho - lam) / col_norm_sq[j]
            elif rho < -lam:
                bj_new = (rho + lam) / col_norm_sq[j]
            else:
                bj_new = 0.0
            if bj_new != bj_old:
                diff = bj_new - bj_old
                r -= X[:, j] * diff
                beta[j] = bj_new
                if abs(diff) > max_change:
                    max_change = abs(diff)
        if max_change < tol:
            break
    return beta


class OldDSHP_SVD_EntryGap:
    """
    Baseline implementation of the original DSHP_1201.pdf algorithm:
      - Lasso warm-up -> normalized rank-1 SVD -> Entry-gap rule (m >= 1)
      - Single-selection FWL -> equal-weight (1/K) aggregation -> Round 3 pooled-residual HC0 sandwich
    Included specifically to benchmark failure modes in Stress Tests 1 & 2.
    """

    def __init__(self, m_g_max: int = 20, lam_const: float = 1.25, alpha: float = 0.05):
        self.m_g_max = int(m_g_max)
        self.lam_const = float(lam_const)
        self.alpha = float(alpha)

    def fit(self, X_list: Sequence[np.ndarray], y_list: Sequence[np.ndarray]) -> Dict[str, object]:
        K = len(X_list)
        p = X_list[0].shape[1]
        n_vec = np.array([Xk.shape[0] for Xk in X_list], dtype=int)
        N = int(np.sum(n_vec))

        V = np.zeros((p, K), dtype=float)
        supp_inits = []
        for k in range(K):
            lam_k = self.lam_const * np.sqrt(np.log(max(p, 3)) / float(n_vec[k]))
            b_k = _soft_threshold_lasso(X_list[k], y_list[k], lam=lam_k)
            supp_inits.append(np.flatnonzero(np.abs(b_k) > 1e-10))
            nk_norm = float(np.linalg.norm(b_k))
            if nk_norm > 1e-12:
                V[:, k] = b_k / nk_norm

        # Rank-1 SVD & Entry-gap rule (cannot select m_g = 0!)
        U, _, _ = np.linalg.svd(V / np.sqrt(K), full_matrices=False)
        q = U[:, 0] ** 2
        order = np.argsort(-q)
        q_sorted = q[order]
        m_cap = min(self.m_g_max, p - 1)
        gaps = q_sorted[:m_cap] - q_sorted[1 : m_cap + 1]
        m_hat = int(np.argmax(gaps) + 1)
        S_g_hat = np.sort(order[:m_hat])

        # Equal-weight FWL aggregation with single-selection
        Sig_agg = np.zeros((m_hat, m_hat))
        g_agg = np.zeros(m_hat)
        cache_tilde = []
        for k in range(K):
            S_kd = np.setdiff1d(supp_inits[k], S_g_hat)
            max_d = max(0, n_vec[k] - m_hat - 5)
            if S_kd.size > max_d:
                S_kd = S_kd[:max_d]
            X_nuis = X_list[k][:, S_kd] if S_kd.size > 0 else None
            Xt, yt = residualize_against_nuisance(X_list[k][:, S_g_hat], y_list[k], X_nuis)
            cache_tilde.append((Xt, yt))
            Sig_agg += (Xt.T @ Xt) / (float(n_vec[k]) * K)
            g_agg += (Xt.T @ yt) / (float(n_vec[k]) * K)

        Sig_inv = np.linalg.pinv(Sig_agg)
        beta_sub = Sig_inv @ g_agg
        beta_g = np.zeros(p)
        beta_g[S_g_hat] = beta_sub

        Omega = np.zeros((m_hat, m_hat))
        for k in range(K):
            Xt, yt = cache_tilde[k]
            eps_hat = yt - Xt @ beta_sub
            Omega += (Xt.T @ (Xt * (eps_hat[:, None] ** 2))) / (float(n_vec[k]) * K)

        cov = (Sig_inv @ Omega @ Sig_inv) / float(N)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-16))
        z_crit = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
        ci = np.column_stack([beta_sub - z_crit * se, beta_sub + z_crit * se])

        # Stage 4 Lasso deviations
        mask_c = np.ones(p, dtype=bool)
        mask_c[S_g_hat] = False
        idx_c = np.flatnonzero(mask_c)
        beta_ks = []
        for k in range(K):
            rk = y_list[k] - X_list[k][:, S_g_hat] @ beta_sub
            lam_d = self.lam_const * np.sqrt(np.log(max(p, 3)) / float(n_vec[k]))
            dk = np.zeros(p)
            if idx_c.size > 0:
                dk[idx_c] = _soft_threshold_lasso(X_list[k][:, idx_c], rk, lam=lam_d)
            beta_ks.append(beta_g + dk)

        return {
            "S_g_hat": S_g_hat,
            "beta_g_hat": beta_g,
            "beta_k_hats": beta_ks,
            "se": se,
            "ci": ci,
        }


def fit_known_support_oracle(
    X_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    S_g_true: np.ndarray,
    S_kd_true_list: Sequence[np.ndarray],
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Known-support sample-weighted pooled FWL OLS oracle with HC1 sandwich intervals."""
    K = len(X_list)
    p = X_list[0].shape[1]
    n_vec = np.array([Xk.shape[0] for Xk in X_list], dtype=int)
    N = int(np.sum(n_vec))
    w_vec = n_vec / float(N)
    S_g_true = np.sort(np.asarray(S_g_true, dtype=int))
    sg = S_g_true.size

    beta_g = np.zeros(p)
    if sg > 0:
        Sig_agg = np.zeros((sg, sg))
        g_agg = np.zeros(sg)
        Omg_agg = np.zeros((sg, sg))
        for k in range(K):
            S_kd = np.asarray(S_kd_true_list[k], dtype=int)
            X_nuis = X_list[k][:, S_kd] if S_kd.size > 0 else None
            Xt, yt = residualize_against_nuisance(X_list[k][:, S_g_true], y_list[k], X_nuis)
            Sig_k = (Xt.T @ Xt) / float(n_vec[k])
            gk = (Xt.T @ yt) / float(n_vec[k])
            th_k = _safe_solve(Sig_k, gk)
            ek = yt - Xt @ th_k
            hc = float(n_vec[k]) / max(1.0, float(n_vec[k] - S_kd.size - sg))
            Omg_k = hc * (Xt.T @ (Xt * (ek[:, None] ** 2))) / float(n_vec[k])
            Sig_agg += w_vec[k] * Sig_k
            g_agg += w_vec[k] * gk
            Omg_agg += w_vec[k] * Omg_k

        Sig_inv = _safe_solve(Sig_agg, np.eye(sg))
        beta_sub = Sig_inv @ g_agg
        beta_g[S_g_true] = beta_sub
        cov = (Sig_inv @ Omg_agg @ Sig_inv) / float(N)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-16))
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        ci = np.column_stack([beta_sub - z_crit * se, beta_sub + z_crit * se])
    else:
        se = np.empty(0)
        ci = np.empty((0, 2))

    beta_ks = []
    for k in range(K):
        rk = y_list[k] - (X_list[k][:, S_g_true] @ beta_g[S_g_true] if sg > 0 else 0.0)
        dk = np.zeros(p)
        S_kd = np.asarray(S_kd_true_list[k], dtype=int)
        if S_kd.size > 0:
            coef_d, _, _ = _ols_fit_subset(X_list[k], rk, S_kd)
            dk[S_kd] = coef_d
        beta_ks.append(beta_g + dk)

    return {"S_g_hat": S_g_true, "beta_g_hat": beta_g, "beta_k_hats": beta_ks, "se": se, "ci": ci}


if __name__ == "__main__":
    diffs = verify_fwl_schur_identity()
    print("Proposition 1 Exact Algebraic FWL Schur Identity Check:")
    for k_name, val in diffs.items():
        print(f"  {k_name:28s} = {val:.3e}")
