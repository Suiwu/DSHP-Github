#!/usr/bin/env python3
"""
Supplementary Experiments S1 & S2:
  - Exp S1: Hyperparameter & Architecture Ablation on Stress Test 1 (p=1000, R=200 per config)
            Comparing ic_type (bic vs gic), r_max (1, 2, 3), hc_type (HC1 vs HC0), c_max (2 vs 3).
  - Exp S2: Fine-Grained Approximate-Equality Phase-Transition Curve (Stress Test 3, 13 tau_N points,
            R=300 per point) comparing DSHP(bic) vs DSHP(gic) vs Local FWL.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Tuple

for env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[env_var] = "1"

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CODE_DIR = os.path.join(ROOT_DIR, "dshp")
DATA_DIR = os.path.join(ROOT_DIR, "results")
sys.path.insert(0, CODE_DIR)

from dshp_core import DSHP
from dshp_stress_tests import make_ar1_chol, support_f1

_G_L_CHOL: np.ndarray | None = None
_G_PARAMS: dict = {}


# ==============================================================================
# EXP S1: Hyperparameter & Architecture Ablation at p=1000 (R=200)
# ==============================================================================
ABLATION_CONFIGS = [
    {"config": "BIC_r2_HC1_c2 (default)", "ic_type": "bic", "r_max": 2, "hc_type": "HC1", "c_max": 2},
    {"config": "GIC_r2_HC1_c2",           "ic_type": "gic", "r_max": 2, "hc_type": "HC1", "c_max": 2},
    {"config": "BIC_r1_HC1_c2",           "ic_type": "bic", "r_max": 1, "hc_type": "HC1", "c_max": 2},
    {"config": "GIC_r1_HC1_c2",           "ic_type": "gic", "r_max": 1, "hc_type": "HC1", "c_max": 2},
    {"config": "BIC_r3_HC1_c2",           "ic_type": "bic", "r_max": 3, "hc_type": "HC1", "c_max": 2},
    {"config": "BIC_r2_HC0_c2",           "ic_type": "bic", "r_max": 2, "hc_type": "HC0", "c_max": 2},
    {"config": "GIC_r2_HC1_c3",           "ic_type": "gic", "r_max": 2, "hc_type": "HC1", "c_max": 3},
]


def _worker_s1(task: Tuple[int, np.random.SeedSequence]) -> List[dict]:
    r, ss = task
    rng = np.random.default_rng(ss)
    L_chol = _G_L_CHOL
    K = _G_PARAMS["K"]
    n_per_center = _G_PARAMS["n_per_center"]
    p = _G_PARAMS["p"]
    seed = _G_PARAMS["seed"]
    S_g_true = _G_PARAMS["S_g_true"]
    beta_g_true = _G_PARAMS["beta_g_true"]
    adv_coords = _G_PARAMS["adv_coords"]
    adv_profiles = _G_PARAMS["adv_profiles"]

    X_list, y_list, beta_k_trues = [], [], []
    for k in range(K):
        Xk = rng.standard_normal((n_per_center, p)) @ L_chol.T
        delta_k = np.zeros(p)
        delta_k[adv_coords] = adv_profiles[:, k]
        for j_extra in range(7, 15):
            if rng.uniform() < 0.30:
                delta_k[j_extra] = rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.1)
        beta_k = beta_g_true + delta_k
        sigma_k = 0.85 + 0.35 * (k / max(K - 1, 1))
        sd_vec = sigma_k * np.sqrt(1.0 + 0.6 * (Xk[:, 0] ** 2))
        yk = Xk @ beta_k + rng.normal(scale=sd_vec)
        X_list.append(Xk)
        y_list.append(yk)
        beta_k_trues.append(beta_k)

    denom_full = float(np.mean([np.linalg.norm(bk) for bk in beta_k_trues]))
    denom_comm = float(np.linalg.norm(beta_g_true))

    rows = []
    for cfg in ABLATION_CONFIGS:
        fit = DSHP(
            r_max=cfg["r_max"],
            c_max=cfg["c_max"],
            ic_type=cfg["ic_type"],
            hc_type=cfg["hc_type"],
            random_state=seed + r,
        ).fit(X_list, y_list)
        f1, fp, fn = support_f1(fit.S_g_hat, S_g_true)
        full_l2 = float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(fit.beta_k_hats, beta_k_trues)]) / denom_full)
        comm_l2 = float(np.linalg.norm(fit.beta_g_hat - beta_g_true) / denom_comm)
        cov_flags, ci_lens = [], []
        scb_ok = True
        for j_true in S_g_true:
            pos = np.flatnonzero(fit.S_g_hat == j_true)
            if pos.size == 1:
                idx_p = int(pos[0])
                lo, hi = fit.ci_ind[idx_p]
                cov_flags.append(float(lo <= beta_g_true[j_true] <= hi))
                ci_lens.append(float(hi - lo))
                slo, shi = fit.scb_ind[idx_p]
                if not (slo <= beta_g_true[j_true] <= shi):
                    scb_ok = False
            else:
                cov_flags.append(0.0)
                scb_ok = False
        rows.append({
            "rep": r,
            "config": cfg["config"],
            "ic_type": cfg["ic_type"],
            "r_max": cfg["r_max"],
            "hc_type": cfg["hc_type"],
            "c_max": cfg["c_max"],
            "superset_size": int(fit.S_g_superset.size),
            "rejected_size": int(fit.U_hat.size),
            "f1": f1, "fp": fp, "fn": fn,
            "exact": float(fp == 0 and fn == 0),
            "full_l2": full_l2, "comm_l2": comm_l2,
            "cov_marg": float(np.mean(cov_flags)),
            "ci_len_sum": float(np.sum(ci_lens)),
            "ci_len_cnt": len(ci_lens),
            "cov_scb": float(scb_ok),
        })
    return rows


def run_exp_s1(reps: int = 200, p: int = 1000, n_workers: int = 32) -> Tuple[pd.DataFrame, pd.DataFrame]:
    global _G_L_CHOL, _G_PARAMS
    K, n_per_center, rho, seed = 15, 220, 0.4, 202611
    S_g_true = np.array([0, 1, 2, 3], dtype=int)
    beta_g_true = np.zeros(p)
    beta_g_true[S_g_true] = np.array([1.2, -1.0, 1.0, -0.9])
    adv_coords = np.array([4, 5, 6], dtype=int)
    adv_profiles = np.vstack([
        np.linspace(0.60, 1.80, K),
        np.linspace(1.75, 0.55, K),
        0.65 + 1.15 * ((np.arange(K) % 3) / 2.0),
    ])
    _G_L_CHOL = make_ar1_chol(p, rho=rho)
    _G_PARAMS = {
        "K": K, "n_per_center": n_per_center, "p": p, "seed": seed,
        "S_g_true": S_g_true, "beta_g_true": beta_g_true,
        "adv_coords": adv_coords, "adv_profiles": adv_profiles,
    }
    tasks = list(enumerate(np.random.SeedSequence(seed).spawn(reps)))
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        nested = pool.map(_worker_s1, tasks)

    raw_df = pd.DataFrame([row for sub in nested for row in sub])
    sum_rows = []
    for cfg in ABLATION_CONFIGS:
        sub = raw_df[raw_df["config"] == cfg["config"]]
        ci_len = float(sub["ci_len_sum"].sum() / max(sub["ci_len_cnt"].sum(), 1))
        sum_rows.append({
            "Config": cfg["config"],
            "reps": reps, "p": p,
            "Superset_mean": float(sub["superset_size"].mean()),
            "Rejected_mean": float(sub["rejected_size"].mean()),
            "Sg_F1_mean": float(sub["f1"].mean()),
            "FP_mean": float(sub["fp"].mean()),
            "FN_mean": float(sub["fn"].mean()),
            "Exact_Recovery": float(sub["exact"].mean()),
            "Full_L2_mean": float(sub["full_l2"].mean()),
            "Comm_L2_mean": float(sub["comm_l2"].mean()),
            "Cov_95_Marg": float(sub["cov_marg"].mean()),
            "CI_Len_mean": ci_len,
            "Cov_95_SCB": float(sub["cov_scb"].mean()),
        })
    return raw_df, pd.DataFrame(sum_rows)


# ==============================================================================
# EXP S2: Fine-Grained Phase Transition (BIC vs GIC, 13 tau_N points, R=300)
# ==============================================================================
def _worker_s2(task: Tuple[int, int, float, np.random.SeedSequence]) -> List[dict]:
    idx_t, r, tau, ss = task
    rng = np.random.default_rng(ss)
    L_chol = _G_L_CHOL
    n_vec = _G_PARAMS["n_vec"]
    K = _G_PARAMS["K"]
    w_vec = _G_PARAMS["w_vec"]
    p = _G_PARAMS["p"]
    u_profile = _G_PARAMS["u_profile"]
    seed = _G_PARAMS["seed"]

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
    rows = []
    for ic_type in ("bic", "gic"):
        res = DSHP(r_max=2, ic_type=ic_type, hc_type="HC1", random_state=seed + idx_t * 10000 + r).fit(X_list, y_list)
        in_sg = int(0 in res.S_g_hat)
        dshp_b0 = np.array([bk_hat[0] for bk_hat in res.beta_k_hats])
        mse_dshp = float(np.sum(w_vec * ((dshp_b0 - beta_0_arr) ** 2)))
        mse_local = float(np.sum(w_vec * ((res.local_theta_tilde[0] - beta_0_arr) ** 2))) if 0 in res.local_theta_tilde else np.nan
        if in_sg:
            pos0 = int(np.flatnonzero(res.S_g_hat == 0)[0])
            lo, hi = res.ci_ind[pos0]
            cov_bar = float(lo <= 1.10 <= hi)
        else:
            cov_bar = np.nan
        rows.append({
            "tau_N": float(tau),
            "ic_type": ic_type,
            "rep": r,
            "retained": float(in_sg),
            "dshp_coord0_mse": mse_dshp,
            "local_coord0_mse": mse_local,
            "pooled_ci_cov": cov_bar,
            "Q_stat_0": float(res.Q_stats[0]) if 0 in res.Q_stats else np.nan,
        })
    return rows


def run_exp_s2(
    reps: int = 300,
    p: int = 250,
    tau_grid: Tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.30),
    n_workers: int = 32,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    global _G_L_CHOL, _G_PARAMS
    n_vec = np.array([110, 130, 150, 175, 200, 220, 245, 270, 300, 330, 355, 380], dtype=int)
    K = int(n_vec.size)
    N = int(np.sum(n_vec))
    w_vec = n_vec / float(N)
    raw_u = np.linspace(-1.0, 1.0, K)
    raw_u = raw_u - np.sum(w_vec * raw_u)
    u_profile = raw_u / np.sqrt(np.sum(w_vec * (raw_u ** 2)))
    seed = 202612

    _G_L_CHOL = make_ar1_chol(p, rho=0.3)
    _G_PARAMS = {"n_vec": n_vec, "K": K, "w_vec": w_vec, "p": p, "u_profile": u_profile, "seed": seed}

    tasks = []
    for idx_t, tau in enumerate(tau_grid):
        ss_list = np.random.SeedSequence(seed + idx_t * 100000).spawn(reps)
        for r in range(reps):
            tasks.append((idx_t, r, float(tau), ss_list[r]))

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        nested = pool.map(_worker_s2, tasks)

    raw_df = pd.DataFrame([row for sub in nested for row in sub])
    sum_rows = []
    for ic_type in ("bic", "gic"):
        for tau in tau_grid:
            sub = raw_df[(raw_df["ic_type"] == ic_type) & np.isclose(raw_df["tau_N"], float(tau))]
            loc_v = sub["local_coord0_mse"].dropna()
            cov_v = sub["pooled_ci_cov"].dropna()
            sum_rows.append({
                "ic_type": ic_type,
                "tau_N": float(tau),
                "reps": reps,
                "pool_retention_prob": float(sub["retained"].mean()),
                "dshp_coord0_mse_mean": float(sub["dshp_coord0_mse"].mean()),
                "dshp_coord0_mse_se": float(sub["dshp_coord0_mse"].std(ddof=1) / np.sqrt(len(sub))),
                "local_coord0_mse_mean": float(loc_v.mean()) if len(loc_v) > 0 else np.nan,
                "n_retained": int(len(cov_v)),
                "pooled_ci_cov_when_retained": float(cov_v.mean()) if len(cov_v) > 0 else np.nan,
                "Q_stat_0_mean": float(sub["Q_stat_0"].dropna().mean()),
            })
    return raw_df, pd.DataFrame(sum_rows)


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    n_workers = 32
    timings = {}

    print("=" * 80)
    print("[S1] Hyperparameter & Architecture Ablation (Stress Test 1, p=1000, R=200)")
    print("=" * 80)
    t0 = time.time()
    raw_s1, sum_s1 = run_exp_s1(reps=200, p=1000, n_workers=n_workers)
    raw_s1.to_csv(os.path.join(DATA_DIR, "exp_s1_ablation_p1000_raw.csv"), index=False)
    sum_s1.to_csv(os.path.join(DATA_DIR, "exp_s1_ablation_p1000_summary.csv"), index=False)
    timings["exp_s1_sec"] = time.time() - t0
    print(sum_s1.to_string(index=False))
    print(f"  Elapsed: {timings['exp_s1_sec']:.1f}s")

    print("\n" + "=" * 80)
    print("[S2] Fine-Grained Phase-Transition Curve (BIC vs GIC, 13 tau_N points, R=300)")
    print("=" * 80)
    t0 = time.time()
    raw_s2, sum_s2 = run_exp_s2(reps=300, p=250, n_workers=n_workers)
    raw_s2.to_csv(os.path.join(DATA_DIR, "exp_s2_phase_bic_gic_raw.csv"), index=False)
    sum_s2.to_csv(os.path.join(DATA_DIR, "exp_s2_phase_bic_gic_summary.csv"), index=False)
    timings["exp_s2_sec"] = time.time() - t0
    print(sum_s2.to_string(index=False))
    print(f"  Elapsed: {timings['exp_s2_sec']:.1f}s")

    with open(os.path.join(DATA_DIR, "exp_s1_s2_timings.json"), "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)
    print("\nEXP S1 & S2 COMPLETED!")


if __name__ == "__main__":
    main()
