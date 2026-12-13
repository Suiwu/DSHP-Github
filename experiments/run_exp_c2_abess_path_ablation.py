#!/usr/bin/env python3
"""
Exp C2: Single-Factor ABESS Path Ablation (warm vs cold_single vs best_of_two)
        & R abess 0.4.8 (fit.intercept=FALSE/TRUE, warm.start=TRUE/FALSE) Cross-Language Check

Evaluates abess_mode in {"warm", "cold_single", "best_of_two"} strictly on
dshp/ across:
  1. GTEx MOFA (use_mofa=True, n_factors=0, S=100 donor splits, seed=2126, dual scale)
  2. GTEx Screened (use_mofa=False, n_factors=3, S=100 donor splits, seed=2126, dual scale)
  3. GTEx Top10 (load_real_ucsc_xena_gtex, n_factors=3, S=100 donor splits, seed=2126, dual scale)
  4. Stress Test 1 (K=15, n_k=220, p=1000, rho=0.4, heteroskedastic=True, R=200 paired datasets)
  5. R abess 0.4.8 cross-language verification: fit.intercept=FALSE vs TRUE and warm/cold/best_of_two
     vs Python abess 0.4.7 on synthetic (uncentered + centered) and real GTEx Lung fixtures.

Uses 16 worker processes with single-threaded BLAS per worker.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import gc
import json
import subprocess
import sys
import tempfile
import time
import multiprocessing as mp
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_DIR = PKG_ROOT / "dshp"
sys.path.insert(0, str(UNIFIED_DIR))

from dshp_core import DSHP, _ols_fit_subset, fit_abess_gic  # noqa: E402
from dshp_gtex_pipeline import (  # noqa: E402
    LeakageFreeTissuePreprocessor,
    load_real_ucsc_xena_gtex,
    load_screened_gtex_dir,
)
from dshp_stress_tests import make_ar1_chol, support_f1  # noqa: E402

GTEX_DATA_DIR = Path(os.environ.get("DSHP_GTEX_DIR", str(PKG_ROOT / "external_data" / "GTEx")))
OUT_DATA_DIR = PKG_ROOT / "results"
OUT_LOG_DIR = PKG_ROOT / "logs"
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)

ABESS_MODES = ("warm", "cold_single", "best_of_two")
N_SPLITS_GTEX = 100
SPLIT_SEED = 2126
ST1_REPS = 200
ST1_K = 15
ST1_NK = 220
ST1_P = 1000
ST1_RHO = 0.4
ST1_SEED = 202601
N_WORKERS = 16

# Globals populated before fork for copy-on-write worker access
_G_DS = None
_G_PERMS = None
_G_NFAC = 0
_G_DSNAME = ""
_G_PRED_NAMES: List[str] = []
_G_ST1_LCHOL = None


def _compute_gic(X: np.ndarray, y: np.ndarray, supp: np.ndarray, p_global_scale: int) -> float:
    n = X.shape[0]
    _, _, rss = _ols_fit_subset(X, y, supp)
    pen = float(np.log(max(p_global_scale, 3)) * np.log(max(np.log(max(n, 3)), np.e)))
    return float(n * np.log(max(rss / n, 1e-15)) + supp.size * pen)


def _stage1_gic_and_local_betas(
    X_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
) -> Dict[str, Tuple[float, List[np.ndarray]]]:
    """
    Compute Stage 1 local betas and exact OLS-GIC for warm, cold_single, and best_of_two
    without redundant refits (best_of_two strictly takes the lower OLS-GIC per center).
    """
    K = len(X_list)
    p = X_list[0].shape[1]
    p_global = p * K
    betas = {m: [] for m in ABESS_MODES}
    gics = {m: [] for m in ABESS_MODES}

    for k in range(K):
        Xk, yk = X_list[k], y_list[k]
        s_max_k = min(p, max(2, min(35, Xk.shape[0] // 5)))
        bw, sw = fit_abess_gic(Xk, yk, p_global_scale=p_global, s_max=s_max_k, c_max=2, abess_mode="warm")
        gw = _compute_gic(Xk, yk, sw, p_global)

        bc, sc = fit_abess_gic(Xk, yk, p_global_scale=p_global, s_max=s_max_k, c_max=2, abess_mode="cold_single")
        gc_val = _compute_gic(Xk, yk, sc, p_global)

        betas["warm"].append(bw)
        gics["warm"].append(gw)
        betas["cold_single"].append(bc)
        gics["cold_single"].append(gc_val)
        if gc_val < gw:
            betas["best_of_two"].append(bc)
            gics["best_of_two"].append(gc_val)
        else:
            betas["best_of_two"].append(bw)
            gics["best_of_two"].append(gw)

    return {m: (float(np.mean(gics[m])), betas[m]) for m in ABESS_MODES}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    return float(len(a & b) / len(u)) if u else 1.0


def _nadeau_bengio_paired_t(diffs: np.ndarray, test_frac: float = 0.2) -> Tuple[float, float, float]:
    """Nadeau-Bengio (2003) variance-corrected paired t-test for repeated train/test splits."""
    d = np.asarray(diffs, dtype=float)
    S = d.size
    mean_d = float(np.mean(d))
    if S < 2:
        return mean_d, np.nan, np.nan
    var_d = float(np.var(d, ddof=1))
    if var_d <= 1e-24:
        return mean_d, 0.0, 1.0
    factor = (1.0 / S) + (test_frac / (1.0 - test_frac))
    se_nb = float(np.sqrt(factor * var_d))
    t_nb = mean_d / se_nb
    p_nb = float(2.0 * stats.t.sf(abs(t_nb), df=S - 1))
    return mean_d, t_nb, p_nb


def _gtex_split_worker(s_idx: int) -> List[Dict[str, object]]:
    tissues, raw_mats, donor_lists, genes, resp_idx = _G_DS
    K = len(tissues)
    perm_donors = _G_PERMS[s_idx]
    n_train_d = int(round(0.80 * len(perm_donors)))
    train_donor_set = set(perm_donors[:n_train_d].tolist())

    X_tr_list, y_tr_list = [], []
    X_te_list, y_te_list = [], []
    scale_list = []

    for k in range(K):
        is_tr = np.array([d in train_donor_set for d in donor_lists[k]], dtype=bool)
        is_te = ~is_tr
        prep_k = LeakageFreeTissuePreprocessor(n_factors=_G_NFAC)
        X_tr_k, y_tr_k = prep_k.fit_transform(raw_mats[k][is_tr], resp_col_idx=resp_idx)
        X_te_k, y_te_k = prep_k.transform(raw_mats[k][is_te], resp_col_idx=resp_idx)
        X_tr_list.append(X_tr_k)
        y_tr_list.append(y_tr_k)
        X_te_list.append(X_te_k)
        y_te_list.append(y_te_k)
        scale_list.append(float(prep_k.sd_raw_[resp_idx] * prep_k.y_sd_))

    n_te_total = int(sum(y.size for y in y_te_list))
    s1_info = _stage1_gic_and_local_betas(X_tr_list, y_tr_list)

    out_rows: List[Dict[str, object]] = []
    for mode in ABESS_MODES:
        t_start = time.monotonic()
        fit_d = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=2026 + s_idx, abess_mode=mode).fit(
            X_tr_list, y_tr_list
        )
        fit_time = time.monotonic() - t_start

        sse_std = sae_std = sse_inp = sae_inp = 0.0
        loc_sse_std = loc_sse_inp = 0.0
        s1_gic_mean, loc_betas = s1_info[mode]

        for k in range(K):
            err_d = y_te_list[k] - X_te_list[k] @ fit_d.beta_k_hats[k]
            sc = scale_list[k]
            sse_std += float(np.dot(err_d, err_d))
            sae_std += float(np.sum(np.abs(err_d)))
            sse_inp += float((sc ** 2) * np.dot(err_d, err_d))
            sae_inp += float(sc * np.sum(np.abs(err_d)))

            err_l = y_te_list[k] - X_te_list[k] @ loc_betas[k]
            loc_sse_std += float(np.dot(err_l, err_l))
            loc_sse_inp += float((sc ** 2) * np.dot(err_l, err_l))

        sg_sorted = sorted(int(j) for j in fit_d.S_g_hat.tolist())
        sg_genes = "|".join(_G_PRED_NAMES[j] for j in sg_sorted)

        out_rows.append({
            "dataset": _G_DSNAME,
            "abess_mode": mode,
            "rep": s_idx,
            "test_n": n_te_total,
            "s1_gic_mean": s1_gic_mean,
            "n_superset": int(fit_d.S_g_superset.size),
            "n_common": len(sg_sorted),
            "empty_sg": int(len(sg_sorted) == 0),
            "common_genes": sg_genes,
            "dshp_mse_std": sse_std / n_te_total,
            "dshp_mae_std": sae_std / n_te_total,
            "dshp_mse_input": sse_inp / n_te_total,
            "dshp_mae_input": sae_inp / n_te_total,
            "local_mse_std": loc_sse_std / n_te_total,
            "local_mse_input": loc_sse_inp / n_te_total,
            "fit_time_sec": fit_time,
        })
    return out_rows


def _run_gtex_dataset(
    ds_name: str,
    dataset: Tuple,
    n_factors: int,
    log,
) -> Tuple[pd.DataFrame, List[Dict[str, object]], List[Dict[str, object]]]:
    global _G_DS, _G_PERMS, _G_NFAC, _G_DSNAME, _G_PRED_NAMES
    t_ds = time.monotonic()
    tissues, raw_mats, donor_lists, genes, resp_idx = dataset
    K = len(tissues)
    pred_names = [g for idx, g in enumerate(genes) if idx != resp_idx]
    donors_all = sorted({d for dl in donor_lists for d in dl})
    rng = np.random.default_rng(SPLIT_SEED)
    perms = [rng.permutation(donors_all) for _ in range(N_SPLITS_GTEX)]

    log(f"\n--- [{ds_name}] K={K}, N={sum(m.shape[0] for m in raw_mats)}, D={len(donors_all)}, p={len(pred_names)}, n_factors={n_factors} ---")

    # 1) Full-sample run for all 3 modes
    X_full, y_full = [], []
    for k in range(K):
        prep = LeakageFreeTissuePreprocessor(n_factors=n_factors)
        Xk, yk = prep.fit_transform(raw_mats[k], resp_col_idx=resp_idx)
        X_full.append(Xk)
        y_full.append(yk)

    s1_full = _stage1_gic_and_local_betas(X_full, y_full)
    full_fits = {}
    full_times = {}
    full_sets: Dict[str, set] = {}

    for mode in ABESS_MODES:
        tf0 = time.monotonic()
        res_f = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=2026, abess_mode=mode).fit(
            X_full, y_full, donor_ids_list=donor_lists, hash_donors=True
        )
        full_times[mode] = time.monotonic() - tf0
        full_fits[mode] = res_f
        full_sets[mode] = {pred_names[int(j)] for j in res_f.S_g_hat.tolist()}
        log(
            f"  [Full {mode:11s}] S1_GIC={s1_full[mode][0]:.2f} | |T|={res_f.S_g_superset.size:2d} | "
            f"|S_g|={res_f.S_g_hat.size} ({sorted(full_sets[mode])}) | time={full_times[mode]:.2f}s"
        )

    # 2) Parallel 100 donor-grouped splits
    _G_DS = dataset
    _G_PERMS = perms
    _G_NFAC = n_factors
    _G_DSNAME = ds_name
    _G_PRED_NAMES = pred_names

    raw_rows: List[Dict[str, object]] = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for done_i, rows_s in enumerate(pool.imap_unordered(_gtex_split_worker, range(N_SPLITS_GTEX)), 1):
            raw_rows.extend(rows_s)
            if done_i % 25 == 0 or done_i == N_SPLITS_GTEX:
                log(f"  [{ds_name}] Splits {done_i}/{N_SPLITS_GTEX} done ({time.monotonic() - t_ds:.1f}s)")

    df_ds = pd.DataFrame(raw_rows).sort_values(["abess_mode", "rep"]).reset_index(drop=True)

    # Compute per-split gene sets and Jaccard/match metrics
    split_sets: Dict[str, List[set]] = {}
    for mode in ABESS_MODES:
        sub = df_ds[df_ds["abess_mode"] == mode].sort_values("rep")
        split_sets[mode] = [set(g.split("|")) if g else set() for g in sub["common_genes"].tolist()]

    # Attach jaccard_vs_full and jaccard_vs_warm to raw df
    j_full_col, ex_full_col, j_warm_col, ex_warm_col = [], [], [], []
    for _, r in df_ds.iterrows():
        m = r["abess_mode"]
        s_i = int(r["rep"])
        cur_set = split_sets[m][s_i]
        f_set = full_sets[m]
        w_set = split_sets["warm"][s_i]
        j_full_col.append(_jaccard(cur_set, f_set))
        ex_full_col.append(int(cur_set == f_set))
        j_warm_col.append(_jaccard(cur_set, w_set))
        ex_warm_col.append(int(cur_set == w_set))
    df_ds["jaccard_vs_full"] = j_full_col
    df_ds["exact_match_full"] = ex_full_col
    df_ds["jaccard_vs_warm"] = j_warm_col
    df_ds["exact_match_warm"] = ex_warm_col

    # Summary & gene frequency rows
    warm_sub = df_ds[df_ds["abess_mode"] == "warm"].sort_values("rep")
    warm_mse_std = warm_sub["dshp_mse_std"].values
    warm_mse_inp = warm_sub["dshp_mse_input"].values

    summary_rows: List[Dict[str, object]] = []
    gene_rows: List[Dict[str, object]] = []

    for mode in ABESS_MODES:
        sub = df_ds[df_ds["abess_mode"] == mode].sort_values("rep")
        sets_m = split_sets[mode]
        # Pairwise Jaccard across all C(100, 2) pairs
        pw_j = []
        for i in range(len(sets_m)):
            for j in range(i + 1, len(sets_m)):
                pw_j.append(_jaccard(sets_m[i], sets_m[j]))
        pw_j_mean = float(np.mean(pw_j))

        # Nadeau-Bengio vs warm
        diff_std = sub["dshp_mse_std"].values - warm_mse_std
        diff_inp = sub["dshp_mse_input"].values - warm_mse_inp
        if mode == "warm":
            nb_d_std, nb_t_std, nb_p_std = 0.0, np.nan, np.nan
            nb_d_inp, nb_t_inp, nb_p_inp = 0.0, np.nan, np.nan
            wins_inp = ties_inp = losses_inp = 0
        else:
            nb_d_std, nb_t_std, nb_p_std = _nadeau_bengio_paired_t(diff_std)
            nb_d_inp, nb_t_inp, nb_p_inp = _nadeau_bengio_paired_t(diff_inp)
            wins_inp = int(np.sum(diff_inp < -1e-12))
            ties_inp = int(np.sum(np.abs(diff_inp) <= 1e-12))
            losses_inp = int(np.sum(diff_inp > 1e-12))

        res_f = full_fits[mode]
        summary_rows.append({
            "dataset": ds_name,
            "abess_mode": mode,
            "n_reps": N_SPLITS_GTEX,
            "full_s1_gic_mean": s1_full[mode][0],
            "split_s1_gic_mean": float(sub["s1_gic_mean"].mean()),
            "full_n_superset": int(res_f.S_g_superset.size),
            "full_n_common": int(res_f.S_g_hat.size),
            "full_common_genes": "|".join(sorted(full_sets[mode])),
            "full_fit_time_sec": full_times[mode],
            "split_mean_n_common": float(sub["n_common"].mean()),
            "split_empty_rate": float(sub["empty_sg"].mean()),
            "split_exact_match_full_rate": float(sub["exact_match_full"].mean()),
            "split_mean_jaccard_vs_full": float(sub["jaccard_vs_full"].mean()),
            "split_mean_pairwise_jaccard": pw_j_mean,
            "split_exact_match_vs_warm_rate": float(sub["exact_match_warm"].mean()),
            "split_mean_jaccard_vs_warm": float(sub["jaccard_vs_warm"].mean()),
            "dshp_mse_std_mean": float(sub["dshp_mse_std"].mean()),
            "dshp_mse_std_median": float(sub["dshp_mse_std"].median()),
            "dshp_mse_std_p95": float(np.quantile(sub["dshp_mse_std"], 0.95)),
            "dshp_mae_std_mean": float(sub["dshp_mae_std"].mean()),
            "dshp_mse_input_mean": float(sub["dshp_mse_input"].mean()),
            "dshp_mse_input_median": float(sub["dshp_mse_input"].median()),
            "dshp_mse_input_p95": float(np.quantile(sub["dshp_mse_input"], 0.95)),
            "dshp_mae_input_mean": float(sub["dshp_mae_input"].mean()),
            "local_mse_std_mean": float(sub["local_mse_std"].mean()),
            "local_mse_input_mean": float(sub["local_mse_input"].mean()),
            "nb_diff_std_vs_warm": nb_d_std,
            "nb_t_std_vs_warm": nb_t_std,
            "nb_p_std_vs_warm": nb_p_std,
            "nb_diff_input_vs_warm": nb_d_inp,
            "nb_t_input_vs_warm": nb_t_inp,
            "nb_p_input_vs_warm": nb_p_inp,
            "wins_input_vs_warm": wins_inp,
            "ties_input_vs_warm": ties_inp,
            "losses_input_vs_warm": losses_inp,
            "split_fit_time_mean_sec": float(sub["fit_time_sec"].mean()),
            "split_fit_time_total_cpu_sec": float(sub["fit_time_sec"].sum()),
        })

        # Gene-level table
        cnt = Counter()
        for s_set in sets_m:
            for g in s_set:
                cnt[g] += 1
        all_genes_m = sorted(set(cnt.keys()) | full_sets[mode], key=lambda g: (-cnt[g], g))
        sg_pos_map = {pred_names[int(j)]: (pos, int(j)) for pos, j in enumerate(res_f.S_g_hat.tolist())}
        for g in all_genes_m:
            in_full = g in sg_pos_map
            if in_full:
                pos, jc = sg_pos_map[g]
                b_g = float(res_f.beta_g_hat[jc])
                se_i = float(res_f.se_ind[pos])
                se_c = float(res_f.se_clu[pos])
                q_v = float(res_f.Q_stats[jc])
                qp_v = float(res_f.Q_pvals[jc])
            else:
                b_g = se_i = se_c = q_v = qp_v = np.nan
            gene_rows.append({
                "dataset": ds_name,
                "abess_mode": mode,
                "gene": g,
                "in_full_sg": int(in_full),
                "split_count": int(cnt[g]),
                "split_freq": float(cnt[g] / N_SPLITS_GTEX),
                "full_beta_g": b_g,
                "full_se_ind": se_i,
                "full_se_clu": se_c,
                "full_Q": q_v,
                "full_Q_pval": qp_v,
            })

    _G_DS = None
    _G_PERMS = None
    gc.collect()
    return df_ds, summary_rows, gene_rows


def _st1_worker(rep_idx: int) -> List[Dict[str, object]]:
    rng = np.random.default_rng(ST1_SEED + rep_idx * 1009)
    L_chol = _G_ST1_LCHOL
    S_g_true = np.array([0, 1, 2, 3], dtype=int)
    beta_g_true = np.zeros(ST1_P, dtype=float)
    beta_g_true[S_g_true] = np.array([1.2, -1.0, 1.0, -0.9])
    adv_coords = np.array([4, 5, 6], dtype=int)
    adv_profiles = np.vstack([
        np.linspace(0.60, 1.80, ST1_K),
        np.linspace(1.75, 0.55, ST1_K),
        0.65 + 1.15 * ((np.arange(ST1_K) % 3) / 2.0),
    ])

    X_list, y_list, beta_k_trues = [], [], []
    for k in range(ST1_K):
        Xk = rng.standard_normal((ST1_NK, ST1_P)) @ L_chol.T
        delta_k = np.zeros(ST1_P, dtype=float)
        delta_k[adv_coords] = adv_profiles[:, k]
        for j_extra in range(7, 15):
            if rng.uniform() < 0.30:
                delta_k[j_extra] = rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.1)
        beta_k = beta_g_true + delta_k
        sigma_k = 0.85 + 0.35 * (k / max(ST1_K - 1, 1))
        sd_vec = sigma_k * np.sqrt(1.0 + 0.6 * (Xk[:, 0] ** 2))
        yk = Xk @ beta_k + rng.normal(scale=sd_vec)
        X_list.append(Xk)
        y_list.append(yk)
        beta_k_trues.append(beta_k)

    denom_full = float(np.mean([np.linalg.norm(bk) for bk in beta_k_trues]))
    denom_comm = float(np.linalg.norm(beta_g_true))
    s1_info = _stage1_gic_and_local_betas(X_list, y_list)

    warm_sg = None
    rows: List[Dict[str, object]] = []
    for mode in ABESS_MODES:
        t0 = time.monotonic()
        res = DSHP(r_max=2, ic_type="bic", hc_type="HC1", random_state=ST1_SEED + rep_idx, abess_mode=mode).fit(
            X_list, y_list
        )
        dt = time.monotonic() - t0
        f1, fp, fn = support_f1(res.S_g_hat, S_g_true)
        exact = int(fp == 0 and fn == 0)
        full_l2 = float(np.mean([np.linalg.norm(bh - bt) for bh, bt in zip(res.beta_k_hats, beta_k_trues)]) / denom_full)
        comm_l2 = float(np.linalg.norm(res.beta_g_hat - beta_g_true) / denom_comm)

        cov_flags = []
        scb_ok = True
        for j_true in S_g_true:
            pos = np.flatnonzero(res.S_g_hat == j_true)
            if pos.size == 1:
                p0 = int(pos[0])
                cov_flags.append(float(res.ci_ind[p0, 0] <= beta_g_true[j_true] <= res.ci_ind[p0, 1]))
                if not (res.scb_ind[p0, 0] <= beta_g_true[j_true] <= res.scb_ind[p0, 1]):
                    scb_ok = False
            else:
                cov_flags.append(0.0)
                scb_ok = False

        sg_set = set(res.S_g_hat.tolist())
        if mode == "warm":
            warm_sg = sg_set

        rows.append({
            "dataset": "ST1_p1000",
            "abess_mode": mode,
            "rep": rep_idx,
            "s1_gic_mean": s1_info[mode][0],
            "n_superset": int(res.S_g_superset.size),
            "n_common": int(res.S_g_hat.size),
            "sg_f1": f1,
            "exact_recovery": exact,
            "fp": fp,
            "fn": fn,
            "full_l2": full_l2,
            "comm_l2": comm_l2,
            "cov_marg": float(np.mean(cov_flags)),
            "cov_scb": float(scb_ok),
            "exact_match_warm": int(sg_set == warm_sg),
            "jaccard_vs_warm": _jaccard(sg_set, warm_sg),
            "fit_time_sec": dt,
        })
    return rows


def _run_r_abess_crosscheck(log) -> List[Dict[str, object]]:
    """
    Compare R abess 0.4.8 (fit.intercept=FALSE vs TRUE; warm/cold_single/best_of_two)
    against Python abess 0.4.7 on:
      (A) Uncentered multi-center fixture (X shifted by +2.5, true no-intercept model)
      (B) Centered multi-center fixture (K=5, n_k=140, p=200, rho=0.5)
      (C) Real GTEx Lung slice (n=288, top-500 highest-variance genes, standardized)
    """
    log("\n--- [R abess 0.4.8 Cross-Language Verification] ---")
    home = os.environ.get("HOME", str(Path.home()))
    rscript_bin = f"{home}/anaconda3/envs/bio/bin/Rscript"
    r_libs_extra = f"/usr/local/lib/R/library:{home}/R/x86_64-pc-linux-gnu-library/4.3"

    r_rows: List[Dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="exp_c2_rcheck_") as tmpdir:
        tmp = Path(tmpdir)

        # Fixture A (uncentered) & Fixture B (centered)
        rng = np.random.default_rng(20260202)
        L200 = make_ar1_chol(200, rho=0.5)
        L80 = make_ar1_chol(80, rho=0.4)
        fixtures = []

        # A: Uncentered X (mean +2.5), true model y = X beta + eps (no intercept)
        Xa_list, ya_list = [], []
        for k in range(4):
            Xk = rng.standard_normal((120, 80)) @ L80.T + 2.5
            bk = np.zeros(80)
            bk[[0, 1, 2]] = [1.2, -1.0, 0.9]
            bk[5 + k] = 0.8 * (1 if k % 2 == 0 else -1)
            yk = Xk @ bk + rng.standard_normal(120)
            Xa_list.append(Xk)
            ya_list.append(yk)
        fixtures.append(("R_check_uncentered_K4_p80", Xa_list, ya_list))

        # B: Centered multi-center K=5, n_k=140, p=200
        Xb_list, yb_list = [], []
        for k in range(5):
            Xk = rng.standard_normal((140, 200)) @ L200.T
            Xk -= Xk.mean(axis=0, keepdims=True)
            bk = np.zeros(200)
            bk[[0, 1, 2, 3]] = [1.1, -0.9, 0.85, -1.0]
            bk[4 + k] = 1.0
            yk = Xk @ bk + rng.standard_normal(140)
            yk -= yk.mean()
            Xb_list.append(Xk)
            yb_list.append(yk)
        fixtures.append(("R_check_centered_K5_p200", Xb_list, yb_list))

        # C: Real GTEx Lung slice (n=288, top-500 highest-variance predictors, standardized)
        tissues, mats, _, _, resp_idx = load_screened_gtex_dir(str(GTEX_DATA_DIR), use_mofa=False)
        lung_idx = tissues.index("Lung")
        prep = LeakageFreeTissuePreprocessor(n_factors=3)
        X_lung, y_lung = prep.fit_transform(mats[lung_idx], resp_col_idx=resp_idx)
        # Pick 500 predictors most marginally correlated + top variance (deterministic slice)
        top500 = np.argsort(-np.abs(X_lung.T @ y_lung))[:500]
        top500 = np.sort(top500)
        X_lung500 = X_lung[:, top500]

        # Save all CSVs for R
        meta = {}
        for fname, Xl, yl in fixtures:
            fpaths = []
            for k, (Xk, yk) in enumerate(zip(Xl, yl)):
                xp = tmp / f"{fname}_X_{k}.csv"
                yp = tmp / f"{fname}_y_{k}.csv"
                np.savetxt(xp, Xk, delimiter=",")
                np.savetxt(yp, yk, delimiter=",")
                fpaths.append((str(xp), str(yp)))
            meta[fname] = fpaths

        lung_xp = tmp / "lung500_X.csv"
        lung_yp = tmp / "lung500_y.csv"
        np.savetxt(lung_xp, X_lung500, delimiter=",")
        np.savetxt(lung_yp, y_lung, delimiter=",")

        r_out_json = tmp / "r_results.json"
        r_script = tmp / "run_check.R"
        r_code = f'''
extra <- strsplit(Sys.getenv("DSHP_R_LIBS_EXTRA"), ":")[[1]]
extra <- extra[nzchar(extra) & dir.exists(extra)]
if (length(extra) > 0) .libPaths(c(.libPaths(), extra))
source("{UNIFIED_DIR / 'dshp_core_and_experiments.R'}")
cat("R_VERSION=", R.version.string, "ABESS_VER=", as.character(packageVersion("abess")), "HAS_ABESS=", HAS_ABESS_PKG, "\\n")

# Legacy buggy version with fit.intercept = TRUE for direct contrast
fit_abess_gic_r_intercept_true <- function(X, y, p_global_scale, s_max = NULL, c_max = 2L, warm_flag = TRUE) {{
  n <- nrow(X); p <- ncol(X)
  if (is.null(s_max)) s_max <- min(p, max(1L, min(35L, floor(n / 5))))
  pen_param <- log(max(p_global_scale, 3)) * log(max(log(max(n, 3)), exp(1)))
  rss0 <- sum(y^2); best_beta <- rep(0.0, p); best_supp <- integer(0)
  best_gic <- n * log(max(rss0 / n, 1e-15))
  col_scales <- sqrt(colSums(X^2) / max(n, 1L))
  valid_cols <- which(col_scales > 1e-12)
  s_max_v <- min(s_max, length(valid_cols))
  ab_fit <- abess::abess(
    x = X[, valid_cols, drop = FALSE], y = y, family = "gaussian",
    tune.path = "sequence", support.size = 0:s_max_v,
    c.max = c_max, normalize = 0,
    fit.intercept = TRUE, warm.start = warm_flag
  )
  beta_mat <- as.matrix(ab_fit$beta)
  for (col_i in seq_len(ncol(beta_mat))) {{
    supp <- valid_cols[which(abs(beta_mat[, col_i]) > 1e-12)]
    ols_s <- ols_subset_r(X, y, supp)
    gic_val <- n * log(max(ols_s$rss / n, 1e-15)) + length(supp) * pen_param
    if (gic_val < best_gic) {{
      best_gic <- gic_val; best_supp <- supp
      best_beta <- rep(0.0, p)
      if (length(supp) > 0L) best_beta[supp] <- ols_s$coef
    }}
  }}
  list(beta = best_beta, supp = sort(best_supp))
}}

load_pair <- function(prefix, K) {{
  Xl <- vector("list", K); yl <- vector("list", K)
  for (k in seq_len(K)) {{
    Xl[[k]] <- as.matrix(read.csv(sprintf("%s_X_%d.csv", prefix, k - 1L), header = FALSE))
    yl[[k]] <- as.numeric(read.csv(sprintf("%s_y_%d.csv", prefix, k - 1L), header = FALSE)[[1]])
  }}
  list(X = Xl, y = yl)
}}

res_lines <- c()
for (cfg in list(list(name="R_check_uncentered_K4_p80", K=4L), list(name="R_check_centered_K5_p200", K=5L))) {{
  dat <- load_pair(file.path("{tmp}", cfg$name), cfg$K)
  for (m in c("warm", "cold_single", "best_of_two")) {{
    fit <- dshp_fit(dat$X, dat$y, abess_mode = m)
    sg0 <- paste(fit$S_g_hat - 1L, collapse = ";")
    bg <- paste(sprintf("%.12g", fit$beta_g_hat), collapse = ";")
    res_lines <- c(res_lines, paste(cfg$name, m, "fit_intercept_FALSE", sg0, bg, sep = "\\t"))
  }}
  # Single-center Stage 1 comparison: fit.intercept=TRUE vs FALSE on center 1
  p_glob <- ncol(dat$X[[1]]) * cfg$K
  f_false <- fit_abess_gic_r(dat$X[[1]], dat$y[[1]], p_global_scale = p_glob, abess_mode = "warm")
  f_true  <- fit_abess_gic_r_intercept_true(dat$X[[1]], dat$y[[1]], p_global_scale = p_glob, warm_flag = TRUE)
  res_lines <- c(res_lines, paste(cfg$name, "s1_center0_warm", "fit_intercept_FALSE",
                                  paste(f_false$supp - 1L, collapse = ";"),
                                  paste(sprintf("%.12g", f_false$beta), collapse = ";"), sep = "\\t"))
  res_lines <- c(res_lines, paste(cfg$name, "s1_center0_warm", "fit_intercept_TRUE",
                                  paste(f_true$supp - 1L, collapse = ";"),
                                  paste(sprintf("%.12g", f_true$beta), collapse = ";"), sep = "\\t"))
}}

# Real GTEx Lung top-500 slice
X_lung <- as.matrix(read.csv("{lung_xp}", header = FALSE))
y_lung <- as.numeric(read.csv("{lung_yp}", header = FALSE)[[1]])
p_glob_lung <- ncol(X_lung) * 10L
for (m in c("warm", "cold_single", "best_of_two")) {{
  fl <- fit_abess_gic_r(X_lung, y_lung, p_global_scale = p_glob_lung, abess_mode = m)
  res_lines <- c(res_lines, paste("R_check_GTEx_Lung500", m, "fit_intercept_FALSE",
                                  paste(fl$supp - 1L, collapse = ";"),
                                  paste(sprintf("%.12g", fl$beta), collapse = ";"), sep = "\\t"))
}}
fl_t <- fit_abess_gic_r_intercept_true(X_lung, y_lung, p_global_scale = p_glob_lung, warm_flag = TRUE)
res_lines <- c(res_lines, paste("R_check_GTEx_Lung500", "warm", "fit_intercept_TRUE",
                                paste(fl_t$supp - 1L, collapse = ";"),
                                paste(sprintf("%.12g", fl_t$beta), collapse = ";"), sep = "\\t"))

writeLines(res_lines, "{r_out_json}")
'''
        r_script.write_text(r_code, encoding="utf-8")
        env = os.environ.copy()
        env["DSHP_R_LIBS_EXTRA"] = r_libs_extra
        proc = subprocess.run([rscript_bin, str(r_script)], env=env, capture_output=True, text=True, check=True)
        for line in proc.stdout.strip().splitlines():
            log("  " + line)

        # Parse R outputs and compare against Python
        r_parsed = {}
        for line in r_out_json.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            ds_k, m_k, ic_k, sg_s, bg_s = parts
            supp = np.array([int(x) for x in sg_s.split(";") if x != ""], dtype=int)
            beta = np.array([float(x) for x in bg_s.split(";") if x != ""], dtype=float)
            r_parsed[(ds_k, m_k, ic_k)] = (supp, beta)

        # Compare multi-center DSHP and Stage 1 center 0
        for fname, Xl, yl in fixtures:
            K_f = len(Xl)
            p_f = Xl[0].shape[1]
            for m in ABESS_MODES:
                py_fit = DSHP(r_max=2, ic_type="bic", hc_type="HC1", abess_mode=m).fit(Xl, yl)
                r_supp, r_beta = r_parsed[(fname, m, "fit_intercept_FALSE")]
                py_supp = np.sort(py_fit.S_g_hat)
                max_diff = float(np.max(np.abs(py_fit.beta_g_hat - r_beta)))
                supp_match = int(np.array_equal(py_supp, np.sort(r_supp)))
                log(f"  [{fname:26s} | {m:11s} | fit.int=FALSE] supp_match={supp_match} | max|Py-R|={max_diff:.3e} | Py={py_supp.tolist()} R={r_supp.tolist()}")
                r_rows.append({
                    "dataset": f"R_abess048_{fname}",
                    "abess_mode": f"{m}_fitIntFALSE",
                    "n_reps": 1,
                    "full_n_common": int(r_supp.size),
                    "full_common_genes": "|".join(map(str, r_supp.tolist())),
                    "r_py_supp_match": supp_match,
                    "r_py_max_beta_diff": max_diff,
                })

            # Stage 1 center 0: fit.intercept=FALSE vs TRUE against Python
            py_b0, py_s0 = fit_abess_gic(Xl[0], yl[0], p_global_scale=p_f * K_f, abess_mode="warm")
            for ic_tag in ("fit_intercept_FALSE", "fit_intercept_TRUE"):
                r_s0, r_b0 = r_parsed[(fname, "s1_center0_warm", ic_tag)]
                max_d0 = float(np.max(np.abs(py_b0 - r_b0)))
                sm0 = int(np.array_equal(np.sort(py_s0), np.sort(r_s0)))
                log(f"  [{fname:26s} | S1_c0 warm  | {ic_tag:19s}] supp_match={sm0} | max|Py-R|={max_d0:.3e} | Py={py_s0.tolist()} R={r_s0.tolist()}")
                r_rows.append({
                    "dataset": f"R_abess048_{fname}_S1c0",
                    "abess_mode": f"warm_{ic_tag}",
                    "n_reps": 1,
                    "full_n_common": int(r_s0.size),
                    "full_common_genes": "|".join(map(str, r_s0.tolist())),
                    "r_py_supp_match": sm0,
                    "r_py_max_beta_diff": max_d0,
                })

        # Real GTEx Lung500 slice
        p_gl = X_lung500.shape[1] * 10
        for m in ABESS_MODES:
            py_bl, py_sl = fit_abess_gic(X_lung500, y_lung, p_global_scale=p_gl, abess_mode=m)
            py_gic = _compute_gic(X_lung500, y_lung, py_sl, p_gl)
            r_sl, r_bl = r_parsed[("R_check_GTEx_Lung500", m, "fit_intercept_FALSE")]
            r_gic = _compute_gic(X_lung500, y_lung, r_sl, p_gl)
            max_dl = float(np.max(np.abs(py_bl - r_bl)))
            sml = int(np.array_equal(np.sort(py_sl), np.sort(r_sl)))
            jacc = _jaccard(set(py_sl.tolist()), set(r_sl.tolist()))
            log(f"  [GTEx_Lung500              | {m:11s} | fit.int=FALSE] supp_match={sml} jacc={jacc:.3f} | Py_GIC={py_gic:.2f} R_GIC={r_gic:.2f} | max|Py-R|={max_dl:.3e}")
            r_rows.append({
                "dataset": "R_abess048_GTEx_Lung500",
                "abess_mode": f"{m}_fitIntFALSE",
                "n_reps": 1,
                "full_s1_gic_mean": r_gic,
                "full_n_common": int(r_sl.size),
                "r_py_supp_match": sml,
                "r_py_jaccard": jacc,
                "r_py_max_beta_diff": max_dl,
            })

        py_bl_w, py_sl_w = fit_abess_gic(X_lung500, y_lung, p_global_scale=p_gl, abess_mode="warm")
        r_slt, r_blt = r_parsed[("R_check_GTEx_Lung500", "warm", "fit_intercept_TRUE")]
        r_gict = _compute_gic(X_lung500, y_lung, r_slt, p_gl)
        max_dlt = float(np.max(np.abs(py_bl_w - r_blt)))
        smlt = int(np.array_equal(np.sort(py_sl_w), np.sort(r_slt)))
        jacct = _jaccard(set(py_sl_w.tolist()), set(r_slt.tolist()))
        log(f"  [GTEx_Lung500              | warm        | fit.int=TRUE ] supp_match={smlt} jacc={jacct:.3f} | R_GIC={r_gict:.2f} | max|Py-R|={max_dlt:.3e}")
        r_rows.append({
            "dataset": "R_abess048_GTEx_Lung500",
            "abess_mode": "warm_fitIntTRUE",
            "n_reps": 1,
            "full_s1_gic_mean": r_gict,
            "full_n_common": int(r_slt.size),
            "r_py_supp_match": smlt,
            "r_py_jaccard": jacct,
            "r_py_max_beta_diff": max_dlt,
        })

    return r_rows


def main() -> None:
    global _G_ST1_LCHOL
    t0 = time.monotonic()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    all_raw_dfs: List[pd.DataFrame] = []
    all_summary_rows: List[Dict[str, object]] = []
    all_gene_rows: List[Dict[str, object]] = []

    # 1) R abess 0.4.8 Cross-Language Verification (fast, ~5s)
    r_rows = _run_r_abess_crosscheck(log)
    all_summary_rows.extend(r_rows)

    # 2) ST1 (p=1000, R=200) across 3 abess_modes
    log(f"\n--- [ST1_p1000] K={ST1_K}, n_k={ST1_NK}, p={ST1_P}, rho={ST1_RHO}, R={ST1_REPS} ---")
    t_st1 = time.monotonic()
    _G_ST1_LCHOL = make_ar1_chol(ST1_P, rho=ST1_RHO)
    st1_rows: List[Dict[str, object]] = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for done_i, rlist in enumerate(pool.imap_unordered(_st1_worker, range(ST1_REPS)), 1):
            st1_rows.extend(rlist)
            if done_i % 50 == 0 or done_i == ST1_REPS:
                log(f"  [ST1_p1000] Completed {done_i}/{ST1_REPS} ({time.monotonic() - t_st1:.1f}s)")
    df_st1 = pd.DataFrame(st1_rows).sort_values(["abess_mode", "rep"]).reset_index(drop=True)
    all_raw_dfs.append(df_st1)

    for mode in ABESS_MODES:
        sub = df_st1[df_st1["abess_mode"] == mode]
        all_summary_rows.append({
            "dataset": "ST1_p1000",
            "abess_mode": mode,
            "n_reps": ST1_REPS,
            "split_s1_gic_mean": float(sub["s1_gic_mean"].mean()),
            "split_mean_n_common": float(sub["n_common"].mean()),
            "split_exact_match_vs_warm_rate": float(sub["exact_match_warm"].mean()),
            "split_mean_jaccard_vs_warm": float(sub["jaccard_vs_warm"].mean()),
            "st1_sg_f1": float(sub["sg_f1"].mean()),
            "st1_exact_recovery": float(sub["exact_recovery"].mean()),
            "st1_fp": float(sub["fp"].mean()),
            "st1_fn": float(sub["fn"].mean()),
            "st1_full_l2": float(sub["full_l2"].mean()),
            "st1_comm_l2": float(sub["comm_l2"].mean()),
            "st1_cov_marg": float(sub["cov_marg"].mean()),
            "st1_cov_scb": float(sub["cov_scb"].mean()),
            "split_fit_time_mean_sec": float(sub["fit_time_sec"].mean()),
            "split_fit_time_total_cpu_sec": float(sub["fit_time_sec"].sum()),
        })
        log(
            f"  [ST1 {mode:11s}] Exact={sub['exact_recovery'].mean():.3f} | F1={sub['sg_f1'].mean():.4f} | "
            f"Full_L2={sub['full_l2'].mean():.5f} | S1_GIC={sub['s1_gic_mean'].mean():.2f} | "
            f"MatchWarm={sub['exact_match_warm'].mean():.3f} | time={sub['fit_time_sec'].mean():.3f}s"
        )

    # 3) GTEx MOFA (f=0, S=100)
    ds_mofa = load_screened_gtex_dir(str(GTEX_DATA_DIR), response_gene="GNG7", use_mofa=True)
    df_mofa, sum_mofa, gen_mofa = _run_gtex_dataset("GTEx_MOFA_f0", ds_mofa, n_factors=0, log=log)
    all_raw_dfs.append(df_mofa)
    all_summary_rows.extend(sum_mofa)
    all_gene_rows.extend(gen_mofa)
    del ds_mofa
    gc.collect()

    # 4) GTEx Screened (f=3, S=100)
    ds_scr = load_screened_gtex_dir(str(GTEX_DATA_DIR), response_gene="GNG7", use_mofa=False)
    df_scr, sum_scr, gen_scr = _run_gtex_dataset("GTEx_Screened_f3", ds_scr, n_factors=3, log=log)
    all_raw_dfs.append(df_scr)
    all_summary_rows.extend(sum_scr)
    all_gene_rows.extend(gen_scr)
    del ds_scr
    gc.collect()

    # 5) GTEx Top10 (f=3, S=100)
    ds_top = load_real_ucsc_xena_gtex(
        str(GTEX_DATA_DIR / "genetype_screened.csv"),
        str(GTEX_DATA_DIR / "phenotype_aligned.csv"),
        response_gene="ENSG00000176533.12",
    )
    df_top, sum_top, gen_top = _run_gtex_dataset("GTEx_Top10_f3", ds_top, n_factors=3, log=log)
    all_raw_dfs.append(df_top)
    all_summary_rows.extend(sum_top)
    all_gene_rows.extend(gen_top)
    del ds_top
    gc.collect()

    # Save all 3 required CSVs
    df_raw_all = pd.concat(all_raw_dfs, ignore_index=True)
    df_sum_all = pd.DataFrame(all_summary_rows)
    df_gen_all = pd.DataFrame(all_gene_rows)

    raw_path = OUT_DATA_DIR / "exp_c2_abess_path_ablation_raw.csv"
    sum_path = OUT_DATA_DIR / "exp_c2_abess_path_ablation_summary.csv"
    gen_path = OUT_DATA_DIR / "exp_c2_abess_path_ablation_genes.csv"

    df_raw_all.to_csv(raw_path, index=False)
    df_sum_all.to_csv(sum_path, index=False)
    df_gen_all.to_csv(gen_path, index=False)

    log("\n=== Exp C2 GTEx Summary Table ===")
    gtex_sum = df_sum_all[df_sum_all["dataset"].str.startswith("GTEx_")]
    cols_show = [
        "dataset", "abess_mode", "full_s1_gic_mean", "split_s1_gic_mean",
        "full_n_common", "split_mean_n_common", "split_mean_jaccard_vs_full", "split_mean_pairwise_jaccard",
        "split_exact_match_vs_warm_rate",
        "dshp_mse_std_mean", "dshp_mse_input_mean", "dshp_mse_input_median", "dshp_mae_input_mean",
        "nb_diff_input_vs_warm", "nb_p_input_vs_warm", "wins_input_vs_warm", "split_fit_time_mean_sec",
    ]
    log(gtex_sum[cols_show].round(4).to_string(index=False))

    log(f"\nSaved raw: {raw_path} ({len(df_raw_all)} rows)")
    log(f"Saved summary: {sum_path} ({len(df_sum_all)} rows)")
    log(f"Saved genes: {gen_path} ({len(df_gen_all)} rows)")
    log(f"Total elapsed: {time.monotonic() - t0:.1f}s")

    (OUT_LOG_DIR / "exp_c2.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
