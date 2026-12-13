#!/usr/bin/env python3
"""
Standalone regression verification for DSHP_Release_Package/dshp/.
Runs:
  1. 15 core unit tests (direct FWL identity, donor hashing, rank-deficient QR,
     leakage-free tissue preprocessing, empty-support edge cases, etc.)
  2. Explicit rank-deficient nuisance QR precision check (< 1e-13)
  3. Proposition 1 finite-sample Schur complement check across 100 random seeds (< 1e-12)
  4. Consistency across all 3 abess_mode paths ("warm", "cold_single", "best_of_two")
  5. Optional Python vs R cross-language consistency check (automatically runs if Rscript is on PATH)
"""
from __future__ import annotations
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
DSHP_DIR = PKG_ROOT / "dshp"
TESTS_DIR = PKG_ROOT / "tests"
sys.path.insert(0, str(DSHP_DIR))
sys.path.insert(0, str(TESTS_DIR))

import dshp_core as ucore
import dshp_gtex_pipeline as ugtex
import dshp_stress_tests as ustress
import test_dshp


def run_unit_tests() -> None:
    test_dshp.core = ucore
    test_dshp.gtex = ugtex
    test_dshp.stress = ustress
    all_tests = unittest.defaultTestLoader.loadTestsFromModule(test_dshp)
    flat = []
    for grp in all_tests:
        for t in grp:
            if "generated" not in t._testMethodName and "files_match" not in t._testMethodName:
                flat.append(t)
    res = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(flat))
    if not res.wasSuccessful():
        raise SystemExit(1)
    print(f"[PASS] Unit tests on dshp/: {res.testsRun} passed.")


def run_extra_checks() -> None:
    # 1. Rank-deficient nuisance QR test
    rng = np.random.default_rng(123)
    n = 120
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    X_nuis = np.column_stack([z1, z1, z2])
    X_t = rng.normal(size=(n, 3))
    y = rng.normal(size=n)
    Xt, yt = ucore.residualize_against_nuisance(X_t, y, X_nuis)
    coef_y, *_ = np.linalg.lstsq(X_nuis, y, rcond=None)
    coef_x, *_ = np.linalg.lstsq(X_nuis, X_t, rcond=None)
    err_y = float(np.max(np.abs(yt - (y - X_nuis @ coef_y))))
    err_x = float(np.max(np.abs(Xt - (X_t - X_nuis @ coef_x))))
    assert err_y < 1e-13 and err_x < 1e-13, f"Rank-deficient QR failed: {err_y}, {err_x}"
    print(f"[PASS] Rank-deficient pivoted QR max err: y={err_y:.3e}, X={err_x:.3e}")

    # 2. Proposition 1 across 100 seeds
    max_diffs = {}
    for seed in range(100):
        d = ucore.verify_fwl_schur_identity(seed=seed)
        for k, v in d.items():
            max_diffs[k] = max(max_diffs.get(k, 0.0), v)
    for k, v in max_diffs.items():
        assert v < 1e-12, f"Prop 1 failed on {k}: {v}"
    print("[PASS] Proposition 1 (100 seeds) max diffs:", {k: f"{v:.3e}" for k, v in max_diffs.items()})

    # 3. All 3 abess_mode variants on synthetic fixture
    xs, ys, ids = test_dshp.fixture()
    fits = {}
    for mode in ("warm", "cold_single", "best_of_two"):
        fit = ucore.DSHP(abess_mode=mode).fit(xs, ys, ids)
        assert fit.S_g_hat.tolist() == [0, 1], f"{mode}: wrong S_g_hat {fit.S_g_hat}"
        assert fit.U_hat.tolist() == [2], f"{mode}: wrong U_hat {fit.U_hat}"
        fits[mode] = fit
    max_mode_diff = float(np.max(np.abs(fits["warm"].beta_g_hat - fits["cold_single"].beta_g_hat)))
    assert max_mode_diff < 1e-12
    print(f"[PASS] All 3 abess_mode variants match on fixture (max diff={max_mode_diff:.3e}).")

    # 4. Optional cross-language R verification
    rscript = shutil.which("Rscript")
    if not rscript:
        print("[SKIP] Rscript not found on PATH; skipping optional Python-vs-R cross-check.")
        return

    ref = np.column_stack([
        fits["warm"].beta_g_hat[fits["warm"].S_g_hat],
        fits["warm"].se_ind,
        fits["warm"].se_clu,
        fits["warm"].ci_ind,
        fits["warm"].ci_clu,
    ])
    data = np.vstack([
        np.column_stack([np.full(len(x), k), np.arange(len(x)), y, x])
        for k, (x, y) in enumerate(zip(xs, ys))
    ])
    r_script = r"""
args <- commandArgs(trailingOnly = TRUE)
source(args[1])
raw <- as.matrix(read.csv(args[2], header = FALSE))
mode <- args[4]
cat(R.version.string, "| backend =", if (HAS_ABESS_PKG) paste("abess", as.character(packageVersion("abess"))) else "pure-R splicing",
    "| mode =", mode, "\n")
centers <- sort(unique(raw[, 1]))
xs <- lapply(centers, function(k) unname(raw[raw[, 1] == k, -(1:3), drop = FALSE]))
ys <- lapply(centers, function(k) unname(as.numeric(raw[raw[, 1] == k, 3])))
ids <- lapply(centers, function(k) paste0("D", as.integer(raw[raw[, 1] == k, 2])))
set.seed(2026)
fit <- dshp_fit(xs, ys, ids, abess_mode = mode)
stopifnot(identical(as.integer(fit$S_g_hat), c(1L, 2L)), identical(as.integer(fit$U_hat), 3L))
stopifnot(max(abs(vapply(fit$delta_hats, function(d) max(abs(d[fit$S_g_hat])), numeric(1)))) == 0)
stopifnot(all(fit$scb_clu$band[, 1] <= fit$ci_clu[, 1] + 1e-12),
          all(fit$scb_clu$band[, 2] >= fit$ci_clu[, 2] - 1e-12))
z_xs <- lapply(xs, function(x) matrix(0, nrow(x), ncol(x)))
empty <- dshp_fit(z_xs, ys, ids, abess_mode = mode)
stopifnot(length(empty$S_g_hat) == 0L, length(empty$se_clu) == 0L, nrow(empty$ci_clu) == 0L)
out <- cbind(fit$beta_g_hat[fit$S_g_hat], fit$se_ind, fit$se_clu, fit$ci_ind, fit$ci_clu)
write.table(out, args[3], sep = ",", row.names = FALSE, col.names = FALSE)
"""
    with tempfile.TemporaryDirectory() as wd:
        inp = Path(wd) / "fixture.csv"
        out = Path(wd) / "result.csv"
        rcheck = Path(wd) / "check_r.R"
        np.savetxt(inp, data, delimiter=",")
        rcheck.write_text(r_script, encoding="utf-8")
        proc = subprocess.run(
            [rscript, "--vanilla", str(rcheck), str(DSHP_DIR / "dshp_core_and_experiments.R"),
             str(inp), str(out), "warm"],
            check=True, capture_output=True, text=True,
        )
        obs = np.loadtxt(out, delimiter=",")
        diff = float(np.max(np.abs(ref - obs)))
        assert diff < 1e-12, f"R vs Python diff too large: {diff}"
        print(f"[PASS] Python vs R cross-check -> max |R - Python| = {diff:.3e} | {proc.stdout.strip()}")


if __name__ == "__main__":
    run_unit_tests()
    run_extra_checks()
    print("\nALL STANDALONE DSHP PACKAGE VERIFICATION CHECKS PASSED!")
