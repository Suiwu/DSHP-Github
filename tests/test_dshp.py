"""Regression tests for the isolated DSHP copy. All fixtures are synthetic."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dshp"
sys.path.insert(0, str(SRC))
import dshp_core as core
import dshp_gtex_pipeline as gtex
import dshp_stress_tests as stress


def fixture():
    rng = np.random.default_rng(147)
    xs, ys, ids = [], [], []
    for k, n in enumerate([80, 104, 127, 153]):
        x = rng.normal(size=(n, 25))
        y = (1.5*x[:, 0] - 1.2*x[:, 1] + [0.7, 2.2, 0.6, 2.0][k]*x[:, 2]
             + 0.5*x[:, 5+k] + 0.3*rng.normal(size=n))
        xs.append(x)
        ys.append(y)
        ids.append([str(j) for j in range(n)])
    return xs, ys, ids


def direct_projection(fit, xs, ys, ids, hc1=True):
    """Re-fit local OLS on nuisance + rejected + common. Never use the Schur code."""
    g = fit.S_g_hat
    meaty = []
    design, response = [], []
    donors = {}
    for x, y, d, labels in zip(xs, ys, fit.nuisance_supports_ds, ids):
        z = x[:, np.union1d(d, fit.U_hat)]
        full = np.column_stack([z, x[:, g]])
        e = y - full @ np.linalg.lstsq(full, y, rcond=None)[0]
        xg = x[:, g] - z @ np.linalg.lstsq(z, x[:, g], rcond=None)[0]
        design.append(xg)
        response.append(y)
        h = len(y) / (len(y)-full.shape[1]) if hc1 else 1
        row_scores = xg * (np.sqrt(h)*e[:, None])
        meaty.append(row_scores)
        for label, row in zip(labels, row_scores):
            donors[label] = donors.get(label, 0) + row
    x_pool = np.vstack(design)
    b = np.linalg.lstsq(x_pool, np.concatenate(response), rcond=None)[0]
    inv = np.linalg.inv(x_pool.T @ x_pool)
    a = np.vstack(meaty) @ inv
    c = np.vstack(list(donors.values())) @ inv
    return b, a.T @ a, c.T @ c * (len(c)/(len(c)-1))


class CoreTests(unittest.TestCase):
    def test_fwl_many_seeds(self):
        values = [max(core.verify_fwl_schur_identity(s).values()) for s in (0, 1, 42, 2026, 202605)]
        self.assertLess(max(values), 1e-12)
        print(f"FWL max over 5 seeds and 5 quantities: {max(values):.3e}")

    def check_direct(self, **kw):
        xs, ys, ids = fixture()
        fit = core.DSHP(**kw).fit(xs, ys, ids)
        assert_array_equal(fit.S_g_hat, [0, 1])
        assert_array_equal(fit.U_hat, [2])
        assert_array_equal(np.union1d(fit.S_g_hat, fit.U_hat), fit.S_g_superset)
        for d, delta, beta in zip(fit.nuisance_supports_ds, fit.delta_hats, fit.beta_k_hats):
            self.assertFalse(np.intersect1d(d, fit.S_g_superset).size)
            assert_array_equal(delta[fit.S_g_hat], 0)
            assert_array_equal(beta, fit.beta_g_hat + delta)
        actual = [fit.beta_g_hat[fit.S_g_hat], fit.cov_ind, fit.cov_clu]
        expected = direct_projection(fit, xs, ys, ids, kw.get("hc_type", "HC1") == "HC1")
        errors = [np.max(np.abs(a-e)) for a, e in zip(actual, expected)]
        self.assertLess(max(errors), 1e-12)
        print(f"direct FWL beta/cov_ind/cov_clu errors ({kw}):", *[f"{v:.3e}" for v in errors])
        for cov, ci, band in ((fit.cov_ind, fit.ci_ind, fit.scb_ind), (fit.cov_clu, fit.ci_clu, fit.scb_clu)):
            self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(), -1e-12)
            self.assertTrue(np.all(band[:, 0] <= ci[:, 0]) and np.all(ci[:, 1] <= band[:, 1]))

    def test_direct_hc1_bic(self):
        self.check_direct()

    def test_direct_hc0_gic(self):
        self.check_direct(hc_type="HC0", ic_type="gic")

    def test_numpy_fallback_full_fit(self):
        with patch.object(core, "HAS_ABESS_CPP", False):
            self.check_direct()

    def test_hash_equivalence(self):
        xs, ys, ids = fixture()
        a = core.DSHP().fit(xs, ys, ids)
        b = core.DSHP().fit(xs, ys, ids, hash_donors=False)
        assert_allclose(a.cov_clu, b.cov_clu, rtol=0, atol=1e-15)
        assert_array_equal(a.scb_clu, b.scb_clu)
        self.assertNotEqual(core.hash_donor_id("d"), core.hash_donor_id("d", salt="other"))

    def test_empty_screen_and_zero_columns(self):
        rng = np.random.default_rng(690)
        z = np.zeros((60, 6))
        y = rng.normal(size=60)
        for native in (True, False):
            b, s = core.fit_abess_gic(z, y, 12, use_cpp_if_available=native)
            self.assertEqual(s.size, 0)
            assert_array_equal(b, 0)
            x = z.copy()
            x[:, 4] = y
            b, s = core.fit_abess_gic(x, y, 12, use_cpp_if_available=native)
            assert_array_equal(s, [4])
            assert_allclose(b[4], 1)
        out = core.DSHP().fit([z, z], [y, y], [range(60)]*2)
        self.assertEqual(out.S_g_superset.size, 0)
        self.assertEqual(out.ci_ind.shape, (0, 2))
        self.assertEqual(out.scb_clu.shape, (0, 2))
        self.assertEqual(out.cov_clu.shape, (0, 0))

    def test_empty_after_homogeneity(self):
        rng = np.random.default_rng(766)
        xs = [rng.normal(size=(100, 16)) for _ in range(4)]
        ys = [c*x[:, 0] + 0.15*rng.normal(size=len(x)) for c, x in zip((.6, 1., 1.8, 2.4), xs)]
        fit = core.DSHP().fit(xs, ys)
        assert_array_equal(fit.S_g_superset, [0])
        assert_array_equal(fit.U_hat, [0])
        self.assertEqual(fit.ci_ind.shape, (0, 2))
        self.assertIsNone(fit.cov_clu)

    def test_splicing_never_repeats_a_coordinate(self):
        x = np.column_stack([np.zeros(50), np.eye(50, 3)])
        path = core.splicing_l0_path_numpy(x, np.zeros(50), 4)
        self.assertEqual(len(path), 4)
        for size, (supp, b, rss) in enumerate(path):
            self.assertEqual(len(set(supp)), size)
            self.assertNotIn(0, supp)
            self.assertAlmostEqual(rss, np.sum((x @ b)**2))

    def test_rank_deficient_projection(self):
        x = fixture()[0][0]
        z = x[:, [0, 0, 3]]
        xt, yt = core.residualize_against_nuisance(x, x[:, 2], z)
        assert_allclose(xt, x - z @ np.linalg.lstsq(z, x, rcond=None)[0], atol=1e-12)
        assert_allclose(yt, xt[:, 2], atol=1e-12)

    def test_input_alignment(self):
        xs, ys, ids = fixture()
        with self.assertRaises(ValueError):
            core.DSHP().fit(xs[:1], ys[:1])
        with self.assertRaises(ValueError):
            core.DSHP().fit(xs, ys[:-1])
        ids[1].pop()
        with self.assertRaises(ValueError):
            core.DSHP().fit(xs, ys, ids)

    def test_f1_and_oracle(self):
        self.assertEqual(stress.support_f1([], []), (1., 0, 0))
        self.assertEqual(stress.support_f1([0, 1], [0, 2]), (0.5, 1, 1))
        xs, ys, _ = fixture()
        oracle = core.fit_known_support_oracle(xs, ys, np.array([0, 1]), [np.array([2, 5+k]) for k in range(4)])
        assert_allclose(oracle["beta_g_hat"][:2], [1.5, -1.2], atol=.06)


class PipelineTests(unittest.TestCase):
    def test_training_only_preprocessing(self):
        x = fixture()[0][0]
        prep = gtex.LeakageFreeTissuePreprocessor(n_factors=3)
        x1, y1 = prep.fit_transform(x[:60], 4)
        x2, y2 = prep.transform(x[:60], 4)
        assert_allclose(x1, x2, atol=1e-12)
        assert_allclose(y1, y2, atol=1e-12)
        before = prep.transform(x[60:], 4)[0]
        altered = x[60:].copy()
        altered[:, 4] += 1e4
        after = prep.transform(altered, 4)[0]
        assert_allclose(before, after, atol=1e-12)
        assert_allclose(prep.mean_raw_, x[:60].mean(axis=0))

    def test_csv_and_tsv_have_identical_alignment(self):
        with TemporaryDirectory(dir=ROOT) as wd:
            path = Path(wd)
            samples = ["GTEX-A-t1", "GTEX-B-t2", "GTEX-A-t2", "GTEX-C-t1"]
            meta = pd.DataFrame({"Sample": samples, "body_site": ["a", "b", "b", "a"]})
            expr = pd.DataFrame({"A": [5, 6, 7, 8], "B": [1, 2, 3, 4], "Y": [0, 1, 0, 1]}, index=samples).iloc[::-1]
            expr.to_csv(path/"e.csv")
            expr.T.to_csv(path/"e.tsv", sep="\t")
            meta.to_csv(path/"m.csv", index=False)
            meta.to_csv(path/"m.tsv", sep="\t", index=False)
            outputs = [gtex.load_real_ucsc_xena_gtex(path/f"e.{ext}", path/f"m.{ext}", "Y", 2, 2)
                       for ext in ("csv", "tsv")]
            for names, mats, ids, genes, response in outputs:
                self.assertEqual(names, ["a", "b"])
                self.assertEqual(genes, ["A", "Y"])
                self.assertEqual(response, 1)
                self.assertEqual(ids, [["GTEX-A", "GTEX-C"], ["GTEX-B", "GTEX-A"]])
                assert_array_equal(mats[0], [[5, 0], [8, 1]])
                assert_array_equal(mats[1], [[6, 1], [7, 0]])

    def test_realized_donor_split(self):
        # Encode the synthetic donor ID in the response, record the actual train/test inputs.
        data = gtex.generate_synthetic_gtex_10tissues_demo(p_predictors=24)
        tissues, mats, donors, genes, response = data
        batches = []
        original = gtex.LeakageFreeTissuePreprocessor

        class Recorder(original):
            def fit_transform(self, expr_train, resp_col_idx):
                self.train = set(expr_train[:, 0])
                return super().fit_transform(expr_train, resp_col_idx)

            def transform(self, expr_test, resp_col_idx):
                batches.append((self.train, set(expr_test[:, 0])))
                return super().transform(expr_test, resp_col_idx)

        for x, labels in zip(mats, donors):
            x[:, 0] = [int(item.split("-")[1]) for item in labels]
        with patch.object(gtex, "LeakageFreeTissuePreprocessor", Recorder):
            out = gtex.run_gtex_full_and_cv(tissues, mats, donors, genes, response, n_factors=2, n_splits=1)
        self.assertEqual(len(batches), 10)
        tr = set().union(*(a for a, _ in batches))
        te = set().union(*(b for _, b in batches))
        self.assertFalse(tr & te)
        self.assertEqual(len(tr), round(.8*len(tr | te)))
        paired = out["paired_splits"]
        self.assertEqual(len(paired), 1)
        assert_allclose(paired.Diff_vs_Local, paired.MSE_DSHP - paired.MSE_Local_ABESS)
        assert_allclose(paired.Diff_vs_Pooled, paired.MSE_DSHP - paired.MSE_Pooled_Lasso)

    def test_abess_modes_and_package_import(self):
        xs, ys, ids = fixture()
        fits = {mode: core.DSHP(abess_mode=mode).fit(xs, ys, ids)
                for mode in ("warm", "cold_single", "best_of_two")}
        for mode, fit in fits.items():
            assert_array_equal(fit.S_g_hat, [0, 1])
            assert_array_equal(fit.U_hat, [2])
            for dk in fit.delta_hats:
                assert_allclose(dk[fit.S_g_hat], 0.0, atol=0.0)
        assert_allclose(fits["warm"].beta_g_hat, fits["cold_single"].beta_g_hat, atol=1e-12)
        assert_allclose(fits["warm"].beta_g_hat, fits["best_of_two"].beta_g_hat, atol=1e-12)


if __name__ == "__main__":
    print("abess native backend available:", core.HAS_ABESS_CPP)
    unittest.main(verbosity=2)
