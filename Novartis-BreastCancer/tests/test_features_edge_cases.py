import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import FeatureConfig, FoldPreprocessor, SUBTABLES, build_features, load_dataset
from models.cox import _efron_nll_and_grad, _prepare_sorted

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class TestFeaturesAndCox(unittest.TestCase):
    def test_cox_efron_gradient_finite_diff(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(40, 6))
        t = rng.integers(1, 10, size=40).astype(float)  # deliberate ties
        e = rng.integers(0, 2, size=40)
        e[:5] = 1
        Xs, ts, es, groups = _prepare_sorted(X, t, e)
        beta = rng.normal(scale=0.2, size=6)
        _, grad = _efron_nll_and_grad(beta, Xs, ts, es, groups, l2=0.3)

        eps = 1e-6
        num_grad = np.zeros_like(beta)
        for j in range(len(beta)):
            bp = beta.copy(); bp[j] += eps
            bm = beta.copy(); bm[j] -= eps
            fp, _ = _efron_nll_and_grad(bp, Xs, ts, es, groups, l2=0.3)
            fm, _ = _efron_nll_and_grad(bm, Xs, ts, es, groups, l2=0.3)
            num_grad[j] = (fp - fm) / (2 * eps)
        np.testing.assert_allclose(grad, num_grad, rtol=1e-5, atol=1e-6)

    def test_edge_case_empty_subtables_and_single_row(self):
        te, _ = load_dataset(DATA_DIR, "test")
        empty_subs = {name: pd.DataFrame(columns=["USUBJID"]) for name in SUBTABLES}
        cfg = FeatureConfig(
            include_clinical_core=True,
            include_longitudinal=True,
            include_prior_tx=True,
            include_meddra_summary=True,
            include_artifacts=True,
        )
        X_empty = build_features(te, empty_subs, cfg)
        self.assertEqual(len(X_empty), len(te))

        # Single-row shuffled input & FoldPreprocessor
        tr, tr_subs = load_dataset(DATA_DIR, "train")
        X_tr = build_features(tr.iloc[:60], tr_subs, cfg)
        prep = FoldPreprocessor().fit(X_tr)
        X_one = build_features(te.iloc[[3]], empty_subs, cfg)
        arr_one = prep.transform(X_one)
        self.assertEqual(arr_one.shape[0], 1)
        self.assertTrue(np.all(np.isfinite(arr_one)))

    def test_main_clinical_alignment_and_no_all_nan(self):
        tr, tr_subs = load_dataset(DATA_DIR, "train")
        cfg = FeatureConfig(
            include_clinical_core=True,
            include_longitudinal=True,
            include_prior_tx=True,
            include_meddra_summary=True,
            include_artifacts=True,
        )
        X = build_features(tr, tr_subs, cfg)
        all_na = [c for c in X.columns if X[c].isna().all()]
        self.assertEqual(all_na, [], msg=f"Unexpected all-NaN columns: {all_na}")
        np.testing.assert_allclose(X["METALOC4"].to_numpy(), tr["METALOC4"].fillna(0.0).to_numpy())
        np.testing.assert_allclose(X["THERAPY1"].to_numpy(), tr["THERAPY1"].fillna(0.0).to_numpy())
        np.testing.assert_allclose(X["SAECOUNT"].to_numpy(), tr["SAECOUNT"].fillna(0.0).to_numpy())
        np.testing.assert_allclose(
            X["STAGEINITDAY"].to_numpy(),
            pd.to_numeric(tr["STAGEINITDAY"], errors="coerce").clip(upper=0.0).to_numpy(),
            equal_nan=True,
        )
        # Shuffled row order must preserve USUBJID alignment
        tr_shuf = tr.sample(frac=1.0, random_state=7).reset_index(drop=True)
        X_shuf = build_features(tr_shuf, tr_subs, cfg)
        np.testing.assert_array_equal(X_shuf.index.to_numpy(), tr_shuf["USUBJID"].to_numpy())
        np.testing.assert_allclose(X_shuf.loc[tr["USUBJID"], "METALOC4"].to_numpy(), X["METALOC4"].to_numpy())


if __name__ == "__main__":
    unittest.main()
