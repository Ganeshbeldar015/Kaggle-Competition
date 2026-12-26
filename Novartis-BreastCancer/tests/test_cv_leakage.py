import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cv import build_strata, get_repeated_folds, paired_bootstrap_compare


class TestCVSetup(unittest.TestCase):
    def _mock_df(self, n: int = 200) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        return pd.DataFrame({
            "USUBJID": [f"p{i:04d}" for i in range(n)],
            "STUDYTYPE": np.full(n, 2),
            "PROGRESS": rng.integers(0, 2, size=n),
            "PROGRESSDAY": rng.uniform(100, 1500, size=n),
        })

    def test_no_overlap_and_complete_coverage(self):
        df = self._mock_df(200)
        splits = get_repeated_folds(df, n_splits=5, n_repeats=3, seed=42)
        self.assertEqual(len(splits), 3)
        for rep in splits:
            seen = []
            for tr, va in rep:
                self.assertEqual(len(set(tr).intersection(set(va))), 0)
                seen.extend(va.tolist())
            self.assertEqual(sorted(seen), list(range(len(df))))

    def test_determinism(self):
        df = self._mock_df(120)
        s1 = get_repeated_folds(df, n_splits=5, n_repeats=2, seed=42)
        s2 = get_repeated_folds(df, n_splits=5, n_repeats=2, seed=42)
        for r in range(2):
            for f in range(5):
                np.testing.assert_array_equal(s1[r][f][1], s2[r][f][1])

    def test_multi_studytype_stratification(self):
        df = self._mock_df(200)
        df.loc[:99, "STUDYTYPE"] = 1
        strata = build_strata(df)
        self.assertGreaterEqual(len(np.unique(strata)), 15)

    def test_paired_bootstrap(self):
        df = self._mock_df(200)
        t = df["PROGRESSDAY"].to_numpy()
        e = df["PROGRESS"].to_numpy()
        good = -t
        bad = t
        res = paired_bootstrap_compare(t, e, good, bad, frac=0.65, n_boot=50, seed=1)
        self.assertGreater(res["mean_diff"], 0.9)
        self.assertEqual(res["prob_a_better"], 1.0)


if __name__ == "__main__":
    unittest.main()
