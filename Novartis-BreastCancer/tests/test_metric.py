import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import domain_stratified_c_index, harrell_c_index


def naive_c_index(times, risk, events) -> float:
    n = len(times)
    concordant = 0.0
    permissible = 0
    for i in range(n):
        for j in range(i + 1, n):
            ti, tj = times[i], times[j]
            ei, ej = events[i], events[j]
            ri, rj = risk[i], risk[j]
            if ti < tj and ei == 1:
                permissible += 1
                concordant += 1.0 if ri > rj else (0.5 if ri == rj else 0.0)
            elif tj < ti and ej == 1:
                permissible += 1
                concordant += 1.0 if rj > ri else (0.5 if ri == rj else 0.0)
            elif ti == tj and ei == 1 and ej == 0:
                permissible += 1
                concordant += 1.0 if ri > rj else (0.5 if ri == rj else 0.0)
            elif ti == tj and ej == 1 and ei == 0:
                permissible += 1
                concordant += 1.0 if rj > ri else (0.5 if ri == rj else 0.0)
    return concordant / permissible


class TestHarrellCIndex(unittest.TestCase):
    def test_perfect_and_reversed(self):
        t = np.array([10.0, 20.0, 30.0, 40.0])
        e = np.array([1, 1, 1, 1])
        risk = np.array([4.0, 3.0, 2.0, 1.0])
        self.assertAlmostEqual(harrell_c_index(t, risk, e), 1.0)
        self.assertAlmostEqual(harrell_c_index(t, -risk, e), 0.0)
        self.assertAlmostEqual(harrell_c_index(t, np.zeros(4), e), 0.5)

    def test_event_time_ties_exact(self):
        # Equal-time event pairs (1,1) excluded; (1,0) included.
        t = np.array([10.0, 10.0, 10.0, 20.0])
        e = np.array([1, 1, 0, 1])
        r = np.array([5.0, 2.0, 3.0, 1.0])
        self.assertAlmostEqual(harrell_c_index(t, r, e), naive_c_index(t, r, e))

    def test_randomized_against_naive(self):
        rng = np.random.default_rng(123)
        for _ in range(50):
            n = int(rng.integers(5, 60))
            t = rng.integers(1, 8, size=n).astype(float)
            e = rng.integers(0, 2, size=n)
            if e.sum() == 0:
                e[0] = 1
            r = rng.integers(-3, 4, size=n).astype(float)
            try:
                expected = naive_c_index(t, r, e)
            except ZeroDivisionError:
                with self.assertRaises(ValueError):
                    harrell_c_index(t, r, e)
                continue
            got = harrell_c_index(t, r, e)
            self.assertAlmostEqual(got, expected, places=12)

    def test_domain_stratified_invariance_and_equal_weight(self):
        t = np.array([1, 2, 3, 4, 1, 2, 3, 4, 5, 6], dtype=float)
        e = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 0])
        r = np.array([4, 3, 2, 1, 1, 2, 3, 4, 5, 6], dtype=float)
        s = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
        base, parts = domain_stratified_c_index(t, r, e, s, return_per_stratum=True)
        self.assertAlmostEqual(base, 0.5 * (parts[1] + parts[2]), places=12)

        # Additive & strictly monotone transform per stratum must leave score invariant.
        r_shift = r.copy()
        r_shift[s == 1] = 100.0 + 3.0 * r_shift[s == 1]
        r_shift[s == 2] = np.exp(0.5 * r_shift[s == 2]) - 500.0
        shifted = domain_stratified_c_index(t, r_shift, e, s)
        self.assertAlmostEqual(base, shifted, places=12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            harrell_c_index([1.0, 2.0], [np.nan, 1.0], [1, 1])
        with self.assertRaises(ValueError):
            harrell_c_index([1.0, 2.0], [0.5, 0.1], [0, 0])
        with self.assertRaises(ValueError):
            harrell_c_index([1.0, 2.0], [0.5, 0.1], [2, 1])


if __name__ == "__main__":
    unittest.main()
