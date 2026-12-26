"""Pure-NumPy tests for SimpleCMAES, backload_preheat, and climate_regime hysteresis."""

import unittest

import numpy as np

from src.cmaes_tuner import SimpleCMAES, run_cmaes
from src.policy_hbd import HBDPolicy
from tests.test_metadata import _sample_meta


class TestCMAESAndRegime(unittest.TestCase):
    def test_cmaes_minimizes_quadratic(self):
        spec = [("x", -2.0, 2.0, 1.0), ("y", -2.0, 2.0, -1.0)]
        res = run_cmaes(spec, lambda p: (p["x"] - 0.3) ** 2 + (p["y"] + 0.5) ** 2, generations=12, seed=7)
        self.assertLess(res["best_f"], 0.02)

    def test_regime_switch_and_backload_smoke(self):
        meta = _sample_meta(reverse_keys=True)
        params = {
            "backload_preheat": True,
            "climate_regime": {
                "threshold_c": -10.0,
                "hysteresis_k": 4.0,
                "cold": {"setback_cold": 13.0, "hw_active": 320.0},
                "mild": {"setback_cold": 11.0, "hw_active": 325.0},
            },
        }
        pol = HBDPolicy(meta, params=params)
        obs = np.zeros(len(meta["observation_field_names"]), dtype=np.float32)
        obs[0:3] = 285.0
        obs[3:5] = 250.0  # -23 C -> cold regime
        obs[5] = 330.0
        obs[6] = 0.0
        obs[7] = 0.0
        pol.get_action(obs)
        self.assertEqual(pol.active_regime, "cold")
        self.assertAlmostEqual(pol.cfg["setback_cold"], 13.0)
        # Verify hysteresis keeps cold regime when EMA is still below -8 C
        obs[3:5] = 264.0
        pol.get_action(obs)
        self.assertEqual(pol.active_regime, "cold")


if __name__ == "__main__":
    unittest.main()
