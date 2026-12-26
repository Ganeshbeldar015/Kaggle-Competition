"""Pure-NumPy tests for Family C (MPCARXPolicy) stability and causal gating."""

import unittest

import numpy as np

from src.policy_mpc_arx import MPCARXPolicy
from tests.test_metadata import _sample_meta


class TestMPCARX(unittest.TestCase):
    def test_mpc_arx_smoke_30_steps(self):
        meta = _sample_meta(reverse_keys=True)
        pol = MPCARXPolicy(meta)
        obs = np.zeros(len(meta["observation_field_names"]), dtype=np.float32)
        obs[0:3] = 289.0
        obs[3:5] = 265.0
        obs[5] = 330.0
        obs[6] = 1.0
        obs[7] = 3.0
        for step in range(30):
            obs[0:3] = 289.0 + 0.08 * step
            act = pol.get_action(obs)
            self.assertEqual(act["continuous_action"].shape, (meta["n_continuous_action"],))
            self.assertTrue(np.all(np.isfinite(act["continuous_action"])))
            self.assertTrue(np.all(np.isfinite(pol.arx_w)))
            self.assertTrue(np.all(np.isfinite(pol.arx_p)))


if __name__ == "__main__":
    unittest.main()
