"""Pure-NumPy tests for Family B floor-plan topology extraction and twin online fitting."""

import unittest

import numpy as np

from src.policy_fdm_twin import FDMTwinPolicy, extract_floor_topology
from tests.test_metadata import _sample_meta


class TestFDMTwin(unittest.TestCase):
    def test_topology_extraction_two_adjacent_rooms(self):
        # 20x30 grid: wall border of 1s, 2 rooms (0s) separated by 2-cell wall band
        grid = np.ones((20, 30), dtype=np.int32)
        grid[2:18, 2:14] = 0
        grid[2:18, 16:28] = 0
        # label rooms 1 and 2
        label = np.zeros_like(grid)
        label[2:18, 2:14] = 1
        label[2:18, 16:28] = 2
        ext_len, adj_len = extract_floor_topology(label, [(0, 1), (1, 2)], 2, np.array([100.0, 100.0]), cell_size_m=0.2)
        self.assertGreater(ext_len[0], 0.0)
        self.assertGreater(ext_len[1], 0.0)
        self.assertGreater(adj_len[0, 1], 0.0)
        self.assertAlmostEqual(adj_len[0, 1], adj_len[1, 0])

    def test_fdm_twin_smoke_and_online_fit(self):
        meta = _sample_meta(reverse_keys=True)
        # Small valid 3-room zone_map
        zm = np.ones((20, 42), dtype=np.int32)
        zm[2:18, 2:12] = 0
        zm[2:18, 14:26] = 0
        zm[2:18, 28:40] = 0
        meta["zone_map"] = zm
        pol = FDMTwinPolicy(meta)
        obs = np.zeros(len(meta["observation_field_names"]), dtype=np.float32)
        obs[0:3] = 290.0
        obs[3:5] = 265.0
        obs[5] = 330.0
        obs[6] = 0.0
        obs[7] = 0.0
        for _ in range(25):
            act = pol.get_action(obs)
            self.assertEqual(act["continuous_action"].shape, (meta["n_continuous_action"],))
            self.assertTrue(np.all(np.isfinite(act["continuous_action"])))
        self.assertGreaterEqual(pol.twin_updates, 1)


if __name__ == "__main__":
    unittest.main()
