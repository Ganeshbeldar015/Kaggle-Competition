"""Pure-NumPy unit tests for Sanitizer, GuardedPolicy, paired stats, and HBD smoke step."""

import unittest

import numpy as np

from src.policy_hbd import HBDPolicy
from src.safety import GuardedPolicy, sanitize_action
from src.stats import lb_se_estimate, paired_summary
from tests.test_metadata import _sample_meta


class _BrokenPolicy:
    def get_action(self, obs):
        raise RuntimeError("boom")


class TestSafetyAndStats(unittest.TestCase):
    def test_sanitizer_clips_and_fixes_nan(self):
        act = sanitize_action(
            {"continuous_action": [np.nan, 5.0, -9.0], "discrete_action": [np.nan, 2, -1]},
            n_continuous=3,
            n_discrete=3,
        )
        np.testing.assert_allclose(act["continuous_action"], [-1.0, 1.0, -1.0])
        np.testing.assert_array_equal(act["discrete_action"], [0, 1, 0])
        self.assertEqual(act["continuous_action"].dtype, np.float32)
        self.assertEqual(act["discrete_action"].dtype, np.int32)

    def test_guarded_policy_failover(self):
        gp = GuardedPolicy(_BrokenPolicy(), n_continuous=4, n_discrete=2, valve_slots=np.array([1, 3]))
        out = gp.get_action(np.array([np.nan, 1.0, np.inf, 2.0]))
        self.assertEqual(gp.guarded_steps, 1)
        self.assertTrue(np.all(np.isfinite(out["continuous_action"])))

    def test_paired_summary_and_se(self):
        a = [0.008, 0.009, 0.010, 0.007]
        b = [0.009, 0.010, 0.010, 0.008]
        s = paired_summary(a, b, buildings=["b1", "b1", "b2", "b2"], n_halves=500, n_boot=500)
        self.assertLess(s["mean_d"], 0.0)
        self.assertEqual(s["wins"], 3)
        self.assertEqual(s["ties"], 1)
        self.assertAlmostEqual(lb_se_estimate(0.000176, 15, 30), 0.0000327, places=6)

    def test_hbd_policy_smoke_both_modes(self):
        meta = _sample_meta(reverse_keys=True)
        obs = np.zeros(len(meta["observation_field_names"]), dtype=np.float32)
        obs[0:3] = 290.0  # cold rooms
        obs[3:5] = 265.0  # -8 C outside
        obs[5] = 330.0
        obs[6] = 1.0  # comfort_mode_now
        obs[7] = 3.0  # num_occupants
        for params in [{}, {"gain_clamp": (0.55, 1.80), "pump_safety": 1.001, "round_up_f32": True, "dispatch_polish": True, "night_flush": True, "occ_bayesian": True, "skip_last_cmd": True, "lead_trim_steps": 0.0, "per_ahu_lead": True, "holiday_safe_lead": True}]:
            pol = HBDPolicy(meta, params=params)
            for _ in range(5):
                act = pol.get_action(obs)
                self.assertEqual(act["continuous_action"].shape, (meta["n_continuous_action"],))
                self.assertEqual(act["discrete_action"].shape, (meta["n_discrete_action"],))
                self.assertTrue(np.all(np.isfinite(act["continuous_action"])))
                self.assertTrue(np.all((act["continuous_action"] >= -1.0) & (act["continuous_action"] <= 1.0)))

    def test_holiday_safe_lead_and_heating_p_polish(self):
        meta = _sample_meta(reverse_keys=True)
        obs = np.zeros(len(meta["observation_field_names"]), dtype=np.float32)
        obs[0:3] = 280.0  # very cold morning so estimate stays below comfort even after 1 step of heating
        obs[3:5] = 250.0  # -23 C outside
        obs[5] = 332.0
        obs[6] = 1.0
        obs[7] = 0.0  # empty holiday morning
        obs[8] = 1.0  # hod_sin(6:00)
        obs[9] = 0.0  # hod_cos(6:00)
        pol = HBDPolicy(meta, params={"holiday_safe_lead": True, "heating_p_polish": True})
        pol.morning_checked = False
        pol._decide(obs)
        self.assertFalse(pol.morning_checked)
        self.assertAlmostEqual(pol.lead_scale, 1.0)
        obs[7] = 3.0  # occupied cold morning
        act = pol._decide(obs)
        self.assertTrue(pol.morning_checked)
        self.assertGreater(pol.lead_scale, 1.0)
        self.assertTrue(np.all(np.isfinite(act["continuous_action"])))

        # Verify heating_p_polish finds a pressure <= coarse grid with zero comfort miss
        p_base = HBDPolicy(meta, params={"heating_p_polish": False})
        p_pol = HBDPolicy(meta, params={"heating_p_polish": True})
        grp = p_base.members[0]
        kw = dict(
            group=grp, temp=np.full(grp.size, 293.0), low=np.full(grp.size, 294.1),
            high=np.full(grp.size, 297.0), load=np.full(grp.size, -500.0), mass=np.full(grp.size, 293.0),
            outside=250.0, water=332.0, max_flow=np.full(grp.size, 2.0), engaged=True, flush=False,
        )
        r_base = p_base._dispatch(**kw)
        r_pol = p_pol._dispatch(**kw)
        self.assertEqual(r_pol["miss"], 0.0)
        self.assertLessEqual(r_pol["pressure"], r_base["pressure"])

    def test_occ_bayesian_multi_cap2_conservation_and_release(self):
        meta = _sample_meta(reverse_keys=False)
        pol = HBDPolicy(meta, params={"occ_bayesian": True, "occ_bayesian_multi": True, "occ_min_samples": 1, "occ_bayes_odds": 20.0})
        pol.outside_ema = 285.0  # mild weather
        pol.samples = [1.0, 1.0, 1.0]
        pol.peak = 6.0  # 3 zones * 2 seats
        pol.count_2, pol.count_1 = 6.0, 5.0
        pol.sensitivity = np.ones(3)
        pol.innovation = np.array([-70.0, 0.0, 0.0])  # clear departure in zone 0
        obs = np.zeros(len(meta["observation_field_names"]), dtype=np.float32)
        obs[7] = 5.0
        # Bypass strict match slightly so Bayesian filter handles departure 1 (1.58 > hi1=1.50, tol>0.42)
        pol.innovation = np.array([-70.0 * 1.55, 0.0, 0.0])
        pol._sense(obs)
        self.assertFalse(pol.released[0])  # still 1 seat left
        self.assertAlmostEqual(float((pol.seat_dist @ np.arange(3)).sum()), 5.0, places=5)
        # Second departure in zone 0 -> should now cross empty threshold and release
        pol.count_2, pol.count_1 = 5.0, 4.0
        pol.innovation = np.array([-70.0 * 1.55, 0.0, 0.0])
        obs[7] = 4.0
        pol._sense(obs)
        self.assertTrue(pol.released[0])
        self.assertFalse(pol.released[1])
        self.assertFalse(pol.released[2])

    def test_engage_idle_miss_and_hw_adaptive_max(self):
        meta = _sample_meta(reverse_keys=False)
        obs = np.zeros(len(meta["observation_field_names"]), dtype=np.float32)
        obs[6] = 0.0  # unoccupied night
        obs[8], obs[9] = 0.0, 1.0  # 00:00 midnight (far past lead_max)
        p_off = HBDPolicy(meta, params={"engage_idle_miss": False, "hw_adaptive": True, "hw_adaptive_max": 348.0})
        p_on = HBDPolicy(meta, params={"engage_idle_miss": True, "hw_adaptive": True, "hw_adaptive_max": 348.0})
        cold = np.full(3, 275.0)
        _, _, _, eng_off, _ = p_off._targets(obs, cold, 250.0, 0.0, 6)
        _, _, _, eng_on, _ = p_on._targets(obs, cold, 250.0, 0.0, 6)
        self.assertFalse(bool(np.any(eng_off)))
        self.assertTrue(bool(np.all(eng_on)))

    def test_exact_comfort_price_scaling(self):
        meta = _sample_meta(reverse_keys=False)
        pol = HBDPolicy(meta, params={"exact_comfort_price": True})
        zw_low = np.array([5412.885, 5412.885])
        zw_hi = np.array([86606.16, 86606.16])
        c_lin = pol._comfort_cost(np.array([[1.0, 0.0]]), zw_low)[0]
        c_quad = pol._comfort_cost(np.array([[10.0, 0.0]]), zw_low)[0]
        self.assertAlmostEqual(c_lin, 5412.885, places=2)
        self.assertAlmostEqual(c_quad, 5412.885 * 10.0, places=2)  # 5 + (5^2)/5 = 10
        # Verify smoke step uses dynamic pricing when occupied and keeps finite outputs
        obs = np.zeros(len(meta["observation_field_names"]), dtype=np.float32)
        obs[0:3] = 292.5
        obs[3:5] = 255.0
        obs[5] = 332.0
        obs[6] = 1.0
        obs[7] = 80.0
        act = pol.get_action(obs)
        self.assertTrue(np.all(np.isfinite(act["continuous_action"])))
        self.assertGreater(pol._comfort_cost(np.array([[1.0, 0.0]]), zw_hi)[0], c_lin * 15.0)


if __name__ == "__main__":
    unittest.main()
