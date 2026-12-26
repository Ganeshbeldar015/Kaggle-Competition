"""Pure-NumPy unit tests for order-invariant metadata parsing and float32 clock fix."""

import math
import unittest

import numpy as np

from src.metadata import decode_clock, encode_action, hours_to_start, parse_building_meta


def _sample_meta(reverse_keys: bool = False):
    zones = ["VAV_1", "VAV_2", "VAV_10"]
    if reverse_keys:
        zones = list(reversed(zones))
    z_act = {z: {"supply_air_damper_percentage_command": 11 + 2 * i, "reheat_valve_percentage_command": 12 + 2 * i} for i, z in enumerate(["VAV_1", "VAV_2", "VAV_10"])}
    if reverse_keys:
        z_act = dict(reversed(list(z_act.items())))
    ahu = {"AHU_1": ["room_10", "room_1"], "AHU_2": ["room_2"]}
    if reverse_keys:
        ahu = dict(reversed(list(ahu.items())))
    obs_names = [
        "VAV_1_zone_air_temperature_sensor",
        "VAV_2_zone_air_temperature_sensor",
        "VAV_10_zone_air_temperature_sensor",
        "ahs_AHU_1_outside_air_temperature_sensor",
        "ahs_AHU_2_outside_air_temperature_sensor",
        "hws_supply_water_temperature_sensor",
        "comfort_mode_now",
        "num_occupants",
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
    ]
    return {
        "n_continuous_action": 17,
        "n_discrete_action": 3,
        "observation_field_names": obs_names,
        "zone_action_indices": z_act,
        "ahu_zone_assignments": ahu,
        "temp_indices": [0, 3],
        "pressure_indices": [1, 4, 9],
        "recirculation_indices": [2, 5],
        "water_indices": [8],
        "comfort_temp_window": [293.15, 297.15],
        "morning_start_hour": 6,
        "evening_start_hour": 19,
    }


class TestMetadata(unittest.TestCase):
    def test_shuffled_keys_invariant(self):
        p1 = parse_building_meta(_sample_meta(False))
        p2 = parse_building_meta(_sample_meta(True))
        self.assertEqual(p1["zones"], ["VAV_1", "VAV_2", "VAV_10"])
        self.assertEqual(p1["zones"], p2["zones"])
        np.testing.assert_array_equal(p1["damper_slot"], p2["damper_slot"])
        np.testing.assert_array_equal(p1["valve_slot"], p2["valve_slot"])
        for g1, g2 in zip(p1["members"], p2["members"]):
            np.testing.assert_array_equal(g1, g2)

    def test_float32_saturday_rounding(self):
        p = parse_building_meta(_sample_meta(False))
        obs = np.zeros(p["n_obs"], dtype=np.float32)
        # True Saturday = day 5, perturbed slightly below 5.0 as float32 can do
        ang = (5.0 - 1e-6) * (2.0 * math.pi / 7.0)
        obs[p["col"]["dow_sin_000"]] = np.float32(math.sin(ang))
        obs[p["col"]["dow_cos_000"]] = np.float32(math.cos(ang))
        _, day = decode_clock(obs, p["col"], 6.0, 0)
        self.assertEqual(day, 5)
        self.assertEqual(hours_to_start(5.0, day, 6.0), 99.0)

    def test_encode_round_up_f32(self):
        val = 12.3456789
        enc_up = encode_action({}, "p", val, 0.0, 20.0, round_up_f32=True)
        decoded = 0.0 + (float(np.float32(enc_up)) + 1.0) * 20.0 / 2.0
        self.assertGreaterEqual(decoded, val - 1e-9)

    def test_extract_floor_components_both_encodings(self):
        from src.metadata import extract_floor_components
        zones = ["VAV_1", "VAV_2", "VAV_10"]
        # Case 1: explicit integer room-ID map (e.g. room_1=1, room_2=2, room_10=10)
        zmap_ids = np.zeros((10, 12), dtype=np.int32)
        zmap_ids[1:5, 1:4] = 1
        zmap_ids[1:5, 5:8] = 2
        zmap_ids[6:9, 1:7] = 10
        areas, lab, rtt = extract_floor_components(zmap_ids, zones, cell_area_m2=0.04)
        self.assertIsNotNone(lab)
        self.assertEqual(len(rtt), 3)
        self.assertAlmostEqual(areas[0], 4.0)  # min clamp 4.0 m^2
        # Case 2: binary 0-interior map (3 rooms separated by 1s)
        zmap_bin = np.ones((20, 40), dtype=np.int32)
        zmap_bin[1:19, 1:11] = 0
        zmap_bin[1:19, 13:25] = 0
        zmap_bin[1:19, 27:39] = 0
        areas2, lab2, _ = extract_floor_components(zmap_bin, zones, cell_area_m2=0.04)
        self.assertIsNotNone(lab2)
        self.assertGreater(areas2[2], areas2[0])


if __name__ == "__main__":
    unittest.main()
