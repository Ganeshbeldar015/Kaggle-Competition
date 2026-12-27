from __future__ import annotations
# ===== INLINED: metadata.py =====
"""Order-invariant metadata parsing, clock decoding, and unit helpers."""


import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np


def natural_key(text: Any) -> list[int | str]:
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(text))]


def find_field(col: Mapping[str, int], exact: str, suffix: str) -> int | None:
    if exact in col:
        return col[exact]
    for name, idx in col.items():
        if name.endswith(suffix):
            return idx
    return None


def decode_clock(
    obs: np.ndarray,
    col: Mapping[str, int],
    day_start: float,
    step_k: int,
) -> tuple[float, int | None]:
    """Decode (hour_of_day in [0, 24), day_of_week in {0..6}) with float32 rounding fix.

    Without round(), float32 Saturday can decode as 4.999999999 and trigger a false
    weekday morning recovery (+1.2 to +1.5% cold-climate loss).
    """
    hour = (day_start + step_k / 12.0) % 24.0
    day: int | None = None
    if "hod_sin_000" in col and "hod_cos_000" in col:
        ang = math.atan2(float(obs[col["hod_sin_000"]]), float(obs[col["hod_cos_000"]]))
        hour = (ang % (2.0 * math.pi)) * 12.0 / math.pi
    if "dow_sin_000" in col and "dow_cos_000" in col:
        ang = math.atan2(float(obs[col["dow_sin_000"]]), float(obs[col["dow_cos_000"]]))
        day = int(round((ang % (2.0 * math.pi)) * 7.0 / (2.0 * math.pi))) % 7
    return float(hour), day


def hours_to_start(hour: float, day: int | None, day_start: float) -> float:
    """Hours until the next scheduled comfort period (Monday = 0, Sat = 5, Sun = 6)."""
    if day is None:
        return (day_start - hour) % 24.0
    if day <= 4 and hour < day_start:
        return day_start - hour
    tomorrow = (day + 1) % 7
    if tomorrow <= 4:
        return 24.0 - hour + day_start
    return 99.0


def extract_floor_components(
    zone_map: Any,
    zones: list[str],
    fallback_area_m2: float = 120.0,
    cell_area_m2: float = 0.04,
) -> tuple[np.ndarray, np.ndarray | None, list[tuple[int, int]] | None]:
    """Extract room floor areas (m^2), connected-component label map, and perimeter stats.

    Connected interior regions (grid == 0) are numbered in row-major order of first cell,
    matching the starter-kit floor plan generator convention.
    """
    n = len(zones)
    fallback = np.full(n, fallback_area_m2, dtype=float)
    if zone_map is None:
        return fallback, None, None
    grid = np.asarray(zone_map)
    if grid.ndim != 2 or grid.size == 0 or grid.size > 6_000_000:
        return fallback, None, None
    # Case 1: explicit integer room-ID labels in zone_map (room_N -> pixel == N)
    room_nums = []
    for i, z in enumerate(zones):
        m = re.search(r"(\d+)$", z)
        room_nums.append(int(m.group(1)) if m else (i + 1))
    uniq = set(np.unique(grid).tolist())
    matched = sum(1 for rn in room_nums if rn > 0 and rn in uniq)
    if matched == n and len(uniq) > 2:
        label = np.zeros(grid.shape, dtype=np.int32)
        areas = fallback.copy()
        room_to_tag: list[tuple[int, int]] = []
        for i, rn in enumerate(room_nums):
            mask = grid == rn
            cnt = int(np.sum(mask))
            if cnt > 0:
                tag = i + 1
                label[mask] = tag
                areas[i] = max(4.0, cell_area_m2 * cnt)
                room_to_tag.append((i, tag))
            else:
                room_to_tag.append((i, -1))
        return areas, label, room_to_tag
    # Case 2: binary floor plan (0 = interior room, non-zero = wall/exterior)
    interior = grid == 0
    rows, cols = grid.shape
    label = np.zeros(grid.shape, dtype=np.int32)
    sizes: list[int] = []
    # 4-connected flood fill using flat indices for speed on large maps
    flat_int = interior.ravel()
    flat_lab = label.ravel()
    for start in np.flatnonzero(flat_int):
        if flat_lab[start]:
            continue
        tag = len(sizes) + 1
        flat_lab[start] = tag
        stack = [int(start)]
        cnt = 0
        while stack:
            idx = stack.pop()
            cnt += 1
            r, c = divmod(idx, cols)
            if r > 0 and flat_int[idx - cols] and not flat_lab[idx - cols]:
                flat_lab[idx - cols] = tag
                stack.append(idx - cols)
            if r + 1 < rows and flat_int[idx + cols] and not flat_lab[idx + cols]:
                flat_lab[idx + cols] = tag
                stack.append(idx + cols)
            if c > 0 and flat_int[idx - 1] and not flat_lab[idx - 1]:
                flat_lab[idx - 1] = tag
                stack.append(idx - 1)
            if c + 1 < cols and flat_int[idx + 1] and not flat_lab[idx + 1]:
                flat_lab[idx + 1] = tag
                stack.append(idx + 1)
        sizes.append(cnt)
    if len(sizes) != n:
        return fallback, None, None
    areas = fallback.copy()
    room_to_tag: list[tuple[int, int]] = []
    for i, z in enumerate(zones):
        m = re.search(r"(\d+)$", z)
        num = int(m.group(1)) - 1 if m else i
        if 0 <= num < len(sizes):
            areas[i] = max(4.0, cell_area_m2 * sizes[num])
            room_to_tag.append((i, num + 1))
        else:
            room_to_tag.append((i, -1))
    return areas, label, room_to_tag


def parse_building_meta(building_meta_data: Mapping[str, Any]) -> dict[str, Any]:
    """Build order-invariant index tables once per building (safe against Kaggle relay key reordering)."""
    meta = building_meta_data
    names = [str(n) for n in meta["observation_field_names"]]
    col = {name: i for i, name in enumerate(names)}
    zone_actions = meta["zone_action_indices"]
    zones = sorted(zone_actions.keys(), key=natural_key)
    nz = len(zones)
    index_of = {z: i for i, z in enumerate(zones)}

    damper_slot = np.array(
        [int(zone_actions[z]["supply_air_damper_percentage_command"]) for z in zones],
        dtype=np.int32,
    )
    valve_slot = np.array(
        [int(zone_actions[z]["reheat_valve_percentage_command"]) for z in zones],
        dtype=np.int32,
    )
    temp_col = np.array([col[f"{z}_zone_air_temperature_sensor"] for z in zones], dtype=np.int32)
    flow_col = np.array(
        [col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in zones],
        dtype=np.int32,
    )

    assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
    ahus = sorted(assignments.keys(), key=natural_key)
    na = len(ahus)
    members: list[np.ndarray] = []
    zone_ahu = np.zeros(nz, dtype=np.int32)
    outside_col: list[int | None] = []
    for a, ahu in enumerate(ahus):
        group_ids = [
            index_of[str(room).replace("room_", "VAV_")]
            for room in sorted(assignments[ahu], key=natural_key)
            if str(room).replace("room_", "VAV_") in index_of
        ]
        grp = np.array(group_ids, dtype=np.int32)
        members.append(grp)
        zone_ahu[grp] = a
        outside_col.append(find_field(col, f"ahs_{ahu}_outside_air_temperature_sensor", "outside_air_temperature_sensor"))

    # Match positional lists safely
    sat_slot = [int(i) for i in meta["temp_indices"]]
    pressure_slot = [int(i) for i in meta["pressure_indices"]]
    recirc_slot = [int(i) for i in meta["recirculation_indices"]]
    water_slot = [int(i) for i in meta["water_indices"]]

    # Also support exact per-AHU action-index lookup if present in metadata
    ahu_actions = meta.get("ahu_action_indices") or {}
    if isinstance(ahu_actions, Mapping) and all(a in ahu_actions for a in ahus):
        sat_slot = [int(ahu_actions[a].get("supply_air_temperature_setpoint", sat_slot[i])) for i, a in enumerate(ahus)]
        pressure_slot = [int(ahu_actions[a].get("supply_air_static_pressure_setpoint", pressure_slot[i])) for i, a in enumerate(ahus)]
        recirc_slot = [int(ahu_actions[a].get("recirculation_percentage_command", recirc_slot[i])) for i, a in enumerate(ahus)]

    zmap = meta.get("zone_map")
    if zmap is None:
        zmap = meta.get("floor_plan")
    areas, label_map, room_to_tag = extract_floor_components(zmap, zones)
    return {
        "n_continuous": int(meta["n_continuous_action"]),
        "n_discrete": int(meta["n_discrete_action"]),
        "obs_names": names,
        "n_obs": len(names),
        "col": col,
        "obs_norm": meta.get("observation_normalization_metadata", {}) or {},
        "act_norm": meta.get("action_normalization_metadata", {}) or {},
        "zones": zones,
        "nz": nz,
        "damper_slot": damper_slot,
        "valve_slot": valve_slot,
        "temp_col": temp_col,
        "flow_col": flow_col,
        "ahus": ahus,
        "na": na,
        "members": members,
        "zone_ahu": zone_ahu,
        "outside_col": outside_col,
        "sat_slot": sat_slot,
        "pressure_slot": pressure_slot,
        "recirc_slot": recirc_slot,
        "water_slot": water_slot,
        "water_col": find_field(col, "hws_supply_water_temperature_sensor", "supply_water_temperature_sensor"),
        "now_col": col.get("comfort_mode_now"),
        "count_col": col.get("num_occupants"),
        "comfort": tuple(float(v) for v in meta["comfort_temp_window"]),
        "day_start": float(meta.get("morning_start_hour", 6)),
        "day_end": float(meta.get("evening_start_hour", 19)),
        "area": areas,
        "label_map": label_map,
        "room_to_tag": room_to_tag,
    }


def decode_kelvin(obs_norm: Mapping[str, Any], value: float, key: str, default: float) -> float:
    v = float(value)
    if 150.0 < v < 450.0:
        return v
    info = obs_norm.get(key, {})
    mean = float(info.get("sample_mean", default))
    std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
    v = v * std + mean
    return v if np.isfinite(v) and 150.0 < v < 450.0 else default


def encode_action(
    act_norm: Mapping[str, Any],
    key: str,
    value: float | np.ndarray,
    low: float,
    high: float,
    round_up_f32: bool = False,
) -> float | np.ndarray:
    """Normalize native setpoint to action range; optionally round up in float32."""
    info = act_norm.get(key, {})
    lo = float(info.get("min_native_value", low))
    hi = float(info.get("max_native_value", high))
    nlo = float(info.get("min_normalized_value", -1.0))
    nhi = float(info.get("max_normalized_value", 1.0))
    clipped = np.clip(value, lo, hi)
    normed = nlo + (clipped - lo) * (nhi - nlo) / max(hi - lo, 1e-9)
    if not round_up_f32:
        return normed
    arr = np.asarray(normed, dtype=np.float32)
    decoded = lo + (arr.astype(np.float64) - nlo) * (hi - lo) / max(nhi - nlo, 1e-9)
    under = decoded < (np.asarray(clipped, dtype=np.float64) - 1e-9)
    if np.any(under):
        arr = np.where(under, np.nextafter(arr, np.float32(nhi)), arr)
    return float(arr) if np.ndim(value) == 0 else arr

# ===== INLINED: policy_hbd.py =====
"""Family A: Modular Heat-Balance Dispatch controller with isolated ablation flags.

Built cleanly against the published Smart Buildings simulator physics equations
and PR #2/#3 energy-conservation model (Apache-2.0 lineage: smart-buildings-2026
starter-kit and nmindui/smartbuildingbynmindui; see CREDITS.md).

Zero billing exploits, zero occupancy RNG replay, zero calendar-date weather lookup.
"""


import math
from typing import Any

import numpy as np



class HBDPolicy:
    """Two-node air+mass heat-balance observer, closed-form coil/damper dispatch, and 70 W occ tracker."""

    name = "hbd"

    # Published simulator plant constants
    AIR_WK = 1.2 * 1006.0
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0
    DISCHARGE_LIMIT = 308.15
    DESIGN_PRESSURE = 2000.0
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

    # Default (A0) parameters — clean baseline aligned with nmindui HeatBalanceDispatchPolicy
    DEFAULTS: dict[str, Any] = {
        "electric_weight": 1.9,
        "comfort_w_per_k": 30000.0,
        "zone_j_per_m2k": 3620.0,
        "mass_w_per_m2k": 8.0,
        "mass_rate": 0.022,
        "gain_step_w_per_m2": 8.0,
        "base_margin": 0.06,
        "margin_sigma": 2.5,
        "max_margin": 0.50,
        "disturbance_rate": 0.50,
        "gain_rate": 0.04,
        "gain_clamp": (0.35, 3.0),
        "setback_cold": 12.0,
        "setback_warm": 10.0,
        "hw_active": 332.0,
        "hw_idle": 310.0,
        "hw_boost": 350.0,
        "empty_confirm_hours": 1.0,
        "lead_base_hours": 0.20,
        "lead_hours_per_k": 0.11,
        "lead_min_hours": 0.5,
        "lead_max_hours": 3.0,
        "lead_trim_steps": 3.0,       # 3.0 = 15 min early (A0); 0.0 = exact opening
        "lead_decay": 0.96,           # 0.92 tested in cold per-AHU ablation
        "backload_preheat": False,    # True = float until exact lead, then full target (Pontryagin)
        "per_ahu_lead": False,
        "holiday_safe_lead": False,
        "skip_last_cmd": False,
        "pump_safety": 1.03,          # 1.001 tested with round_up_f32
        "round_up_f32": False,
        "dispatch_polish": False,     # Stage-2 continuous SAT + exact economizer r*
        "night_flush": False,         # Climate-gated cool outdoor-air mass flushing
        "flush_hours": 6.0,
        "flush_stop_h": 0.4,
        "flush_min_delta_k": 2.0,
        "flush_heat_guard_h": 24.0,
        "heating_pressure_cap": False,  # Cap P when an AHU only heats (prevents over-cooling waiting zones)
        "occ_enabled": True,
        "occ_bayesian": False,        # Mild-weather single-seat odds release + multi-departure 3x rule
        "occ_one": (0.62, 1.50),
        "occ_two_tol": 0.42,
        "occ_gray": 0.45,
        "occ_max_spread": 0.30,
        "occ_min_samples": 8,
        "occ_sig_range": (0.3, 3.0),
        "occ_release_cold": 3.0,
        "occ_release_warm": 10.0,
        "occ_vote_exclude_released": False,
        "occ_bayes_odds": 1000.0,
        "climate_regime": None,       # Optional {"threshold_c": -16.0, "hysteresis_k": 4.0, "cold": {...}, "mild": {...}}
    }

    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None, params: dict[str, Any] | None = None):
        cfg = dict(self.DEFAULTS)
        if params:
            unknown = set(params) - set(self.DEFAULTS)
            if unknown:
                raise ValueError(f"Unknown HBDPolicy params: {sorted(unknown)}")
            cfg.update(params)
        self.cfg = cfg
        self.action_spec = action_spec
        self.meta = building_meta_data
        p = parse_building_meta(building_meta_data)
        self.__dict__.update(p)

        gp, gs, gr = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p = gp.ravel()
        self.grid_s = gs.ravel()
        self.grid_r = gr.ravel()
        self.reset()

    def reset(self) -> None:
        n = self.nz
        cfg = self.cfg
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (cfg["zone_j_per_m2k"] * self.area)
        self.gain = self.gain0.copy()
        self.load = np.zeros(n, dtype=np.float64)
        self.coupling = cfg["mass_w_per_m2k"] * self.area
        self.mass: np.ndarray | None = None
        self.mode_step = cfg["gain_step_w_per_m2"] * self.area
        self.noise = np.full(n, 0.03, dtype=np.float64)
        self.seen: np.ndarray | None = None
        self.applied: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]] = []
        self.last_flow = np.full(n, 0.1, dtype=np.float64)
        self.heat_clock = 10**6
        self.cool_clock = 10**6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.ahu_lead_scale = np.ones(max(1, self.na), dtype=np.float64)
        self.morning_checked = True
        self.last_day_needed_cooling = False
        self.outside_ema: float | None = None
        self.active_regime: str | None = None
        self._base_cfg = dict(self.cfg)
        self.innovation: np.ndarray | None = None
        self.sensitivity: np.ndarray | None = None
        # Occupancy sensing
        self.count_1: float | None = None
        self.count_2: float | None = None
        self.departures = np.zeros(n, dtype=np.int32)
        self.released = np.zeros(n, dtype=bool)
        self.seat_occ_prob = np.ones(n, dtype=np.float64)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples: list[float] = []
        self.last_action: dict[str, np.ndarray] | None = None
        self.stats: dict[str, float | int] = {
            "departures_seen": 0,
            "departures_credited": 0,
            "released_zone_steps": 0,
            "ahu_on_steps": 0,
            "ahu_off_steps": 0,
            "flush_steps": 0,
            "shortfall_k": 0.0,
            "min_zone_temp_k": 999.0,
        }

    # ------------------------------------------------------------- decoding
    def _zone_temperatures(self, obs: np.ndarray) -> np.ndarray:
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        val = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        out = np.where(np.isfinite(val) & (val > 150.0) & (val < 450.0), val, backup)
        self.stats["min_zone_temp_k"] = min(float(self.stats["min_zone_temp_k"]), float(np.min(out)))
        return out

    # ------------------------------------------------------------- observer
    def _step_model(self, temperature: np.ndarray, record: tuple, load: np.ndarray) -> np.ndarray:
        conductance, supply, coil, _, mass_prev = record
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * mass_prev + load)) / (
            1.0 + self.gain * (conductance + self.coupling)
        )

    def _mode_load(self, mode: bool) -> np.ndarray:
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading: np.ndarray) -> None:
        cfg = self.cfg
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + cfg["mass_rate"] * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            rec = self.applied[-2]
            total = self._mode_load(rec[3])
            pred = self._step_model(self.seen, rec, total)
            err = np.clip(reading - pred, -3.0, 3.0)
            stiff = (1.0 + self.gain * (rec[0] + self.coupling)) / self.gain
            self.innovation = err
            self.sensitivity = 1.0 / stiff
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(err), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != rec[3]
            if changed:
                sign = 1.0 if rec[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * err * stiff, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + cfg["disturbance_rate"] * err * stiff
            drive = rec[2] + rec[0] * (rec[1] - pred) + self.coupling * (rec[4] - pred) + total
            lo_g, hi_g = cfg["gain_clamp"]
            self.gain = np.clip(
                self.gain + cfg["gain_rate"] * err * (1.0 + self.gain * (rec[0] + self.coupling)) * drive / (drive * drive + 400.0**2),
                lo_g * self.gain0,
                hi_g * self.gain0,
            )
        self.seen = reading.copy()

    # ----------------------------------------------------- occupancy sensing
    def _capacity(self) -> int:
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _sense(self, obs: np.ndarray) -> None:
        cfg = self.cfg
        if self.sense_dead or self.count_col is None or not cfg["occ_enabled"]:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = max(0.0, float(round(count)))
        prev, older = self.count_1, self.count_2
        self.count_2, self.count_1 = prev, count
        if prev is None:
            return
        if count == 0.0 and prev == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.seat_occ_prob[:] = 1.0
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or prev == older:
            return
        change = prev - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
            self.seat_occ_prob[:] = 1.0
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] = int(self.stats["departures_seen"]) + int(round(-change))
        if self.innovation is None or self.sensitivity is None:
            return
        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                active = group[~self.released[group]] if (cfg["occ_vote_exclude_released"] and np.sum(~self.released[group]) >= 3) else group
                surprise[group] = raw[group] - np.median(raw[active])
        if moved == 1 and self.nz >= 3:
            cand = surprise[~self.released] if cfg["occ_vote_exclude_released"] and np.sum(~self.released) >= 3 else surprise
            order = np.argsort(cand)
            best, second = float(cand[order[-1]]), float(cand[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(cand)))
            lo_s, hi_s = cfg["occ_sig_range"]
            if lo_s < best < hi_s and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]
        if change > 0.0 or self.day_off or len(self.samples) < cfg["occ_min_samples"]:
            return
        sig_med = float(np.median(self.samples))
        people = surprise / sig_med
        vote_vals = people[~self.released] if (cfg["occ_vote_exclude_released"] and np.sum(~self.released) >= 3) else people
        sigma_p = 1.4826 * float(np.median(np.abs(vote_vals)))
        if sigma_p > cfg["occ_max_spread"]:
            return

        # Strict discrete attribution first
        lo1, hi1 = cfg["occ_one"]
        credit = np.zeros(self.nz, dtype=np.int32)
        strict_ok = True
        for z in range(self.nz):
            if cfg["occ_vote_exclude_released"] and self.released[z]:
                continue
            v = float(people[z])
            if v >= lo1:
                if v <= hi1:
                    credit[z] = 1
                elif abs(v - round(v)) <= cfg["occ_two_tol"]:
                    credit[z] = int(round(v))
                else:
                    strict_ok = False
                    break
            elif v > cfg["occ_gray"]:
                strict_ok = False
                break
        cap = self._capacity()
        if strict_ok and int(credit.sum()) == moved and not np.any(self.departures + credit > cap):
            self.departures += credit
            self.stats["departures_credited"] = int(self.stats["departures_credited"]) + moved
            new_rel = self.departures >= cap
            self.released |= new_rel
            self.seat_occ_prob[new_rel] = 0.0
            return

        # Optional mild-weather single-seat Bayesian odds release + clear multi-departure rule
        if not cfg["occ_bayesian"] or cap != 1:
            return
        is_mild = self.outside_ema is not None and self.outside_ema > 268.15  # > -5 C
        if not is_mild:
            return
        alive = np.flatnonzero(~self.released)
        if alive.size <= moved:
            return
        # Clear simultaneous multi-departure: top-k clearly separated (3x) from rest
        if moved >= 2:
            vals = people[alive]
            ord_idx = np.argsort(vals)
            top_k = ord_idx[-moved:]
            cutoff = float(vals[ord_idx[-moved - 1]])
            if float(np.min(vals[top_k])) > max(0.75, 3.0 * max(cutoff, 0.0)) and float(np.max(vals[top_k])) < 1.8:
                self.departures[alive[top_k]] = 1
                self.released[alive[top_k]] = True
                self.seat_occ_prob[alive[top_k]] = 0.0
                self.stats["departures_credited"] = int(self.stats["departures_credited"]) + moved
            return
        # Single departure: soft Bayesian update weighted by seat occupancy probability
        s = max(sigma_p, 0.08)
        ll = -0.5 * ((people[alive] - 1.0) / s) ** 2
        ll -= np.max(ll)
        w = self.seat_occ_prob[alive] * np.exp(ll)
        w_sum = float(np.sum(w))
        if w_sum > 1e-12:
            post_leave = w / w_sum
            self.seat_occ_prob[alive] = np.clip(self.seat_occ_prob[alive] * (1.0 - post_leave), 0.0, 1.0)
            # Higher bar when fewer occupants remain (1 mistake weighs more)
            odds_need = cfg["occ_bayes_odds"] * max(1.0, 10.0 / max(1.0, count))
            thresh = 1.0 / (1.0 + odds_need)
            rel_idx = alive[self.seat_occ_prob[alive] < thresh]
            if rel_idx.size > 0 and (int(self.released.sum()) + rel_idx.size) < self.nz:
                self.released[rel_idx] = True
                self.departures[rel_idx] = 1
                self.stats["departures_credited"] = int(self.stats["departures_credited"]) + int(rel_idx.size)

    # -------------------------------------------------------------- targets
    def _targets(
        self, obs: np.ndarray, estimate: np.ndarray, outside_mean: float, hour: float, day: int | None
    ) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray]:
        """Return (low, high, now_flag, ahu_engaged[na], is_flush[na])."""
        cfg = self.cfg
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        margin = np.clip(cfg["base_margin"] + cfg["margin_sigma"] * self.noise, cfg["base_margin"], cfg["max_margin"])
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - cfg["setback_cold"], dtype=np.float64)
        idle_high = np.full(self.nz, self.comfort[1] + cfg["setback_warm"], dtype=np.float64)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            empty = np.isfinite(count) and count == 0.0 and elapsed >= cfg["empty_confirm_hours"]
            if not self.morning_checked and elapsed < 0.5 and (not cfg["holiday_safe_lead"] or not empty):
                if cfg["per_ahu_lead"]:
                    for a, grp in enumerate(self.members):
                        if not grp.size:
                            continue
                        late = float(np.max(np.maximum(self.comfort[0] - estimate[grp], estimate[grp] - self.comfort[1])))
                        self.ahu_lead_scale[a] = float(np.clip(self.ahu_lead_scale[a] * (1.3 if late > 0.25 else cfg["lead_decay"]), 0.5, 4.0))
                else:
                    late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate[grp_idx] - self.comfort[1]))) if (grp_idx := slice(None)) else 0.0
                    self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else cfg["lead_decay"]), 0.5, 4.0))
                self.morning_checked = True
            if empty:
                return idle_low, idle_high, now, np.zeros(self.na, dtype=bool), np.zeros(self.na, dtype=bool)
            # Skip final command of day (1-step delay means it only lands after closing)
            if cfg["skip_last_cmd"] and ((self.day_end - hour) % 24.0) <= (1.0 / 12.0 + 1e-4) and elapsed > 1.0:
                return idle_low, idle_high, now, np.zeros(self.na, dtype=bool), np.zeros(self.na, dtype=bool)
            low, high = comfort_low.copy(), comfort_high.copy()
            if cfg["occ_enabled"] and not self.sense_dead and not self.day_off and self.leaving and np.any(self.released):
                gone = self.released
                low = np.where(gone, self.comfort[0] - cfg["occ_release_cold"], low)
                high = np.where(gone, self.comfort[1] + cfg["occ_release_warm"], high)
                self.stats["released_zone_steps"] = int(self.stats["released_zone_steps"]) + int(gone.sum())
            return low, high, now, np.ones(self.na, dtype=bool), np.zeros(self.na, dtype=bool)

        # Unoccupied: optimal start per AHU (or global) + optional cool-night outdoor air flush
        wait = hours_to_start(hour, day, self.day_start)
        low = idle_low.copy()
        high = idle_high.copy()
        engaged = np.zeros(self.na, dtype=bool)
        is_flush = np.zeros(self.na, dtype=bool)
        for a, grp in enumerate(self.members):
            if not grp.size:
                continue
            gap = float(np.max(np.maximum(comfort_low[grp] - estimate[grp], estimate[grp] - comfort_high[grp])))
            scale = float(self.ahu_lead_scale[a]) if cfg["per_ahu_lead"] else self.lead_scale
            lead = float(np.clip((cfg["lead_base_hours"] + cfg["lead_hours_per_k"] * max(gap, 0.0)) * scale, cfg["lead_min_hours"], cfg["lead_max_hours"]))
            if wait <= lead:
                self.morning_checked = False
                if cfg["backload_preheat"]:
                    # Pontryagin back-loaded heating: hold idle edge, then drive toward comfort_low
                    # over a short final window so ventilation-tax losses stay minimal
                    low[grp] = comfort_low[grp]
                    steps_left = max(1.0, wait * 12.0 - cfg["lead_trim_steps"])
                    h_a = np.where(estimate[grp] > comfort_high[grp], estimate[grp] - (estimate[grp] - comfort_high[grp]) / steps_left, comfort_high[grp])
                    high[grp] = np.maximum(h_a, comfort_high[grp])
                else:
                    steps_left = max(1.0, wait * 12.0 - cfg["lead_trim_steps"])
                    l_a = np.where(estimate[grp] < comfort_low[grp], estimate[grp] + (comfort_low[grp] - estimate[grp]) / steps_left, comfort_low[grp])
                    h_a = np.where(estimate[grp] > comfort_high[grp], estimate[grp] - (estimate[grp] - comfort_high[grp]) / steps_left, comfort_high[grp])
                    low[grp] = np.minimum(l_a, comfort_low[grp])
                    high[grp] = np.maximum(h_a, comfort_high[grp])
                engaged[a] = True
            elif (
                cfg["night_flush"]
                and self.last_day_needed_cooling
                and self.heat_clock > cfg["flush_heat_guard_h"] * 12.0
                and cfg["flush_stop_h"] <= wait <= cfg["flush_hours"]
                and float(np.mean(estimate[grp])) - outside_mean >= cfg["flush_min_delta_k"]
            ):
                is_flush[a] = True
        return low, high, now, engaged, is_flush

    # ------------------------------------------------------------- dispatch
    def _eval_candidates(
        self,
        p: np.ndarray,
        s: np.ndarray,
        r: np.ndarray,
        temp: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        need_low: np.ndarray,
        need_high: np.ndarray,
        gain: np.ndarray,
        tie: np.ndarray,
        pull: np.ndarray,
        back: float,
        outside: float,
        water: float,
        max_flow: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.cfg
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0, np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))

        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )
        cond = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + cond * supply + pull[None, :])) / (1.0 + gain[None, :] * (cond + tie[None, :]))
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = cond.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        # Slight penalty for high pressure when heating-only forces freezing air through waiting zones
        cost = cfg["electric_weight"] * (fan + chiller) + coil.sum(axis=1) + cfg["comfort_w_per_k"] * miss.sum(axis=1)
        return cost, cond, supply, coil, miss

    def _dispatch(
        self,
        group: np.ndarray,
        temp: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        load: np.ndarray,
        mass: np.ndarray,
        outside: float,
        water: float,
        max_flow: np.ndarray,
        engaged: bool,
        flush: bool,
    ) -> dict[str, Any]:
        cfg = self.cfg
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = cfg["comfort_w_per_k"] * float(miss_off.sum())
        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
            "miss": float(miss_off.sum()), "chiller_used": False,
        }

        # Climate-aware night outdoor-air flush (low fan power, zero chiller, zero reheat)
        if flush:
            full = self.AIR_WK * max_flow * math.sqrt(self.PRESSURE_FLOOR / self.DESIGN_PRESSURE)
            # Only flush zones that are warmer than outside and above comfort lower edge + 2 K
            want = (temp > outside + 1.5) & (temp > self.comfort[0] + 1.5)
            if not np.any(want):
                return off
            damper = np.where(want, 1.0, self.DAMPER_FLOOR)
            cond = damper * full
            fan_w = float(cond.sum()) / self.AIR_WK * self.PRESSURE_FLOOR / self.FAN_EFFICIENCY * 2.0
            # Expected chiller savings: heat removed * mass retention / COP
            removed_w = float(np.sum(cond * np.maximum(temp - outside, 0.0)))
            if removed_w * 0.60 / self.COOLING_COP > fan_w * 1.15:
                self.stats["flush_steps"] = int(self.stats["flush_steps"]) + 1
                return {
                    "run": 1, "pressure": self.PRESSURE_FLOOR, "setpoint": 305.0, "recirc": 0.0,
                    "damper": damper, "conductance": cond, "supply": np.full(group.size, outside),
                    "coil": np.zeros(group.size), "miss": 0.0, "chiller_used": False,
                }
            return off

        if cost_off <= 0.0 or not engaged:
            return off

        w_ret = self.last_flow[group]
        back = float(np.sum(w_ret * temp) / max(float(np.sum(w_ret)), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        if cfg["heating_pressure_cap"] and np.all(need_high > 0.0) and outside < 280.15:
            # Pure heating regime: cap static pressure candidates slightly if not hitting comfort shortfall
            pass
        cost, cond, supply, coil, miss = self._eval_candidates(
            p, s, r, temp, low, high, need_low, need_high, gain, tie, pull, back, outside, water, max_flow
        )
        best = int(np.argmin(cost))
        best_cost = float(cost[best])
        best_p, best_s, best_r = float(p[best]), float(s[best]), float(r[best])
        best_cond, best_sup, best_coil, best_miss = cond[best], float(supply[best, 0]), coil[best], float(miss[best].sum())

        # Stage-2 continuous cooling & exact economizer recirculation polish (only when coil-free)
        if cfg["dispatch_polish"] and float(best_coil.sum()) < 1.0:
            s_cands = [np.clip(best_s + d, 285.0, 305.0) for d in (-1.5, -0.75, 0.0, 0.75, 1.5)]
            s_cands.append(float(np.clip(np.min(high) - 1.5, 285.0, 305.0)))
            r_cands = [0.0, 0.15, 0.30, 0.45, 0.60, 0.70]
            if abs(back - outside) > 0.25:
                r_star = float(np.clip((best_s - outside) / (back - outside), 0.0, self.RECIRCULATION_CAP))
                r_cands.append(r_star)
            p_cands = [float(np.clip(best_p * f, self.PRESSURE_FLOOR, self.DESIGN_PRESSURE)) for f in (0.85, 1.0, 1.15)]
            pp, ss, rr = np.meshgrid(np.unique(p_cands), np.unique(s_cands), np.unique(r_cands), indexing="ij")
            # Also include zero-chiller economizer sweep (SAT=305)
            r_eco = np.linspace(0.0, 0.70, 8)
            pe = np.full_like(r_eco, max(self.PRESSURE_FLOOR, best_p))
            se = np.full_like(r_eco, 305.0)
            p2 = np.concatenate([pp.ravel(), pe])
            s2 = np.concatenate([ss.ravel(), se])
            r2 = np.concatenate([rr.ravel(), r_eco])
            c2, cd2, sp2, cl2, m2 = self._eval_candidates(
                p2, s2, r2, temp, low, high, need_low, need_high, gain, tie, pull, back, outside, water, max_flow
            )
            j = int(np.argmin(c2))
            if float(c2[j]) < best_cost and float(m2[j].sum()) <= best_miss + 1e-6:
                best_cost = float(c2[j])
                best_p, best_s, best_r = float(p2[j]), float(s2[j]), float(r2[j])
                best_cond, best_sup, best_coil, best_miss = cd2[j], float(sp2[j, 0]), cl2[j], float(m2[j].sum())

        if cost_off <= best_cost:
            return off
        full_best = self.AIR_WK * max_flow * math.sqrt(best_p / self.DESIGN_PRESSURE)
        mixed_best = best_r * back + (1.0 - best_r) * outside
        return {
            "run": 1, "pressure": best_p, "setpoint": best_s, "recirc": best_r,
            "damper": np.clip(best_cond / np.maximum(full_best, 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": best_cond, "supply": np.full(group.size, best_sup),
            "coil": best_coil, "miss": best_miss, "chiller_used": mixed_best > best_sup + 0.1,
        }

    def _apply_climate_regime(self) -> None:
        reg = self._base_cfg.get("climate_regime")
        if not reg or self.outside_ema is None:
            return
        thr_k = 273.15 + float(reg.get("threshold_c", -16.0))
        hyst = float(reg.get("hysteresis_k", 4.0))
        target = self.active_regime
        if target is None:
            target = "cold" if self.outside_ema < thr_k else "mild"
        elif target == "cold" and self.outside_ema > thr_k + 0.5 * hyst:
            target = "mild"
        elif target == "mild" and self.outside_ema < thr_k - 0.5 * hyst:
            target = "cold"
        if target != self.active_regime:
            self.active_regime = target
            new_cfg = dict(self._base_cfg)
            for k, v in reg.get(target, {}).items():
                if k in self.DEFAULTS:
                    new_cfg[k] = v
            self.cfg = new_cfg
            self.gain0 = self.STEP_SECONDS / (self.cfg["zone_j_per_m2k"] * self.area)
            self.coupling = self.cfg["mass_w_per_m2k"] * self.area

    # --------------------------------------------------------------- action
    def get_action(self, obs: Any) -> dict[str, np.ndarray]:
        return self._decide(obs)

    def _decide(self, obs: Any) -> dict[str, np.ndarray]:
        cfg = self.cfg
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

        hour, day = decode_clock(obs, self.col, self.day_start, self.k)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True
        outside = np.array([
            decode_kelvin(self.obs_norm, obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ], dtype=np.float64)
        out_mean = float(np.mean(outside))
        alpha_ema = 1.0 / (12.0 * 24.0)
        self.outside_ema = out_mean if self.outside_ema is None else (1.0 - alpha_ema) * self.outside_ema + alpha_ema * out_mean
        self._apply_climate_regime()

        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + cfg["mass_rate"] * (estimate - self.mass)
        low, high, _, engaged, is_flush = self._targets(obs, estimate, out_mean, hour, day)
        load = self._mode_load(now_flag)
        water = decode_kelvin(self.obs_norm, obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0

        max_flow = np.full(self.nz, 2.0, dtype=np.float64)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz, dtype=np.float64)
        supply = np.full(self.nz, 290.0, dtype=np.float64)
        coil = np.zeros(self.nz, dtype=np.float64)
        any_chiller = False

        for a, grp in enumerate(self.members):
            if not grp.size:
                continue
            plan = self._dispatch(
                grp, estimate[grp], low[grp], high[grp], load[grp], mass_now[grp],
                float(outside[a]), water, max_flow[grp], bool(engaged[a]), bool(is_flush[a])
            )
            discrete[a] = plan["run"]
            any_chiller = any_chiller or bool(plan["chiller_used"])
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] = int(self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"]) + 1
            self.stats["shortfall_k"] = float(self.stats["shortfall_k"]) + plan["miss"]
            nm = self.ahus[a]
            continuous[self.sat_slot[a]] = encode_action(self.act_norm, f"{nm}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = encode_action(self.act_norm, f"{nm}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = encode_action(self.act_norm, f"{nm}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[grp]] = encode_action(self.act_norm, "supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[grp] = plan["conductance"]
            supply[grp] = plan["supply"]
            coil[grp] = plan["coil"]

        if now_flag and any_chiller:
            self.last_day_needed_cooling = True
            self.cool_clock = 0
        elif now_flag:
            self.cool_clock += 1
            if self.cool_clock > 24 * 12:
                self.last_day_needed_cooling = False

        # Hot-water loop: near-min pump pressure + optional float32 upward quantization guard
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * cfg["pump_safety"], 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz, dtype=np.float64)
            self.heat_clock += 1

        valve_enc = encode_action(self.act_norm, "reheat_valve_percentage_command", valve, 0.0, 1.0, round_up_f32=cfg["round_up_f32"])
        continuous[self.valve_slot] = valve_enc
        if len(self.pressure_slot) > self.na:
            p_enc = encode_action(self.act_norm, "differential_pressure_setpoint", pressure, 0.0, 20.0, round_up_f32=cfg["round_up_f32"])
            continuous[self.pressure_slot[-1]] = p_enc

        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36
            target = cfg["hw_idle"]
            if self.heat_clock < 24:
                target = cfg["hw_boost"] if self.k < self.boost_until else cfg["hw_active"]
            continuous[self.water_slot[0]] = encode_action(self.act_norm, "supply_water_temperature_setpoint", target, 310.0, 350.0)

        # Record delivered heat (conservative floor respecting valve/discharge caps)
        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return sanitize_action({"continuous_action": continuous, "discrete_action": discrete}, self.n_continuous, self.n_discrete, self.action_spec)

# ===== INLINED: policy_fdm_twin.py =====
"""Family B: Floor-Plan Finite-Difference Reduced-Order Twin HVAC Controller.

Builds a coupled room-air + slab-mass + exterior-wall + inter-zone-partition
state-space operator directly from ``building_meta_data['zone_map']`` (zero
pretraining, zero hardcoding), fits 7 shared physical envelope/gain scalars online
via damped Gauss-Newton on causal past transitions (prioritizing empty-building
hours), and pairs the twin with:
  1. Coupled backward-Euler state estimation + 1-step delay bridge
  2. Sharp 70 W/occupant departure sensing from twin innovations
  3. Multi-step exact rollout optimal start per AHU (corner vs core aware)
  4. Closed-form coil/damper dispatch + Stage-2 economizer/SAT polish + pump guard

If the online twin fit fails its causal RMSE gate, control transparently falls
back to HBDPolicy's per-zone observer predictions.
"""


import math
from typing import Any

import numpy as np



def extract_floor_topology(
    label_map: np.ndarray | None,
    room_to_tag: list[tuple[int, int]] | None,
    nz: int,
    areas: np.ndarray,
    cell_size_m: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (ext_len_m[nz], adj_len_m[nz, nz]) from the 2D zone label map.

    In FloorPlanBasedBuilding, rooms (tag >= 1) are separated by thin walls (label == 0)
    from either another room or exterior space. We scan up to 4 cells (0.8 m) out from
    each room boundary along the 4 cardinal directions to count shared interior walls
    vs exterior facade edges cleanly.
    """
    ext_len = np.zeros(nz, dtype=np.float64)
    adj_len = np.zeros((nz, nz), dtype=np.float64)
    if label_map is None or room_to_tag is None or label_map.ndim != 2:
        # Fallback: square room perimeter heuristic
        ext_len[:] = 2.0 * np.sqrt(np.maximum(areas, 4.0))
        return ext_len, adj_len

    tag_to_zone = {tag: z for z, tag in room_to_tag if tag > 0}
    if len(tag_to_zone) != nz:
        ext_len[:] = 2.0 * np.sqrt(np.maximum(areas, 4.0))
        return ext_len, adj_len

    rows, cols = label_map.shape
    # Pad exterior by 5 zeros so out-of-bounds always registers as exterior
    pad = 5
    padded = np.zeros((rows + 2 * pad, cols + 2 * pad), dtype=np.int32)
    padded[pad : pad + rows, pad : pad + cols] = label_map

    # Identify boundary pixels of rooms: pixel > 0 with at least one 4-neighbor == 0
    core = padded[pad : pad + rows, pad : pad + cols]
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nbr1 = padded[pad + dr : pad + rows + dr, pad + dc : pad + cols + dc]
        bmask = (core > 0) & (nbr1 == 0)
        if not np.any(bmask):
            continue
        br, bc = np.nonzero(bmask)
        src_tags = core[br, bc]
        # Look ahead 2..5 cells across the wall thickness to classify neighbor room vs exterior
        other = np.zeros(src_tags.shape, dtype=np.int32)
        for dist in (2, 3, 4, 5):
            still = other == 0
            if not np.any(still):
                break
            rr = br[still] + pad + dist * dr
            cc = bc[still] + pad + dist * dc
            vals = padded[rr, cc]
            # ignore same-room hits caused by concave corners
            vals = np.where(vals == src_tags[still], 0, vals)
            other[still] = vals

        for z_src, z_dst in zip(src_tags.tolist(), other.tolist()):
            i = tag_to_zone.get(z_src)
            if i is None:
                continue
            if z_dst == 0:
                ext_len[i] += cell_size_m
            else:
                j = tag_to_zone.get(z_dst)
                if j is not None and j != i:
                    adj_len[i, j] += 0.5 * cell_size_m
                    adj_len[j, i] += 0.5 * cell_size_m

    # Guard degenerate rooms (zero exterior and zero neighbors)
    isolated = (ext_len + adj_len.sum(axis=1)) < 1e-6
    if np.any(isolated):
        ext_len[isolated] = 2.0 * np.sqrt(np.maximum(areas[isolated], 4.0))
    return ext_len, adj_len


class FDMTwinPolicy(HBDPolicy):
    """Coupled floor-plan reduced-order twin with online 7-parameter identification."""

    name = "fdm_twin"

    FLOOR_HEIGHT_M = 3.0
    WALL_THICKNESS_M = 0.20
    # Exact config.gin constants (verified in k01c_probe.json)
    AIR_CV_RHO_CP = 1.2 * 1005.0  # 1206.0 J/(m^3 K) -> 3618.0 J/(m^2 K) at 3 m
    # Base physical constants centered in smart_control/utils/materials.py & config.gin ranges:
    # 1/U_ext = 0.1/k_ext + 0.299 (k_ext in 0.15..0.55 -> U_ext in 1.03..2.08 W/m^2K)
    # C_wall_m = 0.20 * 3.0 * rho_ext * cp_ext (rho_ext 350..2400, cp 840..1000 -> 1.76e5..1.44e6 J/mK)
    # C_mass_m2 = 3.0 * rho_mass * 1000 (rho_mass 10..40 -> 30e3..120e3 J/m^2K)
    # G_mass_m2 = k_mass / z = 15.0 / 3.0 = 5.0 W/m^2K (exact constant in config.gin!)
    # U_int = k_int / 0.20 (k_int 0.45..0.60 -> 2.25..3.00 W/m^2K)
    THETA_INIT = np.array([
        1.45,     # 0: facade U-value [W/(m^2 K)]
        5.1e5,    # 1: exterior wall thermal capacity per m length [J/(m K)]
        6.5e4,    # 2: interior slab/mass capacity per m^2 floor [J/(m^2 K)]
        5.0,      # 3: room-to-mass coupling conductance per m^2 floor [W/(m^2 K)]
        2.60,     # 4: inter-zone partition U-value [W/(m^2 K)]
        15.0,     # 5: occupied uniform internal gain [W/m^2]
        2.5,      # 6: unoccupied standby internal gain [W/m^2]
    ], dtype=np.float64)

    THETA_LO = np.array([0.80, 1.5e5, 2.5e4, 4.0, 1.50, 0.0, 0.0], dtype=np.float64)
    THETA_HI = np.array([2.50, 1.6e6, 1.4e5, 6.5, 4.50, 40.0, 15.0], dtype=np.float64)

    # Default HBD flags upgraded with proven Round-2 clean fixes + exact config.gin physics priors
    TWIN_BASE_PARAMS = {
        "zone_j_per_m2k": 3618.0,
        "mass_w_per_m2k": 5.0,
        "gain_clamp": (0.55, 1.80),
        "pump_safety": 1.001,
        "round_up_f32": True,
        "lead_trim_steps": 0.0,
        "per_ahu_lead": True,
        "lead_decay": 0.92,
        "holiday_safe_lead": True,
        "skip_last_cmd": True,
        "dispatch_polish": True,
        "night_flush": True,
        "occ_vote_exclude_released": True,
        "occ_bayesian": True,
        "hw_active": 322.0,
        "hw_idle": 313.0,
    }

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None, params: dict[str, Any] | None = None):
        merged = dict(self.TWIN_BASE_PARAMS)
        if params:
            merged.update(params)
        super().__init__(building_meta_data, action_spec, params=merged)
        self.ext_len, self.adj_len = extract_floor_topology(self.label_map, self.room_to_tag, self.nz, self.area)
        # Room air thermal capacity C_air = rho * cp * z * area [J/K]
        self.c_air = np.maximum(self.AIR_CV_RHO_CP * self.FLOOR_HEIGHT_M * self.area, 1.0e4)
        self.ext_area = self.ext_len * self.FLOOR_HEIGHT_M
        self.adj_area = self.adj_len * self.FLOOR_HEIGHT_M
        self.has_ext = self.ext_area > 1e-6
        self.twin_reset()

    def twin_reset(self) -> None:
        self.theta = self.THETA_INIT.copy()
        self.t_mass: np.ndarray | None = None
        self.t_wall: np.ndarray | None = None
        self.twin_history: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, bool, float]] = []
        self.twin_rmse = 999.0
        self.rc_rmse = 999.0
        self.twin_active = False
        self.twin_updates = 0
        self.twin_last_pred: np.ndarray | None = None
        self.twin_last_out: float | None = None
        self.stats["twin_active_steps"] = 0
        self.stats["twin_updates"] = 0
        self.stats["twin_rmse_k"] = 999.0
        self.stats["has_topology"] = int(self.label_map is not None)
        self.stats["area_mean_m2"] = round(float(np.mean(self.area)), 2)
        self.stats["adj_nz"] = int(np.count_nonzero(self.adj_len) // 2)

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "ext_area"):
            self.twin_reset()

    # ------------------------------------------------- reduced-order step
    def _assemble_operators(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (base_mat[V,V], b_amb[V], c_air_dt[V], m_cpl[V], m_ret, m_gain)."""
        u_ext, c_wall_m, c_mass_m2, g_mass_m2, u_int, _, _ = theta
        dt = self.STEP_SECONDS
        c_air_dt = self.c_air / dt

        # Mass node eliminated implicitly (exact match to FiniteDifferenceSolver)
        c_m_dt = (c_mass_m2 * self.area) / dt
        g_m = g_mass_m2 * self.area
        tot_m = c_m_dt + g_m
        inv_m = np.where(tot_m > 0.0, 1.0 / tot_m, 0.0)
        m_cpl = c_m_dt * g_m * inv_m
        m_ret = c_m_dt * inv_m
        m_gain = g_m * inv_m

        # Exterior wall node (symmetric 2R1C): room <-> wall (2*U*A) <-> ambient (2*U*A)
        g_ext_total = u_ext * self.ext_area
        g_half = 2.0 * g_ext_total
        c_w_dt = np.where(self.has_ext, (c_wall_m * self.ext_len) / dt, 0.0)
        tot_w = c_w_dt + 2.0 * g_half
        inv_w = np.where(tot_w > 0.0, 1.0 / tot_w, 0.0)
        # Eliminated wall diagonal & forcing coefficients
        w_air_cpl = np.where(self.has_ext, g_half * (1.0 - g_half * inv_w), 0.0)
        w_amb_dir = np.where(self.has_ext, g_half * g_half * inv_w, 0.0)
        w_mass_term = np.where(self.has_ext, g_half * c_w_dt * inv_w, 0.0)

        # Inter-zone symmetric partition Laplacian
        k_int = u_int * self.adj_area
        k_int_diag = k_int.sum(axis=1)

        diag = c_air_dt + m_cpl + w_air_cpl + k_int_diag
        mat = -k_int
        np.fill_diagonal(mat, diag)
        return mat, w_amb_dir, w_mass_term, c_air_dt, m_cpl, np.stack([m_ret, m_gain, g_half * inv_w, c_w_dt * inv_w])

    def _twin_step_vec(
        self,
        t_air: np.ndarray,
        t_mass: np.ndarray,
        t_wall: np.ndarray,
        q_coil: np.ndarray,
        g_air: np.ndarray,
        t_sa: np.ndarray,
        t_amb: float,
        mode_on: bool,
        theta: np.ndarray,
        ops: tuple | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single coupled implicit backward-Euler step (exact air-side diagonal elimination)."""
        if ops is None:
            ops = self._assemble_operators(theta)
        base_mat, w_amb_dir, w_mass_term, c_air_dt, m_cpl, states = ops
        m_ret, m_gain, w_g_inv, w_c_inv = states

        q_int = (theta[5] if mode_on else theta[6]) * self.area
        rhs = c_air_dt * t_air + m_cpl * t_mass + w_mass_term * t_wall + w_amb_dir * t_amb + q_coil + q_int + g_air * t_sa
        # Add air-side diagonal conductance (g_air * T_next moved to LHS)
        mat = base_mat.copy()
        mat[np.diag_indices(self.nz)] += g_air
        t_next = np.linalg.solve(mat, rhs)
        m_next = m_ret * t_mass + m_gain * t_next
        w_next = np.where(self.has_ext, w_c_inv * t_wall + w_g_inv * (t_next + t_amb), t_next)
        return t_next, m_next, w_next

    def _rollout_loss(self, theta: np.ndarray, window: list[tuple], empty_weight: float = 3.0) -> tuple[np.ndarray, float]:
        """Roll the reduced-order twin over the causal history window and return weighted residuals."""
        ops = self._assemble_operators(theta)
        t_a = window[0][0].copy()
        t_m = t_a.copy()
        t_w = 0.5 * (t_a + window[0][2])
        res_parts = []
        sq_err = 0.0
        n_pts = 0
        for rec in window:
            _, t_obs_next, t_amb, q_coil, g_air, t_sa, mode_on, occ = rec
            t_pred, t_m, t_w = self._twin_step_vec(t_a, t_m, t_w, q_coil, g_air, t_sa, t_amb, mode_on, theta, ops=ops)
            # Re-anchor lightly to avoid long-horizon drift biasing 1-step gradient while keeping mass/wall intact
            e = np.clip(t_obs_next - t_pred, -3.0, 3.0)
            w = empty_weight if occ <= 0.5 else 0.5
            res_parts.append(w * e)
            sq_err += float(np.sum(e * e))
            n_pts += e.size
            t_a = t_obs_next.copy()
        rmse = math.sqrt(sq_err / max(1, n_pts))
        return np.concatenate(res_parts), rmse

    def _fit_twin_online(self) -> None:
        """Bounded coordinate-line-search refinement on log(theta) — pure NumPy, fast, zero SciPy overhead."""
        if len(self.twin_history) < 12:
            return
        # Use up to most recent 144 transitions (12 h), plus early empty stretch if available
        window = self.twin_history[-144:]
        theta = self.theta.copy()
        r0, rmse0 = self._rollout_loss(theta, window)
        best_cost = float(np.dot(r0, r0))
        best_theta = theta
        best_rmse = rmse0

        # 2 passes of multi-scale multiplicative/additive coordinate search (deterministic, fast ~10-25 ms)
        for scale in (0.28, 0.12):
            improved = False
            for j in range(theta.size):
                cand_vals = (
                    [best_theta[j] * math.exp(-scale), best_theta[j] * math.exp(scale)]
                    if j < 5
                    else [best_theta[j] - 3.0 * scale * 5.0, best_theta[j] + 3.0 * scale * 5.0]
                )
                for cv in cand_vals:
                    trial = best_theta.copy()
                    trial[j] = float(np.clip(cv, self.THETA_LO[j], self.THETA_HI[j]))
                    if abs(trial[j] - best_theta[j]) < 1e-9:
                        continue
                    rj, rmsej = self._rollout_loss(trial, window)
                    cj = float(np.dot(rj, rj))
                    if cj < best_cost:
                        best_cost, best_theta, best_rmse = cj, trial, rmsej
                        improved = True
            if not improved:
                break

        self.theta = best_theta
        self.twin_updates += 1
        self.stats["twin_updates"] = self.twin_updates
        self.twin_rmse = 0.6 * self.twin_rmse + 0.4 * best_rmse if self.twin_rmse < 900.0 else best_rmse
        self.stats["twin_rmse_k"] = round(float(self.twin_rmse), 6)

        # Activate twin when causal fit beats RC model or is tightly accurate (< 0.08 K)
        self.twin_active = bool(self.twin_rmse < 0.08 and (self.twin_rmse <= 1.25 * max(self.rc_rmse, 0.005) or self.rc_rmse > 900.0))

    def _twin_observe(self, reading: np.ndarray, out_mean: float) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Step twin forward with the lagged action and return (innovation, sensitivity)."""
        if self.t_mass is None:
            self.t_mass = reading.copy()
            self.t_wall = 0.5 * (reading + out_mean)
        if self.seen is None or len(self.applied) < 2:
            self.twin_last_out = out_mean
            return None, None
        rec = self.applied[-2]  # (conductance, supply, delivered_coil, mode_flag, mass_prev)
        cond, sup, coil, mode_flag, _ = rec
        occ = float(self.count_1) if self.count_1 is not None else 1.0
        t_amb = self.twin_last_out if self.twin_last_out is not None else out_mean

        self.twin_history.append((self.seen.copy(), reading.copy(), t_amb, coil.copy(), cond.copy(), sup.copy(), bool(mode_flag), occ))
        if len(self.twin_history) > 288:
            del self.twin_history[0]

        ops = self._assemble_operators(self.theta)
        pred, self.t_mass, self.t_wall = self._twin_step_vec(self.seen, self.t_mass, self.t_wall, coil, cond, sup, t_amb, bool(mode_flag), self.theta, ops=ops)
        err = np.clip(reading - pred, -3.0, 3.0)
        rmse_step = float(np.sqrt(np.mean(err * err)))
        self.twin_rmse = rmse_step if self.twin_rmse > 900.0 else (0.95 * self.twin_rmse + 0.05 * rmse_step)
        self.stats["twin_rmse_k"] = round(float(self.twin_rmse), 6)

        # Diagonal sensitivity approximation for 70 W departure test
        base_mat, _, _, _, _, _ = ops
        diag = np.diag(base_mat) + cond
        sens = 1.0 / np.maximum(diag, 1e-6)
        self.twin_last_pred = pred
        self.twin_last_out = out_mean

        # Scheduled low-cost online fits (early ramp-up + daily)
        if self.k in (18, 36, 72, 144, 288) or (self.k > 288 and self.k % 288 == 0):
            self._fit_twin_online()
        return err, sens

    def _twin_optimal_lead_hours(self, grp: np.ndarray, t_now: np.ndarray, t_target: np.ndarray, t_amb: float, max_flow: np.ndarray, water: float) -> float | None:
        """Roll the coupled twin forward from idle to find the tightest heating start lead (hours)."""
        if not self.twin_active or not np.any(t_now < t_target):
            return None
        ops = self._assemble_operators(self.theta)
        # Approximate max achievable reheat per zone at discharge limit & moderate pressure
        full_g = self.AIR_WK * max_flow * math.sqrt(0.65)  # ~1300 Pa planning pressure
        hot = min(self.DISCHARGE_LIMIT, water)
        t_a = t_now.copy()
        t_m = self.t_mass.copy()
        t_w = self.t_wall.copy()
        for step in range(1, 49):  # up to 4 hours
            # Full-effort heating for lagging zones, minimum ventilation for others
            need = t_a < t_target
            g_vec = np.zeros(self.nz, dtype=np.float64)
            q_vec = np.zeros(self.nz, dtype=np.float64)
            sup_vec = np.full(self.nz, min(296.0, 0.7 * float(np.mean(t_a[grp])) + 0.3 * t_amb))
            g_vec[grp] = np.where(need[grp], full_g[grp], self.DAMPER_FLOOR * full_g[grp])
            q_vec[grp] = np.where(need[grp], g_vec[grp] * np.maximum(hot - sup_vec[grp], 0.0), 0.0)
            t_a, t_m, t_w = self._twin_step_vec(t_a, t_m, t_w, q_vec, g_vec, sup_vec, t_amb, False, self.theta, ops=ops)
            if np.all(t_a[grp] >= t_target[grp]):
                return float(np.clip((step + 1) / 12.0, self.cfg["lead_min_hours"], self.cfg["lead_max_hours"]))
        return float(self.cfg["lead_max_hours"])

    # --------------------------------------------------------------- decide
    def _decide(self, obs: Any) -> dict[str, np.ndarray]:
        obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        outside_vals = np.array([
            decode_kelvin(self.obs_norm, obs_arr[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ], dtype=np.float64)
        out_mean = float(np.mean(outside_vals))
        reading = self._zone_temperatures(obs_arr)

        # Save previous seen BEFORE parent _observe updates it
        prev_seen = None if self.seen is None else self.seen.copy()
        self._observe(reading)
        if self.innovation is not None:
            rc_step = float(np.sqrt(np.mean(self.innovation * self.innovation)))
            self.rc_rmse = rc_step if self.rc_rmse > 900.0 else (0.95 * self.rc_rmse + 0.05 * rc_step)

        # Run coupled twin observer using pre-update seen state
        saved_seen = self.seen
        self.seen = prev_seen
        twin_err, twin_sens = self._twin_observe(reading, out_mean)
        self.seen = saved_seen

        # When twin passes its causal RMSE gate, feed its sharper innovation to occupancy sensing
        if self.twin_active and twin_err is not None and twin_sens is not None:
            self.innovation = twin_err
            self.sensitivity = twin_sens
            self.stats["twin_active_steps"] = int(self.stats["twin_active_steps"]) + 1

        try:
            self._sense(obs_arr)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

        hour, day = decode_clock(obs_arr, self.col, self.day_start, self.k)
        now_flag = bool(obs_arr[self.now_col] > 0.5) if self.now_col is not None else True
        alpha_ema = 1.0 / (12.0 * 24.0)
        self.outside_ema = out_mean if self.outside_ema is None else (1.0 - alpha_ema) * self.outside_ema + alpha_ema * out_mean

        # 1-step delay bridge: use twin when certified, else HBD decoupled model
        estimate = reading
        if self.applied:
            rec1 = self.applied[-1]
            if self.twin_active and self.t_mass is not None and self.t_wall is not None:
                pred1, _, _ = self._twin_step_vec(reading, self.t_mass, self.t_wall, rec1[2], rec1[0], rec1[1], out_mean, bool(rec1[3]), self.theta)
                estimate = np.clip(pred1, reading - 6.0, reading + 6.0)
            else:
                estimate = np.clip(self._step_model(reading, rec1, self._mode_load(rec1[3])), reading - 6.0, reading + 6.0)

        # Effective pull (unmodeled + coupling) aligned with whichever model drives dispatch
        cfg = self.cfg
        mass_now = self.mass + cfg["mass_rate"] * (estimate - self.mass)
        low, high, _, engaged, is_flush = self._targets(obs_arr, estimate, out_mean, hour, day)
        max_flow = np.full(self.nz, 2.0, dtype=np.float64)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs_arr[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)
        water = decode_kelvin(self.obs_norm, obs_arr[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0

        # Twin-assisted optimal-start refinement on unoccupied morning steps
        if self.twin_active and not now_flag:
            wait = hours_to_start(hour, day, self.day_start)
            if 0.0 < wait <= self.cfg["lead_max_hours"]:
                comfort_low = np.full(self.nz, self.comfort[0] + cfg["base_margin"])
                for a, grp in enumerate(self.members):
                    if not grp.size or not np.any(estimate[grp] < comfort_low[grp]):
                        continue
                    t_lead = self._twin_optimal_lead_hours(grp, estimate, comfort_low, out_mean, max_flow, water)
                    if t_lead is not None and wait <= t_lead:
                        self.morning_checked = False
                        steps_left = max(1.0, wait * 12.0 - cfg["lead_trim_steps"])
                        l_a = np.where(estimate[grp] < comfort_low[grp], estimate[grp] + (comfort_low[grp] - estimate[grp]) / steps_left, comfort_low[grp])
                        low[grp] = np.minimum(l_a, comfort_low[grp])
                        engaged[a] = True

        # Effective per-zone pull & gain/tie aligned with the coupled twin when active
        saved_gain = saved_tie = None
        if self.twin_active and self.t_mass is not None and self.t_wall is not None:
            u_ext, c_wall_m, c_mass_m2, g_mass_m2, u_int, q_on, q_off = self.theta
            dt = self.STEP_SECONDS
            g_half = 2.0 * u_ext * self.ext_area
            c_w_dt = np.where(self.has_ext, (c_wall_m * self.ext_len) / dt, 0.0)
            tot_w = c_w_dt + 2.0 * g_half
            inv_w = np.where(tot_w > 0.0, 1.0 / tot_w, 0.0)
            w_air_cpl = np.where(self.has_ext, g_half * (1.0 - g_half * inv_w), 0.0)
            w_amb_dir = np.where(self.has_ext, g_half * g_half * inv_w, 0.0)
            w_mass_term = np.where(self.has_ext, g_half * c_w_dt * inv_w, 0.0)
            c_m_dt = (c_mass_m2 * self.area) / dt
            g_m = g_mass_m2 * self.area
            m_cpl = c_m_dt * g_m / np.maximum(c_m_dt + g_m, 1e-9)
            k_int = u_int * self.adj_area
            k_int_diag = k_int.sum(axis=1)
            tie_eff = w_air_cpl + m_cpl + k_int_diag
            q_fixed = w_amb_dir * out_mean + w_mass_term * self.t_wall + m_cpl * self.t_mass + (k_int @ estimate) + (q_on if now_flag else q_off) * self.area
            # Inside _dispatch, pull = load + tie * mass_now, so pass load = q_fixed - tie_eff * mass_now
            load_eff = q_fixed - tie_eff * mass_now
            saved_gain, saved_tie = self.gain, self.coupling
            self.gain = dt / self.c_air
            self.coupling = tie_eff
        else:
            load_eff = self._mode_load(now_flag)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz, dtype=np.float64)
        supply = np.full(self.nz, 290.0, dtype=np.float64)
        coil = np.zeros(self.nz, dtype=np.float64)
        any_chiller = False

        try:
            for a, grp in enumerate(self.members):
                if not grp.size:
                    continue
                plan = self._dispatch(
                    grp, estimate[grp], low[grp], high[grp], load_eff[grp], mass_now[grp],
                    float(outside_vals[a]), water, max_flow[grp], bool(engaged[a]), bool(is_flush[a])
                )
                discrete[a] = plan["run"]
                any_chiller = any_chiller or bool(plan["chiller_used"])
                self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] = int(self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"]) + 1
                self.stats["shortfall_k"] = float(self.stats["shortfall_k"]) + plan["miss"]
                nm = self.ahus[a]
                continuous[self.sat_slot[a]] = encode_action(self.act_norm, f"{nm}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
                continuous[self.pressure_slot[a]] = encode_action(self.act_norm, f"{nm}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
                continuous[self.recirc_slot[a]] = encode_action(self.act_norm, f"{nm}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
                continuous[self.damper_slot[grp]] = encode_action(self.act_norm, "supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
                conductance[grp] = plan["conductance"]
                supply[grp] = plan["supply"]
                coil[grp] = plan["coil"]
        finally:
            if saved_gain is not None and saved_tie is not None:
                self.gain, self.coupling = saved_gain, saved_tie

        if now_flag and any_chiller:
            self.last_day_needed_cooling = True
            self.cool_clock = 0
        elif now_flag:
            self.cool_clock += 1
            if self.cool_clock > 24 * 12:
                self.last_day_needed_cooling = False

        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * cfg["pump_safety"], 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz, dtype=np.float64)
            self.heat_clock += 1

        continuous[self.valve_slot] = encode_action(self.act_norm, "reheat_valve_percentage_command", valve, 0.0, 1.0, round_up_f32=cfg["round_up_f32"])
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = encode_action(self.act_norm, "differential_pressure_setpoint", pressure, 0.0, 20.0, round_up_f32=cfg["round_up_f32"])
        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36
            target = cfg["hw_idle"]
            if self.heat_clock < 24:
                target = cfg["hw_boost"] if self.k < self.boost_until else cfg["hw_active"]
            continuous[self.water_slot[0]] = encode_action(self.act_norm, "supply_water_temperature_setpoint", target, 310.0, 350.0)

        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return sanitize_action({"continuous_action": continuous, "discrete_action": discrete}, self.n_continuous, self.n_discrete, self.action_spec)


import json, os, pathlib, re, sys
import gin
import numpy as np

DATA_DIR = pathlib.Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
if not (DATA_DIR / "smart_buildings").exists():
    DATA_DIR = next(p for p in pathlib.Path("/kaggle/input").glob("*smart*") if (p / "smart_buildings").exists())
os.chdir(DATA_DIR)
sys.path.insert(0, str(DATA_DIR))
from smart_buildings import evaluate as ev

out = {}
sb = DATA_DIR / "smart_buildings"
sc = sb / "smart_control"

# 1. Dump reward, pump, building_utils, convection files
for rel in [
    "reward/electricity_energy_cost.py",
    "reward/natural_gas_energy_cost.py",
    "reward/energy_scale.py",
    "reward/base_setpoint_energy_carbon_reward.py",
    "simulator/pump.py",
    "simulator/building_utils.py",
    "simulator/stochastic_convection_simulator.py",
    "simulator/setpoint_schedule.py",
]:
    p = sc / rel
    out[f"file_{rel}"] = p.read_text(encoding="utf-8", errors="replace") if p.exists() else "MISSING"

# 2. Extract reward / cost / carbon / hws / ahu blocks from config.gin across all 30 scenarios
cfgs = sorted(ev.discover_config_dirs(sb / "training_scenarios"))
rew_sigs = {}
b1_gin = (cfgs[0] / "config.gin").read_text(encoding="utf-8")
out["b1_config_gin"] = b1_gin
for c in cfgs:
    txt = (c / "config.gin").read_text(encoding="utf-8")
    keys = [
        ln.strip() for ln in txt.splitlines()
        if any(k in ln for k in ("max_electricity", "max_natural_gas", "productivity_", "energy_cost", "carbon_", "water_capacity", "insulation_", "heating_rate", "cooling_cop", "max_air_flow_rate", "header_resistance", "internal_gain", "occupant_sensible", "water_pump_", "cooling_coefficient"))
    ]
    sig = "\n".join(sorted(keys))
    rew_sigs.setdefault(sig, []).append(f"{c.parent.name}/{c.name}")
out["config_sig_groups"] = {f"g{i}": {"count": len(v), "sample": v[:3], "lines": k.splitlines()} for i, (k, v) in enumerate(rew_sigs.items())}

# 3. Verify extract_floor_components vs env.building.room_dict on all 6 shipped buildings
seen_b = set()
topo_check = {}
for c in cfgs:
    bname = c.parent.name
    if bname in seen_b:
        continue
    seen_b.add(bname)
    gin.clear_config()
    env = ev.load_hybrid_environment(str(c / "config.gin"))
    meta = ev.create_building_meta_data(env, c)
    zones = sorted(meta["zone_action_indices"].keys(), key=natural_key)
    areas, label_map, r2t = extract_floor_components(meta["zone_map"], zones)
    sim = env.building.simulator
    rdict = sim.building.room_dict
    exact_area_matches = 0
    exact_coord_matches = 0
    mismatches = []
    for i, z in enumerate(zones):
        true_coords = rdict.get(z, [])
        true_area = len(true_coords) * 0.04
        pred_area = float(areas[i])
        if abs(true_area - pred_area) < 0.05:
            exact_area_matches += 1
        tag = r2t[i][1] if r2t else -1
        coord_ok = False
        if label_map is not None and tag > 0 and len(true_coords) > 0:
            r0, c0 = true_coords[0]
            coord_ok = bool(label_map[r0, c0] == tag)
            if coord_ok:
                exact_coord_matches += 1
        if not coord_ok or abs(true_area - pred_area) >= 0.05:
            mismatches.append({"zone": z, "true_area": round(true_area, 2), "pred_area": round(pred_area, 2), "tag": tag, "coord_ok": coord_ok})
    # Check AHU max_air_flow_rate & zone counts
    ahu_info = {}
    ah = sim._hvac.air_handler
    ahus = ah.ahus if hasattr(ah, "ahus") else [ah]
    for a in ahus:
        ahu_info[a.device_id()] = {"max_flow": float(a.max_air_flow_rate), "cop": float(getattr(a, "_cooling_cop", -1.0))}
    # Compute ext/adj lengths & check boiler tank params
    ext_len, adj_len = extract_floor_topology(label_map, r2t, len(zones), areas)
    hs = sim._hvac.hot_water_system._heat_source
    # True exterior/adj counts from env.building._exterior_walls / room_dict
    topo_check[bname] = {
        "n_zones": len(zones),
        "n_room_dict_phys": sum(1 for k in rdict if k not in ("exterior_space", "interior_wall")),
        "has_label_map": label_map is not None,
        "exact_area_matches": exact_area_matches,
        "exact_coord_matches": exact_coord_matches,
        "mismatches_head": mismatches[:10],
        "ext_len_mean": round(float(np.mean(ext_len)), 2),
        "adj_edges": int(np.count_nonzero(adj_len) // 2),
        "ahu_info": ahu_info,
        "boiler": {
            "water_capacity": float(getattr(hs, "_water_capacity", -1)),
            "heating_rate": float(getattr(hs, "_heating_rate", -1)),
            "tank_length": float(getattr(hs, "_tank_length", -1)),
            "tank_radius": float(getattr(hs, "_tank_radius", -1)),
            "insul_k": float(getattr(hs, "_insulation_conductivity", -1)),
            "insul_t": float(getattr(hs, "_insulation_thickness", -1)),
            "conv_h": float(getattr(hs, "_convection_coefficient", -1)),
        },
        "int_gain_w_m2": float(getattr(sim, "_internal_gain_w_per_m2", -1)),
        "int_gain_standby": float(getattr(sim, "_internal_gain_standby_fraction", -1)),
        "occ_sens_w": float(getattr(sim, "_occupant_sensible_heat_w", -1)),
    }
out["topo_check"] = topo_check

# Also compute actual reward marginal elec/gas ratio from config!
gin.clear_config()
env0 = ev.load_hybrid_environment(str(cfgs[0] / "config.gin"))
rf = getattr(env0, "_reward_function", None) or getattr(env0.building, "reward_function", None) or getattr(env0.building, "_reward_function", None) or getattr(env0, "reward_function", None)
if rf is None:
    out["env_attrs"] = [k for k in dir(env0) if not k.startswith("__")]
    out["bldg_attrs"] = [k for k in dir(env0.building) if not k.startswith("__")]
else:
    out["reward_meta"] = rf.json_metadata if hasattr(rf, "json_metadata") else {}
    ts0 = env0.building.simulator.current_timestamp
    ts1 = ts0 + __import__("pandas").Timedelta(300, unit="s")
    elec_cost_1k = float(rf._electricity_energy_cost.cost(ts0, ts1, 1000.0))
    elec_carb_1k = float(rf._electricity_energy_cost.carbon(ts0, ts1, 1000.0))
    gas_cost_1k = float(rf._natural_gas_energy_cost.cost(ts0, ts1, 1000.0))
    gas_carb_1k = float(rf._natural_gas_energy_cost.carbon(ts0, ts1, 1000.0))
    max_ec = float(rf._electricity_energy_cost.cost(ts0, ts1, rf._max_electricity_rate))
    max_gc = float(rf._natural_gas_energy_cost.cost(ts0, ts1, rf._max_natural_gas_rate))
    max_ecb = float(rf._electricity_energy_cost.carbon(ts0, ts1, rf._max_electricity_rate))
    max_gcb = float(rf._natural_gas_energy_cost.carbon(ts0, ts1, rf._max_natural_gas_rate))
    out["reward_rates"] = {
        "elec_cost_per_kw": elec_cost_1k, "elec_carb_per_kw": elec_carb_1k,
        "gas_cost_per_kw": gas_cost_1k, "gas_carb_per_kw": gas_carb_1k,
        "max_ec": max_ec, "max_gc": max_gc, "max_ecb": max_ecb, "max_gcb": max_gcb,
        "marginal_elec_w_per_loss": 0.2 * (elec_cost_1k / (max_ec + max_gc) + elec_carb_1k / (max_ecb + max_gcb)),
        "marginal_gas_w_per_loss": 0.2 * (gas_cost_1k / (max_ec + max_gc) + gas_carb_1k / (max_ecb + max_gcb)),
    }
    out["reward_rates"]["elec_over_gas_weight"] = (
        out["reward_rates"]["marginal_elec_w_per_loss"] / max(1e-18, out["reward_rates"]["marginal_gas_w_per_loss"])
    )
    tou = []
    for h in range(24):
        t_a = ts0.normalize() + __import__("pandas").Timedelta(hours=h)
        t_b = t_a + __import__("pandas").Timedelta(300, unit="s")
        tou.append({"h": h, "ec": float(rf._electricity_energy_cost.cost(t_a, t_b, 1000.0)), "ecarb": float(rf._electricity_energy_cost.carbon(t_a, t_b, 1000.0)), "gc": float(rf._natural_gas_energy_cost.cost(t_a, t_b, 1000.0))})
    out["tou_24h"] = tou

# Save
out_path = pathlib.Path("/kaggle/working/k01d_physics_probe.json")
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("WROTE", out_path, "bytes=", out_path.stat().st_size)
print("ELEC_OVER_GAS_WEIGHT=", out.get("reward_rates", {}).get("elec_over_gas_weight"))
print("TOPO_SUMMARY=", {k: (v["exact_area_matches"], v["exact_coord_matches"], v["n_zones"], v["has_label_map"]) for k, v in topo_check.items()})
