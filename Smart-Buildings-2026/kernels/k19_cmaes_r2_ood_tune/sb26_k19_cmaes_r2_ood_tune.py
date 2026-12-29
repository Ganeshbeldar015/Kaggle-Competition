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

# ===== INLINED: safety.py =====
"""Action sanitizer and exception-safe policy wrapper for zero-crash Kaggle submissions."""


from typing import Any

import numpy as np


def sanitize_action(
    action: dict[str, Any],
    n_continuous: int,
    n_discrete: int,
    action_spec: Any = None,
) -> dict[str, np.ndarray]:
    """Guarantee exact shape, dtype, finiteness, and spec bounds for hybrid actions."""
    c_low, c_high = -1.0, 1.0
    d_low, d_high = 0, 1
    if action_spec is not None and isinstance(action_spec, dict):
        if "continuous_action" in action_spec:
            c_low = np.asarray(action_spec["continuous_action"].low, dtype=np.float32)
            c_high = np.asarray(action_spec["continuous_action"].high, dtype=np.float32)
        if "discrete_action" in action_spec:
            d_low = np.asarray(action_spec["discrete_action"].low, dtype=np.int32)
            d_high = np.asarray(action_spec["discrete_action"].high, dtype=np.int32)

    cont = np.asarray(action["continuous_action"], dtype=np.float64).reshape(-1)
    disc = np.asarray(action["discrete_action"]).reshape(-1)
    if cont.size != n_continuous or disc.size != n_discrete:
        raise ValueError(f"Action shape mismatch: cont={cont.size}/{n_continuous}, disc={disc.size}/{n_discrete}")
    cont = np.nan_to_num(cont, nan=-1.0, posinf=1.0, neginf=-1.0)
    cont = np.clip(cont, c_low, c_high).astype(np.float32)
    disc = np.rint(np.nan_to_num(disc.astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0))
    disc = np.clip(disc, d_low, d_high).astype(np.int32)
    return {"continuous_action": cont, "discrete_action": disc}


class GuardedPolicy:
    """Wrap a primary controller with NaN observation repair and clean failover."""

    def __init__(self, primary: Any, n_continuous: int, n_discrete: int, valve_slots: np.ndarray, action_spec: Any = None, fallback: Any = None):
        self.primary = primary
        self.fallback = fallback
        self.n_continuous = int(n_continuous)
        self.n_discrete = int(n_discrete)
        self.valve_slots = np.asarray(valve_slots, dtype=np.int32)
        self.action_spec = action_spec
        self.last_obs: np.ndarray | None = None
        self.last_action: dict[str, np.ndarray] | None = None
        self.guarded_steps = 0

    def _safe_obs(self, obs: Any) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(arr)):
            base = self.last_obs if (self.last_obs is not None and self.last_obs.size == arr.size) else np.zeros_like(arr)
            arr = np.where(np.isfinite(arr), arr, base)
        self.last_obs = arr.copy()
        return arr

    def get_action(self, obs: Any) -> dict[str, np.ndarray]:
        clean_obs = self._safe_obs(obs)
        try:
            act = self.primary.get_action(clean_obs)
            act = sanitize_action(act, self.n_continuous, self.n_discrete, self.action_spec)
            self.last_action = act
            return act
        except Exception:
            self.guarded_steps += 1
            if self.fallback is not None:
                try:
                    act = self.fallback.get_action(clean_obs)
                    act = sanitize_action(act, self.n_continuous, self.n_discrete, self.action_spec)
                    self.last_action = act
                    return act
                except Exception:
                    pass
            if self.last_action is not None:
                return self.last_action
            cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
            cont[self.valve_slots] = -1.0
            disc = np.ones(self.n_discrete, dtype=np.int32)
            return sanitize_action({"continuous_action": cont, "discrete_action": disc}, self.n_continuous, self.n_discrete, self.action_spec)

# ===== INLINED: stats.py =====
"""Paired comparison, reversal probability, and building-clustered bootstrap CIs."""


from collections.abc import Sequence

import numpy as np


def paired_summary(
    loss_a: Sequence[float],
    loss_b: Sequence[float],
    buildings: Sequence[str] | None = None,
    n_halves: int = 10_000,
    n_boot: int = 5_000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compare candidate A vs baseline B on identical scenarios (lower loss is better).

    d = loss_a - loss_b; negative d means A beats B.
    """
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired inputs must be non-empty arrays with identical shapes")
    d = a - b
    n = d.size
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    rel_pct = float(100.0 * mean_d / max(float(np.mean(b)), 1e-12))
    wins = int(np.sum(d < 0.0))
    ties = int(np.sum(d == 0.0))

    rng = np.random.default_rng(seed)
    half = max(1, n // 2)
    rev = 0
    if mean_d != 0.0 and n >= 2:
        for _ in range(n_halves):
            idx = rng.choice(n, size=half, replace=False)
            if np.mean(d[idx]) * mean_d < 0.0:
                rev += 1
        reversal_p = rev / n_halves
    else:
        reversal_p = 0.0

    # Building-clustered bootstrap when building IDs are supplied
    if buildings is not None and len(buildings) == n:
        uniq = sorted(set(buildings))
        groups = [d[[i for i, g in enumerate(buildings) if g == u]] for u in uniq]
        nb = len(groups)
        boots = np.empty(n_boot, dtype=np.float64)
        for i in range(n_boot):
            pick = rng.integers(0, nb, size=nb)
            vals = np.concatenate([groups[p] for p in pick])
            boots[i] = np.mean(vals)
    else:
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = np.mean(d[idx], axis=1)

    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_d": mean_d,
        "rel_pct": rel_pct,
        "std_d": std_d,
        "wins": wins,
        "ties": ties,
        "losses": int(n - wins - ties),
        "reversal_p": float(reversal_p),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


def lb_se_estimate(std_d: float, n_public: int = 10, n_total: int = 30) -> float:
    """Finite-population standard error of paired difference on the public split."""
    if n_total <= 1 or n_public <= 0 or n_public > n_total:
        raise ValueError("Invalid split counts")
    return float(std_d * np.sqrt((n_total - n_public) / ((n_total - 1) * n_public)))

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
        "exact_comfort_price": False,  # Exact k01d-verified marginal regret/gas W/K during occupied steps
        "exact_comfort_scale": 1.0,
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
        "hw_adaptive": False,         # Scale active boiler setpoint with outside_ema (312..hw_adaptive_max K)
        "hw_adaptive_max": 338.0,
        "engage_idle_miss": False,    # Allow AHU to defend idle_low during extreme unoccupied freezes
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
        "heating_p_polish": False,    # Stage-2b continuous 1D static pressure polish on heating steps
        "exact_recirc": False,        # 1-pass PR #3 damper-weighted return-air T_rec fixed point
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
        "occ_bayesian_multi": False,  # Exact per-zone seat-count posterior for cap >= 2 buildings
        "occ_bayesian_all_temps": False,  # Allow Bayesian release below -5 C (cold-weather ablation)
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
        self.seat_dist: np.ndarray | None = None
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
            "max_occ_dev_k": 0.0,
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
            self.seat_dist = None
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
            self.seat_dist = None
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
        if cfg["occ_bayesian_multi"] and cap >= 2 and (self.seat_dist is None or self.seat_dist.shape[1] != cap + 1):
            sd = np.zeros((self.nz, cap + 1), dtype=np.float64)
            rem = np.clip(cap - self.departures, 0, cap)
            sd[np.arange(self.nz), rem] = 1.0
            self.seat_dist = sd

        if strict_ok and int(credit.sum()) == moved and not np.any(self.departures + credit > cap):
            self.departures += credit
            self.stats["departures_credited"] = int(self.stats["departures_credited"]) + moved
            if self.seat_dist is not None:
                for z in np.flatnonzero(credit > 0):
                    d_z = int(credit[z])
                    shifted = np.zeros(cap + 1, dtype=np.float64)
                    shifted[: cap + 1 - d_z] = self.seat_dist[z, d_z:]
                    s_tot = float(shifted.sum())
                    self.seat_dist[z] = shifted / s_tot if s_tot > 1e-12 else np.eye(1, cap + 1, 0)[0]
            new_rel = self.departures >= cap
            self.released |= new_rel
            self.seat_occ_prob[new_rel] = 0.0
            return

        # Optional Bayesian odds release (cap == 1, or generalized seat-count posterior when occ_bayesian_multi)
        if not cfg["occ_bayesian"]:
            return
        if cap != 1 and not cfg["occ_bayesian_multi"]:
            return
        is_mild = self.outside_ema is not None and self.outside_ema > 268.15  # > -5 C
        if not (is_mild or cfg["occ_bayesian_all_temps"]):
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
                targets = alive[top_k]
                if cap == 1:
                    self.departures[targets] = 1
                    self.released[targets] = True
                    self.seat_occ_prob[targets] = 0.0
                    self.stats["departures_credited"] = int(self.stats["departures_credited"]) + moved
                elif self.seat_dist is not None:
                    self.departures[targets] = np.minimum(self.departures[targets] + 1, cap)
                    for z in targets:
                        shifted = np.zeros(cap + 1, dtype=np.float64)
                        shifted[:cap] = self.seat_dist[z, 1:]
                        s_tot = float(shifted.sum())
                        self.seat_dist[z] = shifted / s_tot if s_tot > 1e-12 else np.eye(1, cap + 1, 0)[0]
                    new_rel = (self.departures >= cap) | (self.seat_dist[:, 0] > 1.0 - 1.0 / max(cfg["occ_bayes_odds"], 2.0))
                    new_rel &= ~self.released
                    if int(self.released.sum() + new_rel.sum()) < self.nz:
                        self.released |= new_rel
                    self.stats["departures_credited"] = int(self.stats["departures_credited"]) + moved
            return
        # Single departure: generalized seat-count Bayesian filter for cap >= 2
        if cap >= 2 and self.seat_dist is not None:
            s = max(sigma_p, 0.08)
            counts_vec = np.arange(cap + 1, dtype=np.float64)
            exp_occ = self.seat_dist[alive] @ counts_vec
            ll = -0.5 * ((people[alive] - 1.0) / s) ** 2
            ll -= np.max(ll)
            w = np.maximum(exp_occ, 0.0) * np.exp(ll)
            w_sum = float(np.sum(w))
            if w_sum > 1e-12:
                post_leave = w / w_sum
                for idx_a, z in enumerate(alive):
                    q = float(post_leave[idx_a])
                    ec = float(exp_occ[idx_a])
                    if q < 1e-9 or ec < 1e-9:
                        continue
                    leave_dist = np.zeros(cap + 1, dtype=np.float64)
                    leave_dist[:cap] = (counts_vec[1:] * self.seat_dist[z, 1:]) / ec
                    updated = (1.0 - q) * self.seat_dist[z] + q * leave_dist
                    self.seat_dist[z] = updated / max(float(updated.sum()), 1e-12)
                odds_need = cfg["occ_bayes_odds"] * max(1.0, 10.0 / max(1.0, count))
                thresh_empty = 1.0 - 1.0 / (1.0 + odds_need)
                rel_idx = alive[self.seat_dist[alive, 0] > thresh_empty]
                if rel_idx.size > 0 and (int(self.released.sum()) + rel_idx.size) < self.nz:
                    self.released[rel_idx] = True
                    self.departures[rel_idx] = cap
                    self.stats["departures_credited"] = int(self.stats["departures_credited"]) + int(rel_idx.size)
            return
        # Single departure (cap == 1): soft Bayesian update weighted by seat occupancy probability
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
            if not self.morning_checked and elapsed < 0.5:
                # Defer lead update while building is empty so holidays don't inflate lead_scale
                if cfg["holiday_safe_lead"] and np.isfinite(count) and count == 0.0:
                    pass
                else:
                    if cfg["per_ahu_lead"]:
                        for a, grp in enumerate(self.members):
                            if not grp.size:
                                continue
                            late = float(np.max(np.maximum(self.comfort[0] - estimate[grp], estimate[grp] - self.comfort[1])))
                            self.ahu_lead_scale[a] = float(np.clip(self.ahu_lead_scale[a] * (1.3 if late > 0.25 else cfg["lead_decay"]), 0.5, 4.0))
                    else:
                        late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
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
            occ_mask = ~self.released if (cfg["occ_enabled"] and not self.sense_dead and not self.day_off and self.leaving) else np.ones(self.nz, dtype=bool)
            if np.any(occ_mask):
                dev_now = float(np.max(np.maximum(self.comfort[0] - estimate[occ_mask], estimate[occ_mask] - self.comfort[1])))
                self.stats["max_occ_dev_k"] = max(float(self.stats["max_occ_dev_k"]), max(0.0, dev_now))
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
            elif cfg["engage_idle_miss"] and bool(np.any(estimate[grp] < idle_low[grp])):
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
    def _comfort_cost(self, miss: np.ndarray, zone_w: np.ndarray) -> np.ndarray:
        """Exact linear (<= 5 K) + quadratic (> 5 K) regret cost per candidate row."""
        lin = np.minimum(miss, 5.0)
        exc = np.maximum(miss - 5.0, 0.0)
        return ((lin + (exc * exc) / 5.0) * zone_w[None, :]).sum(axis=1)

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
        zone_w: np.ndarray | None = None,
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
        zw = zone_w if zone_w is not None else np.full(temp.size, cfg["comfort_w_per_k"], dtype=np.float64)
        cost = cfg["electric_weight"] * (fan + chiller) + coil.sum(axis=1) + self._comfort_cost(miss, zw)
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
        zone_w: np.ndarray | None = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        zw = zone_w if zone_w is not None else np.full(group.size, cfg["comfort_w_per_k"], dtype=np.float64)
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = float(self._comfort_cost(miss_off[None, :], zw)[0])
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
            p, s, r, temp, low, high, need_low, need_high, gain, tie, pull, back, outside, water, max_flow, zone_w=zw
        )
        best = int(np.argmin(cost))
        best_cost = float(cost[best])
        best_p, best_s, best_r = float(p[best]), float(s[best]), float(r[best])
        best_cond, best_sup, best_coil, best_miss = cond[best], float(supply[best, 0]), coil[best], float(miss[best].sum())

        # Optional 1-pass exact PR #3 damper-weighted return-air temperature fixed point
        if cfg["exact_recirc"]:
            tot_c = float(np.sum(best_cond))
            if tot_c > 1e-6:
                back2 = float(np.sum(best_cond * temp) / tot_c)
                if abs(back2 - back) > 0.2:
                    back = back2
                    cost, cond, supply, coil, miss = self._eval_candidates(
                        p, s, r, temp, low, high, need_low, need_high, gain, tie, pull, back, outside, water, max_flow, zone_w=zw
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
                p2, s2, r2, temp, low, high, need_low, need_high, gain, tie, pull, back, outside, water, max_flow, zone_w=zw
            )
            j = int(np.argmin(c2))
            if float(c2[j]) < best_cost and float(m2[j].sum()) <= best_miss + 1e-6:
                best_cost = float(c2[j])
                best_p, best_s, best_r = float(p2[j]), float(s2[j]), float(r2[j])
                best_cond, best_sup, best_coil, best_miss = cd2[j], float(sp2[j, 0]), cl2[j], float(m2[j].sum())

        # Stage-2b: 1D continuous static-pressure polish on pure heating steps (closes 30-36% grid gaps)
        if cfg["heating_p_polish"] and float(best_coil.sum()) > 1.0 and best_miss < 1e-4:
            idx_p = int(np.searchsorted(self.PRESSURES, best_p))
            lo_p = float(self.PRESSURES[idx_p - 1]) if idx_p > 0 else self.PRESSURE_FLOOR
            if best_p > lo_p + 1.0:
                p_grid = np.linspace(lo_p, best_p, 9)
                s_grid = np.full_like(p_grid, 305.0)
                r_grid = np.full_like(p_grid, self.RECIRCULATION_CAP)
                c3, cd3, sp3, cl3, m3 = self._eval_candidates(
                    p_grid, s_grid, r_grid, temp, low, high, need_low, need_high, gain, tie, pull, back, outside, water, max_flow, zone_w=zw
                )
                feasible = (m3.sum(axis=1) <= best_miss + 1e-5) & (c3 < best_cost)
                if np.any(feasible):
                    j3 = int(np.argmin(np.where(feasible, c3, np.inf)))
                    best_cost = float(c3[j3])
                    best_p, best_s, best_r = float(p_grid[j3]), 305.0, self.RECIRCULATION_CAP
                    best_cond, best_sup, best_coil, best_miss = cd3[j3], float(sp3[j3, 0]), cl3[j3], float(m3[j3].sum())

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

        # Exact k01d-verified marginal comfort-to-gas W/K during occupied scored steps (keep 30k for preheat ramps)
        zone_w_all = np.full(self.nz, cfg["comfort_w_per_k"], dtype=np.float64)
        if cfg["exact_comfort_price"] and now_flag and self.count_col is not None:
            tot_occ = float(obs[self.count_col])
            if np.isfinite(tot_occ) and tot_occ > 0.5:
                cap = float(self._capacity())
                w_base = 433030.8 * (max(1, self.na) / 4.0) * float(cfg["exact_comfort_scale"]) / tot_occ
                # Keep full cap weight on non-released zones; avoid underpricing unexpected occupants
                occ_z = np.full(self.nz, cap, dtype=np.float64)
                zone_w_all = w_base * occ_z

        for a, grp in enumerate(self.members):
            if not grp.size:
                continue
            plan = self._dispatch(
                grp, estimate[grp], low[grp], high[grp], load[grp], mass_now[grp],
                float(outside[a]), water, max_flow[grp], bool(engaged[a]), bool(is_flush[a]),
                zone_w=zone_w_all[grp],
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
                active_t = (
                    float(np.clip(332.0 - 0.9 * (self.outside_ema - 270.0), 312.0, cfg["hw_adaptive_max"]))
                    if cfg["hw_adaptive"] and self.outside_ema is not None
                    else cfg["hw_active"]
                )
                target = cfg["hw_boost"] if self.k < self.boost_until else active_t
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

# ===== INLINED: cmaes_tuner.py =====
"""Minimal pure-NumPy CMA-ES tuner for optimizing interpretable controller constants on OOD-Tune."""


import json
import math
import pathlib
from typing import Any, Callable

import numpy as np


class SimpleCMAES:
    """Standard diagonal/full CMA-ES (Hansen 2016) over normalized [0, 1]^d box."""

    def __init__(
        self,
        bounds: list[tuple[float, float]],
        x0: list[float] | None = None,
        sigma0: float = 0.22,
        popsize: int | None = None,
        seed: int = 42,
    ):
        self.lo = np.array([b[0] for b in bounds], dtype=np.float64)
        self.hi = np.array([b[1] for b in bounds], dtype=np.float64)
        self.n = self.lo.size
        self.rng = np.random.default_rng(seed)
        self.mean = (
            np.clip((np.asarray(x0, dtype=np.float64) - self.lo) / np.maximum(self.hi - self.lo, 1e-12), 0.0, 1.0)
            if x0 is not None
            else np.full(self.n, 0.5, dtype=np.float64)
        )
        self.sigma = float(sigma0)
        self.lam = popsize or (4 + int(3 * math.log(max(2, self.n))))
        self.mu = max(1, self.lam // 2)
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / np.sum(w)
        self.mueff = float(1.0 / np.sum(self.weights**2))
        n = self.n
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1.0) + self.cs
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.chiN = math.sqrt(n) * (1.0 - 1.0 / (4 * n) + 1.0 / (21 * n * n))
        self.gen = 0
        self.best_x: np.ndarray | None = None
        self.best_f = float("inf")

    def _decode(self, u: np.ndarray) -> np.ndarray:
        return self.lo + np.clip(u, 0.0, 1.0) * (self.hi - self.lo)

    def ask(self) -> tuple[list[np.ndarray], np.ndarray]:
        evals, evecs = np.linalg.eigh(self.C)
        evals = np.maximum(evals, 1e-12)
        B = evecs * np.sqrt(evals)
        z = self.rng.standard_normal((self.lam, self.n))
        u = self.mean[None, :] + self.sigma * (z @ B.T)
        u_clip = np.clip(u, 0.0, 1.0)
        return [self._decode(row) for row in u_clip], u_clip

    def tell(self, u_samples: np.ndarray, fitness: list[float] | np.ndarray) -> None:
        f = np.asarray(fitness, dtype=np.float64)
        order = np.argsort(f)
        if float(f[order[0]]) < self.best_f:
            self.best_f = float(f[order[0]])
            self.best_x = self._decode(u_samples[order[0]])
        old_mean = self.mean.copy()
        self.mean = self.weights @ u_samples[order[: self.mu]]
        y = (self.mean - old_mean) / max(self.sigma, 1e-12)
        evals, evecs = np.linalg.eigh(self.C)
        evals = np.maximum(evals, 1e-12)
        invsqrtC = (evecs / np.sqrt(evals)) @ evecs.T
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (invsqrtC @ y)
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = float(ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * (self.gen + 1))) < (1.4 + 2.0 / (self.n + 1)) * self.chiN)
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y
        artmp = (u_samples[order[: self.mu]] - old_mean[None, :]) / max(self.sigma, 1e-12)
        self.C = (
            (1.0 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C)
            + self.cmu * (artmp.T * self.weights) @ artmp
        )
        self.C = 0.5 * (self.C + self.C.T)
        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chiN - 1.0))
        self.sigma = float(np.clip(self.sigma, 0.01, 0.6))
        self.gen += 1


def run_cmaes(
    param_spec: list[tuple[str, float, float, float]],
    eval_fn: Callable[[dict[str, float]], float],
    generations: int = 8,
    popsize: int | None = None,
    seed: int = 42,
    checkpoint_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """param_spec: [(name, lo, hi, init), ...]. Minimizes eval_fn(params_dict)."""
    names = [p[0] for p in param_spec]
    bounds = [(p[1], p[2]) for p in param_spec]
    x0 = [p[3] for p in param_spec]
    opt = SimpleCMAES(bounds, x0=x0, popsize=popsize, seed=seed)
    history = []
    for _ in range(generations):
        cands, u_mat = opt.ask()
        fits = [float(eval_fn(dict(zip(names, c.tolist())))) for c in cands]
        opt.tell(u_mat, fits)
        row = {
            "gen": opt.gen,
            "best_f": opt.best_f,
            "gen_best": float(min(fits)),
            "sigma": opt.sigma,
            "best_params": dict(zip(names, opt.best_x.tolist())) if opt.best_x is not None else {},
        }
        history.append(row)
        if checkpoint_path is not None:
            checkpoint_path.write_text(json.dumps({"history": history, "best": row}, indent=2), encoding="utf-8")
    return {"best_f": opt.best_f, "best_params": dict(zip(names, opt.best_x.tolist())), "history": history}

# ===== INLINED: ab_harness.py =====
"""Reusable Kaggle CPU paired A/B evaluator & disjoint rescaled OOD panel generator.

Bundled into Kaggle kernels by src/build_kernel.py (never run locally).
Uses exact shipped building_train_*.yaml ranges (verified in k01_eda_report.json)
so generated OOD buildings match the competition scale instead of the 2.3x oversized
default run_floor_generator.py ranges.
"""


from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
import pathlib
import random
import sys
import tempfile
import time
from typing import Any

import numpy as np

# Verified from k01_eda_report.json across all 6 shipped building_train_*.yaml files
COMP_RANGES = dict(
    width=(315, 435),
    height=(185, 305),
    num_floors=(2, 4),
    min_room_size=(25, 36),
    room_size_span=(11, 16),
    shape_ratio=(0.29, 0.39),
    composite_coverage=(0.65, 0.81),
    composite_style="architectural",
    num_ahus=(3, 7),
    occupants_per_zone=(1, 2),
)

# Strictly unused weather strips already shipped in the competition dataset:
# Used in train: atlanta{1,2,3,5,6,8}, denver{2,3,5,6,7,8}, fairbanks{1,2,4,5,7,8},
#                phoenix{1,3,4,5,6,8}, singapore{1,3,4,6,7,8}, minneapolis{none}
HELD_OUT_TUNE_WEATHERS = [
    "atlanta_4", "denver_1", "fairbanks_3", "phoenix_2", "singapore_2",
    "minneapolis_1", "minneapolis_2",
]
HELD_OUT_CONFIRM_WEATHERS = [
    "atlanta_7", "denver_4", "fairbanks_6", "phoenix_7", "singapore_5",
    "minneapolis_5", "minneapolis_6",
]


def _pick_coldest_unused_weathers(sb: pathlib.Path, count: int = 2) -> list[str]:
    """Select the coldest unused shipped weather strips by YAML temperature summary (no calendar lookup)."""
    unused = [
        "atlanta_4", "atlanta_7", "denver_1", "denver_4", "fairbanks_3", "fairbanks_6",
        "phoenix_2", "phoenix_7", "singapore_2", "singapore_5",
        "minneapolis_1", "minneapolis_2", "minneapolis_3", "minneapolis_4",
        "minneapolis_5", "minneapolis_6", "minneapolis_7", "minneapolis_8",
    ]
    import yaml
    scored: list[tuple[float, str]] = []
    for w in unused:
        wp = sb / "weather" / f"{w}.yaml"
        if not wp.exists():
            continue
        data = yaml.safe_load(wp.read_text(encoding="utf-8"))
        # Average any temperature readings present, else fall back to filename
        vals: list[float] = []
        txt = wp.read_text(encoding="utf-8")
        if isinstance(data, dict):
            for k in ("mean_temp_k", "mean_temp_c", "avg_temp", "low_temp", "min_temp_k", "min_temp_c", "temperature_mean"):
                if isinstance(data.get(k), (int, float)):
                    vals.append(float(data[k]))
            if not vals and isinstance(data.get("weather_file"), str):
                csv_p = sb / "weather" / data["weather_file"]
                if not csv_p.exists():
                    csv_p = sb / "weather" / "csv" / pathlib.Path(data["weather_file"]).name
                if csv_p.exists():
                    import pandas as _pd
                    df = _pd.read_csv(csv_p)
                    for col in df.columns:
                        if "temp" in col.lower() or "dry" in col.lower():
                            vals.append(float(df[col].mean()))
                            break
        if not vals:
            # Parse explicit numeric temp hints inside YAML text if structured differently
            import re as _re
            ms = [float(x) for x in _re.findall(r"temp[^0-9\-]*(-?\d+(?:\.\d+)?)", txt, _re.I)]
            vals = ms[:5]
        mean_t = float(np.mean(vals)) if vals else 999.0
        scored.append((mean_t, w))
    scored.sort()
    print(f"  weather cold ranking (top 6): {[(w, round(t, 2)) for t, w in scored[:6]]}", flush=True)
    return [w for _, w in scored[:count]]


def _generate_rescaled_buildings(
    data_dir: pathlib.Path,
    out_dir: pathlib.Path,
    seed_start: int,
    count: int,
    prefix: str,
    occ_override: int | None = None,
) -> list[pathlib.Path]:
    """Generate `count` valid rescaled building YAMLs with Latin-hypercube materials."""
    os.chdir(data_dir)
    sys.path.insert(0, str(data_dir))
    from smart_buildings.smart_control.utils.config_generator import generate_config
    from smart_buildings.smart_control.utils.materials import draw_materials
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config,
        load_scenario_from_parts,
    )
    import yaml

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_weather = data_dir / "smart_buildings" / "weather" / "atlanta_4.yaml"
    probe_root = out_dir / "_probe"
    mats = draw_materials(random.Random(seed_start), count)
    valid_paths: list[pathlib.Path] = []
    seed = seed_start
    attempts = 0
    while len(valid_paths) < count and attempts < count * 5:
        attempts += 1
        name = f"{prefix}_{seed}"
        cfg = generate_config(name=name, seed=seed, building_shape="composite", **COMP_RANGES)
        if occ_override is not None:
            cfg["simulation"]["occupants_per_zone"] = int(occ_override)
        cfg["materials"] = mats[len(valid_paths)]
        p = out_dir / f"{name}.yaml"
        p.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")
        # Validate floor plan has no < 20 m^2 sliver zone (PR #5) AND builds cleanly in FiniteDifferenceSolver
        try:
            import gin as _gin
            from smart_buildings import evaluate as _ev
            scfg = load_scenario_from_parts(str(p), str(probe_weather), output_base_dir=str(probe_root))
            res = generate_scenario_from_config(scfg)
            _gin.clear_config()
            _ev.load_hybrid_environment(str(pathlib.Path(res["output_dir"]) / "config.gin"))
        except Exception:
            p.unlink(missing_ok=True)
            seed += 1
            continue
        valid_paths.append(p)
        seed += 1
    if len(valid_paths) < count:
        raise RuntimeError(f"Only generated {len(valid_paths)}/{count} valid rescaled buildings")
    return valid_paths


def build_panel_configs(
    data_dir: pathlib.Path,
    work_dir: pathlib.Path,
    panel_name: str,
) -> list[tuple[str, str, str]]:
    """Return list of (building_name, weather_name, config_dir_path) for requested panel."""
    sb = data_dir / "smart_buildings"
    os.chdir(data_dir)
    sys.path.insert(0, str(data_dir))
    from smart_buildings import evaluate as ev

    if panel_name == "public30":
        cfgs = sorted(ev.discover_config_dirs(sb / "training_scenarios"))
        return [(c.parent.name, c.name, str(c)) for c in cfgs]

    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config,
        load_scenario_from_parts,
    )

    if panel_name == "ood_tune":
        b_paths = _generate_rescaled_buildings(data_dir, work_dir / "b_tune", 1100, 7, "ood_t")
        weathers = HELD_OUT_TUNE_WEATHERS
    elif panel_name == "ood_confirm":
        b_paths = _generate_rescaled_buildings(data_dir, work_dir / "b_conf", 2200, 7, "ood_c")
        weathers = HELD_OUT_CONFIRM_WEATHERS
    elif panel_name == "harsh_cold":
        b_paths = _generate_rescaled_buildings(data_dir, work_dir / "b_cold", 3300, 4, "ood_h")
        weathers = ["fairbanks_3", "fairbanks_6", "minneapolis_3", "minneapolis_7"]
    elif panel_name == "confirm_6":
        b_paths = _generate_rescaled_buildings(data_dir, work_dir / "b_c6", 4400, 6, "ood_c6")
        weathers = ["fairbanks_6", "minneapolis_5", "denver_4", "atlanta_7", "phoenix_7", "singapore_5"]
    elif panel_name == "confirm_4_k08":
        all_b = _generate_rescaled_buildings(data_dir, work_dir / "b_c6", 4400, 6, "ood_c6")
        b_paths = [all_b[0], all_b[2], all_b[4], all_b[5]]  # 4400, 4407, 4410, 4412
        weathers = ["fairbanks_6", "denver_4", "phoenix_7", "singapore_5"]
    elif panel_name == "cap2_winter_4":
        cold2 = _pick_coldest_unused_weathers(sb, count=2)
        b_c2 = _generate_rescaled_buildings(data_dir, work_dir / "b_cap2", 5500, 2, "ood_w2", occ_override=2)
        b_c1 = _generate_rescaled_buildings(data_dir, work_dir / "b_cap1", 5600, 2, "ood_w1", occ_override=1)
        b_paths = [b_c2[0], b_c1[0], b_c2[1], b_c1[1]]
        weathers = [cold2[0], cold2[1], "denver_4", "phoenix_7"]
    elif panel_name == "true_winter_4":
        # k01e-verified coldest strictly unused weather strips (-18.3 to -24.4 C mins)
        b_c2 = _generate_rescaled_buildings(data_dir, work_dir / "b_tw2", 6500, 2, "ood_tw2", occ_override=2)
        b_c1 = _generate_rescaled_buildings(data_dir, work_dir / "b_tw1", 6600, 2, "ood_tw1", occ_override=1)
        b_paths = [b_c2[0], b_c2[1], b_c1[0], b_c1[1]]
        weathers = ["minneapolis_1", "fairbanks_3", "minneapolis_2", "denver_1"]
    elif panel_name == "cmaes_tune_4":
        # Strictly disjoint OOD-Tune panel for Step 6 Family D (cold shoulder, spring, hot humid, tropical)
        b_c2 = _generate_rescaled_buildings(data_dir, work_dir / "b_ct2", 7100, 2, "ood_ct2", occ_override=2)
        b_c1 = _generate_rescaled_buildings(data_dir, work_dir / "b_ct1", 7200, 2, "ood_ct1", occ_override=1)
        b_paths = [b_c2[0], b_c1[0], b_c2[1], b_c1[1]]
        weathers = ["minneapolis_8", "minneapolis_3", "atlanta_4", "singapore_2"]
    else:
        raise ValueError(f"Unknown panel: {panel_name}")

    scen_root = work_dir / f"scen_{panel_name}"
    out: list[tuple[str, str, str]] = []
    if panel_name == "harsh_cold":
        pairs = [(bp, w) for bp in b_paths for w in weathers]
    elif panel_name in ("confirm_6", "confirm_4_k08", "cap2_winter_4", "true_winter_4", "cmaes_tune_4"):
        pairs = list(zip(b_paths, weathers))
    else:
        pairs = []
        for i, bp in enumerate(b_paths):
            pairs.append((bp, weathers[i % len(weathers)]))
            pairs.append((bp, weathers[(i + 3) % len(weathers)]))

    for bp, wname in pairs:
        wpath = sb / "weather" / f"{wname}.yaml"
        cfg = load_scenario_from_parts(str(bp), str(wpath), output_base_dir=str(scen_root))
        res = generate_scenario_from_config(cfg)
        out_dir = res["output_dir"]
        out.append((bp.stem, wname, str(out_dir)))
    return out


def _eval_one_worker(args: tuple) -> dict[str, Any]:
    data_dir_str, building, weather, cfg_dir_str, policy_name, policy_factory_code, steps, shuffle_meta, obs_noise_k = args
    import gin
    data_dir = pathlib.Path(data_dir_str)
    os.chdir(data_dir)
    if str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    gin.clear_config()
    from smart_buildings import evaluate as ev

    cfg_dir = pathlib.Path(cfg_dir_str)
    try:
        env = ev.load_hybrid_environment(str(cfg_dir / "config.gin"))
        # Match kaggle_evaluation/gateway.py:328 so real floor_plan.npy & zone_map.npy load!
        meta = ev.create_building_meta_data(env, cfg_dir)
        if meta.get("zone_map") is None and meta.get("floor_plan") is None:
            raise RuntimeError(f"Missing zone_map/floor_plan in metadata for {cfg_dir}")
        spec = env.action_spec()
    except Exception as exc:
        return {
            "building": building, "weather": weather, "station": weather.split("_")[0],
            "policy": policy_name, "steps": 0, "loss": float("nan"),
            "comfort_loss": 0.0, "energy_loss": 0.0, "carbon_loss": 0.0,
            "guarded_steps": 0, "elapsed_sec": 0.0, "error": repr(exc), "stats": {},
        }

    if shuffle_meta:
        rng_m = random.Random(12345)
        for key in ("zone_action_indices", "ahu_zone_assignments"):
            if key in meta and isinstance(meta[key], dict):
                items = list(meta[key].items())
                rng_m.shuffle(items)
                meta[key] = dict(items)

    # Resolve policy constructor from global scope inside bundled script
    primary = eval(policy_factory_code, globals(), {"building_meta_data": meta, "action_spec": spec})  # noqa: S307
    pol = GuardedPolicy(
        primary=primary,
        n_continuous=int(meta["n_continuous_action"]),
        n_discrete=int(meta["n_discrete_action"]),
        valve_slots=primary.valve_slot,
        action_spec=spec,
    )

    rst = env.reset()
    obs = rst[0] if isinstance(rst, tuple) else (rst.observation if hasattr(rst, "observation") else rst)
    total_r = 0.0
    p_term = e_term = c_term = 0.0
    rng_n = np.random.default_rng(77) if obs_noise_k > 0.0 else None
    temp_cols = np.asarray(primary.temp_col, dtype=np.int32) if hasattr(primary, "temp_col") else None
    t0 = time.time()
    for _ in range(steps):
        cur_obs = obs
        if rng_n is not None and temp_cols is not None:
            cur_obs = np.array(obs, copy=True)
            cur_obs[temp_cols] = cur_obs[temp_cols] + rng_n.normal(0.0, obs_noise_k, size=temp_cols.size)
        act = pol.get_action(cur_obs)
        step_out = env.step(act)
        if isinstance(step_out, tuple):
            obs = step_out[0]
            total_r += float(step_out[1])
            info = step_out[4] if len(step_out) >= 5 and isinstance(step_out[4], dict) else {}
        else:
            obs = step_out.observation
            total_r += float(step_out.reward)
            info = {}
        rr = getattr(env, "reward_response", None) or getattr(getattr(env, "unwrapped", None), "reward_response", None) or info.get("reward_response")
        if rr is not None:
            p_term += abs(float(getattr(rr, "normalized_productivity_regret", 0.0))) * 0.6
            e_term += float(getattr(rr, "normalized_energy_cost", 0.0)) * 0.2
            c_term += float(getattr(rr, "normalized_carbon_emission", 0.0)) * 0.2
        elif "reward_components" in info and isinstance(info["reward_components"], dict):
            rc = info["reward_components"]
            p_term += abs(float(rc.get("normalized_productivity_regret", 0.0))) * 0.6
            e_term += float(rc.get("normalized_energy_cost", 0.0)) * 0.2
            c_term += float(rc.get("normalized_carbon_emission", 0.0)) * 0.2

    elapsed = time.time() - t0
    stats = dict(getattr(primary, "stats", {}))
    return {
        "building": building,
        "weather": weather,
        "station": weather.split("_")[0],
        "policy": policy_name,
        "steps": steps,
        "loss": -total_r / steps,
        "comfort_loss": p_term / steps,
        "energy_loss": e_term / steps,
        "carbon_loss": c_term / steps,
        "guarded_steps": int(pol.guarded_steps),
        "elapsed_sec": round(elapsed, 2),
        "stats": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in stats.items()},
    }


def run_ab_suite(
    data_dir: pathlib.Path,
    out_file: pathlib.Path,
    panel_names: list[str],
    policies: dict[str, str],
    base_policy: str,
    steps: int = 8640,
    max_workers: int | None = None,
    shuffle_meta: bool = False,
    obs_noise_k: float = 0.0,
) -> dict[str, Any]:
    """Run all policies across all panels in parallel spawn workers and compute paired stats."""
    t_start = time.time()
    work_dir = pathlib.Path(tempfile.gettempdir()) / "_ood_work"  # keep 100 MB .npy maps out of Kaggle output downloads
    work_dir.mkdir(parents=True, exist_ok=True)
    workers = max_workers or min(4, os.cpu_count() or 2)
    ctx = mp.get_context("spawn")

    suite: dict[str, Any] = {
        "steps": steps,
        "base_policy": base_policy,
        "shuffle_meta": shuffle_meta,
        "obs_noise_k": obs_noise_k,
        "workers": workers,
        "panels": {},
    }
    for pname in panel_names:
        tp = time.time()
        print(f"=== PANEL {pname} (building configs...) ===", flush=True)
        scenarios = build_panel_configs(data_dir, work_dir, pname)
        print(f"  {len(scenarios)} scenarios x {len(policies)} policies = {len(scenarios)*len(policies)} runs ({steps} steps)", flush=True)
        jobs = [
            (str(data_dir), b, w, cfg_dir, pol_name, expr, steps, shuffle_meta, obs_noise_k)
            for b, w, cfg_dir in scenarios
            for pol_name, expr in policies.items()
        ]
        rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(_eval_one_worker, j) for j in jobs]
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                twin_note = ""
                if "twin_rmse_k" in r.get("stats", {}):
                    twin_note = f" tw={r['stats'].get('twin_active_steps', 0)}/{r['stats'].get('twin_rmse_k', 999):.3f}K topo={r['stats'].get('has_topology', '?')}"
                dev_note = f" maxD={r['stats'].get('max_occ_dev_k', 0):.2f}K" if "max_occ_dev_k" in r.get("stats", {}) else ""
                if "error" in r:
                    print(f"  [{pname}] {r['policy']:18s} {r['building']}/{r['weather']:13s} ERROR={r['error']}", flush=True)
                else:
                    print(
                        f"  [{pname}] {r['policy']:18s} {r['building']}/{r['weather']:13s} "
                        f"loss={r['loss']:.5f} (C={r['comfort_loss']:.5f} E={r['energy_loss']:.5f} K={r['carbon_loss']:.5f}) "
                        f"minT={r['stats'].get('min_zone_temp_k', 0)-273.15:5.1f}C g={r['guarded_steps']} {r['elapsed_sec']:.1f}s{dev_note}{twin_note}",
                        flush=True,
                    )
                # Persist partial results incrementally so a late failure never loses completed runs
                out_file.write_text(json.dumps({**suite, "_partial_panel": pname, "_partial_rows": rows}, indent=2, default=str), encoding="utf-8")

        # Paired summaries vs base_policy (skip any errored scenario across all policies for fair pairing)
        ok_rows = [r for r in rows if "error" not in r and np.isfinite(r["loss"])]
        by_pol: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        for r in ok_rows:
            by_pol.setdefault(r["policy"], {})[(r["building"], r["weather"])] = r
        keys = sorted(set.intersection(*(set(by_pol.get(pn, {}).keys()) for pn in policies))) if policies else []
        if not keys:
            suite["panels"][pname] = {"n_scenarios": 0, "elapsed_sec": round(time.time() - tp, 1), "summaries": {}, "rows": rows}
            continue
        base_losses = [by_pol[base_policy][k]["loss"] for k in keys]
        bldgs = [k[0] for k in keys]
        summaries: dict[str, Any] = {}
        for pol_name in policies:
            losses = [by_pol[pol_name][k]["loss"] for k in keys]
            ps = paired_summary(losses, base_losses, buildings=bldgs) if pol_name != base_policy else {"n": len(keys), "mean_a": float(np.mean(losses)), "mean_d": 0.0, "rel_pct": 0.0}
            ps["guarded_total"] = int(sum(by_pol[pol_name][k]["guarded_steps"] for k in keys))
            ps["min_temp_c"] = float(min(by_pol[pol_name][k]["stats"].get("min_zone_temp_k", 999.0) for k in keys) - 273.15)
            ps["comfort_share_pct"] = float(100.0 * sum(by_pol[pol_name][k]["comfort_loss"] for k in keys) / max(1e-12, sum(losses)))
            summaries[pol_name] = ps
            print(
                f"  >>> SUMMARY [{pname}] {pol_name:18s}: mean={ps['mean_a']:.6f} d={ps['mean_d']:+.6f} ({ps['rel_pct']:+.2f}%) "
                f"W={ps.get('wins','-')}/{ps['n']} g={ps['guarded_total']} minT={ps['min_temp_c']:.1f}C "
                f"CI=[{ps.get('ci95_lo',0):+.6f},{ps.get('ci95_hi',0):+.6f}]",
                flush=True,
            )

        suite["panels"][pname] = {
            "n_scenarios": len(keys),
            "elapsed_sec": round(time.time() - tp, 1),
            "summaries": summaries,
            "rows": sorted(rows, key=lambda x: (x["policy"], x["building"], x["weather"])),
        }

    suite["total_elapsed_sec"] = round(time.time() - t_start, 1)
    out_file.write_text(json.dumps(suite, indent=2, default=str), encoding="utf-8")
    print(f"ALL DONE in {suite['total_elapsed_sec']:.1f}s -> {out_file}", flush=True)
    return suite


import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import json, multiprocessing as mp, pathlib, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

_DATA_DIR = pathlib.Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
if not (_DATA_DIR / "smart_buildings").exists():
    _DATA_DIR = next(p for p in pathlib.Path("/kaggle/input").glob("*smart*") if (p / "smart_buildings").exists())

BASE_CFG = {'gain_clamp': (0.55, 1.8), 'holiday_safe_lead': True, 'lead_trim_steps': 0.0, 'per_ahu_lead': True, 'lead_decay': 0.92, 'skip_last_cmd': True, 'pump_safety': 1.001, 'round_up_f32': True, 'dispatch_polish': True, 'hw_active': 322.0, 'hw_idle': 310.0, 'night_flush': True, 'occ_vote_exclude_released': True, 'occ_bayesian': True, 'occ_bayesian_multi': True, 'hw_adaptive': True, 'electric_weight': 1.95, 'heating_p_polish': True, 'lead_max_hours': 6.0, 'exact_recirc': True, 'mass_rate': 0.036, 'margin_sigma': 2.2893, 'lead_hours_per_k': 0.144}
PARAM_SPEC = [
    ("occ_max_spread", 0.40, 1.15, 0.55),
    ("disturbance_rate", 0.55, 0.98, 0.80),
    ("gain_rate", 0.06, 0.25, 0.12),
    ("mass_w_per_m2k", 6.0, 18.0, 9.91),
    ("occ_release_cold", 2.5, 6.0, 3.5),
    ("occ_bayes_odds", 100.0, 1000.0, 503.5),
    ("base_margin", 0.03, 0.14, 0.0664),
    ("lead_base_hours", 0.05, 0.35, 0.1261),
]

if __name__ == "__main__":
    t0 = time.time()
    work_dir = pathlib.Path(tempfile.gettempdir()) / "_ood_cmaes_r2"
    work_dir.mkdir(parents=True, exist_ok=True)
    scenarios = build_panel_configs(_DATA_DIR, work_dir, "cmaes_tune_4")
    print(f"CMA-ES R2 panel cmaes_tune_4: {scenarios}", flush=True)
    steps = 2592  # 9-day proxy; winner MUST be confirmed on full 8640-step k20/k21
    ctx = mp.get_context("spawn")
    ckpt = pathlib.Path("/kaggle/working/k19_cmaes_r2_ckpt.json")
    eval_idx = [0]

    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        def eval_fn(cand_dict):
            eval_idx[0] += 1
            if time.time() - t0 > 7.5 * 3600:
                return 9.9
            cfg = dict(BASE_CFG)
            cfg.update({k: float(v) for k, v in cand_dict.items()})
            expr = f"HBDPolicy(building_meta_data, action_spec, params={cfg!r})"
            jobs = [(str(_DATA_DIR), b, w, cdir, "cand", expr, steps, False, 0.0) for b, w, cdir in scenarios]
            rows = list(ex.map(_eval_one_worker, jobs))
            ok = [r["loss"] for r in rows if "error" not in r and np.isfinite(r["loss"])]
            if len(ok) < len(scenarios):
                print(f"  [eval {eval_idx[0]:02d}] ERROR/INCOMPLETE {rows}", flush=True)
                return 9.9
            score = float(np.mean(ok))
            print(f"  [eval {eval_idx[0]:02d}] mean={score:.6f} per={[round(x,5) for x in ok]} dt={time.time()-t0:.0f}s sp={cfg['occ_max_spread']:.2f} dr={cfg['disturbance_rate']:.2f} gr={cfg['gain_rate']:.3f} mw={cfg['mass_w_per_m2k']:.2f} rc={cfg['occ_release_cold']:.2f}", flush=True)
            return score

        anchor = {k: init for k, _, _, init in PARAM_SPEC}
        anchor_score = eval_fn(anchor)
        print(f"ANCHOR SCORE={anchor_score:.6f}", flush=True)
        res = run_cmaes(PARAM_SPEC, eval_fn, generations=6, popsize=6, seed=2027, checkpoint_path=ckpt)
        res["anchor_score"] = anchor_score
        res["anchor_params"] = anchor
        res["elapsed_sec"] = round(time.time() - t0, 1)
        out_p = pathlib.Path("/kaggle/working/k19_cmaes_r2_ood_tune.json")
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"DONE best={res['best_f']:.6f} vs anchor={anchor_score:.6f} in {res['elapsed_sec']}s -> {out_p}", flush=True)
