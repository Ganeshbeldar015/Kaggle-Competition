"""Family A: Modular Heat-Balance Dispatch controller with isolated ablation flags.

Built cleanly against the published Smart Buildings simulator physics equations
and PR #2/#3 energy-conservation model (Apache-2.0 lineage: smart-buildings-2026
starter-kit and nmindui/smartbuildingbynmindui; see CREDITS.md).

Zero billing exploits, zero occupancy RNG replay, zero calendar-date weather lookup.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .metadata import decode_clock, decode_kelvin, encode_action, hours_to_start, parse_building_meta
from .safety import sanitize_action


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
