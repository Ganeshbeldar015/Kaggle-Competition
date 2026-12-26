"""Family C: Causally-Gated Bounded-RLS Storage-ARX + Morning Recovery MPC Overlay.

Extends HBDPolicy with a parallel vectorized 6-feature Bounded-RLS Storage-ARX
observer per zone:
    dT_t = w0 * (T_{t-1} - T_m) + w1 * (T_amb - T_{t-1}) + w2 * Q_coil
           + w3 * G_air * (T_sa - T_{t-1}) + w4 * mode_on + w5

Key stability guards (for 30-day 8,640-step rollouts):
- Conditional forgetting: skip lambda < 1 when excitation ||x||^2 is tiny (unoccupied stretches).
- Exact covariance symmetrization and diagonal clamp [1e-6, 1e4].
- Strict causal gate: only apply morning shortfall refinement when arx_err < 0.90 * rc_err,
  step >= 24, and sensitivity-scaled correction is capped at +0.25 K.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .metadata import decode_clock, decode_kelvin, encode_action, hours_to_start
from .policy_hbd import HBDPolicy
from .safety import sanitize_action


class MPCARXPolicy(HBDPolicy):
    """HBDPolicy + parallel causally-gated Storage-ARX observer & morning MPC target refinement."""

    name = "mpc_arx"

    MPC_BASE_PARAMS = {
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

    ARX_DIM = 6
    ARX_LAMBDA = 0.992
    ARX_MIN_EXC = 1e-4
    ARX_P_LO = 1e-6
    ARX_P_HI = 1.0e4
    ARX_GATE_RATIO = 0.90
    ARX_MAX_BOOST_K = 0.25

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any = None, params: dict[str, Any] | None = None):
        merged = dict(self.MPC_BASE_PARAMS)
        if params:
            merged.update(params)
        super().__init__(building_meta_data, action_spec, params=merged)
        self._reset_arx()

    def _reset_arx(self) -> None:
        nz, d = self.nz, self.ARX_DIM
        self.arx_w = np.zeros((nz, d), dtype=np.float64)
        # Seed weak physical prior on mass coupling & HVAC gain
        self.arx_w[:, 0] = -0.04
        self.arx_w[:, 1] = 0.005
        self.arx_w[:, 2] = 0.0004
        self.arx_w[:, 3] = 0.0004
        self.arx_p = np.broadcast_to(np.eye(d, dtype=np.float64) * 10.0, (nz, d, d)).copy()
        self.arx_err_ema = np.full(nz, 0.05, dtype=np.float64)
        self.rc_err_ema = np.full(nz, 0.05, dtype=np.float64)
        self.arx_last_out: float | None = None
        self.stats["arx_refinements"] = 0

    def reset(self) -> None:
        super().reset()
        self._reset_arx()

    def _arx_features(
        self,
        t_prev: np.ndarray,
        t_mass: np.ndarray,
        t_amb: float,
        q_coil: np.ndarray,
        g_air: np.ndarray,
        t_sa: np.ndarray,
        mode_on: bool,
    ) -> np.ndarray:
        """Scaled feature matrix [nz, 6] for well-conditioned 30-day RLS."""
        scale_a = np.maximum(self.area, 10.0)
        x = np.empty((self.nz, self.ARX_DIM), dtype=np.float64)
        x[:, 0] = t_prev - t_mass
        x[:, 1] = t_amb - t_prev
        x[:, 2] = q_coil / (100.0 * scale_a)
        x[:, 3] = (g_air * (t_sa - t_prev)) / (100.0 * scale_a)
        x[:, 4] = 1.0 if mode_on else 0.0
        x[:, 5] = 1.0
        return x

    def _arx_update(self, reading: np.ndarray, prev_seen: np.ndarray | None, rc_err: np.ndarray | None, out_mean: float) -> None:
        if prev_seen is None or len(self.applied) < 2 or self.mass is None:
            self.arx_last_out = out_mean
            return
        rec = self.applied[-2]  # (cond, sup, coil, mode_flag, mass_prev)
        cond, sup, coil, mode_flag, mass_prev = rec
        t_amb = self.arx_last_out if self.arx_last_out is not None else out_mean
        x = self._arx_features(prev_seen, mass_prev, t_amb, coil, cond, sup, bool(mode_flag))
        y = np.clip(reading - prev_seen, -3.0, 3.0)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            self.arx_last_out = out_mean
            return

        # Vectorized per-zone bounded RLS update
        pred = np.einsum("ij,ij->i", x, self.arx_w)
        err = y - pred
        self.arx_err_ema = 0.96 * self.arx_err_ema + 0.04 * np.abs(err)
        if rc_err is not None:
            self.rc_err_ema = 0.96 * self.rc_err_ema + 0.04 * np.abs(rc_err)

        px = np.einsum("ijk,ik->ij", self.arx_p, x)
        exc = np.einsum("ij,ij->i", x, px)
        for z in range(self.nz):
            e_z = float(exc[z])
            if not math.isfinite(e_z) or e_z < 1e-10:
                continue
            lam = self.ARX_LAMBDA if float(np.dot(x[z], x[z])) > self.ARX_MIN_EXC else 1.0
            denom = lam + e_z
            gain = px[z] / denom
            w_new = self.arx_w[z] + gain * float(err[z])
            if not np.all(np.isfinite(w_new)):
                self.arx_p[z] = np.eye(self.ARX_DIM) * 10.0
                continue
            p_new = (self.arx_p[z] - np.outer(gain, px[z])) / lam
            p_new = 0.5 * (p_new + p_new.T)
            diag = np.clip(np.diag(p_new), self.ARX_P_LO, self.ARX_P_HI)
            np.fill_diagonal(p_new, diag)
            if np.all(np.isfinite(p_new)):
                self.arx_w[z] = np.clip(w_new, -5.0, 5.0)
                self.arx_p[z] = p_new
        self.arx_last_out = out_mean

    def _decide(self, obs: Any) -> dict[str, np.ndarray]:
        cfg = self.cfg
        obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        outside = np.array([
            decode_kelvin(self.obs_norm, obs_arr[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ], dtype=np.float64)
        out_mean = float(np.mean(outside))
        reading = self._zone_temperatures(obs_arr)
        prev_seen = None if self.seen is None else self.seen.copy()
        self._observe(reading)
        self._arx_update(reading, prev_seen, self.innovation, out_mean)

        try:
            self._sense(obs_arr)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

        hour, day = decode_clock(obs_arr, self.col, self.day_start, self.k)
        now_flag = bool(obs_arr[self.now_col] > 0.5) if self.now_col is not None else True
        alpha_ema = 1.0 / (12.0 * 24.0)
        self.outside_ema = out_mean if self.outside_ema is None else (1.0 - alpha_ema) * self.outside_ema + alpha_ema * out_mean

        estimate = reading
        if self.applied:
            estimate = np.clip(self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3])), reading - 6.0, reading + 6.0)
        mass_now = self.mass + cfg["mass_rate"] * (estimate - self.mass)
        low, high, _, engaged, is_flush = self._targets(obs_arr, estimate, out_mean, hour, day)
        load = self._mode_load(now_flag)
        water = decode_kelvin(self.obs_norm, obs_arr[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0

        max_flow = np.full(self.nz, 2.0, dtype=np.float64)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs_arr[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        # Gate ARX strictly during first 2h of morning occupied heating where ARX clearly beats RC
        elapsed = (hour - self.day_start) % 24.0
        arx_gate = (
            now_flag
            and self.k >= 24
            and 0.0 <= elapsed <= 2.0
            and (self.arx_err_ema < self.ARX_GATE_RATIO * np.maximum(self.rc_err_ema, 1e-4))
        )
        # Apply up to 2 gentle sensitivity-scaled morning heating target refinements (capped at +0.25 K)
        arx_boost = np.zeros(self.nz, dtype=np.float64)
        if np.any(arx_gate) and self.applied:
            last_rec = self.applied[-1]
            x_now = self._arx_features(estimate, mass_now, out_mean, last_rec[2], last_rec[0], last_rec[1], now_flag)
            arx_next = estimate + np.einsum("ij,ij->i", x_now, self.arx_w)
            shortfall = low - arx_next
            apply_mask = arx_gate & (~self.released) & (shortfall > 0.03) & (self.arx_w[:, 2] > 1e-6)
            if np.any(apply_mask):
                arx_boost[apply_mask] = np.clip(0.5 * shortfall[apply_mask], 0.0, self.ARX_MAX_BOOST_K)
                low = low + arx_boost
                self.stats["arx_refinements"] = int(self.stats["arx_refinements"]) + int(np.sum(apply_mask))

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
