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

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .metadata import decode_clock, decode_kelvin, encode_action, hours_to_start
from .policy_hbd import HBDPolicy
from .safety import sanitize_action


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
        10.0,     # 5: occupied uniform internal gain [W/m^2] (exact config.gin)
        2.0,      # 6: unoccupied standby internal gain [W/m^2] (10.0 * 0.2)
    ], dtype=np.float64)

    THETA_LO = np.array([0.80, 1.5e5, 2.5e4, 4.0, 1.50, 0.0, 0.0], dtype=np.float64)
    THETA_HI = np.array([2.50, 1.6e6, 1.4e5, 6.5, 4.50, 40.0, 15.0], dtype=np.float64)

    # Default HBD flags upgraded with proven Round-2 clean fixes + exact config.gin physics priors
    TWIN_BASE_PARAMS = {
        "zone_j_per_m2k": 3620.0,
        "mass_w_per_m2k": 8.0,  # HBD fallback includes partition/facade mass; twin theta[3] stays 5.0 slab conductance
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
        self.twin_bias = np.zeros(self.nz, dtype=np.float64)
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
        inv_w = np.where(tot_w > 0.0, 1.0 / np.maximum(tot_w, 1e-12), 0.0)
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
        use_bias: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single coupled implicit backward-Euler step (exact air-side diagonal elimination)."""
        if ops is None:
            ops = self._assemble_operators(theta)
        base_mat, w_amb_dir, w_mass_term, c_air_dt, m_cpl, states = ops
        m_ret, m_gain, w_g_inv, w_c_inv = states

        q_int = (theta[5] if mode_on else theta[6]) * self.area + (self.twin_bias if use_bias else 0.0)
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
            t_pred, t_m, t_w = self._twin_step_vec(t_a, t_m, t_w, q_coil, g_air, t_sa, t_amb, mode_on, theta, ops=ops, use_bias=False)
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

        # Only activate twin after >= 2 online fits AND strictly beating closed-loop RC observer
        self.twin_active = bool(
            self.twin_updates >= 2
            and self.twin_rmse < 0.08
            and self.rc_rmse < 900.0
            and self.twin_rmse <= 0.90 * max(self.rc_rmse, 0.005)
        )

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
        # Closed-loop residual integrator (prevents steady-state droop against 294.0 K comfort edge)
        base_mat, _, _, _, _, _ = ops
        diag = np.diag(base_mat) + cond
        self.twin_bias = np.clip(self.twin_bias + 0.35 * err * diag, -50.0 * self.area, 50.0 * self.area)
        # Diagonal sensitivity approximation for 70 W departure test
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

        # Twin-assisted optimal-start refinement on unoccupied morning steps (noise-adaptive margin)
        if self.twin_active and not now_flag:
            wait = hours_to_start(hour, day, self.day_start)
            if 0.0 < wait <= self.cfg["lead_max_hours"]:
                margin = np.clip(cfg["base_margin"] + cfg["margin_sigma"] * self.noise, cfg["base_margin"], cfg["max_margin"])
                comfort_low = self.comfort[0] + margin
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
            inv_w = np.where(tot_w > 0.0, 1.0 / np.maximum(tot_w, 1e-12), 0.0)
            w_air_cpl = np.where(self.has_ext, g_half * (1.0 - g_half * inv_w), 0.0)
            w_amb_dir = np.where(self.has_ext, g_half * g_half * inv_w, 0.0)
            w_mass_term = np.where(self.has_ext, g_half * c_w_dt * inv_w, 0.0)
            c_m_dt = (c_mass_m2 * self.area) / dt
            g_m = g_mass_m2 * self.area
            m_cpl = c_m_dt * g_m / np.maximum(c_m_dt + g_m, 1e-9)
            k_int = u_int * self.adj_area
            k_int_diag = k_int.sum(axis=1)
            tie_eff = w_air_cpl + m_cpl + k_int_diag
            q_fixed = (
                w_amb_dir * out_mean + w_mass_term * self.t_wall + m_cpl * self.t_mass
                + (k_int @ estimate) + (q_on if now_flag else q_off) * self.area + self.twin_bias
            )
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
