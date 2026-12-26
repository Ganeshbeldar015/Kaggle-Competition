"""Exact vectorized Jackknife RMST pseudo-observations (Andersen, Hansen & Klein 2003).

Uses all censored + event training records to create unbiased continuous targets
z_i(tau) = n * RMST(tau) - (n - 1) * RMST_{-i}(tau) for Ridge, SVR, ExtraTrees, and HGB.
"""

from __future__ import annotations

import numpy as np


def _km_rmst_from_counts(u_uniq: np.ndarray, d: np.ndarray, r: np.ndarray, tau: float) -> float:
    """Integrate KM step function on [0, tau] given unique sorted times, events d, at-risk r."""
    s = 1.0
    rmst = 0.0
    prev = 0.0
    for k in range(len(u_uniq)):
        tk = float(u_uniq[k])
        if tk >= tau:
            rmst += s * (tau - prev)
            return rmst
        rmst += s * (tk - prev)
        if r[k] > 0 and d[k] > 0:
            s *= 1.0 - float(d[k]) / float(r[k])
        prev = tk
    if prev < tau:
        rmst += s * (tau - prev)
    return rmst


def compute_rmst_pseudo_obs(
    times: np.ndarray,
    events: np.ndarray,
    tau: float,
    time_shift: float = 99.0,
) -> np.ndarray:
    """Compute exact jackknife RMST pseudo-observations on post-landmark time max(t - time_shift, 0)."""
    u = np.maximum(np.asarray(times, dtype=np.float64) - time_shift, 0.0)
    e = np.asarray(events, dtype=np.int64)
    n = len(u)
    if n < 2:
        raise ValueError("At least 2 samples required.")

    # Only unique event times <= tau change the KM survival curve.
    ev_u = u[(e == 1) & (u < tau)]
    if ev_u.size == 0:
        return np.full(n, float(tau), dtype=np.float64)
    t_grid = np.unique(ev_u)
    m = len(t_grid)
    dt = np.diff(np.concatenate([t_grid, [float(tau)]]))
    t0 = float(t_grid[0])

    # Event counts & at-risk counts at each unique event time t_grid[k]
    # Note: u is compared via searchsorted so computing leave-one-out is fully vectorized!
    idx_ev = np.searchsorted(t_grid, u)  # first k with t_grid[k] >= u_i
    d_full = np.bincount(idx_ev[(e == 1) & (u < tau)], minlength=m).astype(np.float64)
    # Patient i is at risk at t_grid[k] iff u_i >= t_grid[k], i.e., k < n_at_risk_idx
    n_lt = np.searchsorted(np.sort(u), t_grid, side="left")
    r_full = (n - n_lt).astype(np.float64)

    # Full KM survival curve S(t_grid[k]) (post-jump) and RMST
    haz = np.where(r_full > 0, 1.0 - d_full / r_full, 1.0)
    s_full = np.cumprod(haz)
    rmst_full = t0 + float(np.dot(s_full, dt))

    # Group patients with identical (u_i_bucket, e_i) so leave-one-out runs in O(m^2) (~2ms!)
    # Two patients with the same (u_gt_k count, is_event_at_k) yield the exact same RMST_{-i}!
    pos_right = np.searchsorted(t_grid, u, side="right")  # number of event times <= u_i
    is_ev_in = ((e == 1) & (u < tau)).astype(np.int64)
    keys = pos_right * 2 + is_ev_in
    uniq_keys, inv = np.unique(keys, return_inverse=True)

    pseudo_by_key = np.empty(len(uniq_keys), dtype=np.float64)
    for gi, key in enumerate(uniq_keys):
        pr = int(key // 2)  # at risk for k = 0..pr-1
        ev_flag = int(key % 2)
        r_loo = r_full.copy()
        d_loo = d_full.copy()
        if pr > 0:
            r_loo[:pr] -= 1.0
            if ev_flag == 1:
                # Since u_i equals t_grid[pr - 1]
                d_loo[pr - 1] -= 1.0
        haz_loo = np.where(r_loo > 0, 1.0 - d_loo / r_loo, 1.0)
        s_loo = np.cumprod(haz_loo)
        rmst_loo = t0 + float(np.dot(s_loo, dt))
        pseudo_by_key[gi] = n * rmst_full - (n - 1) * rmst_loo

    return pseudo_by_key[inv]
