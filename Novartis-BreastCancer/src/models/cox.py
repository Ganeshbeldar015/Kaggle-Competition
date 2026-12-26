"""Pure NumPy/SciPy L2-penalized Cox Proportional Hazards (exact Efron ties).

Zero external dependencies beyond numpy/scipy so it runs identically offline
inside Kaggle Code Competition notebooks.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _efron_nll_and_grad(
    beta: np.ndarray,
    X: np.ndarray,
    t_sorted: np.ndarray,
    e_sorted: np.ndarray,
    group_info: tuple,
    l2: float,
) -> tuple[float, np.ndarray]:
    """Compute vectorized Efron negative partial log-likelihood + L2 penalty & exact gradient."""
    g_ends, g_mev, g_ev_w_row, g_ev_w_gid, ev_idx, ev_gid, max_m = group_info
    eta = X @ beta
    eta_shift = float(np.max(eta))
    w = np.exp(np.clip(eta - eta_shift, -50.0, 50.0))

    risk_cumsum = np.cumsum(w)
    ev_scale = max(1.0, float(ev_idx.size))
    nll = -float(w.shape[0] * 0.0 + eta[ev_idx].sum() - ev_idx.size * eta_shift)

    r_sum = risk_cumsum[g_ends - 1]
    ev_w = np.bincount(g_ev_w_gid, weights=w[g_ev_w_row], minlength=g_ends.size)

    # Vectorized Efron sum across tie multiplicity l = 0..max_m-1 (usually max_m <= 4).
    c_risk = np.zeros(g_ends.size, dtype=np.float64)
    c_ev = np.zeros(g_ends.size, dtype=np.float64)
    for l_idx in range(max_m):
        active = g_mev > l_idx
        frac = np.where(active, l_idx / g_mev, 0.0)
        denom = np.maximum(r_sum - frac * ev_w, 1e-15)
        nll += float(np.log(denom[active]).sum())
        inv_d = np.where(active, 1.0 / denom, 0.0)
        c_risk += inv_d
        c_ev += frac * inv_d

    c_risk_at_end = np.zeros(w.shape[0], dtype=np.float64)
    c_risk_at_end[g_ends - 1] = c_risk
    risk_mult = np.cumsum(c_risk_at_end[::-1])[::-1]

    grad_eta = w * risk_mult
    grad_eta[ev_idx] -= 1.0 + w[ev_idx] * c_ev[ev_gid]

    nll = nll / ev_scale + 0.5 * l2 * float(np.dot(beta, beta))
    grad_beta = (X.T @ grad_eta) / ev_scale + l2 * beta
    return float(nll), grad_beta


def _prepare_sorted(
    X: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    order = np.argsort(-times, kind="mergesort")
    Xs = np.ascontiguousarray(X[order], dtype=np.float64)
    ts = np.asarray(times[order], dtype=np.float64)
    es = np.asarray(events[order], dtype=np.int64)

    g_ends_list: list[int] = []
    g_mev_list: list[int] = []
    g_ev_row_list: list[int] = []
    g_ev_gid_list: list[int] = []

    n = len(ts)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ts[j] == ts[i]:
            j += 1
        ev_local = np.flatnonzero(es[i:j] == 1) + i
        if ev_local.size > 0:
            gid = len(g_ends_list)
            g_ends_list.append(j)
            g_mev_list.append(int(ev_local.size))
            g_ev_row_list.extend(ev_local.tolist())
            g_ev_gid_list.extend([gid] * int(ev_local.size))
        i = j

    g_ends = np.asarray(g_ends_list, dtype=np.int64)
    g_mev = np.asarray(g_mev_list, dtype=np.float64)
    ev_idx = np.asarray(g_ev_row_list, dtype=np.int64)
    ev_gid = np.asarray(g_ev_gid_list, dtype=np.int64)
    max_m = int(g_mev.max()) if g_mev.size > 0 else 0
    group_info = (g_ends, g_mev, ev_idx, ev_gid, ev_idx, ev_gid, max_m)
    return Xs, ts, es, group_info


class RidgeCoxPH:
    """L2-regularized Cox Proportional Hazards model (higher predict() = higher risk)."""

    def __init__(self, l2: float = 1.0, max_iter: int = 500) -> None:
        self.l2 = l2
        self.max_iter = max_iter
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "RidgeCoxPH":
        Xs, ts, es, groups = _prepare_sorted(X, times, events)
        beta0 = np.zeros(Xs.shape[1], dtype=np.float64)
        res = minimize(
            _efron_nll_and_grad,
            beta0,
            args=(Xs, ts, es, groups, self.l2),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-11},
        )
        self.coef_ = res.x.copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return np.asarray(X, dtype=np.float64) @ self.coef_


class ElasticNetCoxPH:
    """L1 + L2 penalized CoxPH (exact Efron ties) solved via FISTA proximal gradient."""

    def __init__(
        self,
        l1: float = 0.01,
        l2: float = 0.5,
        max_iter: int = 400,
        tol: float = 1e-6,
    ) -> None:
        self.l1 = l1
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: np.ndarray | None = None

    @staticmethod
    def _soft_thresh(v: np.ndarray, thresh: float) -> np.ndarray:
        return np.sign(v) * np.maximum(np.abs(v) - thresh, 0.0)

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "ElasticNetCoxPH":
        Xs, ts, es, groups = _prepare_sorted(X, times, events)
        d = Xs.shape[1]
        beta = np.zeros(d, dtype=np.float64)
        z = beta.copy()
        t_acc = 1.0
        step = 1.0

        for _ in range(self.max_iter):
            fz, gz = _efron_nll_and_grad(z, Xs, ts, es, groups, self.l2)
            # Backtracking line search on smooth part f(beta) = Efron NLL + 0.5*l2*||beta||^2
            cur_step = min(step * 1.5, 10.0)
            while True:
                cand = self._soft_thresh(z - cur_step * gz, cur_step * self.l1)
                diff = cand - z
                fc, _ = _efron_nll_and_grad(cand, Xs, ts, es, groups, self.l2)
                quad = fz + float(np.dot(gz, diff)) + 0.5 * float(np.dot(diff, diff)) / cur_step
                if fc <= quad + 1e-10 or cur_step < 1e-7:
                    break
                cur_step *= 0.5
            step = cur_step
            delta = float(np.linalg.norm(cand - beta))
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_acc * t_acc))
            z = cand + ((t_acc - 1.0) / t_next) * (cand - beta)
            # Adaptive restart when momentum opposes gradient step
            if float(np.dot(z - cand, cand - beta)) > 0:
                z = cand.copy()
                t_next = 1.0
            beta = cand
            t_acc = t_next
            if delta < self.tol * max(1.0, float(np.linalg.norm(beta))):
                break

        self.coef_ = beta
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return np.asarray(X, dtype=np.float64) @ self.coef_
