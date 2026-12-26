"""Enhanced Parametric AFT models: Weibull, Log-Normal, Log-Logistic, Student-t + Landmark shift.

Supports residual survival time T_rem = max(PROGRESSDAY - time_shift, min_time) for Day-99
landmark modeling, plus optional horizon risk prediction 1 - S(t*) for Step 8 checks.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, log_ndtr
from scipy.stats import t as student_t_dist


def _log_phi(z: np.ndarray) -> np.ndarray:
    return -0.5 * np.log(2.0 * np.pi) - 0.5 * z * z


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z)


def _aft_v2_nll_and_grad(
    params: np.ndarray,
    X: np.ndarray,
    log_t: np.ndarray,
    events: np.ndarray,
    dist: str,
    l2: float,
    df: float = 5.0,
) -> tuple[float, np.ndarray]:
    n, d = X.shape
    beta = params[:d]
    intercept = params[d]
    log_sigma = float(np.clip(params[d + 1], -4.0, 4.0))
    sigma = np.exp(log_sigma)

    mu = intercept + X @ beta
    z = np.clip((log_t - mu) / sigma, -30.0, 30.0)
    e = events.astype(np.float64)

    if dist == "weibull":
        exp_z = np.exp(np.clip(z, -30.0, 25.0))
        nll_i = e * (log_sigma - z) + exp_z
        dz = exp_z - e
    elif dist == "normal":
        lnd = log_ndtr(-z)
        nll_i = e * (log_sigma + 0.5 * np.log(2.0 * np.pi) + 0.5 * z * z) + (1.0 - e) * (-lnd)
        inv_mills = np.exp(np.clip(_log_phi(-z) - lnd, -30.0, 30.0))
        dz = e * z + (1.0 - e) * inv_mills
    elif dist == "logistic":
        sp = _softplus(z)
        nll_i = e * (log_sigma - z) + (1.0 + e) * sp
        dz = (1.0 + e) * expit(z) - e
    elif dist == "student_t":
        # PDF f(z) = c * (1 + z^2 / df)^(-(df+1)/2); survival S(z) = sf(z, df)
        log_c = gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df) - 0.5 * np.log(df * np.pi)
        log_pdf = log_c - 0.5 * (df + 1.0) * np.log1p((z * z) / df)
        log_sf = np.clip(student_t_dist.logsf(z, df), -50.0, -1e-12)
        nll_i = e * (log_sigma - log_pdf) + (1.0 - e) * (-log_sf)
        # d/dz(-log_pdf) = (df + 1) * z / (df + z^2); d/dz(-log_sf) = pdf / sf = hazard
        dz_ev = (df + 1.0) * z / (df + z * z)
        haz = np.exp(np.clip(log_pdf - log_sf, -30.0, 30.0))
        dz = e * dz_ev + (1.0 - e) * haz
    else:
        raise ValueError(f"Unknown AFT distribution: {dist}")

    nll = float(np.mean(nll_i)) + 0.5 * l2 * float(np.dot(beta, beta))
    d_mu = (-dz / sigma) / n
    grad_beta = X.T @ d_mu + l2 * beta
    grad_intercept = float(np.sum(d_mu))
    grad_log_sigma = float(np.mean(e - dz * z))
    grad = np.concatenate([grad_beta, [grad_intercept, grad_log_sigma]])
    return nll, grad


class LandmarkAFT:
    """L2-penalized parametric AFT on residual landmark time max(t - time_shift, min_time)."""

    def __init__(
        self,
        dist: str = "logistic",
        l2: float = 0.5,
        time_shift: float = 0.0,
        min_time: float = 1.0,
        df: float = 5.0,
        max_iter: int = 500,
    ) -> None:
        self.dist = dist
        self.l2 = l2
        self.time_shift = time_shift
        self.min_time = min_time
        self.df = df
        self.max_iter = max_iter
        self.beta_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.sigma_: float = 1.0

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "LandmarkAFT":
        Xa = np.asarray(X, dtype=np.float64)
        t_adj = np.maximum(np.asarray(times, dtype=np.float64) - self.time_shift, self.min_time)
        log_t = np.log(t_adj)
        ea = np.asarray(events, dtype=np.int64)
        p0 = np.zeros(Xa.shape[1] + 2, dtype=np.float64)
        p0[-2] = float(np.median(log_t))
        p0[-1] = float(np.log(max(np.std(log_t), 0.2)))

        res = minimize(
            _aft_v2_nll_and_grad,
            p0,
            args=(Xa, log_t, ea, self.dist, self.l2, self.df),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-11},
        )
        self.beta_ = res.x[:-2].copy()
        self.intercept_ = float(res.x[-2])
        self.sigma_ = float(np.exp(np.clip(res.x[-1], -4.0, 4.0)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return -mu (higher = shorter expected residual survival)."""
        assert self.beta_ is not None
        return -(self.intercept_ + np.asarray(X, dtype=np.float64) @ self.beta_)
