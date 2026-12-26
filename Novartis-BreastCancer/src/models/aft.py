"""Pure NumPy/SciPy L2-penalized Parametric AFT models (Weibull, Log-Normal, Log-Logistic).

All models return risk score = -mu (higher = shorter expected survival time = higher risk).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr


def _log_phi(z: np.ndarray) -> np.ndarray:
    return -0.5 * np.log(2.0 * np.pi) - 0.5 * z * z


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z)


def _aft_nll_and_grad(
    params: np.ndarray,
    X: np.ndarray,
    log_t: np.ndarray,
    events: np.ndarray,
    dist: str,
    l2: float,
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
        # Event: log_sigma + 0.5*log(2pi) + 0.5*z^2; Censored: -log_ndtr(-z)
        lnd = log_ndtr(-z)
        nll_i = e * (log_sigma + 0.5 * np.log(2.0 * np.pi) + 0.5 * z * z) + (1.0 - e) * (-lnd)
        inv_mills = np.exp(np.clip(_log_phi(-z) - lnd, -30.0, 30.0))
        dz = e * z + (1.0 - e) * inv_mills
    elif dist == "logistic":
        sp = _softplus(z)
        nll_i = e * (log_sigma - z) + (1.0 + e) * sp
        dz = (1.0 + e) * expit(z) - e
    else:
        raise ValueError(f"Unknown AFT distribution: {dist}")

    nll = float(np.mean(nll_i)) + 0.5 * l2 * float(np.dot(beta, beta))
    d_mu = (-dz / sigma) / n
    grad_beta = X.T @ d_mu + l2 * beta
    grad_intercept = float(np.sum(d_mu))
    grad_log_sigma = float(np.mean(e - dz * z))
    grad = np.concatenate([grad_beta, [grad_intercept, grad_log_sigma]])
    return nll, grad


class PenalizedAFT:
    """L2-penalized parametric AFT survival model."""

    def __init__(self, dist: str = "weibull", l2: float = 0.2, max_iter: int = 500) -> None:
        self.dist = dist
        self.l2 = l2
        self.max_iter = max_iter
        self.beta_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.sigma_: float = 1.0

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "PenalizedAFT":
        Xa = np.asarray(X, dtype=np.float64)
        log_t = np.log(np.clip(np.asarray(times, dtype=np.float64), 1e-6, None))
        ea = np.asarray(events, dtype=np.int64)
        p0 = np.zeros(Xa.shape[1] + 2, dtype=np.float64)
        p0[-2] = float(np.median(log_t))
        p0[-1] = float(np.log(max(np.std(log_t), 0.2)))

        res = minimize(
            _aft_nll_and_grad,
            p0,
            args=(Xa, log_t, ea, self.dist, self.l2),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-11},
        )
        self.beta_ = res.x[:-2].copy()
        self.intercept_ = float(res.x[-2])
        self.sigma_ = float(np.exp(np.clip(res.x[-1], -4.0, 4.0)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return risk score = -mu (higher = shorter expected survival)."""
        assert self.beta_ is not None
        return -(self.intercept_ + np.asarray(X, dtype=np.float64) @ self.beta_)
