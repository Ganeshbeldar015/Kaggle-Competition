"""Diverse non-GBDT / non-Cox survival models: IPCW Ridge, ExtraTrees Discrete-Time, Smooth Concordance."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge


def _km_censoring_weights(times: np.ndarray, events: np.ndarray, clip_min: float = 0.05) -> np.ndarray:
    """Fit Kaplan-Meier survival G(t) for censoring (1 - events) on training data; return IPCW for events."""
    order = np.argsort(times, kind="mergesort")
    t_s = times[order]
    c_s = 1 - events[order]
    n = len(t_s)
    # Compute G(t-) step by step
    g_vals = np.ones(n, dtype=np.float64)
    g_cur = 1.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and t_s[j] == t_s[i]:
            j += 1
        at_risk = n - i
        # Events are assumed to happen just before censorings at tied times when estimating G(t-).
        g_vals[i:j] = g_cur
        n_cens = int(c_s[i:j].sum())
        if n_cens > 0 and at_risk > 0:
            g_cur *= max(1.0 - n_cens / at_risk, 1e-6)
        i = j
    g_orig = np.empty(n, dtype=np.float64)
    g_orig[order] = g_vals
    w = np.where(events == 1, 1.0 / np.clip(g_orig, clip_min, 1.0), 0.0)
    return w


class IPCWLogTimeRidge:
    """Inverse-Probability-of-Censoring-Weighted Ridge regression on log(PROGRESSDAY).

    Returns -predicted_log_time so higher score = higher risk.
    """

    def __init__(self, alpha: float = 100.0, clip_min: float = 0.08, weight_cap_q: float = 0.98) -> None:
        self.alpha = alpha
        self.clip_min = clip_min
        self.weight_cap_q = weight_cap_q
        self.model_: Ridge | None = None

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "IPCWLogTimeRidge":
        w = _km_censoring_weights(times, events, clip_min=self.clip_min)
        ev_mask = events == 1
        w_ev = w[ev_mask]
        if len(w_ev) > 5:
            cap = float(np.quantile(w_ev, self.weight_cap_q))
            w_ev = np.clip(w_ev, 0.0, cap)
        w_ev = w_ev / max(float(w_ev.mean()), 1e-8)
        y_ev = np.log(np.clip(times[ev_mask], 1e-6, None))
        self.model_ = Ridge(alpha=self.alpha).fit(X[ev_mask], y_ev, sample_weight=w_ev)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        return -self.model_.predict(X).astype(np.float64)


class ExtraTreesDiscreteSurvival:
    """Bagged ExtraTrees discrete-time logistic-hazard survival forest (returns -RMST)."""

    def __init__(
        self,
        n_bins: int = 10,
        n_estimators: int = 300,
        min_samples_leaf: int = 25,
        max_features: str | float = 0.35,
        random_state: int = 42,
    ) -> None:
        self.n_bins = n_bins
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.edges_: np.ndarray | None = None
        self.dt_: np.ndarray | None = None
        self.model_: ExtraTreesClassifier | None = None

    def _expand(self, X: np.ndarray, t: np.ndarray | None = None, e: np.ndarray | None = None):
        assert self.edges_ is not None
        k = len(self.edges_) - 1
        n = len(X)
        if t is None or e is None:
            X_rep = np.repeat(X, k, axis=0)
            bins = np.tile(np.arange(k, dtype=np.float64), n)[:, None]
            return np.hstack([X_rep, bins])
        ev_bin = np.clip(np.searchsorted(self.edges_[1:], t, side="left"), 0, k - 1)
        counts = ev_bin + 1
        row_idx = np.repeat(np.arange(n), counts)
        # Vectorized per-patient bin indices 0..last_b
        starts = np.cumsum(counts) - counts
        b_idx = np.arange(len(row_idx)) - np.repeat(starts, counts)
        y = ((b_idx == ev_bin[row_idx]) & (e[row_idx] == 1)).astype(np.int32)
        Xb = np.hstack([X[row_idx], b_idx.astype(np.float64)[:, None]])
        return Xb, y

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "ExtraTreesDiscreteSurvival":
        ev_times = times[events == 1]
        edges = np.unique(np.quantile(ev_times, np.linspace(0.0, 1.0, self.n_bins + 1)))
        edges[0] = min(float(times.min()), float(edges[0])) - 1e-3
        edges[-1] = max(float(times.max()), float(edges[-1]))
        self.edges_ = edges
        self.dt_ = np.diff(edges)

        Xb, yb = self._expand(X, times, events)
        self.model_ = ExtraTreesClassifier(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            n_jobs=4,
            random_state=self.random_state,
        ).fit(Xb, yb)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None and self.dt_ is not None and self.edges_ is not None
        k = len(self.edges_) - 1
        Xb = self._expand(X)
        h = self.model_.predict_proba(Xb)[:, 1].reshape(len(X), k)
        surv = np.cumprod(1.0 - np.clip(h, 0.0, 1.0 - 1e-7), axis=1)
        return -(surv @ self.dt_)


class SmoothConcordanceLinear:
    """Linear survival ranker directly optimizing smooth pairwise Harrell's C-index (logistic surrogate)."""

    def __init__(self, l2: float = 0.5, tau: float = 1.0, max_pairs: int = 80000, seed: int = 42) -> None:
        self.l2 = l2
        self.tau = tau
        self.max_pairs = max_pairs
        self.seed = seed
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "SmoothConcordanceLinear":
        Xa = np.asarray(X, dtype=np.float64)
        # Sample permissible pairs (i, j) where e_i == 1 and t_i < t_j (or t_i == t_j & e_j == 0).
        ev_idx = np.flatnonzero(events == 1)
        pi_list = []
        pj_list = []
        for i in ev_idx:
            later = np.flatnonzero((times > times[i]) | ((times == times[i]) & (events == 0)))
            if len(later):
                pi_list.append(np.full(len(later), i, dtype=np.int32))
                pj_list.append(later.astype(np.int32))
        pi = np.concatenate(pi_list)
        pj = np.concatenate(pj_list)
        if len(pi) > self.max_pairs:
            rng = np.random.default_rng(self.seed)
            sel = rng.choice(len(pi), size=self.max_pairs, replace=False)
            pi = pi[sel]
            pj = pj[sel]
        # Difference matrix only computed via matrix-vector trick: sum_k c_k (x_pi[k] - x_pj[k])
        n_pairs = float(len(pi))

        def loss_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = Xa @ beta
            # Want eta[i] > eta[j] (higher risk for earlier event i), so margin = (eta[i] - eta[j]) / tau
            margin = (eta[pi] - eta[pj]) / self.tau
            loss_p = np.logaddexp(0.0, -margin)
            loss = float(loss_p.mean()) + 0.5 * self.l2 * float(np.dot(beta, beta))
            d_margin = -expit(-margin) / (self.tau * n_pairs)
            g_eta = np.bincount(pi, weights=d_margin, minlength=len(Xa)) - np.bincount(
                pj, weights=d_margin, minlength=len(Xa)
            )
            grad = Xa.T @ g_eta + self.l2 * beta
            return loss, grad

        res = minimize(
            loss_and_grad,
            np.zeros(Xa.shape[1], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-10},
        )
        self.coef_ = res.x.copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return np.asarray(X, dtype=np.float64) @ self.coef_
