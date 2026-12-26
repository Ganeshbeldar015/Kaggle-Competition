"""LightGBM survival models: (1) Exact Breslow Cox custom objective, (2) Discrete-Time Logistic-Hazard."""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np


def _breslow_grad_hess(
    preds: np.ndarray,
    t_sorted: np.ndarray,
    e_sorted: np.ndarray,
    inv_order: np.ndarray,
    groups: list[tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Breslow Cox gradient and diagonal Hessian in O(N)."""
    eta = preds[inv_order]
    eta_shift = float(np.max(eta))
    w = np.exp(np.clip(eta - eta_shift, -30.0, 30.0))
    risk_cumsum = np.cumsum(w)

    n = len(eta)
    c1 = np.zeros(n, dtype=np.float64)
    c2 = np.zeros(n, dtype=np.float64)
    for _, g_end, m_ev in groups:
        if m_ev == 0:
            continue
        r_sum = max(float(risk_cumsum[g_end - 1]), 1e-15)
        c1[g_end - 1] += m_ev / r_sum
        c2[g_end - 1] += m_ev / (r_sum * r_sum)

    r1 = np.cumsum(c1[::-1])[::-1]
    r2 = np.cumsum(c2[::-1])[::-1]

    # Use unscaled sum partial log-likelihood so reg_alpha/reg_lambda match standard GBDT scale.
    g_s = w * r1 - e_sorted
    h_s = np.maximum(w * r1 - (w * w) * r2, 1e-6)

    grad = np.empty_like(g_s)
    hess = np.empty_like(h_s)
    grad[inv_order] = g_s
    hess[inv_order] = h_s
    return grad, hess


def _make_groups(t_desc: np.ndarray, e_desc: np.ndarray) -> list[tuple[int, int, int]]:
    groups: list[tuple[int, int, int]] = []
    n = len(t_desc)
    i = 0
    while i < n:
        j = i + 1
        while j < n and t_desc[j] == t_desc[i]:
            j += 1
        groups.append((i, j, int(e_desc[i:j].sum())))
        i = j
    return groups


class LGBMCox:
    """LightGBM boosted Cox proportional hazards with exact Breslow gradient/Hessian."""

    def __init__(self, params: dict | None = None, num_boost_round: int = 300, early_stopping_rounds: int = 40) -> None:
        self.params = dict(params or {})
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.booster_: lgb.Booster | None = None

    def fit(
        self,
        X_tr: np.ndarray,
        t_tr: np.ndarray,
        e_tr: np.ndarray,
        X_va: np.ndarray | None = None,
        t_va: np.ndarray | None = None,
        e_va: np.ndarray | None = None,
    ) -> "LGBMCox":
        tr_order = np.argsort(-t_tr, kind="mergesort")
        tr_t_desc = t_tr[tr_order]
        tr_e_desc = e_tr[tr_order]
        tr_groups = _make_groups(tr_t_desc, tr_e_desc)

        def fobj(preds: np.ndarray, dataset: lgb.Dataset):
            del dataset
            return _breslow_grad_hess(preds, tr_t_desc, tr_e_desc, tr_order, tr_groups)

        def make_feval(t_eval: np.ndarray, e_eval: np.ndarray):
            ev_ord = np.argsort(-t_eval, kind="mergesort")
            ev_td = t_eval[ev_ord]
            ev_ed = e_eval[ev_ord]
            ev_gr = _make_groups(ev_td, ev_ed)
            ev_scale = max(1.0, float(ev_ed.sum()))

            def feval(preds: np.ndarray, dataset: lgb.Dataset):
                del dataset
                eta = preds[ev_ord]
                shift = float(np.max(eta))
                w = np.exp(np.clip(eta - shift, -30.0, 30.0))
                rcs = np.cumsum(w)
                nll = -float(np.dot(ev_ed, eta - shift))
                for _, g_end, m_ev in ev_gr:
                    if m_ev > 0:
                        nll += m_ev * float(np.log(max(rcs[g_end - 1], 1e-15)))
                return "breslow_nll", nll / ev_scale, False

            return feval

        base_params = {
            "learning_rate": 0.03,
            "num_leaves": 7,
            "min_child_samples": 35,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.6,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "objective": fobj,
            "metric": "None",
            "verbose": -1,
            "n_jobs": 4,
            "seed": 42,
        }
        base_params.update(self.params)

        dtrain = lgb.Dataset(X_tr, label=t_tr, free_raw_data=False)
        valid_sets = []
        callbacks = []
        feval_fn = None
        if X_va is not None and t_va is not None and e_va is not None:
            dval = lgb.Dataset(X_va, label=t_va, reference=dtrain, free_raw_data=False)
            valid_sets = [dval]
            feval_fn = make_feval(t_va, e_va)
            callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.booster_ = lgb.train(
                base_params,
                dtrain,
                num_boost_round=self.num_boost_round,
                valid_sets=valid_sets,
                feval=feval_fn,
                callbacks=callbacks,
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.booster_ is not None
        return self.booster_.predict(X, num_iteration=self.booster_.best_iteration or None)


class LGBMDiscreteSurvival:
    """Discrete-time logistic-hazard survival LightGBM (handles non-PH).

    Returns risk score = -RMST (higher = shorter expected progression-free time).
    """

    def __init__(self, n_bins: int = 10, params: dict | None = None, num_boost_round: int = 400) -> None:
        self.n_bins = n_bins
        self.params = dict(params or {})
        self.num_boost_round = num_boost_round
        self.edges_: np.ndarray | None = None
        self.dt_: np.ndarray | None = None
        self.model_: lgb.Booster | None = None

    def _expand(self, X: np.ndarray, t: np.ndarray | None = None, e: np.ndarray | None = None):
        assert self.edges_ is not None
        k = len(self.edges_) - 1
        n, d = X.shape
        if t is None or e is None:
            X_rep = np.repeat(X, k, axis=0)
            bins = np.tile(np.arange(k, dtype=np.float64), n)[:, None]
            return np.hstack([X_rep, bins])

        rows_x = []
        rows_b = []
        rows_y = []
        # Bin index where t falls: 0..k-1
        ev_bin = np.clip(np.searchsorted(self.edges_[1:], t, side="left"), 0, k - 1)
        for i in range(n):
            last_b = int(ev_bin[i])
            # Include intervals 0..last_b for patient i
            for b in range(last_b + 1):
                rows_x.append(X[i])
                rows_b.append(float(b))
                rows_y.append(1 if (b == last_b and e[i] == 1) else 0)
        Xb = np.hstack([np.asarray(rows_x, dtype=np.float64), np.asarray(rows_b)[:, None]])
        yb = np.asarray(rows_y, dtype=np.int32)
        return Xb, yb

    def fit(self, X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray) -> "LGBMDiscreteSurvival":
        ev_times = t_tr[e_tr == 1]
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        edges = np.unique(np.quantile(ev_times, qs))
        edges[0] = min(float(t_tr.min()), float(edges[0])) - 1e-3
        edges[-1] = max(float(t_tr.max()), float(edges[-1]))
        self.edges_ = edges
        self.dt_ = np.diff(edges)

        Xb, yb = self._expand(X_tr, t_tr, e_tr)
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.03,
            "num_leaves": 7,
            "min_child_samples": 60,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.6,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "verbose": -1,
            "n_jobs": 4,
            "seed": 42,
        }
        params.update(self.params)
        dtrain = lgb.Dataset(Xb, label=yb)
        self.model_ = lgb.train(params, dtrain, num_boost_round=self.num_boost_round)
        return self

    def predict_survival(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None and self.edges_ is not None
        k = len(self.edges_) - 1
        Xb = self._expand(X)
        h = self.model_.predict(Xb).reshape(len(X), k)
        return np.cumprod(1.0 - np.clip(h, 0.0, 1.0 - 1e-7), axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.dt_ is not None
        surv = self.predict_survival(X)
        rmst = surv @ self.dt_
        return -rmst
