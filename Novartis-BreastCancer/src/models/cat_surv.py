"""CatBoost survival models: Cox and SurvivalAft."""

from __future__ import annotations

import numpy as np
from catboost import CatBoostRegressor, Pool


class CatBoostCox:
    def __init__(self, params: dict | None = None) -> None:
        self.params = dict(params or {})
        self.model_: CatBoostRegressor | None = None

    @staticmethod
    def _signed_label(t: np.ndarray, e: np.ndarray) -> np.ndarray:
        return np.where(e == 1, t, -t).astype(np.float64)

    def fit(
        self,
        X_tr: np.ndarray,
        t_tr: np.ndarray,
        e_tr: np.ndarray,
        X_va: np.ndarray | None = None,
        t_va: np.ndarray | None = None,
        e_va: np.ndarray | None = None,
    ) -> "CatBoostCox":
        base = {
            "loss_function": "Cox",
            "eval_metric": "Cox",
            "iterations": 800,
            "learning_rate": 0.03,
            "depth": 4,
            "l2_leaf_reg": 15.0,
            "random_strength": 1.5,
            "subsample": 0.8,
            "bootstrap_type": "Bernoulli",
            "random_seed": 42,
            "thread_count": 4,
            "verbose": False,
            "allow_writing_files": False,
        }
        base.update(self.params)
        self.model_ = CatBoostRegressor(**base)
        ptr = Pool(X_tr, label=self._signed_label(t_tr, e_tr))
        if X_va is not None and t_va is not None and e_va is not None:
            pva = Pool(X_va, label=self._signed_label(t_va, e_va))
            self.model_.fit(ptr, eval_set=pva, early_stopping_rounds=80, use_best_model=True)
        else:
            self.model_.fit(ptr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        return np.asarray(self.model_.predict(X), dtype=np.float64)


class CatBoostAFT:
    def __init__(self, params: dict | None = None, dist: str = "Normal", scale: float = 1.2) -> None:
        self.params = dict(params or {})
        self.dist = dist
        self.scale = scale
        self.base_mu_: float = 0.0
        self.model_: CatBoostRegressor | None = None

    @staticmethod
    def _aft_label(t: np.ndarray, e: np.ndarray) -> np.ndarray:
        # CatBoost SurvivalAft label: [lower_bound, upper_bound] with -1 for right-censored +inf.
        lo = np.asarray(t, dtype=np.float64)
        hi = np.where(e == 1, t, -1.0).astype(np.float64)
        return np.column_stack([lo, hi])

    def fit(
        self,
        X_tr: np.ndarray,
        t_tr: np.ndarray,
        e_tr: np.ndarray,
        X_va: np.ndarray | None = None,
        t_va: np.ndarray | None = None,
        e_va: np.ndarray | None = None,
    ) -> "CatBoostAFT":
        loss = f"SurvivalAft:dist={self.dist};scale={self.scale}"
        base = {
            "loss_function": loss,
            "eval_metric": loss,
            "iterations": 800,
            "learning_rate": 0.03,
            "depth": 4,
            "l2_leaf_reg": 15.0,
            "random_strength": 1.5,
            "subsample": 0.8,
            "bootstrap_type": "Bernoulli",
            "random_seed": 42,
            "thread_count": 4,
            "verbose": False,
            "allow_writing_files": False,
        }
        base.update(self.params)
        self.base_mu_ = float(np.median(np.log(np.clip(t_tr, 1e-6, None))))
        self.model_ = CatBoostRegressor(**base)
        ptr = Pool(X_tr, label=self._aft_label(t_tr, e_tr), baseline=np.full(len(X_tr), self.base_mu_))
        if X_va is not None and t_va is not None and e_va is not None:
            pva = Pool(X_va, label=self._aft_label(t_va, e_va), baseline=np.full(len(X_va), self.base_mu_))
            self.model_.fit(ptr, eval_set=pva, early_stopping_rounds=80, use_best_model=True)
        else:
            self.model_.fit(ptr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Negate predicted log-time (RawFormulaVal) so higher = higher risk."""
        assert self.model_ is not None
        pool = Pool(X, baseline=np.full(len(X), self.base_mu_))
        pred = np.asarray(self.model_.predict(pool, prediction_type="RawFormulaVal"), dtype=np.float64)
        return -pred
