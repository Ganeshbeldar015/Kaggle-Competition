"""XGBoost survival models: survival:cox and survival:aft."""

from __future__ import annotations

import numpy as np
import xgboost as xgb


class XGBCox:
    def __init__(self, params: dict | None = None, num_boost_round: int = 400, early_stopping_rounds: int = 40) -> None:
        self.params = dict(params or {})
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.booster_: xgb.Booster | None = None

    @staticmethod
    def _signed_label(t: np.ndarray, e: np.ndarray) -> np.ndarray:
        # XGBoost survival:cox uses positive time for event, negative time for censored.
        return np.where(e == 1, t, -t).astype(np.float32)

    def fit(
        self,
        X_tr: np.ndarray,
        t_tr: np.ndarray,
        e_tr: np.ndarray,
        X_va: np.ndarray | None = None,
        t_va: np.ndarray | None = None,
        e_va: np.ndarray | None = None,
    ) -> "XGBCox":
        dtr = xgb.DMatrix(X_tr, label=self._signed_label(t_tr, e_tr))
        base = {
            "objective": "survival:cox",
            "eval_metric": "cox-nloglik",
            "tree_method": "hist",
            "learning_rate": 0.03,
            "max_depth": 3,
            "min_child_weight": 15.0,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "nthread": 4,
            "seed": 42,
        }
        base.update(self.params)
        evals = []
        es = None
        if X_va is not None and t_va is not None and e_va is not None:
            dva = xgb.DMatrix(X_va, label=self._signed_label(t_va, e_va))
            evals = [(dva, "val")]
            es = self.early_stopping_rounds
        self.booster_ = xgb.train(
            base,
            dtr,
            num_boost_round=self.num_boost_round,
            evals=evals,
            early_stopping_rounds=es,
            verbose_eval=False,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.booster_ is not None
        d = xgb.DMatrix(X)
        # output_margin=True returns log-hazard (cleaner scale for blending)
        best_it = getattr(self.booster_, "best_iteration", None)
        it_range = (0, best_it + 1) if best_it is not None else (0, 0)
        return self.booster_.predict(d, output_margin=True, iteration_range=it_range)


class XGBAFT:
    """XGBoost survival:aft (returns -log(predicted_time) as risk score)."""

    def __init__(self, params: dict | None = None, num_boost_round: int = 500, early_stopping_rounds: int = 50) -> None:
        self.params = dict(params or {})
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.booster_: xgb.Booster | None = None

    @staticmethod
    def _dmatrix(X: np.ndarray, t: np.ndarray, e: np.ndarray) -> xgb.DMatrix:
        d = xgb.DMatrix(X)
        lo = np.asarray(t, dtype=np.float32)
        hi = np.where(e == 1, t, np.inf).astype(np.float32)
        d.set_float_info("label_lower_bound", lo)
        d.set_float_info("label_upper_bound", hi)
        return d

    def fit(
        self,
        X_tr: np.ndarray,
        t_tr: np.ndarray,
        e_tr: np.ndarray,
        X_va: np.ndarray | None = None,
        t_va: np.ndarray | None = None,
        e_va: np.ndarray | None = None,
    ) -> "XGBAFT":
        dtr = self._dmatrix(X_tr, t_tr, e_tr)
        base = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": 1.2,
            "tree_method": "hist",
            "learning_rate": 0.03,
            "max_depth": 3,
            "min_child_weight": 15.0,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "nthread": 4,
            "seed": 42,
        }
        base.update(self.params)
        evals = []
        es = None
        if X_va is not None and t_va is not None and e_va is not None:
            dva = self._dmatrix(X_va, t_va, e_va)
            evals = [(dva, "val")]
            es = self.early_stopping_rounds
        self.booster_ = xgb.train(
            base,
            dtr,
            num_boost_round=self.num_boost_round,
            evals=evals,
            early_stopping_rounds=es,
            verbose_eval=False,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.booster_ is not None
        best_it = getattr(self.booster_, "best_iteration", None)
        it_range = (0, best_it + 1) if best_it is not None else (0, 0)
        mu = self.booster_.predict(xgb.DMatrix(X), output_margin=True, iteration_range=it_range)
        return -mu
