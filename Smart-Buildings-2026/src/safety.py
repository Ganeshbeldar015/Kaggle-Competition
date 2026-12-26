"""Action sanitizer and exception-safe policy wrapper for zero-crash Kaggle submissions."""

from __future__ import annotations

from typing import Any

import numpy as np


def sanitize_action(
    action: dict[str, Any],
    n_continuous: int,
    n_discrete: int,
    action_spec: Any = None,
) -> dict[str, np.ndarray]:
    """Guarantee exact shape, dtype, finiteness, and spec bounds for hybrid actions."""
    c_low, c_high = -1.0, 1.0
    d_low, d_high = 0, 1
    if action_spec is not None and isinstance(action_spec, dict):
        if "continuous_action" in action_spec:
            c_low = np.asarray(action_spec["continuous_action"].low, dtype=np.float32)
            c_high = np.asarray(action_spec["continuous_action"].high, dtype=np.float32)
        if "discrete_action" in action_spec:
            d_low = np.asarray(action_spec["discrete_action"].low, dtype=np.int32)
            d_high = np.asarray(action_spec["discrete_action"].high, dtype=np.int32)

    cont = np.asarray(action["continuous_action"], dtype=np.float64).reshape(-1)
    disc = np.asarray(action["discrete_action"]).reshape(-1)
    if cont.size != n_continuous or disc.size != n_discrete:
        raise ValueError(f"Action shape mismatch: cont={cont.size}/{n_continuous}, disc={disc.size}/{n_discrete}")
    cont = np.nan_to_num(cont, nan=-1.0, posinf=1.0, neginf=-1.0)
    cont = np.clip(cont, c_low, c_high).astype(np.float32)
    disc = np.rint(np.nan_to_num(disc.astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0))
    disc = np.clip(disc, d_low, d_high).astype(np.int32)
    return {"continuous_action": cont, "discrete_action": disc}


class GuardedPolicy:
    """Wrap a primary controller with NaN observation repair and clean failover."""

    def __init__(self, primary: Any, n_continuous: int, n_discrete: int, valve_slots: np.ndarray, action_spec: Any = None, fallback: Any = None):
        self.primary = primary
        self.fallback = fallback
        self.n_continuous = int(n_continuous)
        self.n_discrete = int(n_discrete)
        self.valve_slots = np.asarray(valve_slots, dtype=np.int32)
        self.action_spec = action_spec
        self.last_obs: np.ndarray | None = None
        self.last_action: dict[str, np.ndarray] | None = None
        self.guarded_steps = 0

    def _safe_obs(self, obs: Any) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(arr)):
            base = self.last_obs if (self.last_obs is not None and self.last_obs.size == arr.size) else np.zeros_like(arr)
            arr = np.where(np.isfinite(arr), arr, base)
        self.last_obs = arr.copy()
        return arr

    def get_action(self, obs: Any) -> dict[str, np.ndarray]:
        clean_obs = self._safe_obs(obs)
        try:
            act = self.primary.get_action(clean_obs)
            act = sanitize_action(act, self.n_continuous, self.n_discrete, self.action_spec)
            self.last_action = act
            return act
        except Exception:
            self.guarded_steps += 1
            if self.fallback is not None:
                try:
                    act = self.fallback.get_action(clean_obs)
                    act = sanitize_action(act, self.n_continuous, self.n_discrete, self.action_spec)
                    self.last_action = act
                    return act
                except Exception:
                    pass
            if self.last_action is not None:
                return self.last_action
            cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
            cont[self.valve_slots] = -1.0
            disc = np.ones(self.n_discrete, dtype=np.int32)
            return sanitize_action({"continuous_action": cont, "discrete_action": disc}, self.n_continuous, self.n_discrete, self.action_spec)
