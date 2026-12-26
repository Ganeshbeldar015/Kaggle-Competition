"""Paired comparison, reversal probability, and building-clustered bootstrap CIs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def paired_summary(
    loss_a: Sequence[float],
    loss_b: Sequence[float],
    buildings: Sequence[str] | None = None,
    n_halves: int = 10_000,
    n_boot: int = 5_000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compare candidate A vs baseline B on identical scenarios (lower loss is better).

    d = loss_a - loss_b; negative d means A beats B.
    """
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired inputs must be non-empty arrays with identical shapes")
    d = a - b
    n = d.size
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    rel_pct = float(100.0 * mean_d / max(float(np.mean(b)), 1e-12))
    wins = int(np.sum(d < 0.0))
    ties = int(np.sum(d == 0.0))

    rng = np.random.default_rng(seed)
    half = max(1, n // 2)
    rev = 0
    if mean_d != 0.0 and n >= 2:
        for _ in range(n_halves):
            idx = rng.choice(n, size=half, replace=False)
            if np.mean(d[idx]) * mean_d < 0.0:
                rev += 1
        reversal_p = rev / n_halves
    else:
        reversal_p = 0.0

    # Building-clustered bootstrap when building IDs are supplied
    if buildings is not None and len(buildings) == n:
        uniq = sorted(set(buildings))
        groups = [d[[i for i, g in enumerate(buildings) if g == u]] for u in uniq]
        nb = len(groups)
        boots = np.empty(n_boot, dtype=np.float64)
        for i in range(n_boot):
            pick = rng.integers(0, nb, size=nb)
            vals = np.concatenate([groups[p] for p in pick])
            boots[i] = np.mean(vals)
    else:
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = np.mean(d[idx], axis=1)

    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_d": mean_d,
        "rel_pct": rel_pct,
        "std_d": std_d,
        "wins": wins,
        "ties": ties,
        "losses": int(n - wins - ties),
        "reversal_p": float(reversal_p),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


def lb_se_estimate(std_d: float, n_public: int = 10, n_total: int = 30) -> float:
    """Finite-population standard error of paired difference on the public split."""
    if n_total <= 1 or n_public <= 0 or n_public > n_total:
        raise ValueError("Invalid split counts")
    return float(std_d * np.sqrt((n_total - n_public) / ((n_total - 1) * n_public)))
