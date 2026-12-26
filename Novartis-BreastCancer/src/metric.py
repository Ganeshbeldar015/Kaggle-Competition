"""Exact Domain-Stratified Harrell's Concordance Index (C-index).

Matches Kaggle's competition metric:
    Within each STUDYTYPE stratum:
        lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)
    Overall score:
        Equal-weighted mean across present strata (STUDYTYPE = 1 and 2).

Higher `prediction` indicates higher risk (shorter expected PROGRESSDAY).
"""

from __future__ import annotations

import numpy as np


def _fenwick_add(tree: list[int], idx: int, size: int) -> None:
    while idx <= size:
        tree[idx] += 1
        idx += idx & -idx


def _fenwick_sum(tree: list[int], idx: int) -> int:
    s = 0
    while idx > 0:
        s += tree[idx]
        idx -= idx & -idx
    return s


def harrell_c_index(
    event_times: np.ndarray,
    risk_scores: np.ndarray,
    event_observed: np.ndarray,
) -> float:
    """Compute exact Harrell's C-index in O(N log N) time.

    Args:
        event_times: 1D array of survival/censoring times (PROGRESSDAY).
        risk_scores: 1D array of predicted risk scores (higher = earlier event).
        event_observed: 1D binary array (1 = event/PROGRESS, 0 = censored).

    Returns:
        Concordance index in [0.0, 1.0].
    """
    t = np.asarray(event_times, dtype=np.float64)
    r = np.asarray(risk_scores, dtype=np.float64)
    e = np.asarray(event_observed, dtype=np.int64)

    if t.ndim != 1 or r.ndim != 1 or e.ndim != 1:
        raise ValueError("Inputs must be 1D arrays.")
    n = t.shape[0]
    if r.shape[0] != n or e.shape[0] != n:
        raise ValueError("Inputs must have the same length.")
    if n < 2:
        raise ValueError("At least 2 samples are required to compute C-index.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
        raise ValueError("event_times and risk_scores must contain only finite values.")
    if not np.all((e == 0) | (e == 1)):
        raise ValueError("event_observed must contain only 0 and 1.")

    # Compress risk scores to 1..M integer ranks preserving exact ties.
    _, inv = np.unique(r, return_inverse=True)
    ranks = (inv + 1).tolist()
    max_rank = int(inv.max()) + 1

    # Sort indices by descending time; process censored (0) before events (1) at ties.
    order = np.lexsort((e, -t))
    t_sorted = t[order]
    e_sorted = e[order]
    r_sorted = [ranks[i] for i in order]

    tree = [0] * (max_rank + 1)
    total_seen = 0
    concordant = 0.0
    tied = 0.0
    permissible = 0

    idx = 0
    while idx < n:
        cur_t = t_sorted[idx]
        # 1) Add all censored observations at cur_t (permissible against events at cur_t).
        end_c = idx
        while end_c < n and t_sorted[end_c] == cur_t and e_sorted[end_c] == 0:
            _fenwick_add(tree, r_sorted[end_c], max_rank)
            total_seen += 1
            end_c += 1

        # 2) Score all events at cur_t against strictly later rows + censored at cur_t.
        end_e = end_c
        while end_e < n and t_sorted[end_e] == cur_t and e_sorted[end_e] == 1:
            rk = r_sorted[end_e]
            less = _fenwick_sum(tree, rk - 1)
            le = _fenwick_sum(tree, rk)
            concordant += less
            tied += le - less
            permissible += total_seen
            end_e += 1

        # 3) Add events at cur_t so strictly earlier events can compare against them.
        for k in range(end_c, end_e):
            _fenwick_add(tree, r_sorted[k], max_rank)
            total_seen += 1

        idx = end_e

    if permissible == 0:
        raise ValueError("No permissible pairs found to compute C-index.")

    return float((concordant + 0.5 * tied) / permissible)


def domain_stratified_c_index(
    event_times: np.ndarray,
    risk_scores: np.ndarray,
    event_observed: np.ndarray,
    study_types: np.ndarray,
    return_per_stratum: bool = False,
) -> float | tuple[float, dict[object, float]]:
    """Compute equal-weighted mean Harrell's C-index across STUDYTYPE strata."""
    t = np.asarray(event_times)
    r = np.asarray(risk_scores)
    e = np.asarray(event_observed)
    s = np.asarray(study_types)
    if not (len(t) == len(r) == len(e) == len(s)):
        raise ValueError("All arrays must have the same length.")

    unique_strata = np.unique(s)
    per_stratum: dict[object, float] = {}
    for st in unique_strata:
        mask = s == st
        key = st.item() if hasattr(st, "item") else st
        per_stratum[key] = harrell_c_index(t[mask], r[mask], e[mask])

    score = float(np.mean(list(per_stratum.values())))
    if return_per_stratum:
        return score, per_stratum
    return score
