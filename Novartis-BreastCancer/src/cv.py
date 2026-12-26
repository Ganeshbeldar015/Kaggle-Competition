"""Deterministic Repeated Stratified CV, Shift Stress-Test & Bootstrap utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from metric import domain_stratified_c_index, harrell_c_index

DEFAULT_N_SPLITS = 5
DEFAULT_N_REPEATS = 5
DEFAULT_SEED = 42
TIME_BINS = 5


def build_strata(df: pd.DataFrame, n_time_bins: int = TIME_BINS) -> np.ndarray:
    """Stratify on (STUDYTYPE if >1 value, PROGRESS, PROGRESSDAY quantile bin)."""
    e = df["PROGRESS"].to_numpy(dtype=np.int64)
    t = df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    strata = np.zeros(len(df), dtype=np.int64)
    for ev_val in (0, 1):
        mask = e == ev_val
        # rank-based quantiles avoid duplicate bin edge errors
        ranks = pd.Series(t[mask]).rank(method="first").to_numpy()
        bins = np.floor((ranks - 1) * n_time_bins / len(ranks)).astype(np.int64)
        strata[mask] = ev_val * n_time_bins + bins

    if "STUDYTYPE" in df.columns and df["STUDYTYPE"].nunique() > 1:
        st_codes = pd.Categorical(df["STUDYTYPE"]).codes
        strata = st_codes * (2 * n_time_bins) + strata
    return strata


def get_repeated_folds(
    df: pd.DataFrame,
    n_splits: int = DEFAULT_N_SPLITS,
    n_repeats: int = DEFAULT_N_REPEATS,
    seed: int = DEFAULT_SEED,
    save_path: Path | None = None,
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Return splits[repeat][fold] = (train_idx, val_idx), optionally persisting fold IDs."""
    strata = build_strata(df)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    splits: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n_repeats)]
    fold_table = pd.DataFrame({"USUBJID": df["USUBJID"].values})
    for idx, (tr_idx, va_idx) in enumerate(rskf.split(np.zeros(len(df)), strata)):
        rep = idx // n_splits
        fld = idx % n_splits
        splits[rep].append((tr_idx, va_idx))
        col = f"fold_r{rep}"
        if col not in fold_table.columns:
            fold_table[col] = -1
        fold_table.loc[va_idx, col] = fld

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fold_table.to_csv(save_path, index=False)
    return splits


def evaluate_repeated_oof(
    df: pd.DataFrame,
    oof_by_repeat: np.ndarray,
) -> dict[str, float]:
    """Compute repeat-level OOF C-index summary.

    oof_by_repeat: shape (n_repeats, n_samples)
    """
    t = df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = df["PROGRESS"].to_numpy(dtype=np.int64)
    st = df["STUDYTYPE"].to_numpy() if "STUDYTYPE" in df.columns else np.full(len(df), 2)
    rep_scores = [
        domain_stratified_c_index(t, oof_by_repeat[r], e, st)
        for r in range(oof_by_repeat.shape[0])
    ]
    mean_pred = oof_by_repeat.mean(axis=0)
    return {
        "mean_repeat_cv": float(np.mean(rep_scores)),
        "std_repeat_cv": float(np.std(rep_scores)),
        "min_repeat_cv": float(np.min(rep_scores)),
        "max_repeat_cv": float(np.max(rep_scores)),
        "pooled_avg_oof_cv": float(domain_stratified_c_index(t, mean_pred, e, st)),
        "repeat_scores": [float(x) for x in rep_scores],
    }


def evaluate_fold_scores(
    df: pd.DataFrame,
    oof_by_repeat: np.ndarray,
    splits: list[list[tuple[np.ndarray, np.ndarray]]],
) -> dict[str, float]:
    t = df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = df["PROGRESS"].to_numpy(dtype=np.int64)
    vals = []
    for r, rep in enumerate(splits):
        for _, va_idx in rep:
            vals.append(harrell_c_index(t[va_idx], oof_by_repeat[r, va_idx], e[va_idx]))
    return {"mean_fold_cv": float(np.mean(vals)), "std_fold_cv": float(np.std(vals))}


def bootstrap_c_se(
    t: np.ndarray,
    e: np.ndarray,
    risk: np.ndarray,
    frac: float = 0.35,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Estimate C-index mean and SE on stratified subsamples of size frac * N."""
    rng = np.random.default_rng(seed)
    idx0 = np.where(e == 0)[0]
    idx1 = np.where(e == 1)[0]
    k0 = max(2, int(round(len(idx0) * frac)))
    k1 = max(2, int(round(len(idx1) * frac)))
    scores = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sel = np.concatenate([
            rng.choice(idx0, size=k0, replace=True),
            rng.choice(idx1, size=k1, replace=True),
        ])
        scores[b] = harrell_c_index(t[sel], risk[sel], e[sel])
    return float(scores.mean()), float(scores.std())


def paired_bootstrap_compare(
    t: np.ndarray,
    e: np.ndarray,
    risk_a: np.ndarray,
    risk_b: np.ndarray,
    frac: float = 0.65,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Compare model A vs B on stratified resamples mimicking 65% Private LB."""
    rng = np.random.default_rng(seed)
    idx0 = np.where(e == 0)[0]
    idx1 = np.where(e == 1)[0]
    k0 = max(2, int(round(len(idx0) * frac)))
    k1 = max(2, int(round(len(idx1) * frac)))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sel = np.concatenate([
            rng.choice(idx0, size=k0, replace=True),
            rng.choice(idx1, size=k1, replace=True),
        ])
        diffs[b] = harrell_c_index(t[sel], risk_a[sel], e[sel]) - harrell_c_index(t[sel], risk_b[sel], e[sel])
    return {
        "mean_diff": float(diffs.mean()),
        "std_diff": float(diffs.std()),
        "prob_a_better": float((diffs > 0).mean()),
    }
