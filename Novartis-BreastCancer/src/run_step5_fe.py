"""Step 5: Isolated Feature Engineering & Artifact Ablation on Locked 5x5 CV.

Tests each cohesive feature block separately with proper L2 sweep AND evaluates
both primary 5x5 RepeatedStratifiedKFold CV and domain-shift stress tests
(dropping QS1/QS2/ECG at val time, thinning longitudinal visits by 50%).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv import DEFAULT_N_REPEATS, DEFAULT_N_SPLITS, DEFAULT_SEED, evaluate_repeated_oof, get_repeated_folds
from features import FeatureConfig, FoldPreprocessor, build_features, load_dataset
from models.cox import RidgeCoxPH

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

L2_GRID = (0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0)


def eval_config(
    name: str,
    cfg: FeatureConfig,
    train_df: pd.DataFrame,
    train_subs: dict[str, pd.DataFrame],
    splits: list[list[tuple[np.ndarray, np.ndarray]]],
    l2_grid: tuple[float, ...] = L2_GRID,
) -> dict:
    X_df = build_features(train_df, train_subs, cfg)
    # Build shift stress feature matrices for validation rows ONLY (model trained on full train fold!)
    cfg_drop = FeatureConfig(**{**cfg.__dict__, "drop_subtables": ("QS1", "QS2", "ECG")})
    cfg_thin = FeatureConfig(**{**cfg.__dict__, "thin_longitudinal_keep_prob": 0.5, "stress_seed": 99})
    X_drop_df = build_features(train_df, train_subs, cfg_drop)
    X_thin_df = build_features(train_df, train_subs, cfg_thin)

    t = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = train_df["PROGRESS"].to_numpy(dtype=np.int64)
    n_rep = len(splits)

    best_score = -1.0
    best_res: dict = {}
    for l2 in l2_grid:
        oof = np.zeros((n_rep, len(train_df)), dtype=np.float64)
        oof_drop = np.zeros((n_rep, len(train_df)), dtype=np.float64)
        oof_thin = np.zeros((n_rep, len(train_df)), dtype=np.float64)
        for r, rep in enumerate(splits):
            for tr_idx, va_idx in rep:
                prep = FoldPreprocessor(scale=True).fit(X_df.iloc[tr_idx])
                Xtr = prep.transform(X_df.iloc[tr_idx])
                model = RidgeCoxPH(l2=l2).fit(Xtr, t[tr_idx], e[tr_idx])
                oof[r, va_idx] = model.predict(prep.transform(X_df.iloc[va_idx]))
                oof_drop[r, va_idx] = model.predict(prep.transform(X_drop_df.iloc[va_idx]))
                oof_thin[r, va_idx] = model.predict(prep.transform(X_thin_df.iloc[va_idx]))
        m = evaluate_repeated_oof(train_df, oof)
        if m["mean_repeat_cv"] > best_score:
            best_score = m["mean_repeat_cv"]
            md = evaluate_repeated_oof(train_df, oof_drop)
            mt = evaluate_repeated_oof(train_df, oof_thin)
            best_res = {
                "name": name,
                "n_features": int(X_df.shape[1]),
                "best_l2": float(l2),
                "mean_repeat_cv": m["mean_repeat_cv"],
                "std_repeat_cv": m["std_repeat_cv"],
                "pooled_avg_oof_cv": m["pooled_avg_oof_cv"],
                "shift_drop_qs_ecg_cv": md["mean_repeat_cv"],
                "shift_thin50_cv": mt["mean_repeat_cv"],
            }
    return best_res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, train_subs = load_dataset(DATA_DIR, "train")
    splits = get_repeated_folds(train_df, DEFAULT_N_SPLITS, DEFAULT_N_REPEATS, DEFAULT_SEED)

    experiments = [
        ("E01_baseline_with_art", FeatureConfig(include_artifacts=True)),
        ("E02_baseline_no_art", FeatureConfig(include_artifacts=False)),
        ("E03_base_plus_clinical_core", FeatureConfig(include_clinical_core=True, include_artifacts=False)),
        ("E04_base_plus_prior_tx", FeatureConfig(include_prior_tx=True, include_artifacts=False)),
        ("E05_base_plus_longitudinal", FeatureConfig(include_longitudinal=True, include_artifacts=False)),
        ("E06_base_plus_meddra_sum", FeatureConfig(include_meddra_summary=True, include_artifacts=False)),
        ("E07_base_plus_meddra_raw", FeatureConfig(include_meddra_raw=True, include_artifacts=False)),
        ("E08_core_prior_long_no_art", FeatureConfig(include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_artifacts=False)),
        ("E09_core_prior_long_with_art", FeatureConfig(include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_artifacts=True)),
        ("E10_all_plus_meddra_sum_no_art", FeatureConfig(include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_meddra_summary=True, include_artifacts=False)),
        ("E11_all_plus_meddra_raw_no_art", FeatureConfig(include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_meddra_raw=True, include_artifacts=False)),
    ]

    results = []
    print(f"{'Experiment':32s} | {'Feats':>5s} | {'L2':>5s} | {'CV':>7s} | {'Std':>6s} | {'Pooled':>7s} | {'DropQS/ECG':>10s} | {'Thin50':>7s}")
    print("-" * 102)
    for name, cfg in experiments:
        r = eval_config(name, cfg, train_df, train_subs, splits)
        results.append(r)
        print(
            f"{r['name']:32s} | {r['n_features']:5d} | {r['best_l2']:5.2f} | "
            f"{r['mean_repeat_cv']:7.5f} | {r['std_repeat_cv']:6.5f} | {r['pooled_avg_oof_cv']:7.5f} | "
            f"{r['shift_drop_qs_ecg_cv']:10.5f} | {r['shift_thin50_cv']:7.5f}",
            flush=True,
        )

    (OUT_DIR / "step5_fe_ablation.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
