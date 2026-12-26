"""Step 4: Fast End-to-End Baseline using locked 5x5 RepeatedStratifiedKFold."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv import (
    DEFAULT_N_REPEATS,
    DEFAULT_N_SPLITS,
    DEFAULT_SEED,
    bootstrap_c_se,
    evaluate_fold_scores,
    evaluate_repeated_oof,
    get_repeated_folds,
)
from features import FeatureConfig, FoldPreprocessor, build_features, load_dataset
from models.cox import RidgeCoxPH
from validate_submission import validate_submission

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
SUB_DIR = ROOT / "submissions"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    train_df, train_subs = load_dataset(DATA_DIR, "train")
    test_df, test_subs = load_dataset(DATA_DIR, "test")

    splits = get_repeated_folds(
        train_df,
        n_splits=DEFAULT_N_SPLITS,
        n_repeats=DEFAULT_N_REPEATS,
        seed=DEFAULT_SEED,
        save_path=DATA_DIR / "folds_5x5_seed42.csv",
    )

    cfg = FeatureConfig()  # minimal clean baseline
    X_tr_df = build_features(train_df, train_subs, cfg)
    X_te_df = build_features(test_df, test_subs, cfg)

    t = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = train_df["PROGRESS"].to_numpy(dtype=np.int64)

    n_rep = len(splits)
    oof = np.zeros((n_rep, len(train_df)), dtype=np.float64)
    test_pred = np.zeros((n_rep, len(test_df)), dtype=np.float64)

    for r, rep in enumerate(splits):
        te_fold_preds = []
        for tr_idx, va_idx in rep:
            prep = FoldPreprocessor(scale=True).fit(X_tr_df.iloc[tr_idx])
            Xtr = prep.transform(X_tr_df.iloc[tr_idx])
            Xva = prep.transform(X_tr_df.iloc[va_idx])
            Xte = prep.transform(X_te_df)

            model = RidgeCoxPH(l2=0.5).fit(Xtr, t[tr_idx], e[tr_idx])
            oof[r, va_idx] = model.predict(Xva)
            te_fold_preds.append(model.predict(Xte))
        test_pred[r] = np.mean(te_fold_preds, axis=0)

    rep_metrics = evaluate_repeated_oof(train_df, oof)
    fold_metrics = evaluate_fold_scores(train_df, oof, splits)
    se35_mean, se35_std = bootstrap_c_se(t, e, oof.mean(axis=0), frac=0.35, n_boot=500, seed=42)
    se65_mean, se65_std = bootstrap_c_se(t, e, oof.mean(axis=0), frac=0.65, n_boot=500, seed=42)

    sub = pd.DataFrame({
        "USUBJID": test_df["USUBJID"].values,
        "prediction": test_pred.mean(axis=0),
    })
    sub_path = SUB_DIR / "baseline_dummy_submission.csv"
    sub.to_csv(sub_path, index=False)
    sub_stats = validate_submission(sub, test_df)

    np.save(OUT_DIR / "m00_baseline_cox_oof.npy", oof)
    np.save(OUT_DIR / "m00_baseline_cox_test.npy", test_pred)

    summary = {
        "model": "m00_baseline_cox_l2_0.5",
        "n_features": int(X_tr_df.shape[1]),
        **rep_metrics,
        **fold_metrics,
        "boot_35_mean": se35_mean,
        "boot_35_se": se35_std,
        "boot_65_mean": se65_mean,
        "boot_65_se": se65_std,
        "dummy_submission": sub_stats,
    }
    (OUT_DIR / "m00_baseline_cox_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
