"""Step 5 v2: Fixed alignment + clean table-level, artifact, and FE ablation on locked 5x5 CV."""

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

ALL_TABLES = ("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS", "ECG", "QS1", "QS2")
L2_GRID = (0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0)


def eval_config(
    name: str,
    cfg: FeatureConfig,
    train_df: pd.DataFrame,
    train_subs: dict[str, pd.DataFrame],
    splits: list[list[tuple[np.ndarray, np.ndarray]]],
) -> dict:
    X_df = build_features(train_df, train_subs, cfg)
    cfg_drop = FeatureConfig(**{**cfg.__dict__, "drop_subtables": ("QS1", "QS2", "ECG")})
    cfg_thin = FeatureConfig(**{**cfg.__dict__, "thin_longitudinal_keep_prob": 0.5, "stress_seed": 99})
    X_drop_df = build_features(train_df, train_subs, cfg_drop)
    X_thin_df = build_features(train_df, train_subs, cfg_thin)

    t = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = train_df["PROGRESS"].to_numpy(dtype=np.int64)
    n_rep = len(splits)

    best_score = -1.0
    best_res: dict = {}
    for l2 in L2_GRID:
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
        # Step 4 fixed baseline vs artifact/count cleanup
        ("B01_main_only_no_counts", FeatureConfig(tables=(), include_artifacts=False, include_counts=False)),
        ("B02_main_only_with_counts", FeatureConfig(tables=(), include_artifacts=False, include_counts=True)),
        ("B03_main_core_no_counts", FeatureConfig(tables=(), include_clinical_core=True, include_artifacts=False, include_counts=False)),
        ("B04_base_all_with_art", FeatureConfig(include_artifacts=True, include_counts=True)),
        ("B05_base_all_no_art", FeatureConfig(include_artifacts=False, include_counts=False)),
        # Full FE checks
        ("F01_core_prior_no_art", FeatureConfig(tables=("PriorMED", "PriorRAD", "PriorSUR"), include_clinical_core=True, include_prior_tx=True, include_artifacts=False, include_counts=False)),
        ("F02_core_prior_ecog_vs", FeatureConfig(tables=("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_artifacts=False, include_counts=False)),
        ("F03_core_prior_ecog_vs_qs_pol", FeatureConfig(tables=("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, qs_polarity_only=True, include_artifacts=False, include_counts=False)),
        ("F04_core_prior_long_no_ecg", FeatureConfig(tables=("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_artifacts=False, include_counts=False)),
        ("F05_core_prior_long_ecg_min", FeatureConfig(tables=ALL_TABLES, include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, ecg_minimal=True, include_artifacts=False, include_counts=False)),
        ("F06_core_prior_long_all_no_art", FeatureConfig(tables=ALL_TABLES, include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_artifacts=False, include_counts=False)),
        ("F07_core_prior_long_all_counts", FeatureConfig(tables=ALL_TABLES, include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_artifacts=False, include_counts=True)),
        ("F08_core_prior_long_all_art", FeatureConfig(tables=ALL_TABLES, include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_artifacts=True, include_counts=True)),
        ("F09_all_plus_meddra_sum", FeatureConfig(tables=ALL_TABLES, include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_meddra_summary=True, include_artifacts=False, include_counts=True)),
        ("F10_all_plus_meddra_sum_no_cnt", FeatureConfig(tables=ALL_TABLES, include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_meddra_summary=True, include_artifacts=False, include_counts=False)),
        # Single-table additions on top of B03_main_core_no_counts
        ("T01_core_plus_pmed", FeatureConfig(tables=("PriorMED",), include_clinical_core=True, include_prior_tx=True, include_artifacts=False, include_counts=False)),
        ("T02_core_plus_prad", FeatureConfig(tables=("PriorRAD",), include_clinical_core=True, include_prior_tx=True, include_artifacts=False, include_counts=False)),
        ("T03_core_plus_psur", FeatureConfig(tables=("PriorSUR",), include_clinical_core=True, include_prior_tx=True, include_artifacts=False, include_counts=False)),
        ("T04_core_plus_ecog", FeatureConfig(tables=("ECOG",), include_clinical_core=True, include_longitudinal=True, include_artifacts=False, include_counts=False)),
        ("T05_core_plus_vs", FeatureConfig(tables=("VS",), include_clinical_core=True, include_longitudinal=True, include_artifacts=False, include_counts=False)),
        ("T06_core_plus_ecg", FeatureConfig(tables=("ECG",), include_clinical_core=True, include_longitudinal=True, include_artifacts=False, include_counts=False)),
        ("T07_core_plus_qs", FeatureConfig(tables=("QS1", "QS2"), include_clinical_core=True, include_longitudinal=True, include_artifacts=False, include_counts=False)),
        ("T08_core_plus_qs_pol", FeatureConfig(tables=("QS1", "QS2"), include_clinical_core=True, include_longitudinal=True, qs_polarity_only=True, include_artifacts=False, include_counts=False)),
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

    (OUT_DIR / "step5_fe_v2_ablation.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()