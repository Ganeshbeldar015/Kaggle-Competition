"""Build a self-contained offline Kaggle Code Competition notebook from verified src/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks"


def make_code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


def make_md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def build_baseline_notebook() -> Path:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    metric_src = (SRC_DIR / "metric.py").read_text(encoding="utf-8")
    cv_src = (SRC_DIR / "cv.py").read_text(encoding="utf-8").replace("from metric import", "# from metric import")
    feat_src = (SRC_DIR / "features.py").read_text(encoding="utf-8")
    cox_src = (SRC_DIR / "models" / "cox.py").read_text(encoding="utf-8")
    val_src = (SRC_DIR / "validate_submission.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]

    runner = """
import os
from pathlib import Path
import numpy as np
import pandas as pd

# Auto-detect Kaggle input directory vs local workspace
candidates = [
    Path("/kaggle/input/novartis-breastcancer"),
    Path("/kaggle/input/competitions/novartis-breastcancer"),
    Path("../data"),
    Path("data"),
]
DATA_DIR = next((p for p in candidates if (p / "train.csv").exists()), None)
if DATA_DIR is None:
    raise FileNotFoundError(f"Could not find train.csv in any of: {candidates}")
print("Using DATA_DIR:", DATA_DIR)

train_df, train_subs = load_dataset(DATA_DIR, "train")
test_df, test_subs = load_dataset(DATA_DIR, "test")
print(f"train: {train_df.shape}, test: {test_df.shape}")

splits = get_repeated_folds(train_df, n_splits=5, n_repeats=5, seed=42)
cfg = FeatureConfig()
X_tr_df = build_features(train_df, train_subs, cfg)
X_te_df = build_features(test_df, test_subs, cfg)

t = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
e = train_df["PROGRESS"].to_numpy(dtype=np.int64)
oof = np.zeros((len(splits), len(train_df)), dtype=np.float64)
test_pred = np.zeros((len(splits), len(test_df)), dtype=np.float64)

for r, rep in enumerate(splits):
    fold_preds = []
    for tr_idx, va_idx in rep:
        prep = FoldPreprocessor(scale=True).fit(X_tr_df.iloc[tr_idx])
        model = RidgeCoxPH(l2=0.5).fit(prep.transform(X_tr_df.iloc[tr_idx]), t[tr_idx], e[tr_idx])
        oof[r, va_idx] = model.predict(prep.transform(X_tr_df.iloc[va_idx]))
        fold_preds.append(model.predict(prep.transform(X_te_df)))
    test_pred[r] = np.mean(fold_preds, axis=0)

metrics = evaluate_repeated_oof(train_df, oof)
print("Baseline 5x5 CV:", metrics)

sub = pd.DataFrame({
    "USUBJID": test_df["USUBJID"].values,
    "prediction": test_pred.mean(axis=0).astype(np.float64),
})
sub.to_csv("submission.csv", index=False)
stats = validate_submission(sub, test_df, allow_constant_small=(len(test_df) <= 5))
print("Saved submission.csv | stats:", stats)
"""

    nb = {
        "cells": [
            make_md_cell("# Novartis Breast Cancer — Step 4 Baseline Submission (Offline)\n\nZero extra dependencies, Internet OFF, exact Efron RidgeCoxPH on 5x5 RepeatedStratifiedKFold."),
            make_code_cell(metric_src),
            make_code_cell(cv_src),
            make_code_cell(feat_src),
            make_code_cell(cox_src),
            make_code_cell(val_src),
            make_code_cell(runner),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = NB_DIR / "submit_baseline.ipynb"
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_baseline_notebook()
    print("Generated:", p)
