"""Strict submission validator for Novartis Breast Cancer Progression Prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def validate_submission(
    sub_df: pd.DataFrame,
    test_df: pd.DataFrame,
    allow_constant_small: bool = False,
) -> dict[str, float | int]:
    """Raise ValueError on any format, ID, dtype, or finiteness defect."""
    expected_cols = ["USUBJID", "prediction"]
    if list(sub_df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(sub_df.columns)}")
    if len(sub_df) != len(test_df):
        raise ValueError(f"Row count mismatch: sub={len(sub_df)} vs test={len(test_df)}")
    if sub_df["USUBJID"].isna().any():
        raise ValueError("USUBJID contains NaN values.")
    if sub_df["USUBJID"].duplicated().any():
        raise ValueError("USUBJID contains duplicate identifiers.")
    if set(sub_df["USUBJID"]) != set(test_df["USUBJID"]):
        raise ValueError("USUBJID set does not match test.csv exactly.")

    pred_series = sub_df["prediction"]
    if pred_series.dtype == bool:
        raise ValueError("prediction column must be numeric, not boolean.")
    if not pd.api.types.is_numeric_dtype(pred_series):
        raise ValueError(f"prediction column must be numeric, got {pred_series.dtype}")
    preds = pred_series.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(preds)):
        raise ValueError("prediction contains NaN or Inf values.")
    if len(preds) > 5 and not allow_constant_small and float(np.std(preds)) < 1e-12:
        raise ValueError("prediction is degenerate (near-constant).")

    return {
        "n_rows": int(len(preds)),
        "mean": float(preds.mean()),
        "std": float(preds.std()),
        "min": float(preds.min()),
        "max": float(preds.max()),
        "n_unique": int(np.unique(preds).size),
    }


def validate_submission_file(sub_path: Path, test_path: Path) -> dict[str, float | int]:
    sub_df = pd.read_csv(sub_path)
    test_df = pd.read_csv(test_path)
    return validate_submission(sub_df, test_df)


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data"
    path = Path(sys.argv[1])
    stats = validate_submission_file(path, data_dir / "test.csv")
    print("Submission VALID:", stats)
