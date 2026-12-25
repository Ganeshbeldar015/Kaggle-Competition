"""Strict submission validator simulating Kaggle's exact CSV round-trip."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

import official_metric as om
from score import score_csv_text

EXPECTED_ROWS = om.MAX_N * (om.MAX_N + 1) // 2  # 500,500
REQUIRED_COLS = ["id", "n", "square_id", "x", "y", "angle"]


def validate_submission(
    csv_path: str | Path,
    require_full: bool = True,
    max_rejected: int = 0,
    verify_float64_roundtrip: bool = True,
) -> dict:
    csv_path = Path(csv_path)
    errors: list[str] = []

    df_str = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if list(df_str.columns) != REQUIRED_COLS:
        errors.append(f"Columns mismatch: got {list(df_str.columns)}, expected {REQUIRED_COLS}")

    if require_full and len(df_str) != EXPECTED_ROWS:
        errors.append(f"Row count mismatch: got {len(df_str)}, expected {EXPECTED_ROWS}")

    if "id" in df_str.columns:
        try:
            ids = df_str["id"].astype(int).tolist()
            expected_ids = list(range(len(df_str)))
            if ids != expected_ids:
                errors.append("id column is not contiguous 0..len-1")
        except Exception as e:
            errors.append(f"Invalid id values: {e}")

    # Exact string round-trip (matches Kaggle metric docstring: decimal literals at full precision)
    text_str = df_str[["n", "square_id", "x", "y", "angle"]].to_csv(index=False)
    res_str = score_csv_text(text_str)

    if res_str["n_rejected"] > max_rejected:
        errors.append(
            f"String round-trip rejected {res_str['n_rejected']} puzzles (max allowed {max_rejected}): "
            f"{res_str['rejected'][:10]}"
        )

    # Also test float64 round-trip in case any reader casts coordinates to double
    res_f64 = None
    if verify_float64_roundtrip:
        df_f64 = pd.read_csv(csv_path)
        for col in ("x", "y", "angle"):
            df_f64[col] = df_f64[col].astype(float).map(repr)
        text_f64 = df_f64[["n", "square_id", "x", "y", "angle"]].astype(str).to_csv(index=False)
        res_f64 = score_csv_text(text_f64)
        if res_f64["n_rejected"] > 0:
            errors.append(
                f"Float64 round-trip warning: {res_f64['n_rejected']} puzzles rejected "
                f"(first 5: {res_f64['rejected'][:5]})"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "rows": len(df_str),
        "str_total": res_str["total"],
        "str_rejected": res_str["n_rejected"],
        "str_rejected_list": res_str["rejected"][:25],
        "f64_total": res_f64["total"] if res_f64 else None,
        "f64_rejected": res_f64["n_rejected"] if res_f64 else None,
        "per_n": res_str["per_n"],
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python validate.py <submission.csv> [report.json]")
        sys.exit(2)
    report = validate_submission(sys.argv[1])
    out = {k: v for k, v in report.items() if k != "per_n"}
    print(json.dumps(out, indent=2))
    if len(sys.argv) >= 3:
        Path(sys.argv[2]).write_text(json.dumps(report, indent=2))
    sys.exit(0 if report["valid"] else 1)
