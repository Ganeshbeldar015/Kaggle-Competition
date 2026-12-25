"""Wrapper around the official metric returning per-n scores, total, and rejected list."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

import official_metric as om


def score_csv_text(text: str, puzzle_ns: set[int] | None = None) -> dict:
    if puzzle_ns is None:
        puzzle_ns = set(range(1, om.MAX_N + 1))
    puzzles = om._parse_submission_csv(text)
    total, results = om._evaluate_puzzles_parallel(puzzles, puzzle_ns)
    per_n = {}
    rejected = []
    for n, s, L_text, reason in results:
        per_n[n] = {"score": float(s), "L": L_text, "reason": reason}
        if reason != "ok":
            rejected.append({"n": n, "reason": reason, "score": float(s)})
    return {
        "total": float(total),
        "n_scored": len(results),
        "n_accepted": len(results) - len(rejected),
        "n_rejected": len(rejected),
        "rejected": rejected,
        "per_n": per_n,
    }


def score_csv_file(csv_path: str | Path, puzzle_ns: set[int] | None = None) -> dict:
    # Load as str to preserve exact submitted decimal literals, then round-trip via to_csv.
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    for col in ("n", "square_id", "x", "y", "angle"):
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    text = df[["n", "square_id", "x", "y", "angle"]].to_csv(index=False)
    return score_csv_text(text, puzzle_ns=puzzle_ns)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python score.py <submission.csv> [out.json]")
        sys.exit(2)
    res = score_csv_file(sys.argv[1])
    summary = {k: v for k, v in res.items() if k != "per_n"}
    print(json.dumps(summary, indent=2))
    if len(sys.argv) >= 3:
        Path(sys.argv[2]).write_text(json.dumps(res, indent=2))
