"""Step 2 Exploratory Data Analysis for all 9 competition tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SUBTABLES = ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]


def profile_df(df: pd.DataFrame, name: str) -> None:
    print(f"\n=== {name} | shape={df.shape} ===")
    print("Columns:", list(df.columns))
    if "USUBJID" in df.columns:
        print(f"Unique USUBJID: {df['USUBJID'].nunique()} | dup rows: {df.duplicated().sum()} | dup USUBJID: {df['USUBJID'].duplicated().sum()}")
    rows = []
    for col in df.columns:
        s = df[col]
        miss = s.isna().mean() * 100.0
        nunq = s.nunique(dropna=True)
        sample = s.dropna().unique()[:5].tolist()
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            info = f"min={s.min()}, med={s.median()}, max={s.max()}"
        else:
            info = f"top={s.value_counts(dropna=True).head(3).to_dict()}"
        rows.append(f"  - {col:28s} | {str(s.dtype):10s} | miss={miss:5.1f}% | nuniq={nunq:5d} | {info} | ex={sample}")
    print("\n".join(rows))


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    profile_df(train, "train.csv")
    profile_df(test, "test.csv")
    profile_df(sub, "sample_submission.csv")

    print("\n=== TARGET & DOMAIN SUMMARY ===")
    for col in ["PROGRESS", "PROGRESSDAY", "STUDYTYPE"]:
        if col in train.columns:
            if col == "PROGRESSDAY":
                s = train[col]
                print(f"PROGRESSDAY quantiles: {s.quantile([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).to_dict()}")
                print(f"PROGRESSDAY <= 99: {(s <= 99).sum()} | <= 0: {(s <= 0).sum()} | unique: {s.nunique()}")
            else:
                print(f"train {col} value_counts:\n{train[col].value_counts(dropna=False).to_dict()}")
        if col in test.columns:
            print(f"test {col} value_counts: {test[col].value_counts(dropna=False).to_dict()}")

    if {"PROGRESS", "PROGRESSDAY"}.issubset(train.columns):
        ev = train[train["PROGRESS"] == 1]["PROGRESSDAY"]
        ce = train[train["PROGRESS"] == 0]["PROGRESSDAY"]
        print(f"Events (PROGRESS=1): n={len(ev)} ({len(ev)/len(train):.3f}), min={ev.min()}, med={ev.median()}, max={ev.max()}, <=99={(ev<=99).sum()}")
        print(f"Censored (PROGRESS=0): n={len(ce)} ({len(ce)/len(train):.3f}), min={ce.min()}, med={ce.median()}, max={ce.max()}, <=99={(ce<=99).sum()}")
        dup_ev_times = ev.value_counts()
        print(f"Equal-time event groups (>1 event same day): {(dup_ev_times > 1).sum()} (max={dup_ev_times.max()})")

    extra_in_train = set(train.columns) - set(test.columns)
    extra_in_test = set(test.columns) - set(train.columns)
    print(f"Cols only in train: {sorted(extra_in_train)}")
    print(f"Cols only in test:  {sorted(extra_in_test)}")
    overlap_ids = set(train["USUBJID"]).intersection(set(test["USUBJID"]))
    print(f"Train/Test USUBJID overlap: {len(overlap_ids)}")

    for name in SUBTABLES:
        tr_sub = pd.read_csv(DATA_DIR / "train" / f"{name}.csv")
        te_sub = pd.read_csv(DATA_DIR / "test" / f"{name}.csv")
        profile_df(tr_sub, f"train/{name}.csv")
        print(f"  test/{name}.csv shape={te_sub.shape} | cols_equal={list(te_sub.columns) == list(tr_sub.columns)}")
        if "USUBJID" in tr_sub.columns:
            cov = tr_sub["USUBJID"].isin(train["USUBJID"]).mean() * 100.0
            pat_cov = train["USUBJID"].isin(tr_sub["USUBJID"]).mean() * 100.0
            cnts = tr_sub.groupby("USUBJID").size()
            print(f"  row->train USUBJID match={cov:.1f}% | train patients present={pat_cov:.1f}% | rows/pat min={cnts.min()}, med={cnts.median()}, max={cnts.max()}")
        for c in tr_sub.columns:
            if any(k in c.upper() for k in ["DAY", "DY", "DT", "TIME", "VISIT"]):
                if pd.api.types.is_numeric_dtype(tr_sub[c]) and tr_sub[c].notna().any():
                    gt99 = (tr_sub[c] > 99).sum()
                    print(f"  time check {c}: min={tr_sub[c].min()}, p95={tr_sub[c].quantile(0.95)}, max={tr_sub[c].max()}, >99 count={gt99}")


if __name__ == "__main__":
    main()
