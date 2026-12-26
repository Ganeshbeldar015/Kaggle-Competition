"""Focused deep EDA on target, test schema, key clinical cols, and subtables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    tr = pd.read_csv(DATA_DIR / "train.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("=== TEST & SAMPLE SUB ===")
    print("test shape:", te.shape, "sample_sub shape:", sub.shape)
    print("sample_sub head:\n", sub.head(10).to_string())
    print("test STUDYTYPE:", te["STUDYTYPE"].value_counts(dropna=False).to_dict())
    print("Cols only in train:", sorted(set(tr.columns) - set(te.columns)))
    print("Cols only in test:", sorted(set(te.columns) - set(tr.columns)))

    print("\n=== TARGET (PROGRESS / PROGRESSDAY) ===")
    print("PROGRESS counts:", tr["PROGRESS"].value_counts(dropna=False).to_dict())
    ev = tr[tr["PROGRESS"] == 1]["PROGRESSDAY"]
    ce = tr[tr["PROGRESS"] == 0]["PROGRESSDAY"]
    print(f"Events:   n={len(ev)} ({len(ev)/len(tr):.3f}) min={ev.min()} p10={ev.quantile(0.1):.1f} p25={ev.quantile(0.25):.1f} med={ev.median():.1f} p75={ev.quantile(0.75):.1f} p90={ev.quantile(0.9):.1f} max={ev.max()} <=99={(ev<=99).sum()}")
    print(f"Censored: n={len(ce)} ({len(ce)/len(tr):.3f}) min={ce.min()} p10={ce.quantile(0.1):.1f} p25={ce.quantile(0.25):.1f} med={ce.median():.1f} p75={ce.quantile(0.75):.1f} p90={ce.quantile(0.9):.1f} max={ce.max()} <=99={(ce<=99).sum()}")
    print(f"Equal-time event groups: {(ev.value_counts() > 1).sum()}, max={ev.value_counts().max()}")

    print("\n=== CORE CLINICAL COLUMNS (TRAIN vs TEST) ===")
    core = [
        "ETHNIC", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEINITDAY", "STAGEBSL",
        "META", "LOC", "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
        "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "HISTGRAD", "AEACNRIB",
        "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT",
        "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5",
    ]
    for c in core:
        s = tr[c]
        ts = te[c]
        if s.nunique(dropna=True) <= 12:
            print(f"  {c:14s} | miss tr={s.isna().mean()*100:4.1f}% te={ts.isna().mean()*100:4.1f}% | tr={s.value_counts(dropna=False).to_dict()} | te={ts.value_counts(dropna=False).to_dict()}")
        else:
            print(f"  {c:14s} | miss tr={s.isna().mean()*100:4.1f}% te={ts.isna().mean()*100:4.1f}% | tr min={s.min()} med={s.median()} max={s.max()} nuniq={s.nunique()} | te min={ts.min()} max={ts.max()}")

    print("\n=== SPARSE INDICATOR GROUP SUMMARIES ===")
    for prefix in ["SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_"]:
        cols = [c for c in tr.columns if c.startswith(prefix)]
        vals = tr[cols].to_numpy()
        uniq = np.unique(vals[~np.isnan(vals)])
        miss = np.isnan(vals).mean() * 100
        nnz = (tr[cols].fillna(0) != 0).sum(axis=0)
        print(f"  {prefix:8s} | n_cols={len(cols):2d} | miss={miss:4.1f}% | vals={uniq[:8]} | pos_per_col min={nnz.min()} med={nnz.median():.1f} max={nnz.max()} | cols>=20:{(nnz>=20).sum()} cols>=50:{(nnz>=50).sum()}")
        # Check difference vs test missingness/values
        tvals = te[cols].to_numpy()
        tmiss = np.isnan(tvals).mean() * 100
        print(f"           | test miss={tmiss:4.1f}% | test uniq={np.unique(tvals[~np.isnan(tvals)])[:8]}")

    print("\n=== SUBTABLE DETAILS (ECG, ECOG, PriorMED, PriorRAD) ===")
    for name in ["ECG", "ECOG", "PriorMED", "PriorRAD"]:
        tr_s = pd.read_csv(DATA_DIR / "train" / f"{name}.csv")
        te_s = pd.read_csv(DATA_DIR / "test" / f"{name}.csv")
        print(f"\n--- {name} | tr={tr_s.shape} (pats={tr_s['USUBJID'].nunique()}/{len(tr)}) | te={te_s.shape} (pats={te_s['USUBJID'].nunique()}/{len(te)}) ---")
        for c in tr_s.columns:
            if c == "USUBJID":
                continue
            s = tr_s[c]
            ts = te_s[c]
            if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 10:
                print(f"  {c:18s} | tr miss={s.isna().mean()*100:4.1f}% [{s.min()}, med={s.median()}, {s.max()}] | te miss={ts.isna().mean()*100:4.1f}% [{ts.min()}, {ts.max()}]")
            else:
                print(f"  {c:18s} | tr miss={s.isna().mean()*100:4.1f}% top={s.value_counts(dropna=False).head(8).to_dict()} | te={ts.value_counts(dropna=False).head(6).to_dict()}")

    print("\n=== UNIVARIATE CHECK ON STUDYTYPE=1 vs 2 IN TEST ===")
    if len(te) > 0:
        for st, g in te.groupby("STUDYTYPE"):
            print(f"  test STUDYTYPE={st}: n={len(g)}, SAECOUNT={g['SAECOUNT'].tolist()}, CTCCOUNT={g['CTCCOUNT'].tolist()}, MHCOUNT={g['MHCOUNT'].tolist()}, CMCOUNT={g['CMCOUNT'].tolist()}, THERAPY1={g['THERAPY1'].tolist()}")
            for name in ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]:
                ts = pd.read_csv(DATA_DIR / "test" / f"{name}.csv")
                present = g["USUBJID"].isin(ts["USUBJID"]).sum()
                print(f"    {name:10s}: {present}/{len(g)} pats present")

    print("\n=== CHECK COUNT COLS VS SUM OF INDICATORS ===")
    for cnt, pref in [("SAECOUNT", "SAESOC_"), ("CTCCOUNT", "CTCSOC_"), ("MHCOUNT", "MHSOC_"), ("CMCOUNT", "CMATC_")]:
        cols = [c for c in tr.columns if c.startswith(pref)]
        s = tr[cols].fillna(0).sum(axis=1)
        print(f"  {cnt}: corr={tr[cnt].corr(s):.3f}, exact_eq={(tr[cnt]==s).mean()*100:.1f}%, diff_med={(tr[cnt]-s).median()}, min_cnt={tr[cnt].min()}, max_cnt={tr[cnt].max()}")


if __name__ == "__main__":
    main()
