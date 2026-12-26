"""Quick univariate C-index scan (Step 2 EDA only, never used for fold selection)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import harrell_c_index

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def uni_c(t: np.ndarray, e: np.ndarray, x: pd.Series) -> tuple[float, float]:
    s = pd.to_numeric(x, errors="coerce")
    m = s.notna().to_numpy()
    if m.sum() < 20 or s[m].nunique() < 2:
        return np.nan, m.mean()
    try:
        c = harrell_c_index(t[m], s[m].to_numpy(dtype=float), e[m])
    except ValueError:
        return np.nan, m.mean()
    return c, m.mean()


def main() -> None:
    tr = pd.read_csv(DATA_DIR / "train.csv")
    t = tr["PROGRESSDAY"].to_numpy(dtype=float)
    e = tr["PROGRESS"].to_numpy(dtype=int)

    # Check if NaN in SAE/CTC/MH coincides with COUNT==0
    for cnt, pref in [("SAECOUNT", "SAESOC_"), ("CTCCOUNT", "CTCSOC_"), ("MHCOUNT", "MHSOC_")]:
        cols = [c for c in tr.columns if c.startswith(pref)]
        all_na = tr[cols].isna().all(axis=1)
        print(f"{pref}: all_na={all_na.sum()}, {cnt}==0={(tr[cnt]==0).sum()}, match={(all_na==(tr[cnt]==0)).mean()*100:.2f}%, partial_na={(tr[cols].isna().any(axis=1) & ~all_na).sum()}")

    print("\n=== UNIVARIATE C-INDEX (higher value -> higher risk if >0.5, lower risk if <0.5) ===")
    cols = [
        "ETHNIC", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEINITDAY", "STAGEBSL",
        "META", "LOC", "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
        "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "HISTGRAD", "AEACNRIB",
        "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT",
        "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    ]
    for c in cols:
        val, cov = uni_c(t, e, tr[c])
        # Also test missingness indicator
        miss_ind = tr[c].isna().astype(float)
        mc = uni_c(t, e, miss_ind)[0] if miss_ind.nunique() > 1 else np.nan
        print(f"  {c:14s} | non-na={cov*100:5.1f}% | C={val:.4f} (|C-0.5|={abs(val-0.5):.4f}) | is_na C={mc:.4f}")

    # Check STAGEINIT value-by-value event rate & median time (handle 99/unknown codes)
    print("\n=== STAGEINIT & HISTGRAD & AEACNRIB BREAKDOWN ===")
    for col in ["STAGEINIT", "HISTGRAD", "AEACNRIB", "AGEGROUP", "MENOSTAT"]:
        g = tr.groupby(col, dropna=False).agg(
            n=("PROGRESS", "size"),
            ev_rate=("PROGRESS", "mean"),
            med_t=("PROGRESSDAY", "median"),
        )
        print(f"\n{col}:\n{g.to_string()}")

    # Check subtables quick aggregates
    print("\n=== SUBTABLE QUICK UNIVARIATE C-INDEX ===")
    for name, agg_specs in [
        ("ECOG", [("ECOG", "mean"), ("ECOG", "max"), ("ECOG", "last"), ("ECOG", "first"), ("ECOGDAY", "count")]),
        ("QS1", [("SCORE1", "mean"), ("SCORE1", "last"), ("SCORE2", "mean"), ("SCORE2", "last"), ("SCORE3", "mean"), ("SCORE3", "last"), ("QSDAY", "count")]),
        ("QS2", [("SCORE4", "mean"), ("SCORE4", "last"), ("SCORE5", "mean"), ("SCORE5", "last"), ("QSDAY", "count")]),
        ("VS", [("HRTRATE", "mean"), ("HRTRATE", "last"), ("SYSBP", "mean"), ("DIABP", "mean"), ("WEIGHT", "mean"), ("HEIGHT", "mean"), ("VSTESTDAY", "count")]),
        ("ECG", [("QTCFTIME", "mean"), ("QTCFTIME", "max"), ("QTINTERV", "mean"), ("EGHEARTRAT", "mean"), ("ECGDAY", "count")]),
        ("PriorMED", [("PTMEDSTARTDAY", "max"), ("PTMEDENDDAY", "max"), ("PTMEDSET", "max"), ("PTMEDBRESP", "min"), ("PTMEDREAS", "min"), ("PTMEDNAM", "count")]),
        ("PriorRAD", [("RADIOSTARTDAY", "max"), ("RADIOENDDAY", "max"), ("RADIOSET", "max"), ("RADIOSTARTDAY", "count")]),
        ("PriorSUR", [("SURGERYDAY", "max"), ("SURGERYRESIDIS", "max"), ("SURGERYDAY", "count")]),
    ]:
        s = pd.read_csv(DATA_DIR / "train" / f"{name}.csv")
        day_col = [c for c in s.columns if c.endswith("DAY") and "START" not in c and "END" not in c]
        if day_col:
            s = s.sort_values(["USUBJID", day_col[0]])
        pres = tr["USUBJID"].isin(s["USUBJID"]).astype(float)
        pc, _ = uni_c(t, e, pres)
        print(f"  {name:9s} present ({pres.mean()*100:5.1f}%): C={pc:.4f}")
        for col, fn in agg_specs:
            val_s = s.groupby("USUBJID")[col].agg(fn).reindex(tr["USUBJID"])
            c, cov = uni_c(t, e, val_s)
            print(f"    {col:14s}_{fn:5s} | cov={cov*100:5.1f}% | C={c:.4f} (|C-0.5|={abs(c-0.5):.4f})")

    # Check top univariate sparse columns (just to understand domain semantics)
    print("\n=== TOP 20 UNIVARIATE SPARSE COLS (by |C-0.5|) ===")
    sp_res = []
    for pref in ["SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_"]:
        for c in tr.columns:
            if c.startswith(pref):
                s = tr[c].fillna(0.0)
                if (s > 0).sum() >= 15:
                    cv, _ = uni_c(t, e, s)
                    sp_res.append((abs(cv - 0.5), cv, int((s > 0).sum()), c))
    for _, cv, pos, c in sorted(sp_res, reverse=True)[:20]:
        print(f"  {c:12s} | pos={pos:4d} | C={cv:.4f}")


if __name__ == "__main__":
    main()
