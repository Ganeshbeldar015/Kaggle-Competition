"""Modular, leak-free relational feature builder for Novartis Breast Cancer PFS.

All transformations here are row-wise / patient-wise and strictly respect the
Day-99 landmark cutoff. Any dataset-level imputation, scaling, clipping thresholds,
or feature selection MUST be fit strictly inside each CV training fold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SUBTABLES = ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]
SPARSE_PREFIXES = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
LANDMARK_DAY = 99.0


@dataclass(frozen=True)
class FeatureConfig:
    include_clinical_core: bool = False
    include_longitudinal: bool = False
    include_prior_tx: bool = False
    include_meddra_summary: bool = False
    include_meddra_raw: bool = False
    include_v3_domain: bool = False  # De novo vs recurrent DFI, non-monotone BRESP/AGE, lean landmark changes
    lean_mode: bool = False  # drop redundant/noisy duplicates for small-N & domain-shift stability
    include_artifacts: bool = True  # visit counts & optional subtable presence flags
    include_counts: bool = True  # SAECOUNT, CTCCOUNT, MHCOUNT, CMCOUNT (summary reporting counts)
    tables: tuple[str, ...] = ("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS", "ECG", "QS1", "QS2")
    qs_polarity_only: bool = False  # compact functional/symptom/net burden instead of all 5 raw scores
    ecg_minimal: bool = False  # only QTcF mean/max/delta & HR mean/delta
    drop_subtables: tuple[str, ...] = ()  # for Step 3/5 domain-shift stress testing
    thin_longitudinal_keep_prob: float | None = None  # stress-test visit thinning
    stress_seed: int = 0


def load_dataset(data_dir: Path, split: str = "train") -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    df = pd.read_csv(data_dir / f"{split}.csv")
    subs: dict[str, pd.DataFrame] = {}
    sub_dir = data_dir / split
    for name in SUBTABLES:
        path = sub_dir / f"{name}.csv"
        if path.exists():
            subs[name] = pd.read_csv(path)
        else:
            subs[name] = pd.DataFrame(columns=["USUBJID"])
    return df, subs


def _clean_unknown(s: pd.Series, codes: tuple[float, ...]) -> pd.Series:
    out = pd.to_numeric(s, errors="coerce").astype(np.float64)
    return out.mask(out.isin(codes), np.nan)


def _filter_landmark(df: pd.DataFrame, day_col: str) -> pd.DataFrame:
    if len(df) == 0 or day_col not in df.columns:
        return df.iloc[0:0].copy() if len(df) == 0 else df.copy()
    d = pd.to_numeric(df[day_col], errors="coerce")
    return df.loc[d.isna() | (d <= LANDMARK_DAY)].copy()


def _maybe_stress_sub(
    df: pd.DataFrame,
    name: str,
    cfg: FeatureConfig,
    day_col: str | None = None,
) -> pd.DataFrame:
    if name in cfg.drop_subtables or len(df) == 0:
        return df.iloc[0:0].copy()
    if cfg.thin_longitudinal_keep_prob is not None and name in {"ECG", "ECOG", "QS1", "QS2", "VS"}:
        rng = np.random.default_rng(cfg.stress_seed + SUBTABLES.index(name) * 1009)
        keep_mask = rng.random(len(df)) < cfg.thin_longitudinal_keep_prob
        # Always keep at least the earliest row per patient if thinned below 1
        if day_col and day_col in df.columns:
            first_idx = df.sort_values(day_col).groupby("USUBJID").head(1).index
            keep_mask = keep_mask | df.index.isin(first_idx)
        return df.loc[keep_mask].copy()
    return df


def _slope_per_group(df: pd.DataFrame, id_col: str, x_col: str, y_col: str) -> pd.Series:
    """Fast vectorized OLS slope of y on x per patient (NaN if <2 valid pts or var(x)==0)."""
    sub = df[[id_col, x_col, y_col]].dropna()
    if len(sub) == 0:
        return pd.Series(dtype=np.float64)
    x = sub[x_col].to_numpy(dtype=np.float64)
    y = sub[y_col].to_numpy(dtype=np.float64)
    work = pd.DataFrame({id_col: sub[id_col].values, "_x": x, "_y": y, "_xx": x * x, "_xy": x * y})
    stats = work.groupby(id_col, sort=False).agg(
        n=("_x", "size"),
        sx=("_x", "sum"),
        sy=("_y", "sum"),
        sxx=("_xx", "sum"),
        sxy=("_xy", "sum"),
    )
    denom = stats["n"] * stats["sxx"] - stats["sx"] ** 2
    num = stats["n"] * stats["sxy"] - stats["sx"] * stats["sy"]
    slope = np.where((stats["n"] >= 2) & (denom > 1e-9), num / denom, np.nan)
    return pd.Series(slope, index=stats.index, dtype=np.float64)


def _baseline_agg(
    sub: pd.DataFrame,
    uids: pd.Index,
    day_col: str,
    cols: list[str],
    prefix: str,
    aggs: tuple[str, ...] = ("first", "last", "mean"),
) -> pd.DataFrame:
    out = pd.DataFrame(index=uids)
    if len(sub) == 0:
        for c in cols:
            for a in aggs:
                out[f"{prefix}_{c}_{a}"] = np.nan
        return out
    work = sub.copy()
    work[day_col] = pd.to_numeric(work[day_col], errors="coerce")
    for c in cols:
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")
        else:
            work[c] = np.nan
    work = work.sort_values(["USUBJID", day_col], na_position="first")
    grp = work.groupby("USUBJID", sort=False)
    for c in cols:
        for a in aggs:
            if a == "first":
                s = work.dropna(subset=[c]).groupby("USUBJID", sort=False)[c].first()
            elif a == "last":
                s = work.dropna(subset=[c]).groupby("USUBJID", sort=False)[c].last()
            else:
                s = grp[c].agg(a)
            out[f"{prefix}_{c}_{a}"] = s.reindex(uids).astype(np.float64)
    return out


def _clean_ecg(ecg: pd.DataFrame) -> pd.DataFrame:
    if len(ecg) == 0:
        return ecg.copy()
    out = ecg.copy()
    bounds = {
        "QTCFTIME": (300.0, 650.0),
        "QTINTERV": (240.0, 600.0),
        "QRSINTERV": (40.0, 220.0),
        "PRINTERV": (80.0, 350.0),
        "RRINTERV": (300.0, 1800.0),
        "EGHEARTRAT": (35.0, 170.0),
    }
    for col, (lo, hi) in bounds.items():
        if col in out.columns:
            v = pd.to_numeric(out[col], errors="coerce")
            out[col] = v.mask((v < lo) | (v > hi), np.nan)
    # Recompute Fridericia QTcF when missing using QT and RR (or HR).
    qt = pd.to_numeric(out.get("QTINTERV"), errors="coerce") if "QTINTERV" in out.columns else pd.Series(np.nan, index=out.index)
    rr = pd.to_numeric(out.get("RRINTERV"), errors="coerce") if "RRINTERV" in out.columns else pd.Series(np.nan, index=out.index)
    hr = pd.to_numeric(out.get("EGHEARTRAT"), errors="coerce") if "EGHEARTRAT" in out.columns else pd.Series(np.nan, index=out.index)
    rr_fill = rr.fillna(60000.0 / hr)
    qtcf_calc = qt / ((rr_fill / 1000.0).clip(lower=0.25) ** (1.0 / 3.0))
    qtcf_calc = qtcf_calc.mask((qtcf_calc < 300.0) | (qtcf_calc > 650.0), np.nan)
    if "QTCFTIME" in out.columns:
        out["QTCFTIME_CALC"] = out["QTCFTIME"].fillna(qtcf_calc)
    else:
        out["QTCFTIME_CALC"] = qtcf_calc
    if "QTINTERCAT" in out.columns:
        out["QTINTERCAT"] = pd.to_numeric(out["QTINTERCAT"], errors="coerce")
    return out


def _build_main_clinical(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    uids = pd.Index(df["USUBJID"].values, name="USUBJID")
    # Align df index to USUBJID so Series assignments never silently become NaN.
    df = df.set_axis(uids, axis=0)
    out = pd.DataFrame(index=uids)

    # Safe basic clinical columns (never use STUDYTYPE or constant THERAPY5).
    out["MENOSTAT"] = _clean_unknown(df["MENOSTAT"], (97, 98, 99))
    out["AGEGROUP"] = _clean_unknown(df["AGEGROUP"], (97, 98, 99))
    out["STAGEINIT"] = _clean_unknown(df["STAGEINIT"], (97, 98, 99))
    st_day = pd.to_numeric(df["STAGEINITDAY"], errors="coerce")
    out["STAGEINITDAY"] = st_day.clip(upper=0.0)
    out["STAGEBSL"] = _clean_unknown(df["STAGEBSL"], (97, 98, 99))
    out["META"] = pd.to_numeric(df["META"], errors="coerce")
    out["LOC"] = pd.to_numeric(df["LOC"], errors="coerce")
    for k in range(1, 7):
        out[f"METALOC{k}"] = pd.to_numeric(df[f"METALOC{k}"], errors="coerce").fillna(0.0)
    for k in range(1, 4):
        out[f"RECSTATUS{k}"] = _clean_unknown(df[f"RECSTATUS{k}"], (97, 98, 99))
    out["HISTGRAD"] = _clean_unknown(df["HISTGRAD"], (97, 98, 99))
    out["AEACNRIB_NUM"] = pd.to_numeric(df["AEACNRIB"], errors="coerce").fillna(0.0)
    for k in range(1, 5):
        out[f"THERAPY{k}"] = pd.to_numeric(df[f"THERAPY{k}"], errors="coerce").fillna(0.0)

    # Summary counts (controlled by include_counts so reporting-shift can be ablated cleanly).
    if cfg.include_counts:
        for c in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]:
            if c in df.columns:
                out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    if cfg.include_clinical_core:
        # Log-scaled disease-free interval proxy (time since initial diagnosis).
        dfi_days = (-st_day).clip(lower=0.0)
        out["LOG_DFI_DAYS"] = np.log1p(dfi_days)
        out["IS_DE_NOVO_STAGE8"] = (out["STAGEINIT"] == 8.0).astype(np.float64)
        out["DFI_LE_1YR"] = (dfi_days <= 365.25).astype(np.float64)
        out["DFI_GE_5YR"] = (dfi_days >= 1826.25).astype(np.float64)
        out["META_SITE_COUNT"] = out[[f"METALOC{k}" for k in range(1, 7)]].sum(axis=1)
        out["MULTI_META_GE2"] = (out["META_SITE_COUNT"] >= 2).astype(np.float64)
        out["MULTI_META_GE3"] = (out["META_SITE_COUNT"] >= 3).astype(np.float64)
        out["METALOC4_AND_MULTI"] = out["METALOC4"] * out["META_SITE_COUNT"]
        out["THERAPY_COUNT"] = out[[f"THERAPY{k}" for k in range(1, 5)]].sum(axis=1)
        out["THERAPY1_ONLY"] = ((out["THERAPY1"] == 1) & (out["THERAPY2"] == 0)).astype(np.float64)
        out["AE_ACTION_ANY"] = (out["AEACNRIB_NUM"] > 0).astype(np.float64)
        out["AE_ACTION_SEVERE"] = (out["AEACNRIB_NUM"] >= 2).astype(np.float64)
        out["REC_SUM_HR"] = out["RECSTATUS2"].fillna(0.0) + out["RECSTATUS3"].fillna(0.0)
        out["STAGEINIT_MISSING"] = out["STAGEINIT"].isna().astype(np.float64)
        out["HISTGRAD_HIGH"] = (out["HISTGRAD"] >= 3.0).astype(np.float64)
        out["YOUNG_HIGH_GRADE"] = ((out["AGEGROUP"] <= 2.0) & (out["HISTGRAD"] >= 3.0)).astype(np.float64)
        out["AGE_SQ"] = (out["AGEGROUP"] - 3.0) ** 2
        out["IS_ETHNIC_NON1"] = (pd.to_numeric(df["ETHNIC"], errors="coerce") > 1).astype(np.float64)
        # Log-scaled counts (robust to heavy right tail)
        for c in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]:
            if c in out.columns:
                out[f"LOG_{c}"] = np.log1p(out[c].clip(lower=0.0))
        if {"SAECOUNT", "CTCCOUNT"}.issubset(out.columns):
            out["SAE_RATIO_TO_AE"] = out["SAECOUNT"] / (out["SAECOUNT"] + out["CTCCOUNT"] + 1.0)
        if not cfg.include_counts:
            out.drop(columns=[c for c in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT", "LOG_SAECOUNT", "LOG_CTCCOUNT", "LOG_MHCOUNT", "LOG_CMCOUNT"] if c in out.columns], inplace=True)

    if cfg.include_v3_domain:
        dfi_days = (-st_day).clip(lower=0.0)
        log_dfi = np.log1p(dfi_days)
        is_rec = (out["STAGEINIT"].notna() & (out["STAGEINIT"] < 8.0)).astype(np.float64)
        is_dn = (out["STAGEINIT"] == 8.0).astype(np.float64)
        out["IS_RECURRENT"] = is_rec
        # Fixed 5-yr clinical anchor (log1p(1826.25)=7.51) keeps de novo cleanly at 0.0 without leaking train stats
        out["REC_LOG_DFI_C5Y"] = is_rec * (log_dfi - np.log1p(1826.25))
        out["DN_LOG_TIME_C30D"] = is_dn * (log_dfi - np.log1p(30.0))
        out["EARLY_RELAPSE_LE_2YR"] = (is_rec * (dfi_days <= 730.5)).astype(np.float64)
        out["LATE_RELAPSE_GT_5YR"] = (is_rec * (dfi_days > 1826.25)).astype(np.float64)
        out["STAGEBSL_LT8"] = (out["STAGEBSL"].notna() & (out["STAGEBSL"] < 8.0)).astype(np.float64)
        out["PR_NEG"] = (out["RECSTATUS2"] == 0.0).astype(np.float64)
        out["ER_NEG"] = (out["RECSTATUS3"] == 0.0).astype(np.float64)
        out["REC1_POS"] = (out["RECSTATUS1"] == 1.0).astype(np.float64)
        out["REC_MISSING_ANY"] = out[["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]].isna().any(axis=1).astype(np.float64)
        out["META_SITE_COUNT_V3"] = out[[f"METALOC{k}" for k in range(1, 7)]].sum(axis=1)
        out["METALOC2_ONLY"] = ((out["METALOC2"] == 1.0) & (out["META_SITE_COUNT_V3"] == 1.0)).astype(np.float64)
        out["METALOC3_OR_4"] = ((out["METALOC3"] == 1.0) | (out["METALOC4"] == 1.0)).astype(np.float64)
        out["AGE_G2"] = (out["AGEGROUP"] == 2.0).astype(np.float64)
        out["AGE_GE4"] = (out["AGEGROUP"] >= 4.0).astype(np.float64)
        out["AGE_G5"] = (out["AGEGROUP"] == 5.0).astype(np.float64)
        out["AEACN_EQ1"] = (out["AEACNRIB_NUM"] == 1.0).astype(np.float64)
        out["AEACN_EQ2"] = (out["AEACNRIB_NUM"] == 2.0).astype(np.float64)
        out["THERAPY1_X_LIVER"] = out["THERAPY1"] * out["METALOC4"]
        if cfg.lean_mode:
            out.drop(columns=[c for c in ["METALOC1", "METALOC5", "METALOC6", "THERAPY3", "THERAPY4", "STAGEINIT", "STAGEBSL", "META_SITE_COUNT_V3", "IS_ETHNIC_NON1"] if c in out.columns], inplace=True)

    if cfg.include_meddra_summary:
        # Exact domain semantics verified in EDA: NaN in SAE/CTC/MH coincides with COUNT==0.
        for pref in ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_"):
            cols = [c for c in df.columns if c.startswith(pref)]
            if not cols:
                continue
            mat = df[cols].fillna(0.0).to_numpy(dtype=np.float64)
            out[f"{pref}NZ_CLASSES"] = (mat > 0).sum(axis=1).astype(np.float64)
            out[f"{pref}LOG_SUM"] = np.log1p(np.clip(mat.sum(axis=1), 0.0, None))
            out[f"{pref}MAX_CLASS"] = mat.max(axis=1)
            row_sum = mat.sum(axis=1)
            out[f"{pref}ENTROPY_PROXY"] = np.where(row_sum > 0, (mat > 0).sum(axis=1) / np.maximum(row_sum, 1.0), 0.0)
            if not cfg.include_artifacts:
                out.drop(columns=[f"{pref}LOG_SUM", f"{pref}NZ_CLASSES"], inplace=True)

    if cfg.include_meddra_raw:
        sparse_cols = [c for c in df.columns if c.startswith(SPARSE_PREFIXES)]
        sp = df[sparse_cols].fillna(0.0).astype(np.float64)
        sp.index = uids
        out = pd.concat([out, sp], axis=1)

    return out


def _build_prior_tx(
    uids: pd.Index,
    subs: dict[str, pd.DataFrame],
    st_day: pd.Series,
    cfg: FeatureConfig,
) -> pd.DataFrame:
    out = pd.DataFrame(index=uids)
    pmed = _maybe_stress_sub(subs["PriorMED"], "PriorMED", cfg) if "PriorMED" in cfg.tables else subs["PriorMED"].iloc[0:0].copy()
    prad = _maybe_stress_sub(subs["PriorRAD"], "PriorRAD", cfg) if "PriorRAD" in cfg.tables else subs["PriorRAD"].iloc[0:0].copy()
    psur = _maybe_stress_sub(subs["PriorSUR"], "PriorSUR", cfg) if "PriorSUR" in cfg.tables else subs["PriorSUR"].iloc[0:0].copy()

    # Filter landmark cutoff for any end/start days
    if len(pmed) > 0:
        for c in ["PTMEDSTARTDAY", "PTMEDENDDAY"]:
            pmed[c] = pd.to_numeric(pmed[c], errors="coerce").clip(upper=LANDMARK_DAY)
    if len(prad) > 0:
        for c in ["RADIOSTARTDAY", "RADIOENDDAY"]:
            prad[c] = pd.to_numeric(prad[c], errors="coerce").clip(upper=LANDMARK_DAY)
    if len(psur) > 0:
        psur["SURGERYDAY"] = pd.to_numeric(psur["SURGERYDAY"], errors="coerce").clip(upper=LANDMARK_DAY)
        psur["SURGERYRESIDIS"] = _clean_unknown(psur["SURGERYRESIDIS"], (97, 98, 99))

    # Minimal baseline prior features
    out["PMED_HAS"] = uids.isin(pmed["USUBJID"]).astype(np.float64) if len(pmed) else 0.0
    out["PRAD_HAS"] = uids.isin(prad["USUBJID"]).astype(np.float64) if len(prad) else 0.0
    out["PSUR_HAS"] = uids.isin(psur["USUBJID"]).astype(np.float64) if len(psur) else 0.0

    for name, df_s, col in [
        ("PMED_START_MAX", pmed, "PTMEDSTARTDAY"),
        ("PMED_END_MAX", pmed, "PTMEDENDDAY"),
        ("PRAD_START_MAX", prad, "RADIOSTARTDAY"),
        ("PRAD_END_MAX", prad, "RADIOENDDAY"),
        ("PSUR_DAY_MAX", psur, "SURGERYDAY"),
    ]:
        if len(df_s):
            out[name] = df_s.groupby("USUBJID")[col].max().reindex(uids).astype(np.float64)
        else:
            out[name] = np.nan

    if not cfg.include_prior_tx:
        return out

    # Rich clinical PriorMED features (treatment-free interval = strongest signal!)
    if len(pmed):
        pmed = pmed.copy()
        pmed["PTMEDSET"] = _clean_unknown(pmed["PTMEDSET"], (97, 98, 99))
        pmed["PTMEDBRESP"] = _clean_unknown(pmed["PTMEDBRESP"], (97, 98, 99))
        pmed["PTMEDREAS"] = _clean_unknown(pmed["PTMEDREAS"], (97, 98, 99))
        pmed["DUR"] = (pmed["PTMEDENDDAY"] - pmed["PTMEDSTARTDAY"]).clip(lower=0.0)
        pmed_sorted = pmed.sort_values(["USUBJID", "PTMEDSTARTDAY"], na_position="first")
        g = pmed_sorted.groupby("USUBJID", sort=False)

        out["PMED_COUNT"] = g.size().reindex(uids).fillna(0.0).astype(np.float64)
        out["PMED_NUNIQUE_NAM"] = g["PTMEDNAM"].nunique().reindex(uids).fillna(0.0).astype(np.float64)
        out["PMED_START_MIN"] = g["PTMEDSTARTDAY"].min().reindex(uids)
        out["PMED_END_MIN"] = g["PTMEDENDDAY"].min().reindex(uids)
        out["PMED_DUR_SUM"] = g["DUR"].sum(min_count=1).reindex(uids)
        out["PMED_DUR_LAST"] = g["DUR"].last().reindex(uids)
        out["PMED_SET_MAX"] = g["PTMEDSET"].max().reindex(uids)
        out["PMED_SET_LAST"] = g["PTMEDSET"].last().reindex(uids)
        out["PMED_SET2_ANY"] = pmed.assign(_f=(pmed["PTMEDSET"] == 2).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        out["PMED_SET3_ANY"] = pmed.assign(_f=(pmed["PTMEDSET"] == 3).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        out["PMED_REAS1_ANY"] = pmed.assign(_f=(pmed["PTMEDREAS"] == 1).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        out["PMED_REAS2_ANY"] = pmed.assign(_f=(pmed["PTMEDREAS"] == 2).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        out["PMED_REAS_LAST"] = g["PTMEDREAS"].last().reindex(uids)
        out["PMED_BRESP_MIN"] = g["PTMEDBRESP"].min().reindex(uids)
        out["PMED_BRESP_LAST"] = g["PTMEDBRESP"].last().reindex(uids)
        for nam in (1, 2, 3, 4, 5):
            out[f"PMED_NAM{nam}_ANY"] = pmed.assign(_f=(pmed["PTMEDNAM"] == nam).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
    else:
        for col in [
            "PMED_COUNT", "PMED_NUNIQUE_NAM", "PMED_SET2_ANY", "PMED_SET3_ANY",
            "PMED_REAS1_ANY", "PMED_REAS2_ANY", "PMED_NAM1_ANY", "PMED_NAM2_ANY",
            "PMED_NAM3_ANY", "PMED_NAM4_ANY", "PMED_NAM5_ANY",
        ]:
            out[col] = 0.0
        for col in [
            "PMED_START_MIN", "PMED_END_MIN", "PMED_DUR_SUM", "PMED_DUR_LAST",
            "PMED_SET_MAX", "PMED_SET_LAST", "PMED_REAS_LAST", "PMED_BRESP_MIN", "PMED_BRESP_LAST",
        ]:
            out[col] = np.nan

    # Log-transformed recency & treatment-free intervals (safe for NaN = no prior med).
    out["PMED_LOG_TFI_START"] = np.log1p((-out["PMED_START_MAX"]).clip(lower=0.0))
    out["PMED_LOG_TFI_END"] = np.log1p((-out["PMED_END_MAX"]).clip(lower=0.0))
    out["PMED_LOG_DUR_SUM"] = np.log1p(out["PMED_DUR_SUM"].clip(lower=0.0))
    out["PMED_RECENT_1YR"] = ((out["PMED_END_MAX"] >= -365.25) & out["PMED_END_MAX"].notna()).astype(np.float64)
    out["PMED_RECENT_2YR"] = ((out["PMED_END_MAX"] >= -730.5) & out["PMED_END_MAX"].notna()).astype(np.float64)
    out["PMED_ACTIVE_AT_START"] = ((out["PMED_END_MAX"] >= -30.0) & out["PMED_END_MAX"].notna()).astype(np.float64)

    # PriorRAD features
    if len(prad):
        prad = prad.copy()
        prad["RADIOSET"] = _clean_unknown(prad["RADIOSET"], (97, 98, 99))
        prad["RADIOLOC"] = _clean_unknown(prad["RADIOLOC"], (97, 98, 99))
        prad["DUR"] = (prad["RADIOENDDAY"] - prad["RADIOSTARTDAY"]).clip(lower=0.0)
        gr = prad.sort_values(["USUBJID", "RADIOSTARTDAY"], na_position="first").groupby("USUBJID", sort=False)
        out["PRAD_COUNT"] = gr.size().reindex(uids).fillna(0.0).astype(np.float64)
        out["PRAD_SET_MAX"] = gr["RADIOSET"].max().reindex(uids)
        out["PRAD_SET3_ANY"] = prad.assign(_f=(prad["RADIOSET"] == 3).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        out["PRAD_DUR_SUM"] = gr["DUR"].sum(min_count=1).reindex(uids)
        for loc in (1, 2, 4, 6):
            out[f"PRAD_LOC{loc}_ANY"] = prad.assign(_f=(prad["RADIOLOC"] == loc).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
    else:
        for col in ["PRAD_COUNT", "PRAD_SET3_ANY", "PRAD_LOC1_ANY", "PRAD_LOC2_ANY", "PRAD_LOC4_ANY", "PRAD_LOC6_ANY"]:
            out[col] = 0.0
        for col in ["PRAD_SET_MAX", "PRAD_DUR_SUM"]:
            out[col] = np.nan
    out["PRAD_LOG_TFI_END"] = np.log1p((-out["PRAD_END_MAX"]).clip(lower=0.0))
    out["PRAD_LOG_TFI_START"] = np.log1p((-out["PRAD_START_MAX"]).clip(lower=0.0))
    out["PRAD_RECENT_1YR"] = ((out["PRAD_END_MAX"] >= -365.25) & out["PRAD_END_MAX"].notna()).astype(np.float64)

    # PriorSUR features
    if len(psur):
        gs = psur.sort_values(["USUBJID", "SURGERYDAY"], na_position="first").groupby("USUBJID", sort=False)
        out["PSUR_COUNT"] = gs.size().reindex(uids).fillna(0.0).astype(np.float64)
        out["PSUR_DAY_MIN"] = gs["SURGERYDAY"].min().reindex(uids)
        out["PSUR_RESIDIS_MAX"] = gs["SURGERYRESIDIS"].max().reindex(uids)
    else:
        out["PSUR_COUNT"] = 0.0
        out["PSUR_DAY_MIN"] = np.nan
        out["PSUR_RESIDIS_MAX"] = np.nan
    out["PSUR_LOG_TFI"] = np.log1p((-out["PSUR_DAY_MAX"]).clip(lower=0.0))

    # Cross-table recency & therapy-line synthesis (domain-invariant tumor biology!)
    recent_any = pd.concat([out["PMED_END_MAX"], out["PRAD_END_MAX"], out["PSUR_DAY_MAX"]], axis=1).max(axis=1)
    out["PRIOR_ANY_COUNT"] = out["PMED_HAS"] + out["PRAD_HAS"] + out["PSUR_HAS"]
    out["PRIOR_MOST_RECENT_DAY"] = recent_any
    out["PRIOR_LOG_MOST_RECENT"] = np.log1p((-recent_any).clip(lower=0.0))
    out["GAP_DIAG_TO_PMED"] = out["PMED_START_MIN"] - st_day.to_numpy(dtype=np.float64)
    out["GAP_SURG_TO_PMED"] = out["PMED_START_MAX"] - out["PSUR_DAY_MAX"]
    # Relative time fraction: (last prior med - diagnosis) / (0 - diagnosis)
    diag_span = (-st_day.to_numpy(dtype=np.float64)).clip(min=1.0)
    out["PMED_END_FRAC_OF_DFI"] = np.where(
        out["PMED_END_MAX"].notna(),
        (-out["PMED_END_MAX"]).clip(lower=0.0) / diag_span,
        np.nan,
    )
    out["NO_PRIOR_WITH_DE_NOVO"] = ((out["PRIOR_ANY_COUNT"] == 0) & (st_day.to_numpy(dtype=np.float64) >= -180)).astype(np.float64)
    out["LOG_TFI_CLEAN"] = out["PRIOR_LOG_MOST_RECENT"].where(
        out["PRIOR_MOST_RECENT_DAY"].notna(),
        np.log1p(np.clip(-st_day.to_numpy(dtype=np.float64), 0.0, None)),
    )

    if not cfg.include_artifacts:
        out.drop(columns=[c for c in ["PMED_COUNT", "PRAD_COUNT", "PSUR_COUNT"] if c in out.columns], inplace=True)

    if cfg.include_v3_domain and "PriorMED" in cfg.tables:
        if len(pmed):
            pb = pmed.copy()
            pb["PTMEDBRESP"] = _clean_unknown(pb["PTMEDBRESP"], (97, 98, 99))
            pb["PTMEDSET"] = _clean_unknown(pb["PTMEDSET"], (97, 98, 99))
            pb["PTMEDREAS"] = _clean_unknown(pb["PTMEDREAS"], (97, 98, 99))
            for br in (1, 2, 3, 4):
                out[f"PMED_BRESP{br}_ANY"] = pb.assign(_f=(pb["PTMEDBRESP"] == br).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
            out["PMED_SET1_ANY"] = pb.assign(_f=(pb["PTMEDSET"] == 1).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        else:
            for br in (1, 2, 3, 4):
                out[f"PMED_BRESP{br}_ANY"] = 0.0
            out["PMED_SET1_ANY"] = 0.0
        # Zero-anchored treatment-free interval (separates "no prior med" from treated patients cleanly)
        tfi_end = np.log1p((-out["PMED_END_MAX"]).clip(lower=0.0))
        out["PMED_TFI_END_C2Y"] = np.where(out["PMED_END_MAX"].notna(), tfi_end - np.log1p(730.5), 0.0)
        out["PMED_RECENT_6M"] = ((out["PMED_END_MAX"] >= -182.6) & out["PMED_END_MAX"].notna()).astype(np.float64)
        out["PMED_PD_RECENT_1YR"] = out.get("PMED_REAS1_ANY", 0.0) * out.get("PMED_RECENT_1YR", 0.0)
        if "PMED_BRESP2_ANY" in out.columns and "PMED_BRESP4_ANY" in out.columns:
            out["PMED_BRESP_POOR_2OR4"] = ((out["PMED_BRESP2_ANY"] > 0) | (out["PMED_BRESP4_ANY"] > 0)).astype(np.float64)
        if "PriorSUR" in cfg.tables:
            out["PSUR_RESIDIS_1"] = (out["PSUR_RESIDIS_MAX"] == 1.0).astype(np.float64) if "PSUR_RESIDIS_MAX" in out.columns else 0.0

    # Drop disabled prior-therapy tables cleanly
    drop_prior: list[str] = []
    if "PriorMED" not in cfg.tables:
        drop_prior.extend([c for c in out.columns if c.startswith("PMED_")])
    if "PriorRAD" not in cfg.tables:
        drop_prior.extend([c for c in out.columns if c.startswith("PRAD_")])
    if "PriorSUR" not in cfg.tables:
        drop_prior.extend([c for c in out.columns if c.startswith("PSUR_")])
    if drop_prior:
        out.drop(columns=sorted(set(drop_prior) & set(out.columns)), inplace=True)

    return out


def _build_longitudinal(uids: pd.Index, subs: dict[str, pd.DataFrame], cfg: FeatureConfig) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []

    ecog = _maybe_stress_sub(_filter_landmark(subs["ECOG"], "ECOGDAY"), "ECOG", cfg, "ECOGDAY") if "ECOG" in cfg.tables else subs["ECOG"].iloc[0:0].copy()
    vs = _maybe_stress_sub(_filter_landmark(subs["VS"], "VSTESTDAY"), "VS", cfg, "VSTESTDAY") if "VS" in cfg.tables else subs["VS"].iloc[0:0].copy()
    ecg = _clean_ecg(_maybe_stress_sub(_filter_landmark(subs["ECG"], "ECGDAY"), "ECG", cfg, "ECGDAY")) if "ECG" in cfg.tables else subs["ECG"].iloc[0:0].copy()
    qs1 = _maybe_stress_sub(_filter_landmark(subs["QS1"], "QSDAY"), "QS1", cfg, "QSDAY") if "QS1" in cfg.tables else subs["QS1"].iloc[0:0].copy()
    qs2 = _maybe_stress_sub(_filter_landmark(subs["QS2"], "QSDAY"), "QS2", cfg, "QSDAY") if "QS2" in cfg.tables else subs["QS2"].iloc[0:0].copy()

    # Baseline simple aggregates (only emit columns for enabled tables)
    if "ECOG" in cfg.tables:
        parts.append(_baseline_agg(ecog, uids, "ECOGDAY", ["ECOG"], "ECOG", ("first", "last", "mean", "max")))
    if "VS" in cfg.tables:
        parts.append(_baseline_agg(vs, uids, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"], "VS", ("first", "last", "mean")))
    if "ECG" in cfg.tables:
        ecg_cols = ["QTCFTIME_CALC", "EGHEARTRAT"] if cfg.ecg_minimal else ["QTCFTIME_CALC", "QTINTERV", "QRSINTERV", "PRINTERV", "EGHEARTRAT"]
        ecg_aggs = ("mean", "max") if cfg.ecg_minimal else ("first", "last", "mean", "max")
        parts.append(_baseline_agg(ecg, uids, "ECGDAY", ecg_cols, "ECG", ecg_aggs))
    if "QS1" in cfg.tables:
        parts.append(_baseline_agg(qs1, uids, "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], "QS1", ("first", "last", "mean")))
    if "QS2" in cfg.tables:
        parts.append(_baseline_agg(qs2, uids, "QSDAY", ["SCORE4", "SCORE5"], "QS2", ("first", "last", "mean")))

    if cfg.include_artifacts:
        art = pd.DataFrame(index=uids)
        for name, df_s in [("ECOG", ecog), ("VS", vs), ("ECG", ecg), ("QS1", qs1), ("QS2", qs2)]:
            if name not in cfg.tables:
                continue
            art[f"{name}_PRESENT"] = uids.isin(df_s["USUBJID"]).astype(np.float64) if len(df_s) else 0.0
            art[f"{name}_ROW_COUNT"] = df_s.groupby("USUBJID").size().reindex(uids).fillna(0.0).astype(np.float64) if len(df_s) else 0.0
        if art.shape[1]:
            parts.append(art)

    if cfg.include_longitudinal:
        extra = pd.DataFrame(index=uids)
        base = pd.concat(
            [
                _baseline_agg(ecog, uids, "ECOGDAY", ["ECOG"], "ECOG", ("first", "last", "mean", "max")),
                _baseline_agg(vs, uids, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"], "VS", ("first", "last", "mean")),
                _baseline_agg(ecg, uids, "ECGDAY", ["QTCFTIME_CALC", "QTINTERV", "QRSINTERV", "PRINTERV", "EGHEARTRAT"], "ECG", ("first", "last", "mean", "max")),
                _baseline_agg(qs1, uids, "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], "QS1", ("first", "last", "mean")),
                _baseline_agg(qs2, uids, "QSDAY", ["SCORE4", "SCORE5"], "QS2", ("first", "last", "mean")),
            ],
            axis=1,
        )

        # ECOG trajectory (early worsening is key prognostic indicator!)
        extra["ECOG_DELTA_LAST_FIRST"] = base["ECOG_ECOG_last"] - base["ECOG_ECOG_first"]
        extra["ECOG_DELTA_MAX_FIRST"] = base["ECOG_ECOG_max"] - base["ECOG_ECOG_first"]
        extra["ECOG_WORSENED"] = (extra["ECOG_DELTA_LAST_FIRST"] > 0).astype(np.float64)
        extra["ECOG_IMPROVED"] = (extra["ECOG_DELTA_LAST_FIRST"] < 0).astype(np.float64)
        extra["ECOG_GE1_ANY"] = (base["ECOG_ECOG_max"] >= 1).astype(np.float64)
        extra["ECOG_GE2_ANY"] = (base["ECOG_ECOG_max"] >= 2).astype(np.float64)
        if len(ecog):
            extra["ECOG_STD"] = ecog.groupby("USUBJID")["ECOG"].std().reindex(uids)
            extra["ECOG_SLOPE"] = _slope_per_group(ecog, "USUBJID", "ECOGDAY", "ECOG").reindex(uids)
            # Weighted late ECOG (closer to Day 99 matters more)
            ec_w = ecog.assign(_w=np.exp(pd.to_numeric(ecog["ECOGDAY"], errors="coerce").fillna(0.0) / 50.0))
            ec_w["_wy"] = ec_w["_w"] * pd.to_numeric(ec_w["ECOG"], errors="coerce")
            extra["ECOG_WMEAN_LATE"] = (ec_w.groupby("USUBJID")["_wy"].sum() / ec_w.groupby("USUBJID")["_w"].sum()).reindex(uids)
        else:
            extra["ECOG_STD"] = np.nan
            extra["ECOG_SLOPE"] = np.nan
            extra["ECOG_WMEAN_LATE"] = np.nan

        # Vital signs physiology & cachexia trajectory
        h_m = (base["VS_HEIGHT_mean"] / 100.0).clip(lower=1.2)
        extra["VS_BMI_MEAN"] = base["VS_WEIGHT_mean"] / (h_m ** 2)
        extra["VS_BMI_LAST"] = base["VS_WEIGHT_last"] / (h_m ** 2)
        extra["VS_BSA_MEAN"] = np.sqrt((base["VS_HEIGHT_mean"].clip(lower=100.0) * base["VS_WEIGHT_mean"].clip(lower=20.0)) / 3600.0)
        extra["VS_WEIGHT_PCT_DELTA"] = (base["VS_WEIGHT_last"] - base["VS_WEIGHT_first"]) / base["VS_WEIGHT_first"].clip(lower=20.0)
        extra["VS_WEIGHT_LOSS_GE3PCT"] = (extra["VS_WEIGHT_PCT_DELTA"] <= -0.03).astype(np.float64)
        extra["VS_PULSE_PRESS_MEAN"] = base["VS_SYSBP_mean"] - base["VS_DIABP_mean"]
        extra["VS_MAP_MEAN"] = base["VS_DIABP_mean"] + extra["VS_PULSE_PRESS_MEAN"] / 3.0
        extra["VS_SHOCK_IDX_MEAN"] = base["VS_HRTRATE_mean"] / base["VS_SYSBP_mean"].clip(lower=50.0)
        extra["VS_SHOCK_IDX_LAST"] = base["VS_HRTRATE_last"] / base["VS_SYSBP_last"].clip(lower=50.0)
        extra["VS_HR_DELTA"] = base["VS_HRTRATE_last"] - base["VS_HRTRATE_first"]
        extra["VS_SYSBP_DELTA"] = base["VS_SYSBP_last"] - base["VS_SYSBP_first"]
        extra["VS_DIABP_DELTA"] = base["VS_DIABP_last"] - base["VS_DIABP_first"]
        if len(vs):
            for col in ("WEIGHT", "HRTRATE", "SYSBP"):
                extra[f"VS_{col}_SLOPE"] = _slope_per_group(vs, "USUBJID", "VSTESTDAY", col).reindex(uids)
                extra[f"VS_{col}_STD"] = vs.groupby("USUBJID")[col].std().reindex(uids)
            extra["VS_WEIGHT_MIN"] = vs.groupby("USUBJID")["WEIGHT"].min().reindex(uids)
            extra["VS_HR_MAX"] = vs.groupby("USUBJID")["HRTRATE"].max().reindex(uids)
            extra["VS_SYSBP_MIN"] = vs.groupby("USUBJID")["SYSBP"].min().reindex(uids)
        else:
            for col in ("WEIGHT", "HRTRATE", "SYSBP"):
                extra[f"VS_{col}_SLOPE"] = np.nan
                extra[f"VS_{col}_STD"] = np.nan
            extra["VS_WEIGHT_MIN"] = np.nan
            extra["VS_HR_MAX"] = np.nan
            extra["VS_SYSBP_MIN"] = np.nan

        # ECG deltas & prolongation flags
        extra["ECG_QTCF_DELTA"] = base["ECG_QTCFTIME_CALC_last"] - base["ECG_QTCFTIME_CALC_first"]
        extra["ECG_QTCF_MAX_GE450"] = (base["ECG_QTCFTIME_CALC_max"] >= 450.0).astype(np.float64)
        extra["ECG_HR_DELTA"] = base["ECG_EGHEARTRAT_last"] - base["ECG_EGHEARTRAT_first"]
        extra["ECG_HR_COMBINED_MEAN"] = pd.concat([base["VS_HRTRATE_mean"], base["ECG_EGHEARTRAT_mean"]], axis=1).mean(axis=1)
        if len(ecg) and "QTINTERCAT" in ecg.columns:
            extra["ECG_QTCAT_MAX"] = ecg.groupby("USUBJID")["QTINTERCAT"].max().reindex(uids)
        else:
            extra["ECG_QTCAT_MAX"] = np.nan

        # Patient-Reported Outcomes (QS1 + QS2): polarity-aligned means (robust to missing items!)
        # EDA confirmed SCORE1, SCORE2, SCORE5 = QoL/functioning (higher=better);
        # SCORE3, SCORE4 = symptoms (higher=worse).
        for suffix in ("first", "last", "mean"):
            func_cols = [base[f"QS1_SCORE1_{suffix}"], base[f"QS1_SCORE2_{suffix}"], base[f"QS2_SCORE5_{suffix}"]]
            symp_cols = [base[f"QS1_SCORE3_{suffix}"], base[f"QS2_SCORE4_{suffix}"]]
            extra[f"QS_FUNC_{suffix}"] = pd.concat(func_cols, axis=1).mean(axis=1)
            extra[f"QS_SYMP_{suffix}"] = pd.concat(symp_cols, axis=1).mean(axis=1)
            extra[f"QS_NET_BURDEN_{suffix}"] = extra[f"QS_SYMP_{suffix}"] - extra[f"QS_FUNC_{suffix}"]

        extra["QS_FUNC_DELTA"] = extra["QS_FUNC_last"] - extra["QS_FUNC_first"]
        extra["QS_SYMP_DELTA"] = extra["QS_SYMP_last"] - extra["QS_SYMP_first"]
        extra["QS_NET_BURDEN_DELTA"] = extra["QS_NET_BURDEN_last"] - extra["QS_NET_BURDEN_first"]
        for k, tbl in ((1, "QS1"), (2, "QS1"), (3, "QS1"), (4, "QS2"), (5, "QS2")):
            extra[f"{tbl}_SCORE{k}_DELTA"] = base[f"{tbl}_SCORE{k}_last"] - base[f"{tbl}_SCORE{k}_first"]
        if len(qs1):
            extra["QS1_SCORE2_MIN"] = qs1.groupby("USUBJID")["SCORE2"].min().reindex(uids)
            extra["QS1_SCORE3_MAX"] = qs1.groupby("USUBJID")["SCORE3"].max().reindex(uids)
        else:
            extra["QS1_SCORE2_MIN"] = np.nan
            extra["QS1_SCORE3_MAX"] = np.nan
        if len(qs2):
            extra["QS2_SCORE4_MAX"] = qs2.groupby("USUBJID")["SCORE4"].max().reindex(uids)
            extra["QS2_SCORE5_MIN"] = qs2.groupby("USUBJID")["SCORE5"].min().reindex(uids)
        else:
            extra["QS2_SCORE4_MAX"] = np.nan
            extra["QS2_SCORE5_MIN"] = np.nan

        parts.append(extra)

    if not parts:
        return pd.DataFrame(index=uids)
    out = pd.concat(parts, axis=1)
    # Drop disabled table columns emitted by `extra`
    drop_cols: list[str] = []
    for tbl, pref in [("ECOG", "ECOG_"), ("VS", "VS_"), ("ECG", "ECG_"), ("QS1", "QS1_"), ("QS2", "QS2_")]:
        if tbl not in cfg.tables:
            drop_cols.extend([c for c in out.columns if c.startswith(pref)])
    if ("QS1" not in cfg.tables or "QS2" not in cfg.tables):
        drop_cols.extend([c for c in out.columns if c.startswith("QS_")])
    if "ECG" not in cfg.tables or cfg.ecg_minimal:
        if "ECG" in cfg.tables and cfg.ecg_minimal:
            keep_ecg = {"ECG_QTCFTIME_CALC_mean", "ECG_QTCFTIME_CALC_max", "ECG_EGHEARTRAT_mean", "ECG_QTCF_DELTA", "ECG_QTCF_MAX_GE450", "ECG_HR_DELTA", "ECG_PRESENT", "ECG_ROW_COUNT"}
            drop_cols.extend([c for c in out.columns if c.startswith("ECG_") and c not in keep_ecg])
    if cfg.qs_polarity_only:
        drop_cols.extend([c for c in out.columns if c.startswith(("QS1_SCORE", "QS2_SCORE"))])
    if cfg.lean_mode:
        # Keep only compact, high-SNR longitudinal physiology signals (drop redundant first/last/std duplicates)
        vs_keep = {"VS_BMI_MEAN", "VS_SYSBP_mean", "VS_HRTRATE_mean", "VS_SHOCK_IDX_LAST", "VS_WEIGHT_PCT_DELTA", "VS_WEIGHT_LOSS_GE3PCT", "VS_SYSBP_DELTA"}
        ecog_keep = {"ECOG_ECOG_first", "ECOG_ECOG_last", "ECOG_ECOG_max", "ECOG_WMEAN_LATE", "ECOG_DELTA_MAX_FIRST", "ECOG_WORSENED", "ECOG_GE1_ANY", "ECOG_GE2_ANY"}
        qs_keep = {"QS_FUNC_mean", "QS_SYMP_mean", "QS_NET_BURDEN_mean", "QS_NET_BURDEN_DELTA", "QS_FUNC_DELTA", "QS_SYMP_DELTA"}
        drop_cols.extend([c for c in out.columns if c.startswith("VS_") and c not in vs_keep])
        drop_cols.extend([c for c in out.columns if c.startswith("ECOG_") and c not in ecog_keep])
        drop_cols.extend([c for c in out.columns if c.startswith(("QS1_SCORE", "QS2_SCORE"))])
        drop_cols.extend([c for c in out.columns if c.startswith("QS_") and c not in qs_keep])
    if drop_cols:
        out.drop(columns=sorted(set(drop_cols) & set(out.columns)), inplace=True)
    return out


def build_features(
    df: pd.DataFrame,
    subs: dict[str, pd.DataFrame],
    cfg: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Build deterministic patient-level feature matrix aligned to df['USUBJID']."""
    if cfg is None:
        cfg = FeatureConfig()
    uids = pd.Index(df["USUBJID"].values, name="USUBJID")
    main_f = _build_main_clinical(df, cfg)
    prior_f = _build_prior_tx(uids, subs, pd.to_numeric(df["STAGEINITDAY"], errors="coerce"), cfg)
    long_f = _build_longitudinal(uids, subs, cfg)
    X = pd.concat([main_f, prior_f, long_f], axis=1)
    # Replace accidental +/-inf from ratios with NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    return X


class FoldPreprocessor:
    """Fit-on-train-only median imputer, winsorizer (0.5%/99.5%), and optional scaler."""

    def __init__(
        self,
        scale: bool = True,
        clip_quantiles: tuple[float, float] = (0.005, 0.995),
        impute: bool = True,
    ) -> None:
        self.scale = scale
        self.clip_quantiles = clip_quantiles
        self.impute = impute
        self.columns_: list[str] = []
        self.keep_mask_: np.ndarray | None = None
        self.medians_: np.ndarray | None = None
        self.lo_: np.ndarray | None = None
        self.hi_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame) -> "FoldPreprocessor":
        self.columns_ = list(X.columns)
        arr = X.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        all_na = np.isnan(arr).all(axis=0)
        med = np.zeros(arr.shape[1], dtype=np.float64)
        valid = ~all_na
        med[valid] = np.nanmedian(arr[:, valid], axis=0)
        # Fill to compute winsor bounds & std
        arr_f = np.where(np.isnan(arr), med, arr)
        lo = np.quantile(arr_f, self.clip_quantiles[0], axis=0)
        hi = np.quantile(arr_f, self.clip_quantiles[1], axis=0)
        arr_c = np.clip(arr_f, lo, hi)
        stds = arr_c.std(axis=0)
        keep = valid & (stds > 1e-8)
        self.keep_mask_ = keep
        self.medians_ = med[keep]
        self.lo_ = lo[keep]
        self.hi_ = hi[keep]
        arr_k = arr_c[:, keep]
        self.means_ = arr_k.mean(axis=0)
        self.stds_ = np.maximum(arr_k.std(axis=0), 1e-8)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        assert self.keep_mask_ is not None
        arr = X.reindex(columns=self.columns_).to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        arr = arr[:, self.keep_mask_]
        if self.impute:
            arr = np.where(np.isnan(arr), self.medians_, arr)
            arr = np.clip(arr, self.lo_, self.hi_)
            if self.scale:
                arr = (arr - self.means_) / self.stds_
        else:
            # Preserve native NaNs for GBDT split routing while winsorizing observed values.
            obs = np.isfinite(arr)
            lo_b = np.broadcast_to(self.lo_, arr.shape)
            hi_b = np.broadcast_to(self.hi_, arr.shape)
            arr[obs] = np.clip(arr[obs], lo_b[obs], hi_b[obs])
        return arr

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def feature_names(self) -> list[str]:
        assert self.keep_mask_ is not None
        return [c for c, k in zip(self.columns_, self.keep_mask_) if k]
