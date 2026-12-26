"""Build v4 Kaggle notebook: v4 domain table (fade recency, interactions, fused physiology),
ProbitScale (Rank-Gauss), PolyPairs quadratic interaction kernel, SplinePairs,
LandmarkAFT (T-99), undated shift-safe branch, 5-view modality dropout, Trial-Proxy CV.

100% Kaggle CPU compute, Internet OFF, zero LB-probed negative weights.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_step8_v3_kaggle import _code, _md, _strip

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_v4_kaggle"


def build() -> Path:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    modules = [
        SRC_DIR / "metric.py",
        SRC_DIR / "cv.py",
        SRC_DIR / "features.py",
        SRC_DIR / "models" / "cox.py",
        SRC_DIR / "models" / "aft_v2.py",
        SRC_DIR / "models" / "rf_ipcw.py",
        SRC_DIR / "models" / "lgb_surv.py",
        SRC_DIR / "models" / "cat_surv.py",
        SRC_DIR / "models" / "nn_surv.py",
        SRC_DIR / "validate_submission.py",
    ]
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"v4m_{i}") for i, p in enumerate(modules)]

    runner = r'''
import json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
from scipy.stats import norm, rankdata, spearmanr
from sklearn.preprocessing import SplineTransformer

torch.set_num_threads(1)

candidates = [
    Path("/kaggle/input/novartis-breastcancer"),
    Path("/kaggle/input/competitions/novartis-breastcancer"),
    Path("../data"),
    Path("data"),
]
DATA_DIR = next((p for p in candidates if (p / "train.csv").exists()), None)
if DATA_DIR is None:
    raise FileNotFoundError(f"train.csv not found in {candidates}")

train_df, train_subs = load_dataset(DATA_DIR, "train")
test_df, test_subs = load_dataset(DATA_DIR, "test")
print(f"train={train_df.shape}, test={test_df.shape}", flush=True)
if "STUDYTYPE" in test_df.columns:
    print("test STUDYTYPE counts:", test_df["STUDYTYPE"].value_counts(dropna=False).to_dict(), flush=True)

splits = get_repeated_folds(train_df, n_splits=5, n_repeats=5, seed=42)
t_all = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
e_all = train_df["PROGRESS"].to_numpy(dtype=np.int64)
n_rep, n_tr, n_te = len(splits), len(train_df), len(test_df)

# Trial-proxy mask inside train (complete protocol-like coverage: ECOG, VS, ECG, QS1, QS2 all present)
uid_tr = pd.Index(train_df["USUBJID"].values)
complete_mask = np.ones(n_tr, dtype=bool)
for tb in ("ECOG", "VS", "ECG", "QS1", "QS2"):
    complete_mask &= np.asarray(uid_tr.isin(train_subs[tb]["USUBJID"]), dtype=bool)
print(f"Trial-proxy complete-visit subset in train: {complete_mask.sum()}/{n_tr} ({complete_mask.mean():.1%})", flush=True)

# === 1) v4 DOMAIN FEATURE TABLE (fade recency, fused physiology, liver/therapy interactions) ===
def _fade(days_ago: pd.Series, tau: float) -> pd.Series:
    return (1.0 / (1.0 + np.clip(days_ago, 0.0, None) / tau)).fillna(0.0)

def _safe_num(s: pd.Series, bad=(97, 98, 99)) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce").astype(np.float64)
    return v.mask(v.isin(bad), np.nan)

def build_v4_domain(df: pd.DataFrame, subs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    uids = pd.Index(df["USUBJID"].values, name="USUBJID")
    b = df.set_axis(uids, axis=0)
    out = pd.DataFrame(index=uids)

    # Core static clinical
    age = _safe_num(b["AGEGROUP"])
    meno = _safe_num(b["MENOSTAT"])
    st_init = _safe_num(b["STAGEINIT"])
    st_day = pd.to_numeric(b["STAGEINITDAY"], errors="coerce").clip(upper=0.0)
    st_bsl = _safe_num(b["STAGEBSL"])
    meta = pd.to_numeric(b["META"], errors="coerce")
    loc = pd.to_numeric(b["LOC"], errors="coerce")
    grade = _safe_num(b["HISTGRAD"])
    rec1 = _safe_num(b["RECSTATUS1"])
    rec2 = _safe_num(b["RECSTATUS2"])
    rec3 = _safe_num(b["RECSTATUS3"])
    ae_rib = pd.to_numeric(b["AEACNRIB"], errors="coerce")

    out["age"] = age
    out["age_young"] = (age <= 2).astype(float)
    out["age_elderly"] = (age >= 4).astype(float)
    for k in range(1, 6):
        out[f"age_{k}"] = (age == k).astype(float)
    out["meno"] = meno
    out["age_x_meno"] = age * meno
    out["stageinit"] = st_init
    out["st_1_2"] = ((st_init >= 1) & (st_init <= 3)).astype(float)
    out["st_3"] = ((st_init >= 4) & (st_init <= 7)).astype(float)
    is_dn = (st_init == 8).astype(float)
    is_rec = (st_init.notna() & (st_init < 8)).astype(float)
    dx_days = (-st_day).clip(lower=0.0)
    out["denovo"] = is_dn
    out["stageinit_missing"] = st_init.isna().astype(float)
    out["stagebsl"] = st_bsl
    out["stagebsl_lt8"] = (st_bsl.notna() & (st_bsl < 8)).astype(float)
    out["logdx"] = np.log1p(dx_days)
    out["recurrent"] = is_rec
    out["rec_logdx"] = is_rec * np.log1p(dx_days)
    out["rec_logdx_c5y"] = is_rec * (np.log1p(dx_days) - np.log1p(1826.25))
    out["dn_logdx_c30d"] = is_dn * (np.log1p(dx_days) - np.log1p(30.0))
    out["rec_fade_365"] = is_rec * _fade(dx_days, 365.25)
    out["rec_fade_1095"] = is_rec * _fade(dx_days, 1095.75)
    out["rec_short_dfi_5y"] = (is_rec * (dx_days <= 1826.25)).astype(float)
    out["rec_short_dfi_2y"] = (is_rec * (dx_days <= 730.5)).astype(float)
    out["rec_late_dfi_5y"] = (is_rec * (dx_days > 1826.25)).astype(float)

    out["meta"] = meta
    out["non_meta"] = (meta == 0).astype(float)
    out["loc"] = loc
    for k in range(1, 7):
        out[f"metaloc{k}"] = pd.to_numeric(b[f"METALOC{k}"], errors="coerce").fillna(0.0)
    nmeta = out[[f"metaloc{k}" for k in range(1, 7)]].sum(axis=1)
    out["nmeta"] = nmeta
    out["liver_or_brain"] = ((out["metaloc4"] == 1) | (out["metaloc3"] == 1)).astype(float)
    out["visceral_cnt"] = out["metaloc3"] + out["metaloc4"] + out["metaloc5"]
    out["bone_only"] = ((out["metaloc2"] == 1) & (nmeta == 1)).astype(float)
    out["multi_ge2"] = (nmeta >= 2).astype(float)
    out["multi_ge3"] = (nmeta >= 3).astype(float)

    out["rec1"] = rec1
    out["rec2"] = rec2
    out["rec3"] = rec3
    out["rec1_pos"] = (rec1 == 1).astype(float)
    out["pr_neg"] = (rec2 == 0).astype(float)
    out["er_neg"] = (rec3 == 0).astype(float)
    out["er_or_pr_neg"] = ((rec2 == 0) | (rec3 == 0)).astype(float)
    out["rec_missing_any"] = b[["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]].isna().any(axis=1).astype(float)

    out["grade"] = grade
    out["high_grade"] = (grade >= 3).astype(float)
    out["grade1"] = (grade == 1).astype(float)

    # Undated columns (controlled separately for clean/undated shift-safe branch!)
    for k in range(1, 5):
        out[f"ther{k}"] = pd.to_numeric(b[f"THERAPY{k}"], errors="coerce").fillna(0.0)
    out["ther_cnt"] = out[[f"ther{k}" for k in range(1, 5)]].sum(axis=1)
    out["ae_rib1"] = (ae_rib == 1).astype(float)
    out["ae_rib2"] = (ae_rib == 2).astype(float)
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        if c in b.columns:
            out[c] = pd.to_numeric(b[c], errors="coerce").fillna(0.0)
            out[f"LOG_{c}"] = np.log1p(out[c].clip(lower=0.0))
    if {"SAECOUNT", "CTCCOUNT"}.issubset(b.columns):
        out["sae_ratio_ae"] = out["SAECOUNT"] / (out["SAECOUNT"] + out["CTCCOUNT"] + 1.0)

    # PriorMED: hyperbolic fade recency (0.0 naturally when no prior med!) + non-monotone BRESP/REAS/SET
    pm = subs.get("PriorMED", pd.DataFrame(columns=["USUBJID"])).copy()
    if len(pm):
        for c in ("PTMEDSTARTDAY", "PTMEDENDDAY"):
            pm[c] = pd.to_numeric(pm[c], errors="coerce").clip(upper=99.0)
        for c in ("PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"):
            pm[c] = _safe_num(pm[c])
        pm["dur"] = (pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"]).clip(lower=0.0)
        ps = pm.sort_values(["USUBJID", "PTMEDSTARTDAY", "PTMEDENDDAY"], na_position="first")
        g = ps.groupby("USUBJID", sort=False)
        out["pm_has"] = uids.isin(pm["USUBJID"]).astype(float)
        out["pm_n"] = g.size().reindex(uids).fillna(0.0)
        pm_smax = g["PTMEDSTARTDAY"].max().reindex(uids)
        pm_emax = g["PTMEDENDDAY"].max().reindex(uids)
        pm_smin = g["PTMEDSTARTDAY"].min().reindex(uids)
        out["pm_start_max"] = pm_smax
        out["pm_end_max"] = pm_emax
        out["pm_log_last_start"] = np.log1p((-pm_smax).clip(lower=0.0))
        out["pm_log_last_end"] = np.log1p((-pm_emax).clip(lower=0.0))
        out["pm_tfi_end_c2y"] = np.where(pm_emax.notna(), np.log1p((-pm_emax).clip(lower=0.0)) - np.log1p(730.5), 0.0)
        out["pm_total_dur"] = np.log1p(g["dur"].sum(min_count=1).reindex(uids).fillna(0.0).clip(lower=0.0))
        out["pm_dur_last"] = np.log1p(g["dur"].last().reindex(uids).fillna(0.0).clip(lower=0.0))
        out["pm_set_last"] = g["PTMEDSET"].last().reindex(uids)
        out["pm_set_max"] = g["PTMEDSET"].max().reindex(uids)
        out["pm_ongoing"] = ((pm_emax >= -30.0) & pm_emax.notna()).astype(float)
        out["pm_reas_prog"] = pm.assign(_f=(pm["PTMEDREAS"] == 1).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        out["pm_reas_2"] = pm.assign(_f=(pm["PTMEDREAS"] == 2).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        for br in (1, 2, 3, 4):
            out[f"pm_bresp{br}"] = pm.assign(_f=(pm["PTMEDBRESP"] == br).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        out["pm_bresp_poor"] = ((out["pm_bresp2"] > 0) | (out["pm_bresp4"] > 0)).astype(float)
        for tau in (365.25, 730.5, 1826.25):
            out[f"pm_fs_{int(tau)}"] = _fade(-pm_smax, tau)
        for tau in (365.25, 1095.75):
            out[f"pm_fe_{int(tau)}"] = _fade(-pm_emax, tau)
        out["pm_s_over_dx"] = np.where(pm_smax.notna() & (dx_days > 0), (-pm_smax).clip(lower=0.0) / np.maximum(dx_days, 1.0), 0.0)
        out["pm_e_over_dx"] = np.where(pm_emax.notna() & (dx_days > 0), (-pm_emax).clip(lower=0.0) / np.maximum(dx_days, 1.0), 0.0)
        out["pm_endo_res"] = ((out["pm_fe_730"] if "pm_fe_730" in out else _fade(-pm_emax, 730.5)) * out["pm_has"])
        out["pm_endo_prim_res"] = ((pm_emax >= -182.6) & pm_emax.notna()).astype(float)
        out["pm_pd_recent"] = out["pm_reas_prog"] * _fade(-pm_emax, 365.25)
        for cls in (2, 5):
            sub_c = pm[pm["PTMEDNAM"] == cls]
            if len(sub_c):
                em_c = sub_c.groupby("USUBJID")["PTMEDENDDAY"].max().reindex(uids)
                out[f"pm_cls{cls}"] = uids.isin(sub_c["USUBJID"]).astype(float)
                out[f"pm_cls{cls}_fade"] = _fade(-em_c, 730.5)
            else:
                out[f"pm_cls{cls}"] = 0.0
                out[f"pm_cls{cls}_fade"] = 0.0
        for st_v in (1, 2, 3):
            sub_s = pm[pm["PTMEDSET"] == st_v]
            if len(sub_s):
                em_s = sub_s.groupby("USUBJID")["PTMEDENDDAY"].max().reindex(uids)
                out[f"pm_set{st_v}"] = uids.isin(sub_s["USUBJID"]).astype(float)
                out[f"pm_set{st_v}_fade"] = _fade(-em_s, 730.5)
            else:
                out[f"pm_set{st_v}"] = 0.0
                out[f"pm_set{st_v}_fade"] = 0.0
    else:
        for c in ("pm_has","pm_n","pm_fs_365","pm_fs_730","pm_fs_1826","pm_fe_365","pm_fe_1095","pm_ongoing","pm_reas_prog","pm_reas_2","pm_bresp1","pm_bresp2","pm_bresp3","pm_bresp4","pm_bresp_poor","pm_s_over_dx","pm_e_over_dx","pm_endo_res","pm_endo_prim_res","pm_pd_recent","pm_cls2","pm_cls2_fade","pm_cls5","pm_cls5_fade","pm_set1","pm_set1_fade","pm_set2","pm_set2_fade","pm_set3","pm_set3_fade","pm_total_dur","pm_dur_last","pm_tfi_end_c2y"):
            out[c] = 0.0
        for c in ("pm_start_max","pm_end_max","pm_log_last_start","pm_log_last_end","pm_set_last","pm_set_max"):
            out[c] = np.nan

    # PriorRAD & PriorSUR fade recency
    pr = subs.get("PriorRAD", pd.DataFrame(columns=["USUBJID"])).copy()
    if len(pr):
        for c in ("RADIOSTARTDAY", "RADIOENDDAY"): pr[c] = pd.to_numeric(pr[c], errors="coerce").clip(upper=99.0)
        pr["RADIOSET"] = _safe_num(pr["RADIOSET"])
        gp = pr.groupby("USUBJID")
        rsmax = gp["RADIOSTARTDAY"].max().reindex(uids)
        remax = gp["RADIOENDDAY"].max().reindex(uids)
        out["pr_n"] = gp.size().reindex(uids).fillna(0.0)
        out["pr_log_s"] = np.log1p((-rsmax).clip(lower=0.0))
        out["pr_log_e"] = np.log1p((-remax).clip(lower=0.0))
        out["pr_fs_730"] = _fade(-rsmax, 730.5)
        out["pr_fe_730"] = _fade(-remax, 730.5)
        sub_r1 = pr[pr["RADIOSET"] == 1]
        out["pr_set1_fade"] = _fade(-sub_r1.groupby("USUBJID")["RADIOENDDAY"].max().reindex(uids), 730.5) if len(sub_r1) else 0.0
    else:
        for c in ("pr_n","pr_fs_730","pr_fe_730","pr_set1_fade"): out[c] = 0.0
        out["pr_log_s"] = np.nan; out["pr_log_e"] = np.nan

    psu = subs.get("PriorSUR", pd.DataFrame(columns=["USUBJID"])).copy()
    if len(psu):
        psu["SURGERYDAY"] = pd.to_numeric(psu["SURGERYDAY"], errors="coerce").clip(upper=99.0)
        psu["SURGERYRESIDIS"] = _safe_num(psu["SURGERYRESIDIS"])
        gs = psu.groupby("USUBJID")
        smax = gs["SURGERYDAY"].max().reindex(uids)
        out["ps_has"] = uids.isin(psu["USUBJID"]).astype(float)
        out["ps_n"] = gs.size().reindex(uids).fillna(0.0)
        out["ps_day_max"] = smax
        out["ps_log_last"] = np.log1p((-smax).clip(lower=0.0))
        out["ps_fade_730"] = _fade(-smax, 730.5)
        out["ps_residis1"] = (gs["SURGERYRESIDIS"].max().reindex(uids) == 1).astype(float)
    else:
        for c in ("ps_has","ps_n","ps_fade_730","ps_residis1"): out[c] = 0.0
        out["ps_day_max"] = np.nan; out["ps_log_last"] = np.nan

    # Cross-table recency synthesis
    fades = pd.concat([out["pm_fe_365"], out["pr_fe_730"], out["ps_fade_730"]], axis=1)
    out["prior_max_rec"] = fades.max(axis=1)
    out["prior_mean_rec"] = fades.mean(axis=1)
    out["prior_any_x_rec"] = (out["pm_has"] + (out["pr_n"] > 0).astype(float) + out["ps_has"]) * out["prior_max_rec"]

    # Longitudinal tables (strictly Day <= 99) + Fused HR/Shock + PRO Reserve
    def filt99(name, dcol):
        t = subs.get(name, pd.DataFrame(columns=["USUBJID"]))
        if len(t) == 0 or dcol not in t.columns: return t.iloc[:0].copy()
        t = t.copy(); t[dcol] = pd.to_numeric(t[dcol], errors="coerce")
        return t[t[dcol].isna() | (t[dcol] <= 99.0)].sort_values(["USUBJID", dcol], na_position="first")

    ecog = filt99("ECOG", "ECOGDAY")
    vs = filt99("VS", "VSTESTDAY")
    ecg = _clean_ecg(filt99("ECG", "ECGDAY"))
    qs1 = filt99("QS1", "QSDAY")
    qs2 = filt99("QS2", "QSDAY")

    # ECOG
    ea = _baseline_agg(ecog, uids, "ECOGDAY", ["ECOG"], "e", ("first", "last", "mean", "max"))
    out = pd.concat([out, ea], axis=1)
    out["e_delta"] = out["e_ECOG_last"] - out["e_ECOG_first"]
    out["e_dmax"] = out["e_ECOG_max"] - out["e_ECOG_first"]
    out["e_worse"] = (out["e_delta"] > 0).astype(float)
    out["e_ever_ge1"] = (out["e_ECOG_max"] >= 1).astype(float)
    out["e_ever_ge2"] = (out["e_ECOG_max"] >= 2).astype(float)
    if len(ecog):
        ecog["ECOG"] = pd.to_numeric(ecog["ECOG"], errors="coerce")
        out["e_slope"] = _slope_per_group(ecog, "USUBJID", "ECOGDAY", "ECOG").reindex(uids)
        ew = ecog.assign(_w=np.exp(ecog["ECOGDAY"].fillna(0.0) / 50.0))
        ew["_wy"] = ew["_w"] * ew["ECOG"]
        out["e_wlate"] = (ew.groupby("USUBJID")["_wy"].sum() / ew.groupby("USUBJID")["_w"].sum()).reindex(uids)
    else:
        out["e_slope"] = np.nan; out["e_wlate"] = np.nan

    # VS
    va = _baseline_agg(vs, uids, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"], "v", ("first", "last", "mean"))
    out = pd.concat([out, va], axis=1)
    hm = (out["v_HEIGHT_mean"] / 100.0).clip(lower=1.2)
    out["v_bmi_mean"] = out["v_WEIGHT_mean"] / (hm * hm)
    out["v_bsa_mean"] = np.sqrt((out["v_HEIGHT_mean"].clip(lower=100.0) * out["v_WEIGHT_mean"].clip(lower=20.0)) / 3600.0)
    out["v_pp_mean"] = out["v_SYSBP_mean"] - out["v_DIABP_mean"]
    out["v_pp_last"] = out["v_SYSBP_last"] - out["v_DIABP_last"]
    out["v_map_mean"] = out["v_DIABP_mean"] + out["v_pp_mean"] / 3.0
    out["v_pp_ratio"] = out["v_pp_mean"] / out["v_SYSBP_mean"].clip(lower=50.0)
    out["v_shock_mean"] = out["v_HRTRATE_mean"] / out["v_SYSBP_mean"].clip(lower=50.0)
    out["v_shock_last"] = out["v_HRTRATE_last"] / out["v_SYSBP_last"].clip(lower=50.0)
    out["v_wpct_last"] = (out["v_WEIGHT_last"] - out["v_WEIGHT_first"]) / out["v_WEIGHT_first"].clip(lower=20.0)
    out["v_wloss_ge3"] = (out["v_wpct_last"] <= -0.03).astype(float)
    out["v_sysbp_delta"] = out["v_SYSBP_last"] - out["v_SYSBP_first"]
    out["v_pp_over_age"] = out["v_pp_mean"] / np.maximum(age.fillna(3.0), 1.0)
    # Late vs baseline weight change (Day >= 28 vs Day <= 14)
    if len(vs):
        vs["WEIGHT"] = pd.to_numeric(vs["WEIGHT"], errors="coerce")
        w_base = vs[vs["VSTESTDAY"] <= 14].groupby("USUBJID")["WEIGHT"].first().reindex(uids)
        w_late = vs[vs["VSTESTDAY"] >= 28].groupby("USUBJID")["WEIGHT"].last().reindex(uids)
        out["v_wpct_late"] = (w_late - w_base) / w_base.clip(lower=20.0)
    else:
        out["v_wpct_late"] = np.nan

    # ECG (physiological QTcF cleaned)
    ga = _baseline_agg(ecg, uids, "ECGDAY", ["QTCFTIME_CALC", "QTINTERV", "RRINTERV", "EGHEARTRAT"], "g", ("first", "last", "mean", "max"))
    out = pd.concat([out, ga], axis=1)
    out["g_qtcf_delta"] = out["g_QTCFTIME_CALC_last"] - out["g_QTCFTIME_CALC_first"]
    out["g_qtcf_ge450"] = (out["g_QTCFTIME_CALC_max"] >= 450.0).astype(float)
    out["g_hr_delta"] = out["g_EGHEARTRAT_last"] - out["g_EGHEARTRAT_first"]

    # Fused HR & Fused Shock Index (survives missing VS OR missing ECG!)
    out["fused_hr_mean"] = pd.concat([out["v_HRTRATE_mean"], out["g_EGHEARTRAT_mean"]], axis=1).mean(axis=1)
    out["fused_hr_last"] = out["v_HRTRATE_last"].fillna(out["g_EGHEARTRAT_last"])
    out["fused_shock_mean"] = out["fused_hr_mean"] / out["v_SYSBP_mean"].clip(lower=50.0)
    out["fused_shock_last"] = out["fused_hr_last"] / out["v_SYSBP_last"].clip(lower=50.0)

    # QS1 & QS2 polarity-aligned GLOBAL RESERVE
    q1 = _baseline_agg(qs1, uids, "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], "q1", ("first", "last", "mean"))
    q2 = _baseline_agg(qs2, uids, "QSDAY", ["SCORE4", "SCORE5"], "q2", ("first", "last", "mean"))
    out = pd.concat([out, q1, q2], axis=1)
    for sf in ("first", "last", "mean"):
        func = pd.concat([out[f"q1_SCORE1_{sf}"], out[f"q1_SCORE2_{sf}"], out[f"q2_SCORE5_{sf}"]], axis=1).mean(axis=1)
        symp = pd.concat([out[f"q1_SCORE3_{sf}"], out[f"q2_SCORE4_{sf}"]], axis=1).mean(axis=1)
        out[f"q_func_{sf}"] = func
        out[f"q_symp_{sf}"] = symp
        out[f"q_reserve_{sf}"] = func - symp
    out["q_reserve_delta"] = out["q_reserve_last"] - out["q_reserve_first"]
    out["q_qs1_net_mean"] = 0.5 * (out["q1_SCORE1_mean"] + out["q1_SCORE2_mean"]) - out["q1_SCORE3_mean"]
    out["q_qs2_net_mean"] = out["q2_SCORE5_mean"] - out["q2_SCORE4_mean"]

    # High-signal breast cancer clinical interactions
    out["liver_x_grade"] = out["metaloc4"] * out["grade"].fillna(2.0)
    out["liver_and_multi"] = out["metaloc4"] * nmeta
    out["liver_non_dn"] = out["metaloc4"] * (1.0 - is_dn)
    out["liver_x_pr_neg"] = out["metaloc4"] * out["pr_neg"]
    out["liver_x_young"] = out["metaloc4"] * out["age_young"]
    out["liver_x_ecog"] = out["metaloc4"] * out["e_ECOG_max"].fillna(0.0)
    out["liver_x_pm_rec"] = out["metaloc4"] * out["pm_fe_365"]
    out["hg_x_pr_neg"] = out["high_grade"] * out["pr_neg"]
    out["hg_x_pm_rec"] = out["high_grade"] * out["pm_fe_365"]
    out["fulv_x_liver"] = out["ther1"] * out["metaloc4"]
    out["fulv_x_pm"] = out["ther1"] * out["pm_has"]
    out["fulv_x_pm_rec"] = out["ther1"] * out["pm_fe_365"]
    out["ecog_x_shock"] = out["e_ECOG_mean"].fillna(0.0) * out["fused_shock_mean"].fillna(0.6)
    out["ecog_x_symp"] = out["e_ECOG_mean"].fillna(0.0) * out["q_symp_mean"].fillna(20.0)
    out["ecog_x_reserve"] = out["e_ECOG_mean"].fillna(0.0) * (100.0 - out["q_reserve_mean"].fillna(50.0))

    # Drop noisy duplicate raw VS/ECG/QS sub-columns
    drop_noise = [c for c in out.columns if c.startswith(("v_HEIGHT_", "v_WEIGHT_first", "v_WEIGHT_mean", "v_DIABP_first", "v_DIABP_last", "v_HRTRATE_first", "v_SYSBP_first", "g_QTINTERV_first", "g_QTINTERV_last", "g_QTINTERV_max", "g_RRINTERV_first", "g_RRINTERV_last", "g_RRINTERV_max", "g_EGHEARTRAT_first", "g_EGHEARTRAT_last", "g_EGHEARTRAT_max", "g_QTCFTIME_CALC_first", "q1_SCORE1_last", "q1_SCORE3_first", "q1_SCORE3_last", "q2_SCORE4_first", "q2_SCORE4_last", "q2_SCORE5_last"))]
    out = out.drop(columns=[c for c in drop_noise if c in out.columns]).replace([np.inf, -np.inf], np.nan)
    return out

_UNDATED_RE = re.compile(r"^(SAE|CTC|MH|CMCOUNT|LOG_SAE|LOG_CTC|LOG_MH|LOG_CM|sae_ratio|ae_rib|ther|fulv_)")
def drop_undated(df: pd.DataFrame) -> pd.DataFrame:
    return df[[c for c in df.columns if not _UNDATED_RE.match(c)]].copy()

def drop_visit_table(subs: dict[str, pd.DataFrame], table_name: str) -> dict[str, pd.DataFrame]:
    return {k: (v.iloc[:0].copy() if k == table_name else v) for k, v in subs.items()}

# === 2) PROBIT SCALE (Rank-Gauss fit strictly inside each fold) ===
class ProbitScaler:
    def __init__(self, clip_q=(0.01, 0.99), min_unique=10):
        self.clip_q = clip_q; self.min_unique = min_unique
    def fit(self, X_df: pd.DataFrame):
        self.cols_ = list(X_df.columns)
        arr = X_df.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        valid = ~np.isnan(arr).all(axis=0)
        med = np.zeros(arr.shape[1])
        med[valid] = np.nanmedian(arr[:, valid], axis=0)
        arr_f = np.where(np.isnan(arr), med, arr)
        lo = np.quantile(arr_f, self.clip_q[0], axis=0)
        hi = np.quantile(arr_f, self.clip_q[1], axis=0)
        arr_c = np.clip(arr_f, lo, hi)
        keep = valid & (arr_c.std(axis=0) > 1e-8)
        self.keep_ = keep; self.med_ = med[keep]; self.lo_ = lo[keep]; self.hi_ = hi[keep]
        ak = arr_c[:, keep]
        self.levels_ = {}
        for j in range(ak.shape[1]):
            if len(np.unique(ak[:, j])) > self.min_unique:
                self.levels_[j] = np.sort(ak[:, j])
        ag = self._gauss(ak.copy())
        self.mean_ = ag.mean(axis=0)
        self.sd_ = np.maximum(ag.std(axis=0), 1e-8)
        return self
    def _gauss(self, ak: np.ndarray) -> np.ndarray:
        for j, ref in self.levels_.items():
            l = np.searchsorted(ref, ak[:, j], side="left")
            r = np.searchsorted(ref, ak[:, j], side="right")
            u = np.clip(((l + r) * 0.5 + 0.5) / (len(ref) + 1.0), 1e-4, 1.0 - 1e-4)
            ak[:, j] = norm.ppf(u)
        return ak
    def transform(self, X_df: pd.DataFrame) -> np.ndarray:
        arr = X_df.reindex(columns=self.cols_).to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        arr = arr[:, self.keep_]
        arr = np.where(np.isnan(arr), self.med_, arr)
        arr = np.clip(arr, self.lo_, self.hi_)
        arr = self._gauss(arr)
        return np.ascontiguousarray((arr - self.mean_) / self.sd_, dtype=np.float64)

# === 3) NEW HIGH-SIGNAL MODEL FAMILIES (PolyPairs, SplinePairs, DeepAFT, LGBMAFT) ===
class PolyPairsKernel:
    """Quadratic interaction RKHS kernel K = L + quad * L^2 with gap-weighted logistic pairwise loss."""
    def __init__(self, quad=0.30, gap=0.0, l2=0.02, max_iter=60):
        self.quad, self.gap, self.l2, self.max_iter = quad, gap, l2, max_iter
    def _gram(self, A, B):
        lin = (A @ B.T) / max(A.shape[1], 1.0)
        return lin + self.quad * (lin * lin) if self.quad > 0 else lin
    def fit(self, Z, T, E):
        before = (T[:, None] < T[None, :]) | ((T[:, None] == T[None, :]) & (E[None, :] == 0))
        i, j = np.where(before & (E[:, None] == 1))
        if self.gap > 0:
            w = np.maximum(np.log(np.maximum(T[j], 1.0) / np.maximum(T[i], 1.0)), 1e-3) ** self.gap
        else:
            w = np.ones(len(i), dtype=np.float64)
        w = torch.from_numpy(w / w.sum())
        self.Z_ = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float64))
        K = self._gram(self.Z_, self.Z_)
        it, jt = torch.from_numpy(i), torch.from_numpy(j)
        a = torch.zeros(len(Z), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([a], lr=1.0, max_iter=self.max_iter, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            s = torch.clamp(K @ a, -30.0, 30.0)
            val = torch.sum(w * nn.functional.softplus(s[jt] - s[it])) + 0.5 * self.l2 * torch.dot(a, s)
            val.backward()
            return val
        opt.step(closure)
        self.a_ = a.detach()
        return self
    def predict(self, Z):
        Zt = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float64))
        return (self._gram(Zt, self.Z_) @ self.a_).numpy().astype(np.float64)

class SplinePairsModel:
    """Linear ridge + smooth cubic splines on continuous recency/physiology cols under pairwise loss."""
    def __init__(self, curve_idx, n_knots=4, degree=3, l2=0.04):
        self.curve_idx, self.n_knots, self.degree, self.l2 = curve_idx, n_knots, degree, l2
    def _phi(self, Z, fit=False):
        if not self.curve_idx: return Z
        Xc = Z[:, self.curve_idx]
        if fit:
            self.sp_ = SplineTransformer(n_knots=self.n_knots, degree=self.degree, include_bias=False)
            S = self.sp_.fit_transform(Xc)
        else:
            S = self.sp_.transform(Xc)
        return np.hstack([Z, 0.5 * S])
    def fit(self, Z, T, E):
        Phi = self._phi(Z, fit=True)
        before = (T[:, None] < T[None, :]) | ((T[:, None] == T[None, :]) & (E[None, :] == 0))
        i, j = np.where(before & (E[:, None] == 1))
        P = torch.from_numpy(np.ascontiguousarray(Phi, dtype=np.float64))
        it, jt = torch.from_numpy(i), torch.from_numpy(j)
        w = torch.zeros(Phi.shape[1], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            s = torch.clamp(P @ w, -30.0, 30.0)
            val = nn.functional.softplus(s[jt] - s[it]).mean() + 0.5 * self.l2 * torch.dot(w, w)
            val.backward(); return val
        opt.step(closure)
        self.w_ = w.detach(); return self
    def predict(self, Z):
        P = torch.from_numpy(np.ascontiguousarray(self._phi(Z, False), dtype=np.float64))
        return (P @ self.w_).numpy().astype(np.float64)

class DeepAFTMLP:
    def __init__(self, time_shift=99.0, hidden=(32,), dropout=0.6, lr=2.5e-3, wd=0.2, epochs=100, seeds=(42,43,44,45,46)):
        self.time_shift, self.hidden, self.dropout, self.lr, self.wd, self.epochs, self.seeds = time_shift, hidden, dropout, lr, wd, epochs, seeds
        self.models_ = []
    def fit(self, X_tr, t_tr, e_tr):
        self.models_ = []
        lt_np = np.log(np.maximum(t_tr - self.time_shift, 1.0)).astype(np.float32)
        mu0, s0 = float(np.median(lt_np)), float(np.log(max(np.std(lt_np), 0.2)))
        xtr, lt, ev = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(lt_np), torch.tensor(e_tr, dtype=torch.float32)
        for seed in self.seeds:
            _set_seed(seed)
            net = _MLP(X_tr.shape[1], self.hidden, 1, self.dropout)
            with torch.no_grad(): net.net[-1].bias.fill_(mu0)
            ls_p = nn.Parameter(torch.tensor(s0, dtype=torch.float32))
            opt = torch.optim.AdamW(list(net.parameters()) + [ls_p], lr=self.lr, weight_decay=self.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
            for _ in range(self.epochs):
                net.train(); opt.zero_grad()
                mu = net(xtr).squeeze(-1); ls = torch.clamp(ls_p, -3.0, 3.0)
                z = torch.clamp((lt - mu) / torch.exp(ls), -20.0, 20.0)
                (ev * (ls - z) + (1.0 + ev) * nn.functional.softplus(z)).mean().backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sched.step()
            net.eval(); self.models_.append(net)
        return self
    def predict(self, X):
        x = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad(): return np.mean([-m(x).squeeze(-1).numpy().astype(np.float64) for m in self.models_], axis=0)

class LGBMAFTLogistic:
    def __init__(self, scale=1.0, params=None, num_boost_round=320):
        self.scale, self.params, self.num_boost_round = scale, dict(params or {}), num_boost_round
    def fit(self, X_tr, t_tr, e_tr):
        lt = np.log(np.maximum(t_tr, 1.0)); self.mu0_ = float(np.median(lt))
        ev = e_tr.astype(np.float64); s = self.scale
        def fobj(preds, ds):
            del ds
            z = np.clip((lt - (preds + self.mu0_)) / s, -20.0, 20.0)
            sig = 1.0 / (1.0 + np.exp(-z))
            return -((1.0 + ev) * sig - ev) / s, np.maximum((1.0 + ev) * sig * (1.0 - sig) / (s * s), 1e-6)
        bp = {"learning_rate":0.03,"num_leaves":2,"max_depth":1,"min_child_samples":60,"subsample":0.75,"subsample_freq":1,"colsample_bytree":0.4,"reg_alpha":1.0,"reg_lambda":50.0,"objective":fobj,"metric":"None","verbose":-1,"n_jobs":4,"seed":42}
        bp.update(self.params)
        self.booster_ = lgb.train(bp, lgb.Dataset(X_tr, label=lt, free_raw_data=False), num_boost_round=self.num_boost_round)
        return self
    def predict(self, X): return -(self.booster_.predict(X) + self.mu0_)

# Build all feature views (full v4, undated v4, v3 cnt/rich/clean, raw meddra, and 4 modality-drop test views!)
X_v4_tr = build_v4_domain(train_df, train_subs)
X_v4_te = build_v4_domain(test_df, test_subs)
X_und_tr = drop_undated(X_v4_tr)
X_und_te = drop_undated(X_v4_te)

# Modality-dropout views (for 5-view test-time robustness on v4 & undated!)
drop_tabs = (("VS", 2.0), ("ECG", 1.0), ("QS1", 1.0), ("QS2", 1.0))
X_v4_drop_tr = {tb: build_v4_domain(train_df, drop_visit_table(train_subs, tb)) for tb, _ in drop_tabs}
X_v4_drop_te = {tb: build_v4_domain(test_df, drop_visit_table(test_subs, tb)) for tb, _ in drop_tabs}
X_und_drop_tr = {tb: drop_undated(X_v4_drop_tr[tb]) for tb, _ in drop_tabs}
X_und_drop_te = {tb: drop_undated(X_v4_drop_te[tb]) for tb, _ in drop_tabs}

# Also keep our proven v3 views for direct apples-to-apples comparison vs B4 (0.65142)!
cfg_cnt = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True)
cfg_clean = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False)
cfg_rich = FeatureConfig(tables=("PriorMED","PriorRAD","PriorSUR","ECOG","VS","QS1","QS2","ECG"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, ecg_minimal=True, include_artifacts=False, include_counts=True)
cfg_med = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_meddra_raw=True, include_artifacts=False, include_counts=True)

X_v3_cnt_tr, X_v3_cnt_te = build_features(train_df, train_subs, cfg_cnt), build_features(test_df, test_subs, cfg_cnt)
X_v3_clean_tr, X_v3_clean_te = build_features(train_df, train_subs, cfg_clean), build_features(test_df, test_subs, cfg_clean)
X_v3_rich_tr, X_v3_rich_te = build_features(train_df, train_subs, cfg_rich), build_features(test_df, test_subs, cfg_rich)
X_v3_med_tr, X_v3_med_te = build_features(train_df, train_subs, cfg_med), build_features(test_df, test_subs, cfg_med)

# Slim v4 (drop QS/ECG/PRAD noisy cols -> comparable to v3 lean!)
slim_drop_re = re.compile(r"^(q1_|q2_|q_|g_|pr_|ecog_x_symp|ecog_x_reserve)")
X_v4s_tr = X_v4_tr[[c for c in X_v4_tr.columns if not slim_drop_re.match(c)]].copy()
X_v4s_te = X_v4_te[[c for c in X_v4_te.columns if not slim_drop_re.match(c)]].copy()
X_v4su_tr = drop_undated(X_v4s_tr)
X_v4su_te = drop_undated(X_v4s_te)

print(f"Views: v4={X_v4_tr.shape[1]}, und={X_und_tr.shape[1]}, v4s={X_v4s_tr.shape[1]}, v4su={X_v4su_tr.shape[1]}, v3_cnt={X_v3_cnt_tr.shape[1]}", flush=True)

# Cache builders (Standard vs ProbitScale vs Native-NaN)
CURVE_NAMES = {"logdx","rec_logdx","pm_fs_730","pm_fe_365","pm_s_over_dx","v_pp_mean","v_shock_mean","v_SYSBP_mean","v_bmi_mean","v_wpct_last","e_wlate","q_reserve_mean","fused_hr_mean","fused_shock_mean"}

def make_cache(Xtr_df, Xte_df, mode="std", drop_tr=None, drop_te=None):
    cache = []
    for rep in splits:
        rc = []
        for ti, vi in rep:
            if mode == "probit":
                p = ProbitScaler().fit(Xtr_df.iloc[ti])
                keep_cols = [c for c, k in zip(p.cols_, p.keep_) if k]
                c_idx = [j for j, c in enumerate(keep_cols) if c in CURVE_NAMES]
            elif mode == "nan":
                p = FoldPreprocessor(scale=False, impute=False).fit(Xtr_df.iloc[ti])
                c_idx = []
            else:
                p = FoldPreprocessor(scale=True, impute=True).fit(Xtr_df.iloc[ti])
                c_idx = []
            dtr = {tb: p.transform(drop_tr[tb].iloc[vi]) for tb, _ in drop_tabs} if drop_tr else None
            dte = {tb: p.transform(drop_te[tb]) for tb, _ in drop_tabs} if drop_te else None
            rc.append((ti, vi, p.transform(Xtr_df.iloc[ti]), p.transform(Xtr_df.iloc[vi]), p.transform(Xte_df), c_idx, dtr, dte))
        cache.append(rc)
    return cache

c_v4_p = make_cache(X_v4_tr, X_v4_te, "probit", X_v4_drop_tr, X_v4_drop_te)
c_und_p = make_cache(X_und_tr, X_und_te, "probit", X_und_drop_tr, X_und_drop_te)
c_v4s_p = make_cache(X_v4s_tr, X_v4s_te, "probit")
c_v4su_p = make_cache(X_v4su_tr, X_v4su_te, "probit")
c_v4_s = make_cache(X_v4_tr, X_v4_te, "std")
c_v4s_s = make_cache(X_v4s_tr, X_v4s_te, "std")
c_v4su_s = make_cache(X_v4su_tr, X_v4su_te, "std")
c_v4_nan = make_cache(X_v4_tr, X_v4_te, "nan")
c_und_nan = make_cache(X_und_tr, X_und_te, "nan")
c_v4su_nan = make_cache(X_v4su_tr, X_v4su_te, "nan")
c_v3_cnt = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "std")
c_v3_clean = make_cache(X_v3_clean_tr, X_v3_clean_te, "std")
c_v3_rich = make_cache(X_v3_rich_tr, X_v3_rich_te, "std")
c_v3_med = make_cache(X_v3_med_tr, X_v3_med_te, "std")

oof_store, test_store, registry = {}, {}, []

def eval_save(name, fam, view, cache, builder, use_cidx=False, five_view=False, seeds=None):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte, c_idx, dtr, dte in rc:
            def fit_p(m):
                m.fit(Xtr, t_all[ti], e_all[ti])
                pv = m.predict(Xva); pt = m.predict(Xte)
                if five_view and dtr is not None:
                    # Modality-dropout ensembling (5*full + 2*noVS + 1*noECG + 1*noQS1 + 1*noQS2) / 10
                    pv_sum = 5.0 * pv; pt_sum = 5.0 * pt
                    for tb, wt in drop_tabs:
                        pv_sum += wt * m.predict(dtr[tb])
                        pt_sum += wt * m.predict(dte[tb])
                    pv, pt = pv_sum / 10.0, pt_sum / 10.0
                return pv, pt
            if seeds is None:
                m = builder(c_idx) if use_cidx else builder()
                pv, pt = fit_p(m)
            else:
                pvs, pts = [], []
                for s in seeds:
                    m = builder(s)
                    pv_s, pt_s = fit_p(m); pvs.append(pv_s); pts.append(pt_s)
                pv, pt = np.mean(pvs, axis=0), np.mean(pts, axis=0)
            oof[r, vi] = pv; tf.append(pt)
        tep[r] = np.mean(tf, axis=0)
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(tep)), f"NaN/Inf in {name}"
    ev = evaluate_repeated_oof(train_df, oof)
    # Trial-proxy complete-visit subset CV!
    tp_cv = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    dt = time.perf_counter() - t0
    meta = {"name": name, "family": fam, "view": view, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "trial_proxy_cv": tp_cv, "sec": round(dt, 1)}
    registry.append(meta); oof_store[name] = oof; test_store[name] = tep
    print(f"{name:32s} | {view:8s} | CV={meta['cv']:.5f} | Pool={meta['pooled']:.5f} | TProxy={tp_cv:.5f} | {dt:4.1f}s", flush=True)

print("\n=== 1) PROBIT-SCALE + V4 DOMAIN + POLY-PAIRS + SPLINE-PAIRS ===", flush=True)
# LandmarkAFT (T-99, logistic) comparing std vs probit & v4 vs v4s vs undated!
eval_save("v4_aft_log_probit", "aft", "v4_p", c_v4_p, lambda: LandmarkAFT("logistic", 0.5, 99.0))
eval_save("v4_aft_log_probit_l1", "aft", "v4_p", c_v4_p, lambda: LandmarkAFT("logistic", 1.0, 99.0))
eval_save("v4_aft_log_5view", "aft", "v4_p5v", c_v4_p, lambda: LandmarkAFT("logistic", 1.0, 99.0), five_view=True)
eval_save("v4s_aft_log_probit", "aft", "v4s_p", c_v4s_p, lambda: LandmarkAFT("logistic", 0.5, 99.0))
eval_save("v4s_aft_log_std", "aft", "v4s_s", c_v4s_s, lambda: LandmarkAFT("logistic", 0.5, 99.0))
eval_save("v4su_aft_log_probit", "aft", "v4su_p", c_v4su_p, lambda: LandmarkAFT("logistic", 0.5, 99.0))
eval_save("und_aft_log_probit", "aft", "und_p", c_und_p, lambda: LandmarkAFT("logistic", 1.0, 99.0))
eval_save("und_aft_log_5view", "aft", "und_p5v", c_und_p, lambda: LandmarkAFT("logistic", 1.0, 99.0), five_view=True)
eval_save("v4_aft_norm_probit", "aft", "v4_p", c_v4_p, lambda: LandmarkAFT("normal", 1.0, 0.0))

# PolyPairs quadratic interaction kernel sweep!
for nm, c_obj, q, gp, l2v, fv in [
    ("v4_poly_q03_g0_l02", c_v4_p, 0.30, 0.0, 0.02, False),
    ("v4_poly_q03_g05_l02", c_v4_p, 0.30, 0.5, 0.02, False),
    ("v4_poly_q03_g0_l05", c_v4_p, 0.30, 0.0, 0.05, False),
    ("v4_poly_q00_g0_l02", c_v4_p, 0.00, 0.0, 0.02, False),
    ("v4_poly_q03_g05_5view", c_v4_p, 0.30, 0.5, 0.05, True),
    ("v4s_poly_q03_g0_l02", c_v4s_p, 0.30, 0.0, 0.02, False),
    ("v4s_poly_q03_g05_l04", c_v4s_p, 0.30, 0.5, 0.04, False),
    ("und_poly_q03_g0_l02", c_und_p, 0.30, 0.0, 0.02, False),
    ("und_poly_q03_g05_5view", c_und_p, 0.30, 0.5, 0.05, True),
    ("v4su_poly_q03_g0_l04", c_v4su_p, 0.30, 0.0, 0.04, False),
]:
    eval_save(nm, "poly_pair", "probit", c_obj, lambda q_=q, g_=gp, l_=l2v: PolyPairsKernel(q_, g_, l_), five_view=fv)

# SplinePairs smooth nonlinear curves
eval_save("v4_spline_l04", "spline", "v4_p", c_v4_p, lambda ci: SplinePairsModel(ci, 4, 3, 0.04), use_cidx=True)
eval_save("v4_spline_l10", "spline", "v4_p", c_v4_p, lambda ci: SplinePairsModel(ci, 4, 3, 0.10), use_cidx=True)
eval_save("und_spline_l08_5view", "spline", "und_p5v", c_und_p, lambda ci: SplinePairsModel(ci, 4, 3, 0.08), use_cidx=True, five_view=True)

# CoxPH + SmoothConcordance + DeepAFT + CatBoostAFT + LGBMAFT on v4 & undated
eval_save("v4_ridge_cox_p", "lin_cox", "v4_p", c_v4_p, lambda: RidgeCoxPH(l2=3.0))
eval_save("v4s_ridge_cox_p", "lin_cox", "v4s_p", c_v4s_p, lambda: RidgeCoxPH(l2=2.0))
eval_save("und_ridge_cox_p", "lin_cox", "und_p", c_und_p, lambda: RidgeCoxPH(l2=3.0))
eval_save("v4_enet_cox_p", "enet", "v4_p", c_v4_p, lambda: ElasticNetCoxPH(l1=0.02, l2=0.3, max_iter=150, tol=1e-4))
eval_save("v4_deepaft", "nn_aft", "v4_p", c_v4_p, lambda: DeepAFTMLP(99.0, (32,), 0.6, 2.5e-3, 0.25, 100, (42,43,44,45,46)))
eval_save("v4s_deepaft", "nn_aft", "v4s_p", c_v4s_p, lambda: DeepAFTMLP(99.0, (32,), 0.6, 2.5e-3, 0.25, 100, (42,43,44,45,46)))
eval_save("und_deepaft", "nn_aft", "und_p", c_und_p, lambda: DeepAFTMLP(99.0, (32,), 0.6, 2.5e-3, 0.25, 100, (42,43,44,45,46)))
eval_save("v4_cat_aft_d2", "cat_aft", "v4_nan", c_v4_nan, lambda s: CatBoostAFT(params={"iterations":420,"learning_rate":0.025,"depth":2,"l2_leaf_reg":50.0,"random_strength":2.5,"subsample":0.75,"random_seed":s}, dist="Normal", scale=1.0), seeds=(42,43,44,45))
eval_save("und_cat_aft_d2", "cat_aft", "und_nan", c_und_nan, lambda s: CatBoostAFT(params={"iterations":420,"learning_rate":0.025,"depth":2,"l2_leaf_reg":50.0,"random_strength":2.5,"subsample":0.75,"random_seed":s}, dist="Normal", scale=1.0), seeds=(42,43,44,45))
eval_save("v4_lgb_aft_d1", "lgb_aft", "v4_nan", c_v4_nan, lambda s: LGBMAFTLogistic(1.0, {"seed":s}, 320), seeds=(42,43,44))
eval_save("und_lgb_aft_d1", "lgb_aft", "und_nan", c_und_nan, lambda s: LGBMAFTLogistic(1.0, {"seed":s}, 320), seeds=(42,43,44))

print("\n=== 2) V3 REFERENCE MODELS (DIRECT APPLES-TO-APPLES VS B4=0.65142) ===", flush=True)
eval_save("v3_aft_log_cnt", "aft", "v3_cnt", c_v3_cnt, lambda: LandmarkAFT("logistic", 0.5, 99.0))
eval_save("v3_aft_log_rich", "aft", "v3_rich", c_v3_rich, lambda: LandmarkAFT("logistic", 0.75, 99.0))
eval_save("v3_smooth_c_cnt", "rank_c", "v3_cnt", c_v3_cnt, lambda: SmoothConcordanceLinear(l2=1.0, tau=1.0))
eval_save("v3_enet_meddra", "enet", "v3_med", c_v3_med, lambda: ElasticNetCoxPH(l1=0.04, l2=0.3, max_iter=150, tol=1e-4))
eval_save("v3_deepaft_cnt", "nn_aft", "v3_cnt", c_v3_cnt, lambda: DeepAFTMLP(0.0, (32,), 0.6, 2.5e-3, 0.2, 100, (42,43,44,45,46)))
eval_save("v3_cat_aft_d2", "cat_aft", "v3_cnt", make_cache(X_v3_cnt_tr, X_v3_cnt_te, "nan"), lambda s: CatBoostAFT(params={"iterations":400,"learning_rate":0.025,"depth":2,"l2_leaf_reg":50.0,"random_strength":2.5,"subsample":0.75,"random_seed":s}, dist="Normal", scale=1.0), seeds=(42,43,44,45))
eval_save("v3_lgb_aft_d1", "lgb_aft", "v3_cln", make_cache(X_v3_clean_tr, X_v3_clean_te, "nan"), lambda s: LGBMAFTLogistic(1.0, {"seed":s}, 320), seeds=(42,43,44))
eval_save("v3_et_disc_cnt", "et_disc", "v3_cnt", c_v3_cnt, lambda: ExtraTreesDiscreteSurvival(10, 400, 60, 0.25))

# === 3) COMPARE TOP MODELS & ENSEMBLES (ORDINARY CV + TRIAL-PROXY CV!) ===
registry.sort(key=lambda x: -x["cv"])
print("\n=== TOP 15 SINGLE MODELS (BY 5x5 CV) ===", flush=True)
for r in registry[:15]:
    print(f"  {r['name']:32s} | CV={r['cv']:.5f} | Pool={r['pooled']:.5f} | TProxy={r['trial_proxy_cv']:.5f}", flush=True)

def z(a): return (a - a.mean()) / max(a.std(), 1e-8)

b4_pairs = [("v3_aft_log_cnt",0.25),("v3_aft_log_rich",0.20),("v3_smooth_c_cnt",0.12),("v3_enet_meddra",0.08),
            ("v3_deepaft_cnt",0.12),("v3_cat_aft_d2",0.13),("v3_lgb_aft_d1",0.05),("v3_et_disc_cnt",0.05)]

def make_oof(pairs):
    oof = np.zeros((n_rep, n_tr))
    tot = sum(w for _, w in pairs)
    for r in range(n_rep):
        for nm, w in pairs:
            oof[r] += (w / tot) * z(oof_store[nm][r])
    return oof

b4_oof = make_oof(b4_pairs)
b4_mean = b4_oof.mean(axis=0)

def eval_blend(label, pairs):
    oof = make_oof(pairs)
    ev = evaluate_repeated_oof(train_df, oof)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    pb = paired_bootstrap_compare(t_all, e_all, oof.mean(axis=0), b4_mean, frac=0.65, n_boot=2000, seed=42)
    print(f"  {label:30s} | CV={ev['mean_repeat_cv']:.5f} | Pool={ev['pooled_avg_oof_cv']:.5f} | TProxy={tp:.5f} | d_B4={pb['mean_diff']:+.5f} P(>B4)={pb['prob_a_better']:.3f}", flush=True)
    return {"label": label, "pairs": pairs, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "trial_proxy_cv": tp, "pb_vs_b4": pb}

print("\n=== ENSEMBLE COMPARISON VS B4_REF ===", flush=True)
top_poly = max([r for r in registry if r["family"] == "poly_pair"], key=lambda x: x["cv"])["name"]
top_poly_und = max([r for r in registry if r["family"] == "poly_pair" and r["name"].startswith(("und_", "v4su_"))], key=lambda x: x["cv"])["name"]
top_spline = max([r for r in registry if r["family"] == "spline"], key=lambda x: x["cv"])["name"]
top_v4_aft = max([r for r in registry if r["family"] == "aft" and r["name"].startswith("v4")], key=lambda x: x["cv"])["name"]
top_und_aft = max([r for r in registry if r["family"] == "aft" and r["name"].startswith(("und_", "v4su_"))], key=lambda x: x["cv"])["name"]
print("Picked top:", {"poly": top_poly, "poly_und": top_poly_und, "spline": top_spline, "v4_aft": top_v4_aft, "und_aft": top_und_aft}, flush=True)

blends = [
    eval_blend("B4_v3_ref", b4_pairs),
    eval_blend("V4_all_new_div", [
        (top_v4_aft, 0.25), (top_poly, 0.22), (top_spline, 0.13),
        ("v4_ridge_cox_p", 0.08), ("v4_deepaft", 0.12), ("v4_cat_aft_d2", 0.12), ("v4_lgb_aft_d1", 0.08),
    ]),
    eval_blend("V4_plus_B4_hybrid", [
        (top_v4_aft, 0.18), (top_poly, 0.18), (top_spline, 0.10),
        ("v3_aft_log_cnt", 0.14), ("v3_aft_log_rich", 0.10), ("v3_enet_meddra", 0.07),
        ("v4_deepaft", 0.08), ("v4_cat_aft_d2", 0.09), ("v3_et_disc_cnt", 0.06),
    ]),
    eval_blend("V4_trial_safe_undated_5v", [
        ("und_aft_log_5view", 0.25), ("v4_aft_log_5view", 0.15),
        ("und_poly_q03_g05_5view", 0.22), ("und_spline_l08_5view", 0.13),
        ("und_deepaft", 0.10), ("und_cat_aft_d2", 0.10), ("und_lgb_aft_d1", 0.05),
    ]),
    eval_blend("V4_undated_plus_slim", [
        (top_und_aft, 0.25), (top_poly_und, 0.22), ("und_spline_l08_5view", 0.13),
        ("und_ridge_cox_p", 0.10), ("und_deepaft", 0.10), ("und_cat_aft_d2", 0.12), ("und_lgb_aft_d1", 0.08),
    ]),
    eval_blend("V4_mega_poly_aft_med", [
        (top_v4_aft, 0.20), ("v4s_aft_log_probit", 0.12), (top_poly, 0.18), ("v4_poly_q03_g05_5view", 0.10),
        (top_spline, 0.08), ("v3_enet_meddra", 0.07),
        ("v4_deepaft", 0.09), ("v4_cat_aft_d2", 0.10), ("v3_et_disc_cnt", 0.06),
    ]),
    eval_blend("V4_poly_plus_aft_50_50", [(top_v4_aft, 0.40), (top_poly, 0.35), (top_spline, 0.15), ("v3_enet_meddra", 0.10)]),
]

# Export best Registry/Overall blend AND best Trial-Safe (5-view undated) blend, routed by STUDYTYPE!
best_reg = max([b for b in blends if "trial_safe" not in b["label"]], key=lambda x: x["cv"])
best_tri = max([b for b in blends if "trial_safe" in b["label"] or "undated" in b["label"]], key=lambda x: (x["trial_proxy_cv"] + x["cv"]) * 0.5)

print(f"\nBEST OVERALL / REGISTRY: {best_reg['label']} CV={best_reg['cv']:.5f} Pool={best_reg['pooled']:.5f} TProxy={best_reg['trial_proxy_cv']:.5f} P(>B4)={best_reg['pb_vs_b4']['prob_a_better']:.3f}", flush=True)
print(f"BEST TRIAL-SAFE (5view): {best_tri['label']} CV={best_tri['cv']:.5f} Pool={best_tri['pooled']:.5f} TProxy={best_tri['trial_proxy_cv']:.5f}", flush=True)

def score_blend_test(b):
    pred = np.zeros(n_te, dtype=np.float64)
    tot = sum(w for _, w in b["pairs"])
    for nm, w in b["pairs"]:
        om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
        pred += (w / tot) * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))
    return pred

pred_reg = score_blend_test(best_reg)
pred_tri = score_blend_test(best_tri)
# Study-aware routing: STUDYTYPE=1 uses 5-view undated trial-safe blend; STUDYTYPE=2 uses best overall blend!
st_te = pd.to_numeric(test_df["STUDYTYPE"], errors="coerce").to_numpy() if "STUDYTYPE" in test_df.columns else np.full(n_te, 2.0)
pred_routed = np.where(st_te == 1.0, pred_tri, pred_reg)

# Save all three cleanly (default submission.csv = study-routed best!)
sub_routed = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred_routed})
sub_reg = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred_reg})
sub_tri = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred_tri})
sub_routed.to_csv("submission.csv", index=False)
sub_reg.to_csv("submission_best_overall.csv", index=False)
sub_tri.to_csv("submission_trial_safe.csv", index=False)
print("Val routed:", validate_submission(sub_routed, test_df, allow_constant_small=(n_te <= 5)), flush=True)
print("Val overall:", validate_submission(sub_reg, test_df, allow_constant_small=(n_te <= 5)), flush=True)

Path("v4_report.json").write_text(json.dumps({"registry": registry, "blends": blends, "best_reg": best_reg, "best_tri": best_tri}, indent=2), encoding="utf-8")
np.savez_compressed("oof_v4.npz", **oof_store)
np.savez_compressed("test_v4.npz", **test_store)
print("V4 COMPLETE & SAVED.", flush=True)
'''

    nb = {
        "cells": [_md("# Novartis Breast Cancer — v4 (ProbitScale + Fade Recency + PolyPairs + SplinePairs + LandmarkAFT + 5-View Undated Trial Routing)", "v4_intro"), *mod_cells, _code(runner, "v4_run")],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_v4_kaggle.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-v4-multidomain",
        "title": "novartis-bc-v4-multidomain",
        "code_file": "novartis_v4_kaggle.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["novartis-breastcancer"],
        "kernel_sources": [],
        "model_sources": [],
    }
    (NB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return nb_path


if __name__ == "__main__":
    print("Generated:", build())
