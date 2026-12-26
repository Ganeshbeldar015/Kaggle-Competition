"""Build v7 Kaggle GPU notebook combining our v6 champions (0.65456 CV, 0.70 LB)
with offline pretrained TabPFN v2 (martingale, KM-logt, RMST pseudo-obs, multi-horizon classifier)
and SurvivalPFN v0.1 (SHA-256 verified) on compact + undated + 2-window landmark views.

Uses Kaggle T4 GPU, Internet OFF, zero LB-probed negative weights.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_step8_v3_kaggle import _code, _md, _strip

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_v7_tabpfn"


def build() -> Path:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    modules = [
        SRC_DIR / "metric.py",
        SRC_DIR / "cv.py",
        SRC_DIR / "features.py",
        SRC_DIR / "models" / "cox.py",
        SRC_DIR / "models" / "aft_v2.py",
        SRC_DIR / "models" / "rmst_pseudo.py",
        SRC_DIR / "validate_submission.py",
    ]
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"v7m_{i}") for i, p in enumerate(modules)]

    v4_src = (SRC_DIR / "build_v4_kaggle.py").read_text(encoding="utf-8")
    shared_v4 = v4_src[v4_src.index("# === 1) v4 DOMAIN FEATURE TABLE"):v4_src.index("class DeepAFTMLP:")]

    install_cell = r'''
import glob, hashlib, os, pathlib, subprocess, sys, torch

print("CUDA available:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

wheels = sorted(glob.glob("/kaggle/input/**/*.whl", recursive=True))
print(f"Found {len(wheels)} offline wheels.", flush=True)
if wheels:
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *wheels],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        print("pip stderr:", res.stderr[-1000:], flush=True)
        # Try installing individually so one incompatible wheel cannot block tabpfn
        for w in wheels:
            if "tabpfn" in os.path.basename(w).lower() or "einops" in os.path.basename(w).lower() or "eval_type" in os.path.basename(w).lower():
                r2 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", w], capture_output=True, text=True)
                print("  whl", os.path.basename(w), "rc=", r2.returncode, flush=True)

def find_ckpt(kind):
    hits = sorted(glob.glob(f"/kaggle/input/**/tabpfn-v2-{kind}.ckpt", recursive=True))
    return hits[0] if hits else None

CKPT_REG = find_ckpt("regressor")
CKPT_CLF = find_ckpt("classifier")
SPFN_W = sorted(glob.glob("/kaggle/input/**/survivalpfn_v0.1.pt", recursive=True))
SPFN_PY = sorted(glob.glob("/kaggle/input/**/survival_estimator.py", recursive=True))
print("CKPT_REG:", CKPT_REG, flush=True)
print("CKPT_CLF:", CKPT_CLF, flush=True)
print("SPFN_W:", SPFN_W, flush=True)
print("SPFN_PY:", SPFN_PY, flush=True)
try:
    import tabpfn
    print("tabpfn imported:", getattr(tabpfn, "__version__", "unknown"), flush=True)
except Exception as ex:
    print("tabpfn import FAILED:", repr(ex), flush=True)
'''

    preamble = r'''
import json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import Ridge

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
splits = get_repeated_folds(train_df, n_splits=5, n_repeats=5, seed=42)
t_all = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
e_all = train_df["PROGRESS"].to_numpy(dtype=np.int64)
n_rep, n_tr, n_te = len(splits), len(train_df), len(test_df)

uid_tr = pd.Index(train_df["USUBJID"].values)
complete_mask = np.ones(n_tr, dtype=bool)
for tb in ("ECOG", "VS", "ECG", "QS1", "QS2"):
    complete_mask &= np.asarray(uid_tr.isin(train_subs[tb]["USUBJID"]), dtype=bool)
print(f"train={train_df.shape}, test={test_df.shape}, Trial-proxy={complete_mask.sum()}/{n_tr}", flush=True)
'''

    tail = r'''
# === Survival regression targets (fit strictly on training fold!) ===
def km_curve(T, E):
    ut = np.unique(T)
    d = np.array([E[T == t].sum() for t in ut], dtype=np.float64)
    n = np.array([(T >= t).sum() for t in ut], dtype=np.float64)
    return ut, np.cumprod(1.0 - d / np.maximum(n, 1.0))

def tgt_martingale(T, E):
    # Nelson-Aalen cumulative hazard H_0(T_i); martingale residual = E_i - H_0(T_i) (higher = earlier event = higher risk)
    ut = np.unique(T)
    d = np.array([E[T == t].sum() for t in ut], dtype=np.float64)
    n = np.array([(T >= t).sum() for t in ut], dtype=np.float64)
    H = np.cumsum(d / np.maximum(n, 1.0))
    return E.astype(np.float64) - H[np.searchsorted(ut, T)]

def tgt_km_logt_neg(T, E):
    u = np.maximum(T - 99.0, 1.0)
    ut, S = km_curve(u, E)
    pm = -np.diff(np.r_[1.0, S])
    lt = np.log(ut)
    y = np.log(u).copy()
    tail_s, lmax = float(S[-1]), float(np.log(ut[-1] * 1.5))
    for i in np.where(E == 0)[0]:
        k = ut > u[i]
        w = float(pm[k].sum()) + tail_s
        y[i] = (float((pm[k] * lt[k]).sum()) + tail_s * lmax) / w if w > 0 else lmax
    return -y

def rank01(x):
    return (rankdata(x, method="average") - 0.5) / len(x)

# === Two-window landmark feature builder ([-45..14] & [56..99] -> robust to visit frequency!) ===
def build_landmark_2win(df, subs):
    uids = pd.Index(df["USUBJID"].values, name="USUBJID")
    b = df.set_axis(uids, axis=0)
    out = pd.DataFrame(index=uids)
    for c in ("AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC", "HISTGRAD", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3"):
        out[c] = _safe_num(b[c])
    st_day = pd.to_numeric(b["STAGEINITDAY"], errors="coerce").clip(upper=0.0)
    is_dn = (out["STAGEINIT"] == 8).astype(float)
    is_rec = (out["STAGEINIT"].notna() & (out["STAGEINIT"] < 8)).astype(float)
    dx_days = (-st_day).clip(lower=0.0)
    out["denovo"] = is_dn
    out["rec_logdx"] = is_rec * np.log1p(dx_days)
    out["rec_fade_365"] = is_rec * _fade(dx_days, 365.25)
    out["stagebsl_lt8"] = (out["STAGEBSL"].notna() & (out["STAGEBSL"] < 8)).astype(float)
    for k in range(1, 7):
        out[f"METALOC{k}"] = pd.to_numeric(b[f"METALOC{k}"], errors="coerce").fillna(0.0)
    out["nmeta"] = out[[f"METALOC{k}" for k in range(1, 7)]].sum(axis=1)
    out["liver_or_brain"] = ((out["METALOC4"] == 1) | (out["METALOC3"] == 1)).astype(float)
    out["bone_only"] = ((out["METALOC2"] == 1) & (out["nmeta"] == 1)).astype(float)
    # Prior therapy summaries (no raw record counts except binary/fade)
    pm = subs.get("PriorMED", pd.DataFrame(columns=["USUBJID"])).copy()
    if len(pm):
        for c in ("PTMEDSTARTDAY", "PTMEDENDDAY"): pm[c] = pd.to_numeric(pm[c], errors="coerce").clip(upper=99.0)
        for c in ("PTMEDSET", "PTMEDBRESP", "PTMEDREAS"): pm[c] = _safe_num(pm[c])
        g = pm.sort_values(["USUBJID", "PTMEDSTARTDAY"]).groupby("USUBJID")
        out["pm_has"] = uids.isin(pm["USUBJID"]).astype(float)
        out["pm_fs_365"] = _fade(-g["PTMEDSTARTDAY"].max().reindex(uids), 365.25)
        out["pm_fe_365"] = _fade(-g["PTMEDENDDAY"].max().reindex(uids), 365.25)
        out["pm_set_max"] = g["PTMEDSET"].max().reindex(uids)
        out["pm_reas1"] = pm.assign(_f=(pm["PTMEDREAS"]==1).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
        out["pm_bresp_poor"] = pm.assign(_f=pm["PTMEDBRESP"].isin([2,4]).astype(float)).groupby("USUBJID")["_f"].max().reindex(uids).fillna(0.0)
    else:
        for c in ("pm_has","pm_fs_365","pm_fe_365","pm_reas1","pm_bresp_poor"): out[c] = 0.0
        out["pm_set_max"] = np.nan
    ps = subs.get("PriorSUR", pd.DataFrame(columns=["USUBJID"])).copy()
    if len(ps):
        ps["SURGERYDAY"] = pd.to_numeric(ps["SURGERYDAY"], errors="coerce").clip(upper=99.0)
        out["ps_has"] = uids.isin(ps["USUBJID"]).astype(float)
        out["ps_fade_730"] = _fade(-ps.groupby("USUBJID")["SURGERYDAY"].max().reindex(uids), 730.5)
    else:
        out["ps_has"] = 0.0; out["ps_fade_730"] = 0.0
    pr = subs.get("PriorRAD", pd.DataFrame(columns=["USUBJID"])).copy()
    if len(pr):
        pr["RADIOENDDAY"] = pd.to_numeric(pr["RADIOENDDAY"], errors="coerce").clip(upper=99.0)
        out["pr_fe_730"] = _fade(-pr.groupby("USUBJID")["RADIOENDDAY"].max().reindex(uids), 730.5)
    else:
        out["pr_fe_730"] = 0.0

    def win_med(tbl, dcol, cols, pref):
        t = subs.get(tbl, pd.DataFrame(columns=["USUBJID"]))
        if len(t) == 0 or dcol not in t.columns:
            for c in cols:
                out[f"{pref}_{c}_w0"] = np.nan; out[f"{pref}_{c}_w1"] = np.nan; out[f"{pref}_{c}_dw"] = np.nan
            return
        t = t.copy(); t[dcol] = pd.to_numeric(t[dcol], errors="coerce")
        if tbl == "ECG": t = _clean_ecg(t)
        w0 = t[(t[dcol] >= -45) & (t[dcol] <= 14)]
        w1 = t[(t[dcol] >= 56) & (t[dcol] <= 99)]
        for c in cols:
            if c not in t.columns: continue
            w0v = pd.to_numeric(w0[c], errors="coerce").groupby(w0["USUBJID"]).median().reindex(uids) if len(w0) else pd.Series(np.nan, index=uids)
            w1v = pd.to_numeric(w1[c], errors="coerce").groupby(w1["USUBJID"]).median().reindex(uids) if len(w1) else pd.Series(np.nan, index=uids)
            out[f"{pref}_{c}_w0"] = w0v; out[f"{pref}_{c}_w1"] = w1v; out[f"{pref}_{c}_dw"] = w1v - w0v

    win_med("ECOG", "ECOGDAY", ["ECOG"], "ec")
    win_med("VS", "VSTESTDAY", ["HRTRATE", "SYSBP", "DIABP", "WEIGHT"], "vs")
    win_med("ECG", "ECGDAY", ["QTCFTIME_CALC", "EGHEARTRAT"], "eg")
    win_med("QS1", "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], "q1")
    win_med("QS2", "QSDAY", ["SCORE4", "SCORE5"], "q2")
    return out.replace([np.inf, -np.inf], np.nan)

# === Build views ===
drop_tabs = (("VS", 2.0), ("ECG", 1.0), ("QS1", 1.0), ("QS2", 1.0))
X_v4_tr, X_v4_te = build_v4_domain(train_df, train_subs), build_v4_domain(test_df, test_subs)
X_und_tr, X_und_te = drop_undated(X_v4_tr), drop_undated(X_v4_te)
X_und_dtr = {tb: drop_undated(build_v4_domain(train_df, drop_visit_table(train_subs, tb))) for tb, _ in drop_tabs}
X_und_dte = {tb: drop_undated(build_v4_domain(test_df, drop_visit_table(test_subs, tb))) for tb, _ in drop_tabs}

cfg_cnt = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True)
X_v3_cnt_tr, X_v3_cnt_te = build_features(train_df, train_subs, cfg_cnt), build_features(test_df, test_subs, cfg_cnt)

X_lm_tr, X_lm_te = build_landmark_2win(train_df, train_subs), build_landmark_2win(test_df, test_subs)

# Compact ~60 high-SNR clinical columns for TabPFN v2 (well under 100-col pretraining sweet spot!)
COMPACT_COLS = [
    "age", "age_2", "age_elderly", "meno", "stageinit", "denovo", "stagebsl_lt8", "recurrent",
    "rec_logdx_c5y", "rec_fade_365", "rec_short_dfi_2y", "meta", "loc", "metaloc2", "metaloc3", "metaloc4",
    "nmeta", "liver_or_brain", "bone_only", "rec1", "rec2", "rec3", "pr_neg", "er_neg", "grade", "high_grade",
    "ther1", "ther2", "ae_rib1", "ae_rib2", "LOG_SAECOUNT", "LOG_CTCCOUNT", "LOG_CMCOUNT",
    "pm_has", "pm_fs_365", "pm_fs_730", "pm_fe_365", "pm_set_last", "pm_reas_prog", "pm_reas_2",
    "pm_bresp2", "pm_bresp4", "pm_bresp_poor", "pm_total_dur", "pm_dur_last", "pm_cls2_fade", "pm_set3_fade",
    "pr_fe_730", "ps_has", "ps_fade_730", "prior_max_rec",
    "e_ECOG_first", "e_ECOG_last", "e_ECOG_max", "e_dmax", "e_worse", "e_wlate",
    "v_SYSBP_mean", "v_bmi_mean", "v_wpct_last", "fused_hr_mean", "fused_shock_mean",
    "q_reserve_mean", "q_reserve_delta", "g_QTCFTIME_CALC_mean",
    "liver_x_grade", "liver_and_multi", "fulv_x_liver",
]
COMPACT_COLS = [c for c in COMPACT_COLS if c in X_v4_tr.columns]
COMPACT_UND = [c for c in COMPACT_COLS if not _UNDATED_RE.match(c)]
print(f"Views: compact={len(COMPACT_COLS)}, compact_und={len(COMPACT_UND)}, landmark_2win={X_lm_tr.shape[1]}, und={X_und_tr.shape[1]}", flush=True)

def make_cache(Xtr_df, Xte_df, mode="std", dtr_map=None, dte_map=None):
    cache = []
    for rep in splits:
        rc = []
        for ti, vi in rep:
            if mode == "probit": p = ProbitScaler().fit(Xtr_df.iloc[ti])
            elif mode == "nan": p = FoldPreprocessor(scale=False, impute=False).fit(Xtr_df.iloc[ti])
            else: p = FoldPreprocessor(scale=True, impute=True).fit(Xtr_df.iloc[ti])
            dtr = {tb: p.transform(dtr_map[tb].iloc[vi]) for tb, _ in drop_tabs} if dtr_map else None
            dte = {tb: p.transform(dte_map[tb]) for tb, _ in drop_tabs} if dte_map else None
            rc.append((ti, vi, p.transform(Xtr_df.iloc[ti]), p.transform(Xtr_df.iloc[vi]), p.transform(Xte_df), dtr, dte))
        cache.append(rc)
    return cache

c_und_p = make_cache(X_und_tr, X_und_te, "probit", X_und_dtr, X_und_dte)
c_v3_cnt = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "std")
c_cmp_nan = make_cache(X_v4_tr[COMPACT_COLS], X_v4_te[COMPACT_COLS], "nan")
c_cmpu_nan = make_cache(X_v4_tr[COMPACT_UND], X_v4_te[COMPACT_UND], "nan")
c_lm_nan = make_cache(X_lm_tr, X_lm_te, "nan")
c_lm_p = make_cache(X_lm_tr, X_lm_te, "probit")

oof_store, test_store, registry = {}, {}, []

def eval_store(name, fam, view, oof, tep, dt):
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(tep)), f"NaN in {name}"
    ev = evaluate_repeated_oof(train_df, oof)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    meta = {"name": name, "family": fam, "view": view, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "sec": round(dt, 1)}
    registry.append(meta); oof_store[name] = oof; test_store[name] = tep
    print(f"{name:28s} | {view:8s} | CV={meta['cv']:.5f} (std={meta['std']:.4f}) | Pool={meta['pooled']:.5f} | TProxy={tp:.5f} | {dt:5.1f}s", flush=True)

# === 1) OUR V6 CHAMPIONS (exact baseline inside v7!) ===
print("\n=== 1) V6 CHAMPION BASELINES ===", flush=True)
def run_classic(name, fam, view, cache, builder, five_view=False):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte, dtr, dte in rc:
            m = builder().fit(Xtr, t_all[ti], e_all[ti])
            pv, pt = m.predict(Xva), m.predict(Xte)
            if five_view and dtr is not None:
                pvs, pts = 5.0 * pv, 5.0 * pt
                for tb, wt in drop_tabs:
                    pvs += wt * m.predict(dtr[tb]); pts += wt * m.predict(dte[tb])
                pv, pt = pvs / 10.0, pts / 10.0
            oof[r, vi] = pv; tf.append(pt)
        tep[r] = np.mean(tf, axis=0)
    eval_store(name, fam, view, oof, tep, time.perf_counter() - t0)

run_classic("und_aft_5v_l1.5", "aft", "und_p5v", c_und_p, lambda: LandmarkAFT("logistic", 1.5, 99.0), five_view=True)
run_classic("und_poly_5v_l0.015", "poly", "und_p5v", c_und_p, lambda: PolyPairsKernel(0.30, 0.0, 0.015), five_view=True)
run_classic("v3_aft_log_cnt", "aft", "v3_cnt", c_v3_cnt, lambda: LandmarkAFT("logistic", 0.5, 99.0))
run_classic("lm_aft_log_l1.0", "aft", "lm_p", c_lm_p, lambda: LandmarkAFT("logistic", 1.0, 99.0))
run_classic("lm_poly_l0.02", "poly", "lm_p", c_lm_p, lambda: PolyPairsKernel(0.30, 0.0, 0.02))

t0 = time.perf_counter()
oof_r = np.zeros((n_rep, n_tr)); tep_r = np.zeros((n_rep, n_te))
for r, rc in enumerate(c_v3_cnt):
    tf = []
    for ti, vi, Xtr, Xva, Xte, _, _ in rc:
        pvh, pth = [], []
        for tau in (365.0, 730.0, 1095.0):
            zy = compute_rmst_pseudo_obs(t_all[ti], e_all[ti], tau, time_shift=99.0)
            zy = (zy - float(zy.mean())) / max(float(zy.std()), 1e-8)
            reg = Ridge(alpha=400.0).fit(Xtr, zy)
            pvh.append(-reg.predict(Xva)); pth.append(-reg.predict(Xte))
        oof_r[r, vi] = np.mean(pvh, axis=0); tf.append(np.mean(pth, axis=0))
    tep_r[r] = np.mean(tf, axis=0)
eval_store("rmst_ridge_v3cnt", "rmst", "v3_cnt", oof_r, tep_r, time.perf_counter() - t0)

# === 2) OFFLINE PRETRAINED TABPFN v2 (GPU T4) ===
print("\n=== 2) TABPFN v2 SURVIVAL FOUNDATION MODELS ===", flush=True)
tabpfn_ok = False
try:
    from tabpfn import TabPFNRegressor, TabPFNClassifier
    from tabpfn.constants import ModelVersion
    tabpfn_ok = (CKPT_REG is not None and CKPT_CLF is not None)
except Exception as ex:
    print("TabPFN unavailable:", repr(ex), flush=True)

def run_tabpfn_reg(name, view, cache, target_fn, n_est=4):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte, _, _ in rc:
            y = target_fn(t_all[ti], e_all[ti]).astype(np.float32)
            m = TabPFNRegressor.create_default_for_version(
                ModelVersion.V2, model_path=CKPT_REG, device=DEVICE,
                n_estimators=n_est, random_state=42 + r, ignore_pretraining_limits=True,
            )
            m.fit(Xtr.astype(np.float32), y)
            oof[r, vi] = m.predict(Xva.astype(np.float32)).astype(np.float64)
            tf.append(m.predict(Xte.astype(np.float32)).astype(np.float64))
        tep[r] = np.mean(tf, axis=0)
    eval_store(name, "tabpfn_r", view, oof, tep, time.perf_counter() - t0)

def run_tabpfn_clf(name, view, cache, horizons=(250.0, 400.0, 600.0, 900.0), n_est=4):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte, _, _ in rc:
            Xtr32, Xva32, Xte32 = Xtr.astype(np.float32), Xva.astype(np.float32), Xte.astype(np.float32)
            Ttr, Etr = t_all[ti], e_all[ti]
            pv_h, pt_h = [], []
            for h in horizons:
                keep = (Ttr >= h) | (Etr == 1)
                yh = ((Ttr[keep] < h) & (Etr[keep] == 1)).astype(np.int64)
                m = TabPFNClassifier.create_default_for_version(
                    ModelVersion.V2, model_path=CKPT_CLF, device=DEVICE,
                    n_estimators=n_est, random_state=42 + r, ignore_pretraining_limits=True,
                )
                m.fit(Xtr32[keep], yh)
                pv_h.append(m.predict_proba(Xva32)[:, 1].astype(np.float64))
                pt_h.append(m.predict_proba(Xte32)[:, 1].astype(np.float64))
            oof[r, vi] = np.mean(pv_h, axis=0)
            tf.append(np.mean(pt_h, axis=0))
        tep[r] = np.mean(tf, axis=0)
    eval_store(name, "tabpfn_c", view, oof, tep, time.perf_counter() - t0)

if tabpfn_ok:
    def rmst_neg(T, E):
        z1 = -compute_rmst_pseudo_obs(T, E, 730.0, 99.0)
        z2 = -compute_rmst_pseudo_obs(T, E, 1095.0, 99.0)
        return 0.5 * ((z1 - z1.mean()) / max(z1.std(), 1e-8) + (z2 - z2.mean()) / max(z2.std(), 1e-8))
    run_tabpfn_reg("tabpfn_mart_cmp", "cmp_nan", c_cmp_nan, tgt_martingale, n_est=4)
    run_tabpfn_reg("tabpfn_mart_und", "cmpu_nan", c_cmpu_nan, tgt_martingale, n_est=4)
    run_tabpfn_reg("tabpfn_logt_und", "cmpu_nan", c_cmpu_nan, tgt_km_logt_neg, n_est=4)
    run_tabpfn_reg("tabpfn_rmst_und", "cmpu_nan", c_cmpu_nan, rmst_neg, n_est=4)
    run_tabpfn_reg("tabpfn_mart_lm", "lm_nan", c_lm_nan, tgt_martingale, n_est=4)
    run_tabpfn_clf("tabpfn_clf_cmp", "cmp_nan", c_cmp_nan, n_est=4)
    run_tabpfn_clf("tabpfn_clf_und", "cmpu_nan", c_cmpu_nan, n_est=4)
    run_tabpfn_clf("tabpfn_clf_lm", "lm_nan", c_lm_nan, n_est=4)
else:
    print("SKIPPED TabPFN block — check wheel/ckpt logs above.", flush=True)

# === 3) OFFLINE SURVIVALPFN v0.1 (SHA-256 verified) ===
print("\n=== 3) SURVIVALPFN v0.1 ===", flush=True)
SPFN_SHA = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
if SPFN_W and SPFN_PY:
    try:
        wpath = pathlib.Path(SPFN_W[0])
        assert hashlib.sha256(wpath.read_bytes()).hexdigest() == SPFN_SHA, "SurvivalPFN SHA mismatch!"
        sys.path.insert(0, str(pathlib.Path(SPFN_PY[0]).parent.parent))
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        from survivalpfn import SurvivalEstimator

        def run_spfn(name, view, cache):
            t0 = time.perf_counter()
            oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
            # Try CUDA first, fallback cleanly to CPU if library expects CPU
            dev = DEVICE
            try:
                _t = SurvivalEstimator(device=dev, model_path=str(wpath))
            except Exception:
                dev = "cpu"
            print(f"  Running {name} on device={dev}", flush=True)
            for r, rc in enumerate(cache):
                tf = []
                for ti, vi, Xtr, Xva, Xte, _, _ in rc:
                    torch.manual_seed(19 + r)
                    m = SurvivalEstimator(device=dev, model_path=str(wpath)).fit(
                        X=Xtr.astype(np.float32),
                        T=np.maximum(t_all[ti] - 99.0, 1.0).astype(np.float32),
                        delta=e_all[ti].astype(np.float32),
                    )
                    cv = m.predict_event_distribution(Xva.astype(np.float32))
                    ct = m.predict_event_distribution(Xte.astype(np.float32))
                    rv = 0.5 * rank01(-cv.median().detach().cpu().numpy()) + 0.5 * rank01(-cv.rmst().detach().cpu().numpy())
                    rt = 0.5 * rank01(-ct.median().detach().cpu().numpy()) + 0.5 * rank01(-ct.rmst().detach().cpu().numpy())
                    oof[r, vi] = rv; tf.append(rt)
                tep[r] = np.mean(tf, axis=0)
            eval_store(name, "spfn", view, oof, tep, time.perf_counter() - t0)

        run_spfn("spfn_lm", "lm_nan", c_lm_nan)
        run_spfn("spfn_cmpu", "cmpu_nan", c_cmpu_nan)
    except Exception as ex:
        print("SurvivalPFN failed:", repr(ex), flush=True)
else:
    print("SKIPPED SurvivalPFN — weights/py missing.", flush=True)

# === 4) COMPARE ALL SINGLE MODELS + BLENDS VS V6_4MODEL_RMST (0.65456 CV / 0.65615 Pool / 0.66848 TProxy) ===
registry.sort(key=lambda x: -x["cv"])
v6_pairs = [("und_aft_5v_l1.5", 0.37), ("und_poly_5v_l0.015", 0.23), ("v3_aft_log_cnt", 0.32), ("rmst_ridge_v3cnt", 0.08)]
def z(a): return (a - a.mean()) / max(a.std(), 1e-8)
def mix(pairs):
    o = np.zeros((n_rep, n_tr)); tot = sum(w for _, w in pairs)
    for r in range(n_rep):
        for nm, w in pairs: o[r] += (w / tot) * z(oof_store[nm][r])
    return o

v6_oof = mix(v6_pairs)
v6_mean = v6_oof.mean(axis=0)

print("\n=== LEADERBOARD & CORRELATION WITH V6 ===", flush=True)
for r in registry:
    cr = float(spearmanr(v6_mean, oof_store[r["name"]].mean(axis=0)).statistic)
    r["corr_v6"] = cr
    print(f"  {r['name']:28s} | {r['family']:8s} | CV={r['cv']:.5f} | Pool={r['pooled']:.5f} | TProxy={r['tproxy']:.5f} | corr_v6={cr:.3f}", flush=True)

def check_blend(label, pairs):
    pairs = [(n, w) for n, w in pairs if n in oof_store]
    if not pairs: return None
    o = mix(pairs)
    ev = evaluate_repeated_oof(train_df, o)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], o[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    pb = paired_bootstrap_compare(t_all, e_all, o.mean(axis=0), v6_mean, frac=0.65, n_boot=2000, seed=42)
    print(f"  {label:30s} | CV={ev['mean_repeat_cv']:.5f} | Pool={ev['pooled_avg_oof_cv']:.5f} | TProxy={tp:.5f} | d_v6={pb['mean_diff']:+.5f} P(>v6)={pb['prob_a_better']:.3f}", flush=True)
    return {"label": label, "pairs": pairs, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "pb_vs_v6": pb}

pfn_r = [r["name"] for r in registry if r["family"] == "tabpfn_r"]
pfn_c = [r["name"] for r in registry if r["family"] == "tabpfn_c"]
spfn_l = [r["name"] for r in registry if r["family"] == "spfn"]

print("\n=== V7 ENSEMBLES VS V6 (0.65456 CV / 0.66848 TProxy) ===", flush=True)
blends = [check_blend("V6_4model_rmst_ref", v6_pairs)]
if pfn_r:
    top_pr = pfn_r[0]
    blends.append(check_blend("V7_v6_plus_pfn_reg_10", v6_pairs + [(top_pr, 0.11)]))
    blends.append(check_blend("V7_v6_plus_pfn_reg_20", v6_pairs + [(top_pr, 0.25)]))
    blends.append(check_blend("V7_v6_plus_pfn_reg_30", v6_pairs + [(top_pr, 0.43)]))
if pfn_c:
    top_pc = pfn_c[0]
    blends.append(check_blend("V7_v6_plus_pfn_clf_15", v6_pairs + [(top_pc, 0.18)]))
if pfn_r and pfn_c:
    blends.append(check_blend("V7_v6_plus_pfn_both_20", v6_pairs + [(pfn_r[0], 0.15), (pfn_c[0], 0.10)]))
    blends.append(check_blend("V7_v6_plus_pfn_both_30", v6_pairs + [(pfn_r[0], 0.25), (pfn_c[0], 0.18)]))
if spfn_l:
    blends.append(check_blend("V7_v6_plus_spfn_10", v6_pairs + [(spfn_l[0], 0.11)]))
    blends.append(check_blend("V7_v6_plus_spfn_20", v6_pairs + [(spfn_l[0], 0.25)]))
if pfn_r and spfn_l:
    blends.append(check_blend("V7_grand_v6_tabpfn_spfn", v6_pairs + [(pfn_r[0], 0.18), (spfn_l[0], 0.10)] + ([(pfn_c[0], 0.10)] if pfn_c else [])))
    blends.append(check_blend("V7_trial_safe_und_pfn", [("und_aft_5v_l1.5", 0.30), ("und_poly_5v_l0.015", 0.20), ("lm_aft_log_l1.0", 0.15), (pfn_r[0], 0.20), (spfn_l[0], 0.15)]))

blends = [b for b in blends if b is not None]
winner = max(blends, key=lambda b: b["cv"])
print(f"\nWINNER: {winner['label']} | CV={winner['cv']:.5f} Pool={winner['pooled']:.5f} TProxy={winner['tproxy']:.5f} P(>v6)={winner['pb_vs_v6']['prob_a_better']:.3f}", flush=True)

def make_sub(b):
    pred = np.zeros(n_te, dtype=np.float64); tot = sum(w for _, w in b["pairs"])
    for nm, w in b["pairs"]:
        om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
        pred += (w / tot) * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))
    return pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred})

# Study-aware variant: keep winner on registry (STUDYTYPE=2), test trial blend with TabPFN/SurvivalPFN on STUDYTYPE=1
sub_w = make_sub(winner)
sub_w.to_csv("submission.csv", index=False)
sub_w.to_csv("submission_v7_best_cv.csv", index=False)
print("Validated submission.csv:", validate_submission(sub_w, test_df, allow_constant_small=(n_te <= 5)), flush=True)

Path("v7_report.json").write_text(json.dumps({"registry": registry, "blends": blends, "winner": winner}, indent=2), encoding="utf-8")
np.savez_compressed("oof_v7.npz", **oof_store)
np.savez_compressed("test_v7.npz", **test_store)
print("V7 COMPLETE & SAVED.", flush=True)
'''

    runner = preamble + "\n" + shared_v4 + "\n" + tail
    nb = {
        "cells": [
            _md("# Novartis Breast Cancer — v7 Offline Foundation Models (`TabPFN v2` + `SurvivalPFN v0.1`) + `v6` Champions\n\n"
                "Kaggle T4 GPU, `Internet OFF`. Uses `prvsiyan/tabpfn-offline-wheels`, `prior-labsai/tabpfn-v2-models/Other/default/1`, "
                "and `leoprovorov/survivalpfn-v01-offline` (SHA-256 verified), evaluated honestly on locked `5×5` CV + Trial-Proxy + 65% bootstrap vs `v6`.", "v7_intro"),
            _code(install_cell, "v7_install"),
            *mod_cells,
            _code(runner, "v7_run"),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_v7_tabpfn.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-v7-tabpfn-survival",
        "title": "novartis-bc-v7-tabpfn-survival",
        "code_file": "novartis_v7_tabpfn.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "leoprovorov/survivalpfn-v01-offline",
            "prvsiyan/tabpfn-offline-wheels",
        ],
        "competition_sources": ["novartis-breastcancer"],
        "kernel_sources": [],
        "model_sources": [
            "prior-labsai/tabpfn-v2-models/Other/default/1",
        ],
    }
    (NB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return nb_path


if __name__ == "__main__":
    print("Generated:", build())
