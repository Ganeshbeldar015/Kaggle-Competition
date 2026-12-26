"""Build FINAL anti-overfit v11 Kaggle CPU notebook (Internet OFF, ~8 min, zero local compute):
- Uses ONLY the proven v10 compact biological views:
  * CORE_UND  (71 pure biological + PriorMED/SUR + ECOG + VS cols; ZERO counts/therapy/AEACNRIB/QS/ECG/PriorRAD/MedDRA/artifacts/missing-flags)
  * CORE_FULL (80 cols: CORE_UND + therapy/counts/ae_rib)
  * DOM_UND   (80 cols: CORE_UND + QS reserve + ECG QTcF + PriorRAD, used with 5-view dropout!)
- Nested inner-CV (4-fold inside each outer tr_idx) selects regularization `l2` strictly WITHOUT seeing outer va_idx!
- Stress-tests every model & flat/low-DOF ensemble on:
  1) Unbiased Nested 5x5 RepeatedStratifiedKFold CV
  2) 50% longitudinal visit thinning (VS & ECOG)
  3) Complete-Visit Trial Proxy (680)
  4) Trial-Eligibility Proxy (1,035)
  5) 10,000 stratified 65% Private-LB bootstrap resamples (5th/50th/95th percentiles + P(ens > single))
- Saves TWO clean, zero-LB-probed, zero-negative-weight final submission files:
  * submission.csv (Slot 1: Nested-verified multi-family diverse ensemble)
  * submission_slot2_pure_core.csv (Slot 2: Pure CORE_UND domain-invariant multi-family ensemble)
"""

from __future__ import annotations

import json
from pathlib import Path

from build_step8_v3_kaggle import _code, _md, _strip

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_v11_nested_final"


def build() -> Path:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    modules = [
        SRC_DIR / "metric.py",
        SRC_DIR / "cv.py",
        SRC_DIR / "features.py",
        SRC_DIR / "models" / "cox.py",
        SRC_DIR / "models" / "aft_v2.py",
        SRC_DIR / "models" / "rmst_pseudo.py",
        SRC_DIR / "models" / "nn_surv.py",
        SRC_DIR / "validate_submission.py",
    ]
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"v11m_{i}") for i, p in enumerate(modules)]

    v4_src = (SRC_DIR / "build_v4_kaggle.py").read_text(encoding="utf-8")
    shared_v4 = v4_src[v4_src.index("# === 1) v4 DOMAIN FEATURE TABLE"):v4_src.index("class PolyPairsKernel:")]
    deep_aft_code = v4_src[v4_src.index("class DeepAFTMLP:"):v4_src.index("class LGBMAFTLogistic:")]

    runner = r'''
import json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostRegressor, Pool
from scipy.stats import norm, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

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
splits = get_repeated_folds(train_df, n_splits=5, n_repeats=5, seed=42)
t_all = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
e_all = train_df["PROGRESS"].to_numpy(dtype=np.int64)
n_rep, n_tr, n_te = len(splits), len(train_df), len(test_df)
''' + "\n" + shared_v4 + "\n" + deep_aft_code + r'''
def _kern(A, B, kind, g):
    p = max(float(A.shape[1]), 1.0)
    if kind == "poly2":
        l = (A @ B.T) / p
        return l + g * (l * l)
    if kind == "add":
        K = (A @ B.T).copy()
        for j in range(A.shape[1]):
            d = A[:, j:j+1] - B[:, j:j+1].T
            K += np.exp(-g * (d * d))
        return K / p
    raise ValueError(kind)

class RKHSAFT:
    def __init__(self, kind="poly2", g=0.30, l2=0.015, dist="student_t", df=6.0, time_shift=99.0):
        self.kind, self.g, self.l2, self.dist, self.df, self.time_shift = kind, g, l2, dist, df, time_shift
    def fit(self, Z, T, E):
        self.Z_ = np.asarray(Z, dtype=np.float64)
        K = _kern(self.Z_, self.Z_, self.kind, self.g)
        self.m_ = K.mean(axis=0); self.mm_ = float(K.mean())
        Kc = K - self.m_ - self.m_[:, None] + self.mm_
        w, V = np.linalg.eigh(Kc)
        keep = w > max(float(w[-1]), 1e-12) * 1e-7
        Phi = V[:, keep] * np.sqrt(w[keep])[None, :]
        self.B_ = V[:, keep] / np.sqrt(w[keep])[None, :]
        m = LandmarkAFT(self.dist, l2=self.l2, time_shift=self.time_shift, df=self.df).fit(Phi, T, E)
        self.alpha_ = self.B_ @ m.beta_
        return self
    def predict(self, Z):
        K = _kern(np.asarray(Z, dtype=np.float64), self.Z_, self.kind, self.g)
        return -((K - K.mean(axis=1, keepdims=True) - self.m_ + self.mm_) @ self.alpha_)

class MultiScaleCatAFT:
    def __init__(self, seeds=(42,43,44,45,46,47), scales=(0.55,0.65,0.75,0.85,0.95,1.05), rsm=0.30, depth=2, l2=35.0, iters=550, time_shift=99.0):
        self.seeds, self.scales, self.rsm, self.depth, self.l2, self.iters, self.time_shift = seeds, scales, rsm, depth, l2, iters, time_shift
    def fit(self, X, T, E):
        ta = np.maximum(T - self.time_shift, 1.0); self.mu0_ = float(np.median(np.log(ta)))
        y = np.column_stack([ta, np.where(E == 1, ta, -1.0)])
        ptr = Pool(X, label=y, baseline=np.full(len(X), self.mu0_))
        self.ms_ = []
        for k, sd in enumerate(self.seeds):
            m = CatBoostRegressor(
                loss_function=f"SurvivalAft:dist=Normal;scale={self.scales[k % len(self.scales)]}",
                iterations=self.iters, depth=self.depth, learning_rate=0.02,
                l2_leaf_reg=self.l2, rsm=self.rsm, subsample=0.75, bootstrap_type="Bernoulli",
                random_seed=sd, thread_count=4, verbose=False, allow_writing_files=False,
            )
            m.fit(ptr); self.ms_.append(m)
        return self
    def predict(self, X):
        pool = Pool(X, baseline=np.full(len(X), self.mu0_))
        return -np.mean([m.predict(pool, prediction_type="RawFormulaVal") for m in self.ms_], axis=0)

# === Thin longitudinal stress test helper (keeps earliest visit per patient if thinned) ===
def thin_subs(subs, keep_prob=0.5, seed=99):
    out = {}
    for idx, (nm, df_s) in enumerate(subs.items()):
        if nm in ("ECOG", "VS", "ECG", "QS1", "QS2") and len(df_s):
            dcol = {"ECOG":"ECOGDAY","VS":"VSTESTDAY","ECG":"ECGDAY","QS1":"QSDAY","QS2":"QSDAY"}[nm]
            rng = np.random.default_rng(seed + idx * 1009)
            m = rng.random(len(df_s)) < keep_prob
            first_i = df_s.sort_values(dcol).groupby("USUBJID").head(1).index
            m = m | df_s.index.isin(first_i)
            out[nm] = df_s.loc[m].copy()
        else:
            out[nm] = df_s.copy()
    return out

# === Build clean views ===
DOM_COLS = [
    "age", "age_2", "age_young", "age_elderly", "meno", "stageinit", "denovo", "stagebsl_lt8", "recurrent",
    "rec_logdx", "rec_logdx_c5y", "rec_fade_365", "rec_short_dfi_2y", "rec_short_dfi_5y", "stageinit_missing",
    "meta", "loc", "metaloc2", "metaloc3", "metaloc4", "nmeta", "liver_or_brain", "bone_only", "multi_ge2",
    "rec1", "rec2", "rec3", "pr_neg", "er_neg", "grade", "high_grade", "grade1",
    "ther1", "ther2", "ae_rib1", "ae_rib2", "LOG_SAECOUNT", "LOG_CTCCOUNT", "LOG_MHCOUNT", "LOG_CMCOUNT",
    "pm_has", "pm_fs_365", "pm_fs_730", "pm_fe_365", "pm_fe_1095", "pm_s_over_dx", "pm_tfi_end_c2y",
    "pm_set_last", "pm_set2_fade", "pm_set3_fade", "pm_reas_prog", "pm_reas_2",
    "pm_bresp2", "pm_bresp4", "pm_bresp_poor", "pm_total_dur", "pm_dur_last", "pm_cls2_fade", "pm_pd_recent",
    "pr_fe_730", "ps_has", "ps_fade_730", "prior_max_rec",
    "e_ECOG_first", "e_ECOG_last", "e_ECOG_max", "e_ECOG_mean", "e_dmax", "e_worse", "e_wlate", "e_ever_ge1",
    "v_SYSBP_mean", "v_pp_mean", "v_bmi_mean", "v_wpct_last", "v_wloss_ge3", "fused_hr_mean", "fused_shock_mean",
    "q_func_mean", "q_symp_mean", "q_reserve_mean", "q_reserve_delta", "g_QTCFTIME_CALC_mean",
    "liver_x_grade", "liver_and_multi", "liver_x_ecog", "liver_x_pm_rec", "hg_x_pr_neg", "fulv_x_liver", "fulv_x_pm_rec",
]

drop_tabs = (("VS", 2.0), ("ECG", 1.0), ("QS1", 1.0), ("QS2", 1.0))
X_v4_tr, X_v4_te = build_v4_domain(train_df, train_subs), build_v4_domain(test_df, test_subs)
X_v4_thin = build_v4_domain(train_df, thin_subs(train_subs, 0.5, 99))
X_v4_dtr = {tb: build_v4_domain(train_df, drop_visit_table(train_subs, tb)) for tb, _ in drop_tabs}
X_v4_dte = {tb: build_v4_domain(test_df, drop_visit_table(test_subs, tb)) for tb, _ in drop_tabs}

DOM_COLS = [c for c in DOM_COLS if c in X_v4_tr.columns]
DOM_UND = [c for c in DOM_COLS if not _UNDATED_RE.match(c)]
CORE_UND = [c for c in DOM_UND if not c.startswith(("q_", "g_", "pr_", "fused_hr", "fused_shock"))]
CORE_FULL = [c for c in DOM_COLS if not c.startswith(("q_", "g_", "pr_", "fused_hr", "fused_shock"))]
# Zero-artifact biological sanity check: also verify zero SAE/CTC/MH/CM/THERAPY/AEACNRIB/QS/ECG/PRAD in CORE_UND!
for bad_p in ("q_", "g_", "pr_", "ther", "fulv_", "ae_rib", "LOG_SAE", "LOG_CTC", "LOG_MH", "LOG_CM", "SAE", "CTC", "MH", "CMCOUNT"):
    assert not any(c.startswith(bad_p) for c in CORE_UND), f"Leak/artifact prefix {bad_p} found in CORE_UND"
print(f"Verified CORE_UND={len(CORE_UND)} (pure), CORE_FULL={len(CORE_FULL)}, DOM_UND={len(DOM_UND)}", flush=True)

uid_tr = pd.Index(train_df["USUBJID"].values)
complete_mask = np.ones(n_tr, dtype=bool)
for tb in ("ECOG", "VS", "ECG", "QS1", "QS2"):
    complete_mask &= np.asarray(uid_tr.isin(train_subs[tb]["USUBJID"]), dtype=bool)
elig_mask = ((X_v4_tr["e_ECOG_first"].isna() | (X_v4_tr["e_ECOG_first"] <= 1.0)) & (X_v4_tr["rec1"] != 1.0)).to_numpy(dtype=bool)

def make_cache(cols, mode="probit", with_drops=False):
    cache = []
    str_df = X_v4_tr[cols]; ste_df = X_v4_te[cols]; sth_df = X_v4_thin[cols]
    for rep in splits:
        rc = []
        for ti, vi in rep:
            if mode == "probit": p = ProbitScaler(clip_q=(0.01, 0.99), min_unique=10).fit(str_df.iloc[ti])
            elif mode == "nan": p = FoldPreprocessor(scale=False, impute=False).fit(str_df.iloc[ti])
            else: p = FoldPreprocessor(scale=True, impute=True).fit(str_df.iloc[ti])
            dtr = {tb: p.transform(X_v4_dtr[tb][cols].iloc[vi]) for tb, _ in drop_tabs} if with_drops else None
            dte = {tb: p.transform(X_v4_dte[tb][cols]) for tb, _ in drop_tabs} if with_drops else None
            rc.append((ti, vi, p.transform(str_df.iloc[ti]), p.transform(str_df.iloc[vi]), p.transform(ste_df), p.transform(sth_df.iloc[vi]), dtr, dte))
        cache.append(rc)
    return cache

c_coreu_p = make_cache(CORE_UND, "probit")
c_coref_p = make_cache(CORE_FULL, "probit")
c_domu_p5 = make_cache(DOM_UND, "probit", with_drops=True)
c_coreu_nan = make_cache(CORE_UND, "nan")
c_coref_nan = make_cache(CORE_FULL, "nan")

oof_store, thin_store, test_store, registry = {}, {}, {}, []

def record(name, family, view, oof, oth, tep, dt, extra=""):
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(tep)), f"NaN in {name}"
    ev = evaluate_repeated_oof(train_df, oof)
    th = evaluate_repeated_oof(train_df, oth)["mean_repeat_cv"]
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    el = float(np.mean([harrell_c_index(t_all[elig_mask], oof[r, elig_mask], e_all[elig_mask]) for r in range(n_rep)]))
    meta = {"name": name, "family": family, "view": view, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "thin50": th, "tproxy": tp, "elig": el, "sec": round(dt, 1), "extra": extra}
    registry.append(meta); oof_store[name] = oof; thin_store[name] = oth; test_store[name] = tep
    print(f"{name:30s} | CV={meta['cv']:.5f} (std={meta['std']:.4f}) | Pool={meta['pooled']:.5f} | Thin50={th:.5f} | TPrx={tp:.5f} | Elig={el:.5f} | {dt:4.1f}s {extra}", flush=True)

# === NESTED INNER-CV RUNNER (ZERO HYPERPARAMETER PEEKING ON OUTER VA_IDX!) ===
def run_nested(name, family, view, cache, grid, fit_factory, five_view=False):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); oth = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    chosen_l2 = []
    for r, rc in enumerate(cache):
        tf = []
        for f, (ti, vi, Xtr, Xva, Xte, Xth, dtr, dte) in enumerate(rc):
            # Inner 4-fold stratified CV strictly inside tr_idx!
            inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + r * 10 + f)
            inner_splits = list(inner_skf.split(Xtr, e_all[ti]))
            best_l2, best_ic = grid[0], -1.0
            for l2v in grid:
                ip = np.zeros(len(ti), dtype=np.float64)
                for ii, iv in inner_splits:
                    m_i = fit_factory(l2v).fit(Xtr[ii], t_all[ti[ii]], e_all[ti[ii]])
                    ip[iv] = m_i.predict(Xtr[iv])
                ic = harrell_c_index(t_all[ti], ip, e_all[ti])
                if ic > best_ic:
                    best_ic, best_l2 = ic, l2v
            chosen_l2.append(best_l2)
            # Refit on full outer tr_idx with inner-selected l2
            m = fit_factory(best_l2).fit(Xtr, t_all[ti], e_all[ti])
            pv, pt, ph = m.predict(Xva), m.predict(Xte), m.predict(Xth)
            if five_view and dtr is not None:
                pvs, pts = 5.0 * pv, 5.0 * pt
                for tb, wt in drop_tabs:
                    pvs += wt * m.predict(dtr[tb]); pts += wt * m.predict(dte[tb])
                pv, pt = pvs / 10.0, pts / 10.0
            oof[r, vi] = pv; oth[r, vi] = ph; tf.append(pt)
        tep[r] = np.mean(tf, axis=0)
    vals, cnts = np.unique(chosen_l2, return_counts=True)
    dist_str = "l2=" + ",".join(f"{v}:{c}" for v, c in zip(vals, cnts))
    record(name, family, view, oof, oth, tep, time.perf_counter() - t0, dist_str)

def run_fixed(name, family, view, cache, builder, five_view=False):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); oth = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte, Xth, dtr, dte in rc:
            m = builder().fit(Xtr, t_all[ti], e_all[ti])
            pv, pt, ph = m.predict(Xva), m.predict(Xte), m.predict(Xth)
            if five_view and dtr is not None:
                pvs, pts = 5.0 * pv, 5.0 * pt
                for tb, wt in drop_tabs:
                    pvs += wt * m.predict(dtr[tb]); pts += wt * m.predict(dte[tb])
                pv, pt = pvs / 10.0, pts / 10.0
            oof[r, vi] = pv; oth[r, vi] = ph; tf.append(pt)
        tep[r] = np.mean(tf, axis=0)
    record(name, family, view, oof, oth, tep, time.perf_counter() - t0)

print("=== 1) UNBIASED NESTED-CV MODELS (INNER 4-FOLD SELECTS L2!) ===", flush=True)
# Linear LandmarkAFT (pure biological CORE_UND & CORE_FULL)
run_nested("nest_lin_aft_coreu", "lin_aft", "coreu", c_coreu_p, (0.3, 0.5, 0.8, 1.2, 2.0), lambda l: LandmarkAFT("logistic", l, 99.0))
run_nested("nest_lin_aft_coref", "lin_aft", "coref", c_coref_p, (0.3, 0.5, 0.8, 1.2, 2.0), lambda l: LandmarkAFT("logistic", l, 99.0))
# RKHS poly2 Student-t (df=6) LandmarkAFT (CORE_UND & CORE_FULL & DOM_UND 5-view)
run_nested("nest_p2t_coreu", "rkhs_p2", "coreu", c_coreu_p, (0.005, 0.008, 0.012, 0.020, 0.030), lambda l: RKHSAFT("poly2", 0.30, l, "student_t", 6.0, 99.0))
run_nested("nest_p2t_coref", "rkhs_p2", "coref", c_coref_p, (0.005, 0.008, 0.012, 0.020, 0.030), lambda l: RKHSAFT("poly2", 0.30, l, "student_t", 6.0, 99.0))
run_nested("nest_p2t_domu5v", "rkhs_p2", "domu5v", c_domu_p5, (0.008, 0.012, 0.018, 0.028), lambda l: RKHSAFT("poly2", 0.30, l, "student_t", 6.0, 99.0), five_view=True)
# RKHS add (1D GAM-RBF) LandmarkAFT (logistic, T-99)
run_nested("nest_add_coreu", "rkhs_add", "coreu", c_coreu_p, (0.005, 0.010, 0.018, 0.030), lambda l: RKHSAFT("add", 0.50, l, "logistic", 6.0, 99.0))
run_nested("nest_add_coref", "rkhs_add", "coref", c_coref_p, (0.005, 0.010, 0.018, 0.030), lambda l: RKHSAFT("add", 0.50, l, "logistic", 6.0, 99.0))
# Nested Efron CoxPH (different loss family — PH baseline!)
run_nested("nest_cox_coreu", "lin_cox", "coreu", c_coreu_p, (0.5, 1.0, 2.0, 4.0, 8.0), lambda l: RidgeCoxPH(l2=l))

print("\n=== 2) DIVERSE NON-LINEAR FAMILIES (FIXED CONSERVATIVE HYPERPARAMS, ZERO OUTER VAL LEAKAGE) ===", flush=True)
SEEDS10 = tuple(range(42, 52))
run_fixed("nn_deepaft_coreu_10s", "nn_aft", "coreu", c_coreu_p, lambda: DeepAFTMLP(99.0, (32,), 0.6, 2.5e-3, 0.2, 100, SEEDS10))
run_fixed("nn_deepaft_coref_10s", "nn_aft", "coref", c_coref_p, lambda: DeepAFTMLP(99.0, (32,), 0.6, 2.5e-3, 0.2, 100, SEEDS10))
run_fixed("cat_ms_aft_coreu", "cat_aft", "coreu", c_coreu_nan, lambda: MultiScaleCatAFT())
run_fixed("cat_ms_aft_coref", "cat_aft", "coref", c_coref_nan, lambda: MultiScaleCatAFT())

# RMST pseudo-obs Ridge (CORE_UND + CORE_FULL + DOM_UND 5-view)
for rnm, c_obj, fv in [("rmst_coreu", c_coreu_p, False), ("rmst_coref", c_coref_p, False), ("rmst_domu5v", c_domu_p5, True)]:
    t0 = time.perf_counter()
    oof_r = np.zeros((n_rep, n_tr)); oth_r = np.zeros((n_rep, n_tr)); tep_r = np.zeros((n_rep, n_te))
    for r, rc in enumerate(c_obj):
        tf = []
        for ti, vi, Xtr, Xva, Xte, Xth, dtr, dte in rc:
            pvh, pth, phh = [], [], []
            for tau in (365.0, 730.0, 1095.0):
                zy = compute_rmst_pseudo_obs(t_all[ti], e_all[ti], tau, time_shift=99.0)
                zy = (zy - float(zy.mean())) / max(float(zy.std()), 1e-8)
                reg = Ridge(alpha=400.0).fit(Xtr, zy)
                pv, pt, ph = -reg.predict(Xva), -reg.predict(Xte), -reg.predict(Xth)
                if fv and dtr is not None:
                    pvs, pts = 5.0 * pv, 5.0 * pt
                    for tb, wt in drop_tabs:
                        pvs += wt * (-reg.predict(dtr[tb])); pts += wt * (-reg.predict(dte[tb]))
                    pv, pt = pvs / 10.0, pts / 10.0
                pvh.append(pv); pth.append(pt); phh.append(ph)
            oof_r[r, vi] = np.mean(pvh, axis=0); oth_r[r, vi] = np.mean(phh, axis=0); tf.append(np.mean(pth, axis=0))
        tep_r[r] = np.mean(tf, axis=0)
    record(rnm, "rmst", "domu5v" if fv else rnm.split("_")[1], oof_r, oth_r, tep_r, time.perf_counter() - t0)

# === 3) FLAT EQUAL-WEIGHT & LOW-DOF ENSEMBLES (ZERO WEIGHT OVERFITTING!) ===
print("\n=== 3) FLAT / LOW-DOF ANTI-OVERFIT ENSEMBLES + 10,000x 65% PRIVATE-LB BOOTSTRAP ===", flush=True)
def z(a): return (a - a.mean()) / max(a.std(), 1e-8)
def mix(store, pairs):
    o = np.zeros((n_rep, n_tr)); tot = sum(w for _, w in pairs)
    for r in range(n_rep):
        for nm, w in pairs: o[r] += (w / tot) * z(store[nm][r])
    return o

ref_single = oof_store["nest_p2t_coreu"].mean(axis=0)

def boot65_stats(risk_a, risk_b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    idx0 = np.where(e_all == 0)[0]; idx1 = np.where(e_all == 1)[0]
    k0 = int(round(len(idx0) * 0.65)); k1 = int(round(len(idx1) * 0.65))
    sa = np.empty(n_boot); sb = np.empty(n_boot)
    for b in range(n_boot):
        sel = np.concatenate([rng.choice(idx0, k0, True), rng.choice(idx1, k1, True)])
        sa[b] = harrell_c_index(t_all[sel], risk_a[sel], e_all[sel])
        sb[b] = harrell_c_index(t_all[sel], risk_b[sel], e_all[sel])
    diff = sa - sb
    return {
        "p05": float(np.quantile(sa, 0.05)), "p50": float(np.quantile(sa, 0.50)), "p95": float(np.quantile(sa, 0.95)),
        "mean_diff": float(diff.mean()), "prob_better": float((diff > 0).mean()),
    }

ens_defs = [
    ("SINGLE_nest_p2t_coreu", [("nest_p2t_coreu", 1.0)]),
    ("PURE_COREU_eq3_aft_p2t_add", [("nest_lin_aft_coreu", 1.0), ("nest_p2t_coreu", 1.0), ("nest_add_coreu", 1.0)]),
    ("PURE_COREU_4fam_lowdof", [
        ("nest_p2t_coreu", 0.30), ("nest_add_coreu", 0.25), ("nest_lin_aft_coreu", 0.20),
        ("nn_deepaft_coreu_10s", 0.10), ("rmst_coreu", 0.08), ("cat_ms_aft_coreu", 0.07),
    ]),
    ("PURE_COREU_eq5_families", [
        ("nest_p2t_coreu", 1.0), ("nest_add_coreu", 1.0), ("nest_lin_aft_coreu", 1.0),
        ("nn_deepaft_coreu_10s", 1.0), ("rmst_coreu", 1.0),
    ]),
    ("MIX_COREU_COREF_eq4", [
        ("nest_p2t_coreu", 1.0), ("nest_p2t_coref", 1.0), ("nest_add_coreu", 1.0), ("nest_add_coref", 1.0),
    ]),
    ("MIX_COREU_COREF_DOMU_eq6", [
        ("nest_p2t_coreu", 1.0), ("nest_p2t_coref", 1.0), ("nest_add_coref", 1.0),
        ("nest_p2t_domu5v", 1.0), ("nest_lin_aft_coreu", 1.0), ("nest_cox_coreu", 1.0),
    ]),
    ("SLOT1_BALANCED_6FAM", [
        ("nest_p2t_coreu", 0.25), ("nest_p2t_coref", 0.18), ("nest_add_coref", 0.15),
        ("nest_p2t_domu5v", 0.12), ("nest_lin_aft_coreu", 0.10),
        ("nn_deepaft_coref_10s", 0.08), ("rmst_coreu", 0.06), ("cat_ms_aft_coref", 0.06),
    ]),
]

ens_results = []
for lbl, pairs in ens_defs:
    o = mix(oof_store, pairs)
    oh = mix(thin_store, pairs)
    ev = evaluate_repeated_oof(train_df, o)
    th = evaluate_repeated_oof(train_df, oh)["mean_repeat_cv"]
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], o[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    el = float(np.mean([harrell_c_index(t_all[elig_mask], o[r, elig_mask], e_all[elig_mask]) for r in range(n_rep)]))
    bs = boot65_stats(o.mean(axis=0), ref_single, n_boot=10000, seed=42)
    res = {
        "label": lbl, "pairs": pairs,
        "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"],
        "thin50": th, "tproxy": tp, "elig": el, "boot65": bs,
    }
    ens_results.append(res)
    print(f"  {lbl:28s} | CV={res['cv']:.5f} (s={res['std']:.4f}) | Pool={res['pooled']:.5f} | Thin={th:.5f} | TPrx={tp:.5f} | Elig={el:.5f} | 65%[5/50/95]={bs['p05']:.3f}/{bs['p50']:.3f}/{bs['p95']:.3f} P(>sgl)={bs['prob_better']:.3f}", flush=True)

# Pick Slot 1 = highest CV among diverse ensembles; Slot 2 = best PURE_COREU ensemble (maximum shift immunity!)
slot1 = max([e for e in ens_results if e["label"] != "SINGLE_nest_p2t_coreu"], key=lambda x: x["cv"])
slot2 = max([e for e in ens_results if e["label"].startswith("PURE_COREU")], key=lambda x: x["cv"])
print(f"\nFINAL SLOT 1: {slot1['label']} | CV={slot1['cv']:.5f} Pool={slot1['pooled']:.5f} Thin={slot1['thin50']:.5f} TPrx={slot1['tproxy']:.5f} Elig={slot1['elig']:.5f}", flush=True)
print(f"FINAL SLOT 2: {slot2['label']} | CV={slot2['cv']:.5f} Pool={slot2['pooled']:.5f} Thin={slot2['thin50']:.5f} TPrx={slot2['tproxy']:.5f} Elig={slot2['elig']:.5f}", flush=True)

def save_sub(b, fname):
    pred = np.zeros(n_te, dtype=np.float64); tot = sum(w for _, w in b["pairs"])
    for nm, w in b["pairs"]:
        om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
        pred += (w / tot) * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))
    sub = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred})
    sub.to_csv(fname, index=False)
    print(f"Validated {fname}:", validate_submission(sub, test_df, allow_constant_small=(n_te <= 5)), flush=True)

save_sub(slot1, "submission.csv")
save_sub(slot2, "submission_slot2_pure_core.csv")

Path("v11_report.json").write_text(json.dumps({"registry": registry, "ensembles": ens_results, "slot1": slot1, "slot2": slot2}, indent=2), encoding="utf-8")
np.savez_compressed("oof_v11.npz", **oof_store)
np.savez_compressed("test_v11.npz", **test_store)
print("V11 COMPLETE & SAVED.", flush=True)
'''

    nb = {
        "cells": [
            _md("# Novartis Breast Cancer — v11 Final Nested-CV Anti-Overfit Ensemble (Offline, Internet OFF)\n\n"
                "Nested inner 4-fold `l2` selection (zero outer-fold peeking), 50% visit thinning stress test, "
                "Complete-Visit & Trial-Eligibility proxies, 10,000× 65% Private-LB bootstrap, flat/low-DOF family blends.", "v11_intro"),
            *mod_cells,
            _code(runner, "v11_run"),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_v11_nested_final.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-v11-nested-final",
        "title": "novartis-bc-v11-nested-final",
        "code_file": "novartis_v11_nested_final.ipynb",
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
