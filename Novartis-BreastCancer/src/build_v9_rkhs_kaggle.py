"""Build v9 Kaggle CPU notebook:
- Centered RKHS eigendecomposition (`Phi = V * sqrt(w)`) for 6 kernels:
  lin, poly2, poly3, rbf, lap, add (1D additive RBF + linear)
  combined with our #1 non-PH objective: LandmarkAFT(logistic, T-99) (plus pair & cox!)
- Compact ~55-feature high-SNR clinical domain view (dom_v9, undated & full) + flags=True/False ablation
- Multi-horizon L2 LogisticRegression (180..1100d, non-PH)
- Multi-scale CatBoostAFT (rsm=0.35, scales 0.55/0.65/0.75/0.85, baseline=median(log t))
- Evaluated on locked 5x5 CV + Complete-Visit Trial Proxy + Trial-Eligibility Proxy + 65% paired bootstrap vs v6 (0.65456 / 0.70 LB).

100% Kaggle CPU compute, zero GPU queue, Internet OFF, zero LB-probed negative weights.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_step8_v3_kaggle import _code, _md, _strip

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_v9_rkhs_aft"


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
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"v9m_{i}") for i, p in enumerate(modules)]

    v4_src = (SRC_DIR / "build_v4_kaggle.py").read_text(encoding="utf-8")
    shared_v4 = v4_src[v4_src.index("# === 1) v4 DOMAIN FEATURE TABLE"):v4_src.index("class PolyPairsKernel:")]

    runner = r'''
import json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import norm, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge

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
''' + "\n" + shared_v4 + r'''
# === v9: Compact domain view + ProbitScaler w/ optional missing flags ===
class ProbitScalerFlags:
    def __init__(self, flags=False, clip_q=(0.01, 0.99), min_unique=10):
        self.flags, self.clip_q, self.min_unique = flags, clip_q, min_unique
    def fit(self, X_df):
        self.cols_ = list(X_df.columns)
        arr = X_df.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        na_rate = np.isnan(arr).mean(axis=0)
        valid = ~np.all(np.isnan(arr), axis=0)
        self.flag_idx_ = np.flatnonzero(valid & (na_rate > 0.03) & (na_rate < 0.97)) if self.flags else np.array([], dtype=int)
        med = np.zeros(arr.shape[1])
        med[valid] = np.nanmedian(arr[:, valid], axis=0)
        arr_f = np.where(np.isnan(arr), med, arr)
        lo = np.quantile(arr_f, self.clip_q[0], axis=0)
        hi = np.quantile(arr_f, self.clip_q[1], axis=0)
        arr_c = np.clip(arr_f, lo, hi)
        keep = valid & (arr_c.std(axis=0) > 1e-8)
        self.keep_ = keep; self.med_ = med[keep]; self.lo_ = lo[keep]; self.hi_ = hi[keep]
        ak = arr_c[:, keep]
        self.levels_ = {j: np.sort(ak[:, j]) for j in range(ak.shape[1]) if len(np.unique(ak[:, j])) > self.min_unique}
        Z = self._build(arr, ak)
        self.mean_ = Z.mean(axis=0)
        self.sd_ = np.maximum(Z.std(axis=0), 1e-8)
        return self
    def _build(self, raw_arr, ak):
        out = ak.copy()
        for j, ref in self.levels_.items():
            l = np.searchsorted(ref, out[:, j], side="left")
            r = np.searchsorted(ref, out[:, j], side="right")
            u = np.clip(((l + r) * 0.5 + 0.5) / (len(ref) + 1.0), 1e-3, 1.0 - 1e-3)
            out[:, j] = norm.ppf(u)
        if self.flag_idx_.size > 0:
            fl = np.isnan(raw_arr[:, self.flag_idx_]).astype(np.float64)
            out = np.hstack([out, fl])
        return out
    def transform(self, X_df):
        raw = X_df.reindex(columns=self.cols_).to_numpy(dtype=np.float64, copy=True)
        raw[~np.isfinite(raw)] = np.nan
        ak = raw[:, self.keep_].copy()
        ak = np.where(np.isnan(ak), self.med_, ak)
        ak = np.clip(ak, self.lo_, self.hi_)
        Z = self._build(raw, ak)
        return np.ascontiguousarray(np.clip((Z - self.mean_) / self.sd_, -4.0, 4.0), dtype=np.float64)

def _kern(A, B, kind, g):
    p = max(float(A.shape[1]), 1.0)
    if kind == "lin":
        return (A @ B.T) / p
    if kind == "poly2":
        l = (A @ B.T) / p
        return l + g * (l * l)
    if kind == "poly3":
        l = (A @ B.T) / p
        return l + g * (l * l) + (g * g) * (l * l * l)
    if kind == "rbf":
        return np.exp(-g * cdist(A, B, "sqeuclidean") / p)
    if kind == "lap":
        return np.exp(-g * cdist(A, B, "cityblock") / p)
    if kind == "add":
        # Smooth 1D additive RBF curve per feature + linear term (GAM-like, dimension-normalized)
        K = (A @ B.T).copy()
        for j in range(A.shape[1]):
            diff = A[:, j:j+1] - B[:, j:j+1].T
            K += np.exp(-g * (diff * diff))
        return K / p
    raise ValueError(kind)

class RKHSModel:
    """Centered RKHS model supporting LandmarkAFT(logistic/normal, T-99), Efron Cox, and logistic pairwise loss."""
    def __init__(self, kind="poly2", g=0.3, l2=0.5, loss="aft_log", time_shift=99.0):
        self.kind, self.g, self.l2, self.loss, self.time_shift = kind, g, l2, loss, time_shift
    def fit(self, Z, T, E):
        self.Z_ = np.asarray(Z, dtype=np.float64)
        K = _kern(self.Z_, self.Z_, self.kind, self.g)
        self.m_ = K.mean(axis=0)
        self.mm_ = float(K.mean())
        Kc = K - self.m_ - self.m_[:, None] + self.mm_
        w, V = np.linalg.eigh(Kc)
        top = max(float(w[-1]), 1e-12)
        keep = w > top * 1e-7
        Phi = V[:, keep] * np.sqrt(w[keep])[None, :]
        self.B_ = V[:, keep] / np.sqrt(w[keep])[None, :]
        if self.loss == "aft_log":
            m = LandmarkAFT("logistic", l2=self.l2, time_shift=self.time_shift).fit(Phi, T, E)
            self.alpha_ = self.B_ @ m.beta_
            self.sign_ = -1.0  # risk = -(intercept + Phi @ beta) = -(Phi @ beta) up to const
        elif self.loss == "aft_norm":
            m = LandmarkAFT("normal", l2=self.l2, time_shift=self.time_shift).fit(Phi, T, E)
            self.alpha_ = self.B_ @ m.beta_
            self.sign_ = -1.0
        elif self.loss == "cox":
            m = RidgeCoxPH(l2=self.l2).fit(Phi, T, E)
            self.alpha_ = self.B_ @ m.coef_
            self.sign_ = 1.0
        elif self.loss == "pair":
            before = (T[:, None] < T[None, :]) | ((T[:, None] == T[None, :]) & (E[None, :] == 0))
            pi, pj = np.where(before & (E[:, None] == 1))
            n_p = float(len(pi))
            def obj(b):
                h = Phi @ b
                d = np.clip(h[pj] - h[pi], -30.0, 30.0)
                val = float(np.logaddexp(0.0, d).mean()) + 0.5 * self.l2 * float(np.dot(b, b))
                g_m = expit(d) / n_p
                gh = np.bincount(pj, weights=g_m, minlength=len(T)) - np.bincount(pi, weights=g_m, minlength=len(T))
                return val, Phi.T @ gh + self.l2 * b
            res = minimize(obj, np.zeros(Phi.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-10})
            self.alpha_ = self.B_ @ res.x
            self.sign_ = 1.0
        else:
            raise ValueError(self.loss)
        return self
    def predict(self, Z):
        K = _kern(np.asarray(Z, dtype=np.float64), self.Z_, self.kind, self.g)
        Kc = K - K.mean(axis=1, keepdims=True) - self.m_ + self.mm_
        return self.sign_ * (Kc @ self.alpha_)

class HorizonLogReg:
    """Non-PH multi-horizon L2 LogisticRegression: P(progressed before day h)."""
    def __init__(self, horizons=(180, 250, 350, 450, 600, 800, 1100), C=0.05):
        self.horizons, self.C = horizons, C
    def fit(self, Z, T, E):
        self.ms_ = []
        for h in self.horizons:
            keep = (T >= h) | (E == 1)
            y = ((T[keep] < h) & (E[keep] == 1)).astype(np.int64)
            if y.sum() >= 5 and (len(y) - y.sum()) >= 5:
                m = LogisticRegression(C=self.C, max_iter=500).fit(Z[keep], y)
                self.ms_.append(m)
        return self
    def predict(self, Z):
        probs = [m.predict_proba(Z)[:, 1] for m in self.ms_]
        # Average logit probabilities to avoid saturation compression at tails
        logits = [np.log(np.clip(p, 1e-5, 1 - 1e-5) / np.clip(1 - p, 1e-5, 1 - 1e-5)) for p in probs]
        return np.mean(logits, axis=0)

class MultiScaleCatAFT:
    def __init__(self, seeds=(42, 43, 44, 45), scales=(0.55, 0.65, 0.75, 0.85), rsm=0.35, depth=2, l2=30.0, iters=550, time_shift=99.0):
        self.seeds, self.scales, self.rsm, self.depth, self.l2, self.iters, self.time_shift = seeds, scales, rsm, depth, l2, iters, time_shift
    def fit(self, X, T, E):
        ta = np.maximum(T - self.time_shift, 1.0)
        self.mu0_ = float(np.median(np.log(ta)))
        y = np.column_stack([ta, np.where(E == 1, ta, -1.0)])
        base = np.full(len(X), self.mu0_)
        ptr = Pool(X, label=y, baseline=base)
        self.ms_ = []
        for k, sd in enumerate(self.seeds):
            sc = self.scales[k % len(self.scales)]
            m = CatBoostRegressor(
                loss_function=f"SurvivalAft:dist=Normal;scale={sc}",
                iterations=self.iters, depth=self.depth, learning_rate=0.02,
                l2_leaf_reg=self.l2, rsm=self.rsm, subsample=0.75, bootstrap_type="Bernoulli",
                random_seed=sd, thread_count=4, verbose=False, allow_writing_files=False,
            )
            m.fit(ptr)
            self.ms_.append(m)
        return self
    def predict(self, X):
        pool = Pool(X, baseline=np.full(len(X), self.mu0_))
        return -np.mean([m.predict(pool, prediction_type="RawFormulaVal") for m in self.ms_], axis=0)

# === Build feature views + Trial proxies ===
drop_tabs = (("VS", 2.0), ("ECG", 1.0), ("QS1", 1.0), ("QS2", 1.0))
X_v4_tr, X_v4_te = build_v4_domain(train_df, train_subs), build_v4_domain(test_df, test_subs)
X_und_tr, X_und_te = drop_undated(X_v4_tr), drop_undated(X_v4_te)
X_v4_dtr = {tb: build_v4_domain(train_df, drop_visit_table(train_subs, tb)) for tb, _ in drop_tabs}
X_v4_dte = {tb: build_v4_domain(test_df, drop_visit_table(test_subs, tb)) for tb, _ in drop_tabs}
X_und_dtr = {tb: drop_undated(X_v4_dtr[tb]) for tb, _ in drop_tabs}
X_und_dte = {tb: drop_undated(X_v4_dte[tb]) for tb, _ in drop_tabs}

cfg_cnt = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True)
X_v3_cnt_tr, X_v3_cnt_te = build_features(train_df, train_subs, cfg_cnt), build_features(test_df, test_subs, cfg_cnt)

# Ultra-compact high-SNR clinical domain view (~55 features, zero sparse clutter!)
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
DOM_COLS = [c for c in DOM_COLS if c in X_v4_tr.columns]
DOM_UND = [c for c in DOM_COLS if not _UNDATED_RE.match(c)]

# Two trial proxies in train!
uid_tr = pd.Index(train_df["USUBJID"].values)
complete_mask = np.ones(n_tr, dtype=bool)
for tb in ("ECOG", "VS", "ECG", "QS1", "QS2"):
    complete_mask &= np.asarray(uid_tr.isin(train_subs[tb]["USUBJID"]), dtype=bool)

# Trial-eligibility proxy: ECOG_first <= 1 (or NaN), RECSTATUS1 != 1, not (advanced setting PTMEDSET==3 & chemo)
ec_ok = X_v4_tr["e_ECOG_first"].isna() | (X_v4_tr["e_ECOG_first"] <= 1.0)
r1_ok = X_v4_tr["rec1"] != 1.0
elig_mask = (ec_ok & r1_ok).to_numpy(dtype=bool)
print(f"train={train_df.shape}, DOM={len(DOM_COLS)}, DOM_UND={len(DOM_UND)}, Complete={complete_mask.sum()}, Eligible={elig_mask.sum()}", flush=True)

def make_cache(Xtr_df, Xte_df, mode="probit", flags=False, dtr_map=None, dte_map=None, keep_cols=None):
    str_df = Xtr_df[keep_cols] if keep_cols is not None else Xtr_df
    ste_df = Xte_df[keep_cols] if keep_cols is not None else Xte_df
    cache = []
    for rep in splits:
        rc = []
        for ti, vi in rep:
            if mode == "probit": p = ProbitScalerFlags(flags=flags).fit(str_df.iloc[ti])
            elif mode == "nan": p = FoldPreprocessor(scale=False, impute=False).fit(str_df.iloc[ti])
            else: p = FoldPreprocessor(scale=True, impute=True).fit(str_df.iloc[ti])
            if dtr_map is not None:
                dtr = {tb: p.transform((dtr_map[tb][keep_cols] if keep_cols else dtr_map[tb]).iloc[vi]) for tb, _ in drop_tabs}
                dte = {tb: p.transform(dte_map[tb][keep_cols] if keep_cols else dte_map[tb]) for tb, _ in drop_tabs}
            else:
                dtr, dte = None, None
            rc.append((ti, vi, p.transform(str_df.iloc[ti]), p.transform(str_df.iloc[vi]), p.transform(ste_df), dtr, dte))
        cache.append(rc)
    return cache

c_und_p = make_cache(X_und_tr, X_und_te, "probit", False, X_und_dtr, X_und_dte)
c_und_pf = make_cache(X_und_tr, X_und_te, "probit", True, X_und_dtr, X_und_dte)
c_v4_p = make_cache(X_v4_tr, X_v4_te, "probit", False, X_v4_dtr, X_v4_dte)
c_dom_p = make_cache(X_v4_tr, X_v4_te, "probit", False, X_v4_dtr, X_v4_dte, DOM_COLS)
c_domu_p = make_cache(X_und_tr, X_und_te, "probit", False, X_und_dtr, X_und_dte, DOM_UND)
c_domu_pf = make_cache(X_und_tr, X_und_te, "probit", True, X_und_dtr, X_und_dte, DOM_UND)
c_v3_cnt = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "std")
c_und_nan = make_cache(X_und_tr, X_und_te, "nan")
c_domu_nan = make_cache(X_und_tr, X_und_te, "nan", keep_cols=DOM_UND)

oof_store, test_store, registry = {}, {}, []

def eval_run(name, fam, view, cache, builder, five_view=False):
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
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(tep)), f"NaN in {name}"
    ev = evaluate_repeated_oof(train_df, oof)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    el = float(np.mean([harrell_c_index(t_all[elig_mask], oof[r, elig_mask], e_all[elig_mask]) for r in range(n_rep)]))
    dt = time.perf_counter() - t0
    meta = {"name": name, "family": fam, "view": view, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "elig": el, "sec": round(dt, 1)}
    registry.append(meta); oof_store[name] = oof; test_store[name] = tep
    print(f"{name:30s} | {view:8s} | CV={meta['cv']:.5f} | Pool={meta['pooled']:.5f} | TPrx={tp:.5f} | Elig={el:.5f} | {dt:4.1f}s", flush=True)

print("\n=== 1) V6 CHAMPION BASELINES ===", flush=True)
eval_run("und_aft_5v_l1.5", "aft", "und_p5v", c_und_p, lambda: LandmarkAFT("logistic", 1.5, 99.0), five_view=True)
eval_run("und_poly_5v_l0.015", "rkhs_p", "und_p5v", c_und_p, lambda: RKHSModel("poly2", 0.30, 0.015, "pair"), five_view=True)
eval_run("v3_aft_log_cnt", "aft", "v3_cnt", c_v3_cnt, lambda: LandmarkAFT("logistic", 0.5, 99.0))
# RMST Ridge baseline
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
ev_r = evaluate_repeated_oof(train_df, oof_r)
tp_r = float(np.mean([harrell_c_index(t_all[complete_mask], oof_r[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
el_r = float(np.mean([harrell_c_index(t_all[elig_mask], oof_r[r, elig_mask], e_all[elig_mask]) for r in range(n_rep)]))
registry.append({"name":"rmst_ridge_v3cnt","family":"rmst","view":"v3_cnt","cv":ev_r["mean_repeat_cv"],"std":ev_r["std_repeat_cv"],"pooled":ev_r["pooled_avg_oof_cv"],"tproxy":tp_r,"elig":el_r,"sec":round(time.perf_counter()-t0,1)})
oof_store["rmst_ridge_v3cnt"] = oof_r; test_store["rmst_ridge_v3cnt"] = tep_r
print(f"{'rmst_ridge_v3cnt':30s} | {'v3_cnt':8s} | CV={ev_r['mean_repeat_cv']:.5f} | Pool={ev_r['pooled_avg_oof_cv']:.5f} | TPrx={tp_r:.5f} | Elig={el_r:.5f}", flush=True)

print("\n=== 2) RKHS KERNEL LANDMARK-AFT + COX + PAIR (6 KERNELS, DIMENSION-NORMALIZED!) ===", flush=True)
# Test flags=True ablation on our #1 single model first!
eval_run("und_aft_5v_flags", "aft", "und_pf5v", c_und_pf, lambda: LandmarkAFT("logistic", 1.5, 99.0), five_view=True)
eval_run("domu_aft_5v_l1.0", "aft", "domu_p5v", c_domu_p, lambda: LandmarkAFT("logistic", 1.0, 99.0), five_view=True)
eval_run("domu_aft_5v_flags", "aft", "domu_pf5", c_domu_pf, lambda: LandmarkAFT("logistic", 1.0, 99.0), five_view=True)
eval_run("dom_aft_5v_l1.0", "aft", "dom_p5v", c_dom_p, lambda: LandmarkAFT("logistic", 1.0, 99.0), five_view=True)

# Centered RKHS LandmarkAFT(logistic, T-99) across ALL 6 kernels!
for nm, c_obj, kind, g, l2v, loss in [
    # Undated 183 cols (5-view)
    ("rkhs_aft_poly2_und5v", c_und_p, "poly2", 0.30, 0.015, "aft_log"),
    ("rkhs_aft_poly2_l008_und5v", c_und_p, "poly2", 0.30, 0.008, "aft_log"),
    ("rkhs_aft_poly3_und5v", c_und_p, "poly3", 0.50, 0.020, "aft_log"),
    ("rkhs_aft_rbf_g02_und5v", c_und_p, "rbf", 0.20, 0.004, "aft_log"),
    ("rkhs_aft_rbf_g04_und5v", c_und_p, "rbf", 0.40, 0.008, "aft_log"),
    ("rkhs_aft_lap_g02_und5v", c_und_p, "lap", 0.20, 0.015, "aft_log"),
    ("rkhs_aft_add_g05_und5v", c_und_p, "add", 0.50, 0.015, "aft_log"),
    ("rkhs_aft_add_g05_l008", c_und_p, "add", 0.50, 0.008, "aft_log"),
    ("rkhs_aft_add_g10_und5v", c_und_p, "add", 1.00, 0.015, "aft_log"),
    # DOM undated ~78 cols (5-view)
    ("rkhs_aft_poly2_domu5v", c_domu_p, "poly2", 0.30, 0.015, "aft_log"),
    ("rkhs_aft_rbf_domu5v", c_domu_p, "rbf", 0.20, 0.005, "aft_log"),
    ("rkhs_aft_lap_domu5v", c_domu_p, "lap", 0.20, 0.015, "aft_log"),
    ("rkhs_aft_add_domu5v", c_domu_p, "add", 0.50, 0.015, "aft_log"),
    # DOM full ~90 cols (5-view)
    ("rkhs_aft_poly2_dom5v", c_dom_p, "poly2", 0.30, 0.015, "aft_log"),
    ("rkhs_aft_add_dom5v", c_dom_p, "add", 0.50, 0.015, "aft_log"),
    # Full v4 202 cols (5-view)
    ("rkhs_aft_rbf_v45v", c_v4_p, "rbf", 0.20, 0.005, "aft_log"),
    ("rkhs_aft_add_v45v", c_v4_p, "add", 0.50, 0.015, "aft_log"),
    # Pairwise & Cox losses on best nonlinear kernels (lap/rbf/add/poly3)
    ("rkhs_pair_rbf_und5v", c_und_p, "rbf", 0.20, 0.004, "pair"),
    ("rkhs_pair_add_und5v", c_und_p, "add", 0.50, 0.015, "pair"),
    ("rkhs_pair_lap_und5v", c_und_p, "lap", 0.20, 0.015, "pair"),
    ("rkhs_pair_poly3_und5v", c_und_p, "poly3", 0.50, 0.020, "pair"),
    ("rkhs_cox_add_und5v", c_und_p, "add", 0.50, 0.020, "cox"),
    ("rkhs_cox_rbf_und5v", c_und_p, "rbf", 0.20, 0.005, "cox"),
]:
    eval_run(nm, f"rkhs_{loss}", kind, c_obj, lambda k=kind, gv=g, l=l2v, lo=loss: RKHSModel(k, gv, l, lo, 99.0), five_view=True)

print("\n=== 3) HORIZON LOGREG (NON-PH) + MULTI-SCALE CATAFT (RSM=0.35) ===", flush=True)
eval_run("horiz_lr_und5v_c05", "horiz_lr", "und_p5v", c_und_p, lambda: HorizonLogReg(C=0.05), five_view=True)
eval_run("horiz_lr_und5v_c02", "horiz_lr", "und_p5v", c_und_p, lambda: HorizonLogReg(C=0.02), five_view=True)
eval_run("horiz_lr_domu5v_c05", "horiz_lr", "domu_p5v", c_domu_p, lambda: HorizonLogReg(C=0.05), five_view=True)
eval_run("horiz_lr_v3cnt_c05", "horiz_lr", "v3_cnt", c_v3_cnt, lambda: HorizonLogReg(C=0.05))
eval_run("cat_ms_aft_und", "cat_aft", "und_nan", c_und_nan, lambda: MultiScaleCatAFT(seeds=(42,43,44,45), rsm=0.35, depth=2, l2=30.0, iters=550))
eval_run("cat_ms_aft_domu", "cat_aft", "domu_nan", c_domu_nan, lambda: MultiScaleCatAFT(seeds=(42,43,44,45), rsm=0.35, depth=2, l2=30.0, iters=550))

# === 4) RANKING & ENSEMBLES VS V6 (0.65456 / 0.65615 Pool / 0.66848 TProxy) ===
registry.sort(key=lambda x: -x["cv"])
v6_pairs = [("und_aft_5v_l1.5", 0.37), ("und_poly_5v_l0.015", 0.23), ("v3_aft_log_cnt", 0.32), ("rmst_ridge_v3cnt", 0.08)]
def z(a): return (a - a.mean()) / max(a.std(), 1e-8)
def mix(pairs):
    o = np.zeros((n_rep, n_tr)); tot = sum(w for _, w in pairs)
    for r in range(n_rep):
        for nm, w in pairs: o[r] += (w / tot) * z(oof_store[nm][r])
    return o

v6_mean = mix(v6_pairs).mean(axis=0)
print("\n=== TOP 20 SINGLE MODELS ===", flush=True)
for r in registry[:20]:
    cr = float(spearmanr(v6_mean, oof_store[r["name"]].mean(axis=0)).statistic)
    r["corr_v6"] = cr
    print(f"  {r['name']:30s} | {r['view']:8s} | CV={r['cv']:.5f} | Pool={r['pooled']:.5f} | TPrx={r['tproxy']:.5f} | Elig={r['elig']:.5f} | corr={cr:.3f}", flush=True)

def check_b(label, pairs):
    o = mix(pairs)
    ev = evaluate_repeated_oof(train_df, o)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], o[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    el = float(np.mean([harrell_c_index(t_all[elig_mask], o[r, elig_mask], e_all[elig_mask]) for r in range(n_rep)]))
    pb = paired_bootstrap_compare(t_all, e_all, o.mean(axis=0), v6_mean, frac=0.65, n_boot=2000, seed=42)
    print(f"  {label:32s} | CV={ev['mean_repeat_cv']:.5f} | Pool={ev['pooled_avg_oof_cv']:.5f} | TPrx={tp:.5f} | Elig={el:.5f} | d_v6={pb['mean_diff']:+.5f} P(>v6)={pb['prob_a_better']:.3f}", flush=True)
    return {"label": label, "pairs": pairs, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "elig": el, "pb_vs_v6": pb}

top_aft_k = [r["name"] for r in registry if r["family"] == "rkhs_aft_log"][0]
top_add = max([r for r in registry if "add" in r["name"]], key=lambda x: x["cv"])["name"]
top_rbf = max([r for r in registry if "rbf" in r["name"]], key=lambda x: x["cv"])["name"]
top_lap = max([r for r in registry if "lap" in r["name"]], key=lambda x: x["cv"])["name"]
top_dom = max([r for r in registry if "dom" in r["name"]], key=lambda x: x["cv"])["name"]
top_hlr = max([r for r in registry if r["family"] == "horiz_lr"], key=lambda x: x["cv"])["name"]
top_cat = max([r for r in registry if r["family"] == "cat_aft"], key=lambda x: x["cv"])["name"]
print("\nPicks:", dict(rkhs_aft=top_aft_k, add=top_add, rbf=top_rbf, lap=top_lap, dom=top_dom, hlr=top_hlr, cat=top_cat), flush=True)

print("\n=== V9 ENSEMBLES VS V6 (0.65456 CV / 0.65615 Pool / 0.66848 TProxy) ===", flush=True)
blends = [
    check_b("V6_4model_rmst_ref", v6_pairs),
    check_b("V9_rkhs_multi_kernel_only", [
        (top_aft_k, 0.25), (top_add, 0.25), (top_rbf, 0.20), (top_lap, 0.15), ("und_aft_5v_l1.5", 0.15),
    ]),
    check_b("V9_rkhs_plus_v3cnt", [
        (top_aft_k, 0.22), (top_add, 0.20), (top_rbf, 0.12), (top_lap, 0.10),
        ("v3_aft_log_cnt", 0.28), ("rmst_ridge_v3cnt", 0.08),
    ]),
    check_b("V9_grand_all_families", [
        ("und_aft_5v_l1.5", 0.18), (top_aft_k, 0.16), (top_add, 0.14), (top_rbf, 0.08), (top_lap, 0.06),
        ("v3_aft_log_cnt", 0.20), ("rmst_ridge_v3cnt", 0.05), (top_hlr, 0.06), (top_cat, 0.07),
    ]),
    check_b("V9_v6_plus_rbf_add_dom", [
        ("und_aft_5v_l1.5", 0.22), ("und_poly_5v_l0.015", 0.12), (top_add, 0.12), (top_rbf, 0.10),
        (top_dom, 0.10), ("v3_aft_log_cnt", 0.26), ("rmst_ridge_v3cnt", 0.08),
    ]),
    check_b("V9_v6_plus_add_lap_hlr", [
        ("und_aft_5v_l1.5", 0.25), ("und_poly_5v_l0.015", 0.12), (top_add, 0.14), (top_lap, 0.08),
        ("v3_aft_log_cnt", 0.26), ("rmst_ridge_v3cnt", 0.07), (top_hlr, 0.08),
    ]),
    check_b("V9_clean_undated_rkhs_cat", [
        ("und_aft_5v_l1.5", 0.22), (top_aft_k, 0.20), (top_add, 0.18), (top_rbf, 0.14), (top_lap, 0.08),
        (top_hlr, 0.08), (top_cat, 0.10),
    ]),
    check_b("V9_v6_plus_cat_ms", [
        ("und_aft_5v_l1.5", 0.34), ("und_poly_5v_l0.015", 0.20), ("v3_aft_log_cnt", 0.28),
        ("rmst_ridge_v3cnt", 0.06), (top_cat, 0.12),
    ]),
]

winner = max(blends, key=lambda b: b["cv"])
safe_t = [b for b in blends if b["label"] == "V9_clean_undated_rkhs_cat"][0]
print(f"\nWINNER: {winner['label']} | CV={winner['cv']:.5f} Pool={winner['pooled']:.5f} TPrx={winner['tproxy']:.5f} Elig={winner['elig']:.5f} P(>v6)={winner['pb_vs_v6']['prob_a_better']:.3f}", flush=True)

def save_sub(b, fname):
    pred = np.zeros(n_te, dtype=np.float64); tot = sum(w for _, w in b["pairs"])
    for nm, w in b["pairs"]:
        om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
        pred += (w / tot) * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))
    sub = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred})
    sub.to_csv(fname, index=False)
    print(f"Validated {fname}:", validate_submission(sub, test_df, allow_constant_small=(n_te <= 5)), flush=True)

save_sub(winner, "submission.csv")
save_sub(safe_t, "submission_v9_undated_safe.csv")

Path("v9_report.json").write_text(json.dumps({"registry": registry, "blends": blends, "winner": winner}, indent=2), encoding="utf-8")
np.savez_compressed("oof_v9.npz", **oof_store)
np.savez_compressed("test_v9.npz", **test_store)
print("V9 COMPLETE & SAVED.", flush=True)
'''

    nb = {
        "cells": [
            _md("# Novartis Breast Cancer — v9 RKHS Landmark AFT (6 Kernels × 5-View + Horizon LogReg + Multi-Scale CatBoostAFT)\n\n"
                "Kaggle CPU, `Internet OFF`, zero GPU queue, zero external weights, zero LB-probed negative weights.", "v9_intro"),
            *mod_cells,
            _code(runner, "v9_run"),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_v9_rkhs_aft.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-v9-rkhs-aft",
        "title": "novartis-bc-v9-rkhs-aft",
        "code_file": "novartis_v9_rkhs_aft.ipynb",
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
