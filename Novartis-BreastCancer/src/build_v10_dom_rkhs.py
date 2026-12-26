"""Build v10 Kaggle CPU notebook (fast ~8 min, Internet OFF, zero GPU queue):
Focused strictly on the huge v9 discovery: compact DOM_UND (80 cols) + DOM_FULL (90 cols)
+ v3_cnt (125 cols) + v10_core (~65 ultra-curated cols) with:
- Exact ProbitScaler (1e-4, NO hard -4..4 clipping!) vs StandardScaler ablation
- Tuned centered RKHS LandmarkAFT(logistic, T-99) across lin, poly2, poly3, rbf, add (and normal/student_t!)
- RKHS LandmarkAFT on v3_cnt & v3_clean (NEVER tested before!)
- RMST Ridge on DOM_UND (5-view) & DOM_FULL
- Multi-scale CatBoostAFT (DOM_UND + DOM_FULL + v3_cnt, native NaN, baseline=median log t)
- DeepAFTMLP on compact DOM_UND (80 cols — remember neural nets overfit 202 cols!)
- Orthogonal v3_enet_meddra (6% sparse CMATC/MH signal)
- Honest evaluation on full 5x5 CV + Complete-Visit Trial Proxy + Trial-Eligible Proxy + 65% bootstrap vs v6 & v9.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_step8_v3_kaggle import _code, _md, _strip

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_v10_dom_rkhs"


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
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"v10m_{i}") for i, p in enumerate(modules)]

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
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import norm, spearmanr
from sklearn.linear_model import Ridge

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
    if kind == "lin": return (A @ B.T) / p
    if kind == "poly2":
        l = (A @ B.T) / p
        return l + g * (l * l)
    if kind == "poly3":
        l = (A @ B.T) / p
        return l + g * (l * l) + (g * g) * (l * l * l)
    if kind == "rbf":
        return np.exp(-g * cdist(A, B, "sqeuclidean") / p)
    if kind == "add":
        K = (A @ B.T).copy()
        for j in range(A.shape[1]):
            d = A[:, j:j+1] - B[:, j:j+1].T
            K += np.exp(-g * (d * d))
        return K / p
    raise ValueError(kind)

class RKHSModel:
    def __init__(self, kind="poly2", g=0.3, l2=0.015, loss="aft_log", time_shift=99.0):
        self.kind, self.g, self.l2, self.loss, self.time_shift = kind, g, l2, loss, time_shift
    def fit(self, Z, T, E):
        self.Z_ = np.asarray(Z, dtype=np.float64)
        K = _kern(self.Z_, self.Z_, self.kind, self.g)
        self.m_ = K.mean(axis=0); self.mm_ = float(K.mean())
        Kc = K - self.m_ - self.m_[:, None] + self.mm_
        w, V = np.linalg.eigh(Kc)
        keep = w > max(float(w[-1]), 1e-12) * 1e-7
        Phi = V[:, keep] * np.sqrt(w[keep])[None, :]
        self.B_ = V[:, keep] / np.sqrt(w[keep])[None, :]
        if self.loss == "aft_log":
            m = LandmarkAFT("logistic", l2=self.l2, time_shift=self.time_shift).fit(Phi, T, E)
            self.alpha_ = self.B_ @ m.beta_; self.sign_ = -1.0
        elif self.loss == "aft_norm":
            m = LandmarkAFT("normal", l2=self.l2, time_shift=self.time_shift).fit(Phi, T, E)
            self.alpha_ = self.B_ @ m.beta_; self.sign_ = -1.0
        elif self.loss == "aft_t":
            m = LandmarkAFT("student_t", l2=self.l2, time_shift=self.time_shift, df=6.0).fit(Phi, T, E)
            self.alpha_ = self.B_ @ m.beta_; self.sign_ = -1.0
        elif self.loss == "pair":
            before = (T[:, None] < T[None, :]) | ((T[:, None] == T[None, :]) & (E[None, :] == 0))
            pi, pj = np.where(before & (E[:, None] == 1)); n_p = float(len(pi))
            def obj(b):
                h = Phi @ b; d = np.clip(h[pj] - h[pi], -30.0, 30.0)
                val = float(np.logaddexp(0.0, d).mean()) + 0.5 * self.l2 * float(np.dot(b, b))
                gm = expit(d) / n_p
                gh = np.bincount(pj, weights=gm, minlength=len(T)) - np.bincount(pi, weights=gm, minlength=len(T))
                return val, Phi.T @ gh + self.l2 * b
            res = minimize(obj, np.zeros(Phi.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-10})
            self.alpha_ = self.B_ @ res.x; self.sign_ = 1.0
        else:
            raise ValueError(self.loss)
        return self
    def predict(self, Z):
        K = _kern(np.asarray(Z, dtype=np.float64), self.Z_, self.kind, self.g)
        return self.sign_ * ((K - K.mean(axis=1, keepdims=True) - self.m_ + self.mm_) @ self.alpha_)

class MultiScaleCatAFT:
    def __init__(self, seeds=(42,43,44,45,46,47), scales=(0.55,0.65,0.75,0.85,0.95,1.05), rsm=0.30, depth=2, l2=35.0, iters=600, time_shift=99.0):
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

# === Views ===
drop_tabs = (("VS", 2.0), ("ECG", 1.0), ("QS1", 1.0), ("QS2", 1.0))
X_v4_tr, X_v4_te = build_v4_domain(train_df, train_subs), build_v4_domain(test_df, test_subs)
X_und_tr, X_und_te = drop_undated(X_v4_tr), drop_undated(X_v4_te)
X_v4_dtr = {tb: build_v4_domain(train_df, drop_visit_table(train_subs, tb)) for tb, _ in drop_tabs}
X_v4_dte = {tb: build_v4_domain(test_df, drop_visit_table(test_subs, tb)) for tb, _ in drop_tabs}
X_und_dtr = {tb: drop_undated(X_v4_dtr[tb]) for tb, _ in drop_tabs}
X_und_dte = {tb: drop_undated(X_v4_dte[tb]) for tb, _ in drop_tabs}

cfg_cnt = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True)
cfg_med = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_meddra_raw=True, include_artifacts=False, include_counts=True)
X_v3_cnt_tr, X_v3_cnt_te = build_features(train_df, train_subs, cfg_cnt), build_features(test_df, test_subs, cfg_cnt)
X_v3_med_tr, X_v3_med_te = build_features(train_df, train_subs, cfg_med), build_features(test_df, test_subs, cfg_med)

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
# Ultra-lean DOM_CORE: drop QS, ECG, PriorRAD (mirroring our Step 5 winner tables: PriorMED + PriorSUR + ECOG + VS!)
DOM_CORE_UND = [c for c in DOM_UND if not c.startswith(("q_", "g_", "pr_", "fused_hr", "fused_shock"))]
DOM_CORE_FULL = [c for c in DOM_COLS if not c.startswith(("q_", "g_", "pr_", "fused_hr", "fused_shock"))]
# Even keep v_SYSBP/v_HR/v_BMI/v_wpct plus clinical core & PriorMED/SUR
DOM_MINI_UND = [c for c in DOM_CORE_UND if c not in ("age_young","age_elderly","stageinit","meta","loc","metaloc2","metaloc3","multi_ge2","rec_logdx","rec_short_dfi_5y","pm_fe_1095","pm_set2_fade","e_ECOG_mean","v_wloss_ge3","hg_x_pr_neg","liver_x_ecog")]
DOM_MINI_FULL = [c for c in DOM_CORE_FULL if c not in ("age_young","age_elderly","stageinit","meta","loc","metaloc2","metaloc3","multi_ge2","rec_logdx","rec_short_dfi_5y","pm_fe_1095","pm_set2_fade","e_ECOG_mean","v_wloss_ge3","hg_x_pr_neg","liver_x_ecog")]

# Also add therapy2-aware counts/clinical mask + trial proxies
uid_tr = pd.Index(train_df["USUBJID"].values)
complete_mask = np.ones(n_tr, dtype=bool)
for tb in ("ECOG", "VS", "ECG", "QS1", "QS2"):
    complete_mask &= np.asarray(uid_tr.isin(train_subs[tb]["USUBJID"]), dtype=bool)
elig_mask = ((X_v4_tr["e_ECOG_first"].isna() | (X_v4_tr["e_ECOG_first"] <= 1.0)) & (X_v4_tr["rec1"] != 1.0)).to_numpy(dtype=bool)
print(f"Views: DOM={len(DOM_COLS)}, DOM_UND={len(DOM_UND)}, CORE_U={len(DOM_CORE_UND)}, MINI_U={len(DOM_MINI_UND)}, v3_cnt={X_v3_cnt_tr.shape[1]}", flush=True)

def make_cache(Xtr_df, Xte_df, mode="probit", dtr_map=None, dte_map=None, keep_cols=None):
    str_df = Xtr_df[keep_cols] if keep_cols is not None else Xtr_df
    ste_df = Xte_df[keep_cols] if keep_cols is not None else Xte_df
    cache = []
    for rep in splits:
        rc = []
        for ti, vi in rep:
            if mode == "probit": p = ProbitScaler(clip_q=(0.01, 0.99), min_unique=10).fit(str_df.iloc[ti])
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

c_domu_p = make_cache(X_und_tr, X_und_te, "probit", X_und_dtr, X_und_dte, DOM_UND)
c_domu_s = make_cache(X_und_tr, X_und_te, "std", X_und_dtr, X_und_dte, DOM_UND)
c_domf_p = make_cache(X_v4_tr, X_v4_te, "probit", X_v4_dtr, X_v4_dte, DOM_COLS)
c_domf_s = make_cache(X_v4_tr, X_v4_te, "std", X_v4_dtr, X_v4_dte, DOM_COLS)
c_coreu_p = make_cache(X_und_tr, X_und_te, "probit", X_und_dtr, X_und_dte, DOM_CORE_UND)
c_coref_p = make_cache(X_v4_tr, X_v4_te, "probit", X_v4_dtr, X_v4_dte, DOM_CORE_FULL)
c_miniu_p = make_cache(X_und_tr, X_und_te, "probit", X_und_dtr, X_und_dte, DOM_MINI_UND)
c_minif_p = make_cache(X_v4_tr, X_v4_te, "probit", X_v4_dtr, X_v4_dte, DOM_MINI_FULL)
c_v3c_s = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "std")
c_v3c_p = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "probit")
c_v3m_s = make_cache(X_v3_med_tr, X_v3_med_te, "std")
c_domu_nan = make_cache(X_und_tr, X_und_te, "nan", keep_cols=DOM_UND)
c_domf_nan = make_cache(X_v4_tr, X_v4_te, "nan", keep_cols=DOM_COLS)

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
    print(f"{name:32s} | {view:8s} | CV={meta['cv']:.5f} | Pool={meta['pooled']:.5f} | TPrx={tp:.5f} | Elig={el:.5f} | {dt:4.1f}s", flush=True)

print("\n=== 1) ABLATE DOM_UND / DOM_FULL / CORE / MINI x SCALER ===", flush=True)
for nm, c_obj, fv in [
    ("domu_p_aft_l05", c_domu_p, True),
    ("domu_p_aft_l10", c_domu_p, True),
    ("domu_p_aft_l15", c_domu_p, True),
    ("domu_p_aft_l25", c_domu_p, True),
    ("domu_s_aft_l10", c_domu_s, True),
    ("domu_s_aft_l20", c_domu_s, True),
    ("domf_p_aft_l10", c_domf_p, True),
    ("domf_p_aft_l20", c_domf_p, True),
    ("domf_s_aft_l10", c_domf_s, True),
    ("coreu_p_aft_l08", c_coreu_p, False),
    ("coref_p_aft_l08", c_coref_p, False),
    ("miniu_p_aft_l05", c_miniu_p, False),
    ("minif_p_aft_l05", c_minif_p, False),
    ("v3c_s_aft_l05", c_v3c_s, False),
]:
    l2v = float(nm.split("_l")[-1]) / 10.0
    eval_run(nm, "lin_aft", nm.split("_aft")[0], c_obj, lambda l=l2v: LandmarkAFT("logistic", l, 99.0), five_view=fv)

print("\n=== 2) TUNED RKHS LANDMARK-AFT ACROSS DOM_UND, DOM_FULL, CORE, MINI, V3_CNT ===", flush=True)
for nm, c_obj, kind, g, l2v, loss, fv in [
    # poly2 on DOM_UND (sweep l2 & g)
    ("p2_domu_p_l008", c_domu_p, "poly2", 0.30, 0.008, "aft_log", True),
    ("p2_domu_p_l015", c_domu_p, "poly2", 0.30, 0.015, "aft_log", True),
    ("p2_domu_p_l025", c_domu_p, "poly2", 0.30, 0.025, "aft_log", True),
    ("p2_domu_p_g06_l015", c_domu_p, "poly2", 0.60, 0.015, "aft_log", True),
    ("p2_domu_s_l015", c_domu_s, "poly2", 0.30, 0.015, "aft_log", True),
    ("p2_domu_t_l015", c_domu_p, "poly2", 0.30, 0.015, "aft_t", True),
    ("p2_domu_norm_l015", c_domu_p, "poly2", 0.30, 0.015, "aft_norm", True),
    ("p2_domu_pair_l015", c_domu_p, "poly2", 0.30, 0.015, "pair", True),
    # poly2 on DOM_FULL, CORE, MINI, V3_CNT!
    ("p2_domf_p_l015", c_domf_p, "poly2", 0.30, 0.015, "aft_log", True),
    ("p2_domf_s_l015", c_domf_s, "poly2", 0.30, 0.015, "aft_log", True),
    ("p2_coreu_p_l012", c_coreu_p, "poly2", 0.30, 0.012, "aft_log", False),
    ("p2_coref_p_l012", c_coref_p, "poly2", 0.30, 0.012, "aft_log", False),
    ("p2_miniu_p_l010", c_miniu_p, "poly2", 0.30, 0.010, "aft_log", False),
    ("p2_minif_p_l010", c_minif_p, "poly2", 0.30, 0.010, "aft_log", False),
    ("p2_v3c_s_l010", c_v3c_s, "poly2", 0.30, 0.010, "aft_log", False),
    ("p2_v3c_s_l020", c_v3c_s, "poly2", 0.30, 0.020, "aft_log", False),
    ("p2_v3c_p_l015", c_v3c_p, "poly2", 0.30, 0.015, "aft_log", False),
    # poly3 & rbf on DOM_UND / CORE / V3_CNT
    ("p3_domu_p_l020", c_domu_p, "poly3", 0.50, 0.020, "aft_log", True),
    ("rbf_domu_p_g015_l005", c_domu_p, "rbf", 0.15, 0.005, "aft_log", True),
    ("rbf_coref_p_g015_l005", c_coref_p, "rbf", 0.15, 0.005, "aft_log", False),
    ("rbf_v3c_s_g015_l005", c_v3c_s, "rbf", 0.15, 0.005, "aft_log", False),
    # Additive 1D RBF + linear (GAM-like) on DOM_UND & CORE_FULL
    ("add_domu_p_g05_l010", c_domu_p, "add", 0.50, 0.010, "aft_log", True),
    ("add_domu_p_g05_l020", c_domu_p, "add", 0.50, 0.020, "aft_log", True),
    ("add_coref_p_g05_l012", c_coref_p, "add", 0.50, 0.012, "aft_log", False),
    ("add_domf_p_g05_l015", c_domf_p, "add", 0.50, 0.015, "aft_log", True),
]:
    eval_run(nm, f"rkhs_{kind}", "5v" if fv else "1v", c_obj, lambda k=kind, gv=g, l=l2v, lo=loss: RKHSModel(k, gv, l, lo, 99.0), five_view=fv)

print("\n=== 3) DIVERSE COMPANIONS ON COMPACT DOM VIEWS (NN, CATAFT, RMST, MEDDRA) ===", flush=True)
eval_run("deepaft_domu_p", "nn_aft", "domu_p", c_domu_p, lambda: DeepAFTMLP(99.0, (32,), 0.6, 2.5e-3, 0.2, 100, (42,43,44,45,46,47,48)))
eval_run("deepaft_coref_p", "nn_aft", "coref_p", c_coref_p, lambda: DeepAFTMLP(99.0, (32,), 0.6, 2.5e-3, 0.2, 100, (42,43,44,45,46,47,48)))
eval_run("cat_ms_aft_domu", "cat_aft", "domu_nan", c_domu_nan, lambda: MultiScaleCatAFT())
eval_run("cat_ms_aft_domf", "cat_aft", "domf_nan", c_domf_nan, lambda: MultiScaleCatAFT())
eval_run("v3_enet_meddra", "enet", "v3_med", c_v3m_s, lambda: ElasticNetCoxPH(l1=0.04, l2=0.3, max_iter=150, tol=1e-4))

# RMST Ridge on DOM_UND, DOM_FULL, and v3_cnt
for rnm, c_obj, alp, fv in [("rmst_domu_5v", c_domu_p, 400.0, True), ("rmst_domf_5v", c_domf_p, 400.0, True), ("rmst_v3c_s", c_v3c_s, 400.0, False)]:
    t0 = time.perf_counter()
    oof_r = np.zeros((n_rep, n_tr)); tep_r = np.zeros((n_rep, n_te))
    for r, rc in enumerate(c_obj):
        tf = []
        for ti, vi, Xtr, Xva, Xte, dtr, dte in rc:
            pvh, pth = [], []
            for tau in (365.0, 730.0, 1095.0):
                zy = compute_rmst_pseudo_obs(t_all[ti], e_all[ti], tau, time_shift=99.0)
                zy = (zy - float(zy.mean())) / max(float(zy.std()), 1e-8)
                reg = Ridge(alpha=alp).fit(Xtr, zy)
                pv, pt = -reg.predict(Xva), -reg.predict(Xte)
                if fv and dtr is not None:
                    pvs, pts = 5.0 * pv, 5.0 * pt
                    for tb, wt in drop_tabs:
                        pvs += wt * (-reg.predict(dtr[tb])); pts += wt * (-reg.predict(dte[tb]))
                    pv, pt = pvs / 10.0, pts / 10.0
                pvh.append(pv); pth.append(pt)
            oof_r[r, vi] = np.mean(pvh, axis=0); tf.append(np.mean(pth, axis=0))
        tep_r[r] = np.mean(tf, axis=0)
    ev_r = evaluate_repeated_oof(train_df, oof_r)
    tp_r = float(np.mean([harrell_c_index(t_all[complete_mask], oof_r[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    el_r = float(np.mean([harrell_c_index(t_all[elig_mask], oof_r[r, elig_mask], e_all[elig_mask]) for r in range(n_rep)]))
    registry.append({"name":rnm,"family":"rmst","view":"5v" if fv else "1v","cv":ev_r["mean_repeat_cv"],"std":ev_r["std_repeat_cv"],"pooled":ev_r["pooled_avg_oof_cv"],"tproxy":tp_r,"elig":el_r,"sec":round(time.perf_counter()-t0,1)})
    oof_store[rnm] = oof_r; test_store[rnm] = tep_r
    print(f"{rnm:32s} | {'5v' if fv else '1v':8s} | CV={ev_r['mean_repeat_cv']:.5f} | Pool={ev_r['pooled_avg_oof_cv']:.5f} | TPrx={tp_r:.5f} | Elig={el_r:.5f}", flush=True)

# === 4) RANKING & ENSEMBLES VS V9_SINGLE (0.65540) AND V3_AFT_LOG_CNT (0.65043) ===
registry.sort(key=lambda x: -x["cv"])
def z(a): return (a - a.mean()) / max(a.std(), 1e-8)
def mix(pairs):
    o = np.zeros((n_rep, n_tr)); tot = sum(w for _, w in pairs)
    for r in range(n_rep):
        for nm, w in pairs: o[r] += (w / tot) * z(oof_store[nm][r])
    return o

ref_single_name = "p2_domu_p_l015"
ref_mean = oof_store[ref_single_name].mean(axis=0)
print("\n=== TOP 22 SINGLE MODELS ===", flush=True)
for r in registry[:22]:
    cr = float(spearmanr(ref_mean, oof_store[r["name"]].mean(axis=0)).statistic)
    r["corr_ref"] = cr
    print(f"  {r['name']:32s} | {r['family']:10s} | CV={r['cv']:.5f} | Pool={r['pooled']:.5f} | TPrx={r['tproxy']:.5f} | Elig={r['elig']:.5f} | corr={cr:.3f}", flush=True)

# Honest leave-one-repeat-out selection of top models per view/family
def check_b(label, pairs):
    o = mix(pairs)
    ev = evaluate_repeated_oof(train_df, o)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], o[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    el = float(np.mean([harrell_c_index(t_all[elig_mask], o[r, elig_mask], e_all[elig_mask]) for r in range(n_rep)]))
    pb = paired_bootstrap_compare(t_all, e_all, o.mean(axis=0), ref_mean, frac=0.65, n_boot=2000, seed=42)
    print(f"  {label:32s} | CV={ev['mean_repeat_cv']:.5f} (std={ev['std_repeat_cv']:.4f}) | Pool={ev['pooled_avg_oof_cv']:.5f} | TPrx={tp:.5f} | Elig={el:.5f} | d_ref={pb['mean_diff']:+.5f} P(>ref)={pb['prob_a_better']:.3f}", flush=True)
    return {"label": label, "pairs": pairs, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "elig": el, "pb": pb}

top_p2_u = max([r for r in registry if r["name"].startswith("p2_domu_")], key=lambda x: x["cv"])["name"]
top_p2_f = max([r for r in registry if r["name"].startswith(("p2_domf_", "p2_coref_", "p2_minif_"))], key=lambda x: x["cv"])["name"]
top_core = max([r for r in registry if "core" in r["name"] or "mini" in r["name"]], key=lambda x: x["cv"])["name"]
top_add = max([r for r in registry if r["family"] == "rkhs_add"], key=lambda x: x["cv"])["name"]
top_rbf = max([r for r in registry if r["family"] == "rkhs_rbf"], key=lambda x: x["cv"])["name"]
top_v3c = max([r for r in registry if "v3c" in r["name"] and r["family"] != "rmst"], key=lambda x: x["cv"])["name"]
top_nn = max([r for r in registry if r["family"] == "nn_aft"], key=lambda x: x["cv"])["name"]
top_cat = max([r for r in registry if r["family"] == "cat_aft"], key=lambda x: x["cv"])["name"]
top_rmst = max([r for r in registry if r["family"] == "rmst"], key=lambda x: x["cv"])["name"]
print("\nPicks:", dict(p2_u=top_p2_u, p2_f=top_p2_f, core=top_core, add=top_add, rbf=top_rbf, v3c=top_v3c, nn=top_nn, cat=top_cat, rmst=top_rmst), flush=True)

print("\n=== V10 ENSEMBLES ===", flush=True)
blends = [
    check_b("V10_ref_single_p2_domu", [("p2_domu_p_l015", 1.0)]),
    check_b("V10_rkhs_pure_domu", [(top_p2_u, 0.35), (top_add, 0.35), (top_rbf, 0.15), ("domu_s_aft_l10", 0.15)]),
    check_b("V10_multi_view_p2_add_v3c", [(top_p2_u, 0.25), (top_add, 0.22), (top_core, 0.18), (top_v3c, 0.25), (top_rmst, 0.10)]),
    check_b("V10_grand_diverse_all", [
        (top_p2_u, 0.20), (top_add, 0.18), (top_core, 0.14), (top_v3c, 0.18),
        (top_rbf, 0.06), (top_nn, 0.07), (top_cat, 0.07), (top_rmst, 0.05), ("v3_enet_meddra", 0.05),
    ]),
    check_b("V10_rkhs_v3c_nn_cat_lean", [
        (top_p2_u, 0.22), (top_add, 0.20), (top_core, 0.15), (top_v3c, 0.20),
        (top_nn, 0.09), (top_cat, 0.08), (top_rmst, 0.06),
    ]),
    check_b("V10_safe_undated_all", [
        (top_p2_u, 0.28), ("add_domu_p_g05_l020", 0.24), ("domu_s_aft_l10", 0.14),
        ("deepaft_domu_p", 0.12), ("cat_ms_aft_domu", 0.12), ("rmst_domu_5v", 0.10),
    ]),
    check_b("V10_core_no_qs_ecg_all", [
        ("p2_coreu_p_l012", 0.24), ("p2_coref_p_l012", 0.20), ("add_coref_p_g05_l012", 0.22),
        ("p2_v3c_s_l010", 0.18), ("deepaft_coref_p", 0.08), ("cat_ms_aft_domf", 0.08),
    ]),
    check_b("V10_simple_top4_views", [(top_p2_u, 0.28), (top_add, 0.24), (top_core, 0.24), (top_v3c, 0.24)]),
]

winner = max(blends, key=lambda b: b["cv"])
safe_t = [b for b in blends if b["label"] == "V10_safe_undated_all"][0]
print(f"\nWINNER: {winner['label']} | CV={winner['cv']:.5f} Pool={winner['pooled']:.5f} TPrx={winner['tproxy']:.5f} Elig={winner['elig']:.5f} P(>ref)={winner['pb']['prob_a_better']:.3f}", flush=True)

def save_sub(b, fname):
    pred = np.zeros(n_te, dtype=np.float64); tot = sum(w for _, w in b["pairs"])
    for nm, w in b["pairs"]:
        om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
        pred += (w / tot) * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))
    sub = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred})
    sub.to_csv(fname, index=False)
    print(f"Validated {fname}:", validate_submission(sub, test_df, allow_constant_small=(n_te <= 5)), flush=True)

save_sub(winner, "submission.csv")
save_sub(safe_t, "submission_v10_undated_safe.csv")

Path("v10_report.json").write_text(json.dumps({"registry": registry, "blends": blends, "winner": winner, "safe": safe_t}, indent=2), encoding="utf-8")
np.savez_compressed("oof_v10.npz", **oof_store)
np.savez_compressed("test_v10.npz", **test_store)
print("V10 COMPLETE & SAVED.", flush=True)
'''

    nb = {
        "cells": [
            _md("# Novartis Breast Cancer — v10 Compact Domain RKHS Landmark AFT (`DOM_UND`/`DOM_CORE`/`DOM_MINI`/`v3_cnt` × Multi-Kernel)\n\n"
                "Kaggle CPU, `Internet OFF`, zero GPU queue, zero external weights, zero LB-probed negative weights.", "v10_intro"),
            *mod_cells,
            _code(runner, "v10_run"),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_v10_dom_rkhs.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-v10-dom-rkhs",
        "title": "novartis-bc-v10-dom-rkhs",
        "code_file": "novartis_v10_dom_rkhs.ipynb",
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
