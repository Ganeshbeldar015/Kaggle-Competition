"""Build v5 Kaggle champions notebook:
- Tunes und_aft_log_5view (l2 0.8..6.0), v4_aft_log_5view, und_poly_q03_5view (l2 0.006..0.03),
  and adds PolyPairs + 5-view dropout on our high-TProxy v3_cnt view.
- Adds exact vectorized Jackknife RMST pseudo-observations (tau=365, 730, 1095 post-Day-99)
  with 4 diverse continuous regressors: Ridge, SVR(rbf), ExtraTreesRegressor, HistGradientBoosting.
- Compares every blend honestly on 5x5 CV + Trial-Proxy CV + 65% paired bootstrap vs B4 (LB=0.69) and V4 (0.65444).
100% Kaggle CPU compute, Internet OFF, zero LB-probed negative weights.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_step8_v3_kaggle import _code, _md, _strip

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_v5_kaggle"


def build() -> Path:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    modules = [
        SRC_DIR / "metric.py",
        SRC_DIR / "cv.py",
        SRC_DIR / "features.py",
        SRC_DIR / "models" / "cox.py",
        SRC_DIR / "models" / "aft_v2.py",
        SRC_DIR / "models" / "rmst_pseudo.py",
        SRC_DIR / "models" / "rf_ipcw.py",
        SRC_DIR / "models" / "lgb_surv.py",
        SRC_DIR / "models" / "cat_surv.py",
        SRC_DIR / "models" / "nn_surv.py",
        SRC_DIR / "validate_submission.py",
    ]
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"v5m_{i}") for i, p in enumerate(modules)]

    # Reuse build_v4_domain, drop_undated, ProbitScaler, PolyPairsKernel, DeepAFTMLP, LGBMAFTLogistic directly from build_v4_kaggle source
    v4_src = (SRC_DIR / "build_v4_kaggle.py").read_text(encoding="utf-8")
    # Extract between "# === 1) v4 DOMAIN FEATURE TABLE" and "# Build all feature views"
    start_marker = "# === 1) v4 DOMAIN FEATURE TABLE"
    end_marker = "# Build all feature views"
    shared_v4_code = v4_src[v4_src.index(start_marker):v4_src.index(end_marker)]

    preamble = r'''
import json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
from scipy.stats import norm, rankdata, spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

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

uid_tr = pd.Index(train_df["USUBJID"].values)
complete_mask = np.ones(n_tr, dtype=bool)
for tb in ("ECOG", "VS", "ECG", "QS1", "QS2"):
    complete_mask &= np.asarray(uid_tr.isin(train_subs[tb]["USUBJID"]), dtype=bool)
print(f"train={train_df.shape}, test={test_df.shape}, Trial-proxy={complete_mask.sum()}/{n_tr}", flush=True)
'''

    runner_tail = r'''
# Quick RMST pseudo-obs sanity check on Kaggle
z_chk = compute_rmst_pseudo_obs(np.array([150.,250.,400.,700.]), np.ones(4, int), 365.0, 99.0)
np.testing.assert_allclose(z_chk, [51.,151.,301.,365.], atol=1e-9)
print("RMST pseudo-obs check PASSED.", flush=True)

# Build feature views
drop_tabs = (("VS", 2.0), ("ECG", 1.0), ("QS1", 1.0), ("QS2", 1.0))
X_v4_tr, X_v4_te = build_v4_domain(train_df, train_subs), build_v4_domain(test_df, test_subs)
X_und_tr, X_und_te = drop_undated(X_v4_tr), drop_undated(X_v4_te)
X_v4_dtr = {tb: build_v4_domain(train_df, drop_visit_table(train_subs, tb)) for tb, _ in drop_tabs}
X_v4_dte = {tb: build_v4_domain(test_df, drop_visit_table(test_subs, tb)) for tb, _ in drop_tabs}
X_und_dtr = {tb: drop_undated(X_v4_dtr[tb]) for tb, _ in drop_tabs}
X_und_dte = {tb: drop_undated(X_v4_dte[tb]) for tb, _ in drop_tabs}

slim_re = re.compile(r"^(q1_|q2_|q_|g_|pr_|ecog_x_symp|ecog_x_reserve)")
X_v4s_tr = X_v4_tr[[c for c in X_v4_tr.columns if not slim_re.match(c)]].copy()
X_v4s_te = X_v4_te[[c for c in X_v4_te.columns if not slim_re.match(c)]].copy()

cfg_cnt = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True)
cfg_clean = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False)
cfg_rich = FeatureConfig(tables=("PriorMED","PriorRAD","PriorSUR","ECOG","VS","QS1","QS2","ECG"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, ecg_minimal=True, include_artifacts=False, include_counts=True)
cfg_med = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_meddra_raw=True, include_artifacts=False, include_counts=True)

X_v3_cnt_tr, X_v3_cnt_te = build_features(train_df, train_subs, cfg_cnt), build_features(test_df, test_subs, cfg_cnt)
X_v3_clean_tr, X_v3_clean_te = build_features(train_df, train_subs, cfg_clean), build_features(test_df, test_subs, cfg_clean)
X_v3_rich_tr, X_v3_rich_te = build_features(train_df, train_subs, cfg_rich), build_features(test_df, test_subs, cfg_rich)
X_v3_med_tr, X_v3_med_te = build_features(train_df, train_subs, cfg_med), build_features(test_df, test_subs, cfg_med)

# Modality-dropout views for v3_rich (only has VS/ECG/QS1/QS2)
X_v3r_dtr = {tb: build_features(train_df, drop_visit_table(train_subs, tb), cfg_rich) for tb, _ in drop_tabs}
X_v3r_dte = {tb: build_features(test_df, drop_visit_table(test_subs, tb), cfg_rich) for tb, _ in drop_tabs}

def make_cache(Xtr_df, Xte_df, mode="std", dtr_map=None, dte_map=None):
    cache = []
    for rep in splits:
        rc = []
        for ti, vi in rep:
            if mode == "probit":
                p = ProbitScaler().fit(Xtr_df.iloc[ti])
            elif mode == "nan":
                p = FoldPreprocessor(scale=False, impute=False).fit(Xtr_df.iloc[ti])
            else:
                p = FoldPreprocessor(scale=True, impute=True).fit(Xtr_df.iloc[ti])
            dtr = {tb: p.transform(dtr_map[tb].iloc[vi]) for tb, _ in drop_tabs} if dtr_map else None
            dte = {tb: p.transform(dte_map[tb]) for tb, _ in drop_tabs} if dte_map else None
            rc.append((ti, vi, p.transform(Xtr_df.iloc[ti]), p.transform(Xtr_df.iloc[vi]), p.transform(Xte_df), dtr, dte))
        cache.append(rc)
    return cache

c_v4_p = make_cache(X_v4_tr, X_v4_te, "probit", X_v4_dtr, X_v4_dte)
c_und_p = make_cache(X_und_tr, X_und_te, "probit", X_und_dtr, X_und_dte)
c_v4s_p = make_cache(X_v4s_tr, X_v4s_te, "probit")
c_und_nan = make_cache(X_und_tr, X_und_te, "nan")
c_v4_nan = make_cache(X_v4_tr, X_v4_te, "nan")
c_v3_cnt = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "std")
c_v3_cnt_p = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "probit")
c_v3_clean_nan = make_cache(X_v3_clean_tr, X_v3_clean_te, "nan")
c_v3_cnt_nan = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "nan")
c_v3_rich = make_cache(X_v3_rich_tr, X_v3_rich_te, "std", X_v3r_dtr, X_v3r_dte)
c_v3_rich_p = make_cache(X_v3_rich_tr, X_v3_rich_te, "probit", X_v3r_dtr, X_v3r_dte)
c_v3_med = make_cache(X_v3_med_tr, X_v3_med_te, "std")

# Precompute exact fold-local Jackknife RMST pseudo-observations at tau = 365, 730, 1095 (fit strictly on tr_idx!)
TAUS = (365.0, 730.0, 1095.0)
pseudo_cache = {}
for r, rep in enumerate(splits):
    for f, (ti, _) in enumerate(rep):
        zs = [compute_rmst_pseudo_obs(t_all[ti], e_all[ti], tau, time_shift=99.0) for tau in TAUS]
        # Standardize each horizon target inside fold so horizons combine equally
        zs_n = [(z - float(z.mean())) / max(float(z.std()), 1e-8) for z in zs]
        pseudo_cache[(r, f)] = (zs_n, np.mean(zs_n, axis=0))

oof_store, test_store, registry = {}, {}, []

def eval_save(name, fam, view, cache, builder, five_view=False, seeds=None):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte, dtr, dte in rc:
            def run_m(m):
                m.fit(Xtr, t_all[ti], e_all[ti])
                pv = m.predict(Xva); pt = m.predict(Xte)
                if five_view and dtr is not None:
                    pvs = 5.0 * pv; pts = 5.0 * pt
                    for tb, wt in drop_tabs:
                        pvs += wt * m.predict(dtr[tb]); pts += wt * m.predict(dte[tb])
                    pv, pt = pvs / 10.0, pts / 10.0
                return pv, pt
            if seeds is None:
                pv, pt = run_m(builder())
            else:
                pvs, pts = zip(*[run_m(builder(s)) for s in seeds])
                pv, pt = np.mean(pvs, axis=0), np.mean(pts, axis=0)
            oof[r, vi] = pv; tf.append(pt)
        tep[r] = np.mean(tf, axis=0)
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(tep)), f"NaN in {name}"
    ev = evaluate_repeated_oof(train_df, oof)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    dt = time.perf_counter() - t0
    meta = {"name": name, "family": fam, "view": view, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "sec": round(dt, 1)}
    registry.append(meta); oof_store[name] = oof; test_store[name] = tep
    print(f"{name:32s} | {view:8s} | CV={meta['cv']:.5f} | Pool={meta['pooled']:.5f} | TProxy={tp:.5f} | {dt:4.1f}s", flush=True)

def eval_rmst(name, fam, view, cache, reg_builder, five_view=False):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    for r, rc in enumerate(cache):
        tf = []
        for f, (ti, vi, Xtr, Xva, Xte, dtr, dte) in enumerate(rc):
            zs_n, _ = pseudo_cache[(r, f)]
            pva_h, pte_h = [], []
            for z_y in zs_n:
                reg = reg_builder().fit(Xtr, z_y)
                pv = -reg.predict(Xva); pt = -reg.predict(Xte)
                if five_view and dtr is not None:
                    pvs = 5.0 * pv; pts = 5.0 * pt
                    for tb, wt in drop_tabs:
                        pvs += wt * (-reg.predict(dtr[tb])); pts += wt * (-reg.predict(dte[tb]))
                    pv, pt = pvs / 10.0, pts / 10.0
                pva_h.append(pv); pte_h.append(pt)
            oof[r, vi] = np.mean(pva_h, axis=0)
            tf.append(np.mean(pte_h, axis=0))
        tep[r] = np.mean(tf, axis=0)
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(tep)), f"NaN in {name}"
    ev = evaluate_repeated_oof(train_df, oof)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    dt = time.perf_counter() - t0
    meta = {"name": name, "family": fam, "view": view, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "sec": round(dt, 1)}
    registry.append(meta); oof_store[name] = oof; test_store[name] = tep
    print(f"{name:32s} | {view:8s} | CV={meta['cv']:.5f} | Pool={meta['pooled']:.5f} | TProxy={tp:.5f} | {dt:4.1f}s", flush=True)

print("\n=== 1) FINE L2 SWEEP ON V4/UNDATED 5-VIEW LANDMARK AFT + POLYPAIRS ===", flush=True)
for l2v in (0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
    eval_save(f"und_aft_5v_l{l2v}", "aft", "und_p5v", c_und_p, lambda l=l2v: LandmarkAFT("logistic", l, 99.0), five_view=True)
for l2v in (1.0, 2.0, 4.0):
    eval_save(f"v4_aft_5v_l{l2v}", "aft", "v4_p5v", c_v4_p, lambda l=l2v: LandmarkAFT("logistic", l, 99.0), five_view=True)
eval_save("v3_rich_aft_5v_p", "aft", "v3r_p5v", c_v3_rich_p, lambda: LandmarkAFT("logistic", 1.0, 99.0), five_view=True)
eval_save("v3_rich_aft_5v_s", "aft", "v3r_s5v", c_v3_rich, lambda: LandmarkAFT("logistic", 0.75, 99.0), five_view=True)

for l2v in (0.008, 0.015, 0.025):
    eval_save(f"und_poly_5v_l{l2v}", "poly", "und_p5v", c_und_p, lambda l=l2v: PolyPairsKernel(0.30, 0.0, l), five_view=True)
eval_save("und_poly_no5v_l012", "poly", "und_p", c_und_p, lambda: PolyPairsKernel(0.30, 0.0, 0.012), five_view=False)
eval_save("v4s_poly_l015", "poly", "v4s_p", c_v4s_p, lambda: PolyPairsKernel(0.30, 0.0, 0.015), five_view=False)
eval_save("v3_cnt_poly_p_l02", "poly", "v3c_p", c_v3_cnt_p, lambda: PolyPairsKernel(0.30, 0.0, 0.02), five_view=False)
eval_save("v3_cnt_poly_q0_l02", "poly", "v3c_p", c_v3_cnt_p, lambda: PolyPairsKernel(0.0, 0.0, 0.02), five_view=False)
eval_save("v3_rich_poly_5v", "poly", "v3r_p5v", c_v3_rich_p, lambda: PolyPairsKernel(0.30, 0.0, 0.02), five_view=True)

print("\n=== 2) JACKKNIFE RMST PSEUDO-OBSERVATION MODELS (tau=365,730,1095) ===", flush=True)
eval_rmst("rmst_ridge_und_5v", "rmst_lin", "und_p5v", c_und_p, lambda: Ridge(alpha=600.0), five_view=True)
eval_rmst("rmst_ridge_v4_5v", "rmst_lin", "v4_p5v", c_v4_p, lambda: Ridge(alpha=600.0), five_view=True)
eval_rmst("rmst_ridge_v3cnt", "rmst_lin", "v3_cnt", c_v3_cnt, lambda: Ridge(alpha=400.0))
eval_rmst("rmst_svr_und_5v", "rmst_svr", "und_p5v", c_und_p, lambda: SVR(kernel="rbf", C=0.5, epsilon=0.1), five_view=True)
eval_rmst("rmst_svr_v4_5v", "rmst_svr", "v4_p5v", c_v4_p, lambda: SVR(kernel="rbf", C=0.5, epsilon=0.1), five_view=True)
eval_rmst("rmst_svr_v3cnt", "rmst_svr", "v3_cnt", c_v3_cnt, lambda: SVR(kernel="rbf", C=0.5, epsilon=0.1))
eval_rmst("rmst_et_und", "rmst_et", "und_p", c_und_p, lambda: ExtraTreesRegressor(n_estimators=250, min_samples_leaf=25, max_features=0.35, n_jobs=4, random_state=42))
eval_rmst("rmst_et_v3cnt", "rmst_et", "v3_cnt", c_v3_cnt, lambda: ExtraTreesRegressor(n_estimators=250, min_samples_leaf=25, max_features=0.35, n_jobs=4, random_state=42))
eval_rmst("rmst_hgb_und", "rmst_hgb", "und_nan", c_und_nan, lambda: HistGradientBoostingRegressor(max_depth=2, learning_rate=0.03, max_iter=180, min_samples_leaf=45, l2_regularization=20.0, random_state=42))
eval_rmst("rmst_hgb_v3cnt", "rmst_hgb", "v3c_nan", c_v3_cnt_nan, lambda: HistGradientBoostingRegressor(max_depth=2, learning_rate=0.03, max_iter=180, min_samples_leaf=45, l2_regularization=20.0, random_state=42))

print("\n=== 3) CORE V3 + DIVERSE NON-LINEAR COMPANIONS ===", flush=True)
eval_save("v3_aft_log_cnt", "aft", "v3_cnt", c_v3_cnt, lambda: LandmarkAFT("logistic", 0.5, 99.0))
eval_save("v3_aft_log_cnt_p", "aft", "v3c_p", c_v3_cnt_p, lambda: LandmarkAFT("logistic", 0.75, 99.0))
eval_save("v3_aft_log_rich", "aft", "v3_rich", c_v3_rich, lambda: LandmarkAFT("logistic", 0.75, 99.0))
eval_save("v3_smooth_c_cnt", "rank_c", "v3_cnt", c_v3_cnt, lambda: SmoothConcordanceLinear(l2=1.0, tau=1.0))
eval_save("v3_enet_meddra", "enet", "v3_med", c_v3_med, lambda: ElasticNetCoxPH(l1=0.04, l2=0.3, max_iter=150, tol=1e-4))
eval_save("v3_deepaft_cnt", "nn_aft", "v3_cnt", c_v3_cnt, lambda: DeepAFTMLP(0.0, (32,), 0.6, 2.5e-3, 0.2, 100, (42,43,44,45,46)))
eval_save("und_cat_aft_d2", "cat_aft", "und_nan", c_und_nan, lambda s: CatBoostAFT(params={"iterations":420,"learning_rate":0.025,"depth":2,"l2_leaf_reg":50.0,"random_strength":2.5,"subsample":0.75,"random_seed":s}, dist="Normal", scale=1.0), seeds=(42,43,44,45))
eval_save("v3_lgb_aft_d1", "lgb_aft", "v3_cln", c_v3_clean_nan, lambda s: LGBMAFTLogistic(1.0, {"seed":s}, 320), seeds=(42,43,44))
eval_save("v3_et_disc_cnt", "et_disc", "v3_cnt", c_v3_cnt, lambda: ExtraTreesDiscreteSurvival(10, 400, 60, 0.25))

registry.sort(key=lambda x: -x["cv"])
print("\n=== TOP 18 SINGLE MODELS ===", flush=True)
for r in registry[:18]:
    print(f"  {r['name']:32s} | {r['family']:8s} | CV={r['cv']:.5f} | Pool={r['pooled']:.5f} | TProxy={r['tproxy']:.5f}", flush=True)

def z(a): return (a - a.mean()) / max(a.std(), 1e-8)
def oof_mix(pairs):
    o = np.zeros((n_rep, n_tr)); tot = sum(w for _, w in pairs)
    for r in range(n_rep):
        for nm, w in pairs: o[r] += (w / tot) * z(oof_store[nm][r])
    return o

# Reference: B4 (LB=0.69) and V4 best single
b4_pairs = [("v3_aft_log_cnt",0.25),("v3_aft_log_rich",0.20),("v3_smooth_c_cnt",0.12),("v3_enet_meddra",0.08),
            ("v3_deepaft_cnt",0.12),("und_cat_aft_d2",0.13),("v3_lgb_aft_d1",0.05),("v3_et_disc_cnt",0.05)]
b4_mean = oof_mix(b4_pairs).mean(axis=0)

best_und_aft = max([r for r in registry if r["name"].startswith("und_aft_5v_")], key=lambda x: x["cv"])["name"]
best_v4_aft = max([r for r in registry if r["name"].startswith("v4_aft_5v_")], key=lambda x: x["cv"])["name"]
best_poly = max([r for r in registry if r["family"] == "poly"], key=lambda x: x["cv"])["name"]
best_poly_5v = max([r for r in registry if r["family"] == "poly" and "5v" in r["name"]], key=lambda x: x["cv"])["name"]
best_rmst_lin = max([r for r in registry if r["family"] == "rmst_lin"], key=lambda x: x["cv"])["name"]
best_rmst_svr = max([r for r in registry if r["family"] == "rmst_svr"], key=lambda x: x["cv"])["name"]
best_rmst_tree = max([r for r in registry if r["family"] in ("rmst_et", "rmst_hgb")], key=lambda x: x["cv"])["name"]
print("Best picks:", dict(und_aft=best_und_aft, v4_aft=best_v4_aft, poly=best_poly, poly_5v=best_poly_5v, rmst_lin=best_rmst_lin, rmst_svr=best_rmst_svr, rmst_tree=best_rmst_tree), flush=True)

def check_b(label, pairs):
    o = oof_mix(pairs)
    ev = evaluate_repeated_oof(train_df, o)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], o[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    pb = paired_bootstrap_compare(t_all, e_all, o.mean(axis=0), b4_mean, frac=0.65, n_boot=2000, seed=42)
    print(f"  {label:32s} | CV={ev['mean_repeat_cv']:.5f} | Pool={ev['pooled_avg_oof_cv']:.5f} | TProxy={tp:.5f} | d_B4={pb['mean_diff']:+.5f} P(>B4)={pb['prob_a_better']:.3f}", flush=True)
    return {"label": label, "pairs": pairs, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "pb_vs_b4": pb}

print("\n=== 4) V5 ENSEMBLE COMPARISON VS B4 (LB=0.69) ===", flush=True)
blends = [
    check_b("B4_ref_LB069", b4_pairs),
    check_b("V5_3way_aft5v_poly_v3cnt", [(best_und_aft, 0.40), (best_poly, 0.25), ("v3_aft_log_cnt", 0.35)]),
    check_b("V5_5way_plus_rmst_all", [
        (best_und_aft, 0.28), (best_poly_5v, 0.16), ("v3_aft_log_cnt", 0.22),
        (best_rmst_lin, 0.10), (best_rmst_svr, 0.12), (best_rmst_tree, 0.12),
    ]),
    check_b("V5_grand_all_families", [
        (best_und_aft, 0.22), (best_v4_aft, 0.08), (best_poly_5v, 0.14), ("v3_cnt_poly_p_l02", 0.08),
        ("v3_aft_log_cnt", 0.14), ("v3_enet_meddra", 0.04),
        (best_rmst_lin, 0.05), (best_rmst_svr, 0.08), (best_rmst_tree, 0.05),
        ("v3_deepaft_cnt", 0.05), ("und_cat_aft_d2", 0.05), ("v3_lgb_aft_d1", 0.02),
    ]),
    check_b("V5_aft_poly_rmst_svr_cat_nn", [
        (best_und_aft, 0.24), (best_poly_5v, 0.18), ("v3_aft_log_cnt", 0.18), ("v3_rich_aft_5v_s", 0.08),
        (best_rmst_svr, 0.10), (best_rmst_tree, 0.06), ("v3_deepaft_cnt", 0.06), ("und_cat_aft_d2", 0.06), ("v3_enet_meddra", 0.04),
    ]),
    check_b("V5_rmst_only_check", [(best_rmst_lin, 0.30), (best_rmst_svr, 0.35), (best_rmst_tree, 0.35)]),
    check_b("V5_core_clean_undated_5v", [
        (best_und_aft, 0.35), (best_poly_5v, 0.22), ("rmst_ridge_und_5v", 0.10), ("rmst_svr_und_5v", 0.15), ("rmst_hgb_und", 0.08), ("und_cat_aft_d2", 0.10),
    ]),
    check_b("V5_v3rich5v_und5v_poly_rmst", [
        (best_und_aft, 0.26), ("v3_aft_log_cnt", 0.18), ("v3_rich_aft_5v_s", 0.10), ("v3_rich_poly_5v", 0.10),
        (best_poly_5v, 0.14), (best_rmst_svr, 0.08), (best_rmst_tree, 0.06), ("v3_deepaft_cnt", 0.04), ("und_cat_aft_d2", 0.04),
    ]),
]

# Winner by balanced score: highest CV (check TProxy too!)
best_overall = max(blends, key=lambda b: b["cv"])
best_balanced = max([b for b in blends if b["label"] not in ("B4_ref_LB069", "V5_rmst_only_check")], key=lambda b: 0.65 * b["cv"] + 0.35 * b["tproxy"])
print(f"\nBEST CV:       {best_overall['label']} | CV={best_overall['cv']:.5f} Pool={best_overall['pooled']:.5f} TProxy={best_overall['tproxy']:.5f} P(>B4)={best_overall['pb_vs_b4']['prob_a_better']:.3f}", flush=True)
print(f"BEST BALANCED: {best_balanced['label']} | CV={best_balanced['cv']:.5f} Pool={best_balanced['pooled']:.5f} TProxy={best_balanced['tproxy']:.5f} P(>B4)={best_balanced['pb_vs_b4']['prob_a_better']:.3f}", flush=True)

def make_sub(b):
    pred = np.zeros(n_te, dtype=np.float64)
    tot = sum(w for _, w in b["pairs"])
    for nm, w in b["pairs"]:
        om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
        pred += (w / tot) * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))
    return pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred})

# Default submission.csv = best_overall (pure highest 5x5 CV across all models!)
sub_best = make_sub(best_overall)
sub_bal = make_sub(best_balanced)
sub_best.to_csv("submission.csv", index=False)
sub_best.to_csv("submission_v5_best_cv.csv", index=False)
sub_bal.to_csv("submission_v5_balanced.csv", index=False)
print("Val best_cv:", validate_submission(sub_best, test_df, allow_constant_small=(n_te <= 5)), flush=True)
print("Val balanced:", validate_submission(sub_bal, test_df, allow_constant_small=(n_te <= 5)), flush=True)

Path("v5_report.json").write_text(json.dumps({"registry": registry, "blends": blends, "best_overall": best_overall, "best_balanced": best_balanced}, indent=2), encoding="utf-8")
np.savez_compressed("oof_v5.npz", **oof_store)
np.savez_compressed("test_v5.npz", **test_store)
print("V5 COMPLETE & SAVED.", flush=True)
'''

    runner = preamble + "\n" + shared_v4_code + "\n" + runner_tail
    nb = {
        "cells": [_md("# Novartis Breast Cancer — v5 Champions (Tuned 5-View LandmarkAFT + PolyPairs + Jackknife RMST Pseudo-Obs)", "v5_intro"), *mod_cells, _code(runner, "v5_run")],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_v5_kaggle.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-v5-champions",
        "title": "novartis-bc-v5-champions",
        "code_file": "novartis_v5_kaggle.ipynb",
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
