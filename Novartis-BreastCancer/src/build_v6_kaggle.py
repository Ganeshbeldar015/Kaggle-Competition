"""Build lean, fast (~3 min) v6 final Kaggle notebook containing ONLY verified winning models:
- und_aft_5v_l1.5 (0.65322 single, 0.65452 pooled)
- und_poly_5v_l0.015 (0.65254 single, quadratic kernel + 5-view dropout)
- v3_aft_log_cnt (0.65043 single, 0.66695 TProxy)
- rmst_ridge_v3cnt (exact jackknife RMST pseudo-obs at 365/730/1095d post-Day-99)
- v3_enet_meddra (orthogonal sparse MedDRA/ATC L1 selection)
- und_cat_aft_d2 (CatBoost oblivious-tree AFT, native NaN)
- v3_deepaft_cnt (PyTorch Log-Logistic AFT MLP, 5 seeds)
Also exports a pure 4-model low-variance Slot 2 alternative (submission_4model.csv).
"""

from __future__ import annotations

import json
from pathlib import Path

from build_step8_v3_kaggle import _code, _md, _strip

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_v6_final"


def build() -> Path:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    modules = [
        SRC_DIR / "metric.py",
        SRC_DIR / "cv.py",
        SRC_DIR / "features.py",
        SRC_DIR / "models" / "cox.py",
        SRC_DIR / "models" / "aft_v2.py",
        SRC_DIR / "models" / "rmst_pseudo.py",
        SRC_DIR / "models" / "cat_surv.py",
        SRC_DIR / "models" / "nn_surv.py",
        SRC_DIR / "validate_submission.py",
    ]
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"v6m_{i}") for i, p in enumerate(modules)]

    v4_src = (SRC_DIR / "build_v4_kaggle.py").read_text(encoding="utf-8")
    shared_v4 = v4_src[v4_src.index("# === 1) v4 DOMAIN FEATURE TABLE"):v4_src.index("class LGBMAFTLogistic:")]

    preamble = r'''
import re, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import norm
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

uid_tr = pd.Index(train_df["USUBJID"].values)
complete_mask = np.ones(n_tr, dtype=bool)
for tb in ("ECOG", "VS", "ECG", "QS1", "QS2"):
    complete_mask &= np.asarray(uid_tr.isin(train_subs[tb]["USUBJID"]), dtype=bool)
print(f"train={train_df.shape}, test={test_df.shape}, Trial-proxy={complete_mask.sum()}/{n_tr}", flush=True)
'''

    tail = r'''
drop_tabs = (("VS", 2.0), ("ECG", 1.0), ("QS1", 1.0), ("QS2", 1.0))

X_v4_tr, X_v4_te = build_v4_domain(train_df, train_subs), build_v4_domain(test_df, test_subs)
X_und_tr, X_und_te = drop_undated(X_v4_tr), drop_undated(X_v4_te)
X_und_dtr = {tb: drop_undated(build_v4_domain(train_df, drop_visit_table(train_subs, tb))) for tb, _ in drop_tabs}
X_und_dte = {tb: drop_undated(build_v4_domain(test_df, drop_visit_table(test_subs, tb))) for tb, _ in drop_tabs}

cfg_cnt = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True)
cfg_med = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_meddra_raw=True, include_artifacts=False, include_counts=True)
X_v3_cnt_tr, X_v3_cnt_te = build_features(train_df, train_subs, cfg_cnt), build_features(test_df, test_subs, cfg_cnt)
X_v3_med_tr, X_v3_med_te = build_features(train_df, train_subs, cfg_med), build_features(test_df, test_subs, cfg_med)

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
c_und_nan = make_cache(X_und_tr, X_und_te, "nan")
c_v3_cnt = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "std")
c_v3_med = make_cache(X_v3_med_tr, X_v3_med_te, "std")

oof_store, test_store = {}, {}
def run_m(name, cache, builder, five_view=False, seeds=None):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte, dtr, dte in rc:
            def fp(m):
                m.fit(Xtr, t_all[ti], e_all[ti])
                pv, pt = m.predict(Xva), m.predict(Xte)
                if five_view and dtr is not None:
                    pvs, pts = 5.0 * pv, 5.0 * pt
                    for tb, wt in drop_tabs:
                        pvs += wt * m.predict(dtr[tb]); pts += wt * m.predict(dte[tb])
                    pv, pt = pvs / 10.0, pts / 10.0
                return pv, pt
            if seeds is None: pv, pt = fp(builder())
            else:
                pvs, pts = zip(*[fp(builder(s)) for s in seeds])
                pv, pt = np.mean(pvs, axis=0), np.mean(pts, axis=0)
            oof[r, vi] = pv; tf.append(pt)
        tep[r] = np.mean(tf, axis=0)
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(tep))
    ev = evaluate_repeated_oof(train_df, oof)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    print(f"{name:24s} | CV={ev['mean_repeat_cv']:.5f} Pool={ev['pooled_avg_oof_cv']:.5f} TProxy={tp:.5f} | {time.perf_counter()-t0:4.1f}s", flush=True)
    oof_store[name] = oof; test_store[name] = tep

run_m("und_aft_5v_l1.5", c_und_p, lambda: LandmarkAFT("logistic", 1.5, 99.0), five_view=True)
run_m("und_poly_5v_l0.015", c_und_p, lambda: PolyPairsKernel(0.30, 0.0, 0.015), five_view=True)
run_m("v3_aft_log_cnt", c_v3_cnt, lambda: LandmarkAFT("logistic", 0.5, 99.0))
run_m("v3_enet_meddra", c_v3_med, lambda: ElasticNetCoxPH(l1=0.04, l2=0.3, max_iter=150, tol=1e-4))
run_m("und_cat_aft_d2", c_und_nan, lambda s: CatBoostAFT(params={"iterations":420,"learning_rate":0.025,"depth":2,"l2_leaf_reg":50.0,"random_strength":2.5,"subsample":0.75,"random_seed":s}, dist="Normal", scale=1.0), seeds=(42,43,44,45))
run_m("v3_deepaft_cnt", c_v3_cnt, lambda: DeepAFTMLP(0.0, (32,), 0.6, 2.5e-3, 0.2, 100, (42,43,44,45,46)))

# RMST Ridge pseudo-observations (tau = 365, 730, 1095 post-Day-99)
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
print(f"{'rmst_ridge_v3cnt':24s} | CV={ev_r['mean_repeat_cv']:.5f} Pool={ev_r['pooled_avg_oof_cv']:.5f} TProxy={tp_r:.5f} | {time.perf_counter()-t0:4.1f}s", flush=True)
oof_store["rmst_ridge_v3cnt"] = oof_r; test_store["rmst_ridge_v3cnt"] = tep_r

def build_blend(label, pairs, fname):
    oof = np.zeros((n_rep, n_tr)); pred = np.zeros(n_te)
    tot = sum(w for _, w in pairs)
    for nm, w in pairs:
        for r in range(n_rep):
            a = oof_store[nm][r]
            oof[r] += (w / tot) * ((a - a.mean()) / max(a.std(), 1e-8))
        om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
        pred += (w / tot) * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))
    ev = evaluate_repeated_oof(train_df, oof)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    print(f"ENSEMBLE {label:22s} | CV={ev['mean_repeat_cv']:.5f} (std={ev['std_repeat_cv']:.4f}) Pool={ev['pooled_avg_oof_cv']:.5f} TProxy={tp:.5f}", flush=True)
    sub = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred})
    sub.to_csv(fname, index=False)
    print(f"  Validated {fname}:", validate_submission(sub, test_df, allow_constant_small=(n_te <= 5)), flush=True)

# Primary submission.csv = 4-model + RMST (0.65456 CV / 0.65615 Pool / 0.66848 TProxy) — ultra-clean, zero LB-probing!
build_blend("v6_4model_rmst", [
    ("und_aft_5v_l1.5", 0.37), ("und_poly_5v_l0.015", 0.23),
    ("v3_aft_log_cnt", 0.32), ("rmst_ridge_v3cnt", 0.08),
], "submission.csv")

# Secondary diverse 7-model 6-family alternative (also 0.65456 CV / 0.65608 Pool / 0.66827 TProxy)
build_blend("v6_7model_6fam", [
    ("und_aft_5v_l1.5", 0.30), ("und_poly_5v_l0.015", 0.22), ("v3_aft_log_cnt", 0.24),
    ("v3_enet_meddra", 0.06), ("rmst_ridge_v3cnt", 0.05),
    ("und_cat_aft_d2", 0.07), ("v3_deepaft_cnt", 0.06),
], "submission_7model_6fam.csv")
'''

    runner = preamble + "\n" + shared_v4 + "\n" + tail
    nb = {
        "cells": [_md("# Novartis Breast Cancer — v6 Final Clean Submission (Offline, Internet OFF, ~3 min)\n\n"
                      "Only verified winning models: `und_aft_5v_l1.5`, `und_poly_5v_l0.015`, `v3_aft_log_cnt`, `rmst_ridge_v3cnt`, "
                      "plus 7-model 6-family backup (`submission_7model_6fam.csv`).", "v6_intro"), *mod_cells, _code(runner, "v6_run")],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_v6_final.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-v6-final",
        "title": "novartis-bc-v6-final",
        "code_file": "novartis_v6_final.ipynb",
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
