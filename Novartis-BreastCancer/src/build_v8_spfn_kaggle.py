"""Build fast (~5 min), full 5x5 Kaggle CPU notebook combining our v6 champions
(0.65456 CV / 0.65615 Pool / 0.66848 TProxy / 0.70 LB) with SHA-256 verified
SurvivalPFN v0.1 across 5 views (cmpu, cmpu_5v, cmp, v3_cnt, lm_2win).

Runs cleanly on CPU (no GPU queue, Internet OFF, fast hidden-test execution).
"""

from __future__ import annotations

import json
from pathlib import Path

from build_step8_v3_kaggle import _code, _md, _strip

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_v8_spfn_final"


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
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"v8m_{i}") for i, p in enumerate(modules)]

    v4_src = (SRC_DIR / "build_v4_kaggle.py").read_text(encoding="utf-8")
    shared_v4 = v4_src[v4_src.index("# === 1) v4 DOMAIN FEATURE TABLE"):v4_src.index("class DeepAFTMLP:")]

    v7_src = (SRC_DIR / "build_v7_tabpfn_kaggle.py").read_text(encoding="utf-8")
    lm_code = v7_src[v7_src.index("def rank01("):v7_src.index("# === Build views ===")]

    runner = r'''
import glob, hashlib, json, os, pathlib, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import norm, rankdata, spearmanr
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

# Load & SHA-256 verify SurvivalPFN v0.1 offline
SPFN_SHA = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
spfn_w = sorted(glob.glob("/kaggle/input/**/survivalpfn_v0.1.pt", recursive=True))[0]
spfn_py = sorted(glob.glob("/kaggle/input/**/survival_estimator.py", recursive=True))[0]
assert hashlib.sha256(pathlib.Path(spfn_w).read_bytes()).hexdigest() == SPFN_SHA, "SurvivalPFN SHA mismatch!"
sys.path.insert(0, str(pathlib.Path(spfn_py).parent.parent))
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
from survivalpfn import SurvivalEstimator
print("SurvivalPFN v0.1 SHA-256 verified & loaded:", spfn_w, flush=True)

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
''' + "\n" + shared_v4 + "\n" + lm_code + r'''
drop_tabs = (("VS", 2.0), ("ECG", 1.0), ("QS1", 1.0), ("QS2", 1.0))

X_v4_tr, X_v4_te = build_v4_domain(train_df, train_subs), build_v4_domain(test_df, test_subs)
X_und_tr, X_und_te = drop_undated(X_v4_tr), drop_undated(X_v4_te)
X_und_dtr = {tb: drop_undated(build_v4_domain(train_df, drop_visit_table(train_subs, tb))) for tb, _ in drop_tabs}
X_und_dte = {tb: drop_undated(build_v4_domain(test_df, drop_visit_table(test_subs, tb))) for tb, _ in drop_tabs}

cfg_cnt = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True)
X_v3_cnt_tr, X_v3_cnt_te = build_features(train_df, train_subs, cfg_cnt), build_features(test_df, test_subs, cfg_cnt)
X_lm_tr, X_lm_te = build_landmark_2win(train_df, train_subs), build_landmark_2win(test_df, test_subs)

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

def make_cache(Xtr_df, Xte_df, mode="std", dtr_map=None, dte_map=None, keep_cols=None):
    cache = []
    sub_tr = Xtr_df[keep_cols] if keep_cols is not None else Xtr_df
    sub_te = Xte_df[keep_cols] if keep_cols is not None else Xte_df
    for rep in splits:
        rc = []
        for ti, vi in rep:
            if mode == "probit": p = ProbitScaler().fit(sub_tr.iloc[ti])
            elif mode == "nan": p = FoldPreprocessor(scale=False, impute=False).fit(sub_tr.iloc[ti])
            else: p = FoldPreprocessor(scale=True, impute=True).fit(sub_tr.iloc[ti])
            if dtr_map is not None:
                dtr = {tb: p.transform((dtr_map[tb][keep_cols] if keep_cols else dtr_map[tb]).iloc[vi]) for tb, _ in drop_tabs}
                dte = {tb: p.transform(dte_map[tb][keep_cols] if keep_cols else dte_map[tb]) for tb, _ in drop_tabs}
            else:
                dtr, dte = None, None
            rc.append((ti, vi, p.transform(sub_tr.iloc[ti]), p.transform(sub_tr.iloc[vi]), p.transform(sub_te), dtr, dte))
        cache.append(rc)
    return cache

c_und_p = make_cache(X_und_tr, X_und_te, "probit", X_und_dtr, X_und_dte)
c_v3_cnt = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "std")
c_cmpu_nan = make_cache(X_und_tr, X_und_te, "nan", X_und_dtr, X_und_dte, keep_cols=COMPACT_UND)
c_cmp_nan = make_cache(X_v4_tr, X_v4_te, "nan", keep_cols=COMPACT_COLS)
c_v3cnt_nan = make_cache(X_v3_cnt_tr, X_v3_cnt_te, "nan")
c_lm_nan = make_cache(X_lm_tr, X_lm_te, "nan")

oof_store, test_store, registry = {}, {}, []

def eval_store(name, fam, view, oof, tep, dt):
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(tep)), f"NaN in {name}"
    ev = evaluate_repeated_oof(train_df, oof)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], oof[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    meta = {"name": name, "family": fam, "view": view, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "sec": round(dt, 1)}
    registry.append(meta); oof_store[name] = oof; test_store[name] = tep
    print(f"{name:26s} | {view:9s} | CV={meta['cv']:.5f} (std={meta['std']:.4f}) | Pool={meta['pooled']:.5f} | TProxy={tp:.5f} | {dt:5.1f}s", flush=True)

# 1) Exact v6 champions (5x5 CV)
print("\n=== 1) V6 CHAMPION BASELINES (FULL 5x5) ===", flush=True)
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

# 2) Full 5x5 SurvivalPFN v0.1 across 5 views! (fast ~40-60s each on CPU!)
print("\n=== 2) SURVIVALPFN v0.1 MULTI-VIEW (FULL 5x5) ===", flush=True)
def run_spfn(name, view, cache, five_view=False, mode="rank_mix"):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    def score_curve(c):
        med = -c.median().detach().numpy().astype(np.float64)
        rm = -c.rmst().detach().numpy().astype(np.float64)
        if mode == "raw_log_med":
            return -np.log(np.maximum(-med, 1.0))
        elif mode == "raw_rmst":
            return rm
        return 0.5 * rank01(med) + 0.5 * rank01(rm)
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte, dtr, dte in rc:
            torch.manual_seed(19 + r)
            m = SurvivalEstimator(device="cpu", model_path=spfn_w).fit(
                X=Xtr.astype(np.float32),
                T=np.maximum(t_all[ti] - 99.0, 1.0).astype(np.float32),
                delta=e_all[ti].astype(np.float32),
            )
            pv = score_curve(m.predict_event_distribution(Xva.astype(np.float32)))
            pt = score_curve(m.predict_event_distribution(Xte.astype(np.float32)))
            if five_view and dtr is not None:
                pvs, pts = 5.0 * pv, 5.0 * pt
                for tb, wt in drop_tabs:
                    pvs += wt * score_curve(m.predict_event_distribution(dtr[tb].astype(np.float32)))
                    pts += wt * score_curve(m.predict_event_distribution(dte[tb].astype(np.float32)))
                pv, pt = pvs / 10.0, pts / 10.0
            oof[r, vi] = pv; tf.append(pt)
        tep[r] = np.mean(tf, axis=0)
    eval_store(name, "spfn", view, oof, tep, time.perf_counter() - t0)

run_spfn("spfn_cmpu", "cmpu_nan", c_cmpu_nan, five_view=False, mode="rank_mix")
run_spfn("spfn_cmpu_raw_rmst", "cmpu_nan", c_cmpu_nan, five_view=False, mode="raw_rmst")
run_spfn("spfn_cmpu_5v", "cmpu_5v", c_cmpu_nan, five_view=True, mode="raw_rmst")
run_spfn("spfn_cmp", "cmp_nan", c_cmp_nan, five_view=False, mode="raw_rmst")
run_spfn("spfn_v3cnt", "v3c_nan", c_v3cnt_nan, five_view=False, mode="raw_rmst")
run_spfn("spfn_lm", "lm_nan", c_lm_nan, five_view=False, mode="raw_rmst")

# 3) Evaluate ensembles honestly against v6_4model_rmst (0.65456 CV / 0.65615 Pool / 0.66848 TProxy / 0.70 LB)
v6_pairs = [("und_aft_5v_l1.5", 0.37), ("und_poly_5v_l0.015", 0.23), ("v3_aft_log_cnt", 0.32), ("rmst_ridge_v3cnt", 0.08)]
def z(a): return (a - a.mean()) / max(a.std(), 1e-8)
def mix(pairs):
    o = np.zeros((n_rep, n_tr)); tot = sum(w for _, w in pairs)
    for r in range(n_rep):
        for nm, w in pairs: o[r] += (w / tot) * z(oof_store[nm][r])
    return o

v6_mean = mix(v6_pairs).mean(axis=0)
print("\n=== CORRELATIONS WITH V6 ===", flush=True)
for r in sorted(registry, key=lambda x: -x["cv"]):
    cr = float(spearmanr(v6_mean, oof_store[r["name"]].mean(axis=0)).statistic)
    r["corr_v6"] = cr
    print(f"  {r['name']:26s} | CV={r['cv']:.5f} | Pool={r['pooled']:.5f} | TProxy={r['tproxy']:.5f} | corr_v6={cr:.3f}", flush=True)

def check_b(label, pairs):
    o = mix(pairs)
    ev = evaluate_repeated_oof(train_df, o)
    tp = float(np.mean([harrell_c_index(t_all[complete_mask], o[r, complete_mask], e_all[complete_mask]) for r in range(n_rep)]))
    pb = paired_bootstrap_compare(t_all, e_all, o.mean(axis=0), v6_mean, frac=0.65, n_boot=2000, seed=42)
    print(f"  {label:32s} | CV={ev['mean_repeat_cv']:.5f} (std={ev['std_repeat_cv']:.4f}) | Pool={ev['pooled_avg_oof_cv']:.5f} | TProxy={tp:.5f} | d_v6={pb['mean_diff']:+.5f} P(>v6)={pb['prob_a_better']:.3f}", flush=True)
    return {"label": label, "pairs": pairs, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "tproxy": tp, "pb_vs_v6": pb}

best_spfn = max([r for r in registry if r["family"] == "spfn"], key=lambda x: x["cv"])["name"]
print("\nBest SurvivalPFN view:", best_spfn, flush=True)

print("\n=== V8 ENSEMBLES VS V6_4MODEL_RMST ===", flush=True)
blends = [
    check_b("V6_4model_rmst_ref", v6_pairs),
    check_b("V8_v6_plus_spfn_06", [("und_aft_5v_l1.5",0.35),("und_poly_5v_l0.015",0.22),("v3_aft_log_cnt",0.30),("rmst_ridge_v3cnt",0.07),(best_spfn,0.06)]),
    check_b("V8_v6_plus_spfn_10", [("und_aft_5v_l1.5",0.33),("und_poly_5v_l0.015",0.21),("v3_aft_log_cnt",0.29),("rmst_ridge_v3cnt",0.07),(best_spfn,0.10)]),
    check_b("V8_v6_plus_spfn_14", [("und_aft_5v_l1.5",0.32),("und_poly_5v_l0.015",0.20),("v3_aft_log_cnt",0.27),("rmst_ridge_v3cnt",0.07),(best_spfn,0.14)]),
    check_b("V8_v6_plus_spfn_v3c_5v", [("und_aft_5v_l1.5",0.32),("und_poly_5v_l0.015",0.20),("v3_aft_log_cnt",0.28),("rmst_ridge_v3cnt",0.06),("spfn_cmpu_5v",0.07),("spfn_v3cnt",0.07)]),
    check_b("V8_v6_plus_spfn_dual", [("und_aft_5v_l1.5",0.32),("und_poly_5v_l0.015",0.20),("v3_aft_log_cnt",0.28),("rmst_ridge_v3cnt",0.06),("spfn_cmpu_5v",0.08),("spfn_cmp",0.06)]),
    check_b("V8_v6_plus_spfn_12_lm04", [("und_aft_5v_l1.5",0.31),("und_poly_5v_l0.015",0.20),("v3_aft_log_cnt",0.27),("rmst_ridge_v3cnt",0.06),(best_spfn,0.12),("spfn_lm",0.04)]),
    check_b("V8_trial_safe_und_spfn", [("und_aft_5v_l1.5",0.40),("und_poly_5v_l0.015",0.28),("rmst_ridge_v3cnt",0.12),("spfn_cmpu_5v",0.14),("spfn_lm",0.06)]),
]

winner = max([b for b in blends if "trial_safe" not in b["label"]], key=lambda b: b["cv"])
safe_t = [b for b in blends if "trial_safe" in b["label"]][0]
print(f"\nWINNER: {winner['label']} | CV={winner['cv']:.5f} Pool={winner['pooled']:.5f} TProxy={winner['tproxy']:.5f} P(>v6)={winner['pb_vs_v6']['prob_a_better']:.3f}", flush=True)

def make_sub(b, fname):
    pred = np.zeros(n_te, dtype=np.float64); tot = sum(w for _, w in b["pairs"])
    for nm, w in b["pairs"]:
        om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
        pred += (w / tot) * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))
    sub = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred})
    sub.to_csv(fname, index=False)
    print(f"Validated {fname}:", validate_submission(sub, test_df, allow_constant_small=(n_te <= 5)), flush=True)

make_sub(winner, "submission.csv")
make_sub(safe_t, "submission_v8_trial_safe.csv")

Path("v8_report.json").write_text(json.dumps({"registry": registry, "blends": blends, "winner": winner}, indent=2), encoding="utf-8")
np.savez_compressed("oof_v8.npz", **oof_store)
np.savez_compressed("test_v8.npz", **test_store)
print("V8 COMPLETE & SAVED.", flush=True)
'''

    nb = {
        "cells": [
            _md("# Novartis Breast Cancer — v8 Final (`v6` Champions + Full 5×5 `SurvivalPFN v0.1`, CPU, Internet OFF)\n\n"
                "Fast (~5 min) offline Kaggle CPU notebook combining `und_aft_5v_l1.5`, `und_poly_5v_l0.015`, `v3_aft_log_cnt`, `rmst_ridge_v3cnt`, "
                "and SHA-256 verified `SurvivalPFN v0.1` (`leoprovorov/survivalpfn-v01-offline`).", "v8_intro"),
            *mod_cells,
            _code(runner, "v8_run"),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_v8_spfn_final.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-v8-spfn-final",
        "title": "novartis-bc-v8-spfn-final",
        "code_file": "novartis_v8_spfn_final.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": ["leoprovorov/survivalpfn-v01-offline"],
        "competition_sources": ["novartis-breastcancer"],
        "kernel_sources": [],
        "model_sources": [],
    }
    (NB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return nb_path


if __name__ == "__main__":
    print("Generated:", build())
