"""Build standalone private offline Kaggle submission notebook for Slot 2 (Domain-Invariant Safe Clean Ensemble)."""

from __future__ import annotations

import json
from pathlib import Path

from build_step8_v3_kaggle import _code, _md, _strip

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_submit_slot2_safe"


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
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"s2m_{i}") for i, p in enumerate(modules)]

    runner = r'''
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb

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

# Slot 2 strictly uses domain-invariant V04_clean_no_cnt (ZERO counts/QS/ECG/PriorRAD/MedDRA/artifacts)
cfg_clean = FeatureConfig(
    tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
    include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
    include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False,
)
X_tr_df = build_features(train_df, train_subs, cfg_clean)
X_te_df = build_features(test_df, test_subs, cfg_clean)

def make_cache(impute=True, scale=True):
    cache = []
    for rep in splits:
        rc = []
        for ti, vi in rep:
            p = FoldPreprocessor(scale=scale, impute=impute).fit(X_tr_df.iloc[ti])
            rc.append((ti, vi, p.transform(X_tr_df.iloc[ti]), p.transform(X_tr_df.iloc[vi]), p.transform(X_te_df)))
        cache.append(rc)
    return cache

c_std = make_cache(True, True)
c_nan = make_cache(False, False)

class DeepAFTMLP:
    def __init__(self, time_shift=99.0, hidden=(32,), dropout=0.6, lr=2.5e-3, wd=0.2, epochs=100, seeds=(42,43,44,45,46,47,48)):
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
                mu = net(xtr).squeeze(-1)
                ls = torch.clamp(ls_p, -3.0, 3.0)
                z = torch.clamp((lt - mu) / torch.exp(ls), -20.0, 20.0)
                (ev * (ls - z) + (1.0 + ev) * nn.functional.softplus(z)).mean().backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step(); sched.step()
            net.eval(); self.models_.append(net)
        return self
    def predict(self, X):
        x = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            return np.mean([-m(x).squeeze(-1).numpy().astype(np.float64) for m in self.models_], axis=0)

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

oof_store, test_store = {}, {}
def run(name, cache, builder, seeds=None):
    oof = np.zeros((n_rep, n_tr)); tep = np.zeros((n_rep, n_te))
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte in rc:
            if seeds is None:
                m = builder().fit(Xtr, t_all[ti], e_all[ti])
                oof[r, vi] = m.predict(Xva); tf.append(m.predict(Xte))
            else:
                pv = np.zeros(len(Xva)); pt = np.zeros(len(Xte))
                for s in seeds:
                    m = builder(s).fit(Xtr, t_all[ti], e_all[ti])
                    pv += m.predict(Xva); pt += m.predict(Xte)
                oof[r, vi] = pv / len(seeds); tf.append(pt / len(seeds))
        tep[r] = np.mean(tf, axis=0)
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(tep))
    ev = evaluate_repeated_oof(train_df, oof)
    print(f"{name:22s} | CV={ev['mean_repeat_cv']:.5f} (std={ev['std_repeat_cv']:.4f}) | Pool={ev['pooled_avg_oof_cv']:.5f}", flush=True)
    oof_store[name] = oof; test_store[name] = tep

run("aft_log_clean", c_std, lambda: LandmarkAFT("logistic", 0.5, 99.0))
run("aft_norm_clean", c_std, lambda: LandmarkAFT("normal", 1.0, 0.0))
run("smooth_c_clean", c_std, lambda: SmoothConcordanceLinear(l2=1.0, tau=1.0))
run("ridge_cox_clean", c_std, lambda: RidgeCoxPH(l2=2.0))
run("nn_deepaft_clean", c_std, lambda: DeepAFTMLP(99.0))
run("cat_aft_d1_clean", c_nan, lambda s: CatBoostAFT(params={"iterations":450,"learning_rate":0.03,"depth":1,"l2_leaf_reg":40.0,"random_strength":2.0,"subsample":0.75,"random_seed":s}, dist="Normal", scale=1.0), seeds=(42,43,44,45,46))
run("lgb_aft_d1_clean", c_nan, lambda s: LGBMAFTLogistic(1.0, {"seed":s}, 320), seeds=(42,43,44,45,46))

weights = [
    ("aft_log_clean", 0.35), ("aft_norm_clean", 0.15), ("smooth_c_clean", 0.15),
    ("ridge_cox_clean", 0.10), ("nn_deepaft_clean", 0.10),
    ("cat_aft_d1_clean", 0.10), ("lgb_aft_d1_clean", 0.05),
]
oof_b = np.zeros((n_rep, n_tr)); pred_te = np.zeros(n_te)
for nm, w in weights:
    for r in range(n_rep):
        a = oof_store[nm][r]
        oof_b[r] += w * ((a - a.mean()) / max(a.std(), 1e-8))
    om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
    pred_te += w * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))

ev = evaluate_repeated_oof(train_df, oof_b)
print(f"\nSLOT 2 ENSEMBLE | CV={ev['mean_repeat_cv']:.5f} (std={ev['std_repeat_cv']:.4f}) | Pool={ev['pooled_avg_oof_cv']:.5f}", flush=True)

sub = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred_te})
sub.to_csv("submission.csv", index=False)
print("Validated submission.csv:", validate_submission(sub, test_df, allow_constant_small=(n_te <= 5)), flush=True)
'''

    nb = {
        "cells": [_md("# Novartis Breast Cancer — Slot 2 Domain-Invariant Submission (Offline, Internet OFF)\n\nZero counts, zero QS/ECG/PriorRAD/MedDRA, zero visit-count/presence artifacts. 6 diverse survival families blended on `5×5` RepeatedStratifiedKFold.", "s2_intro"), *mod_cells, _code(runner, "s2_run")],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_submit_slot2_safe.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-submit-slot2-safe",
        "title": "novartis-bc-submit-slot2-safe",
        "code_file": "novartis_submit_slot2_safe.ipynb",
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
