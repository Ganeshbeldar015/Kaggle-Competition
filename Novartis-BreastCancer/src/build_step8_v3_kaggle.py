"""Build fast (~6 min) Kaggle v3 notebook testing multi-view sparse LandmarkAFT blocks + final Slot 1/Slot 2 submissions."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_step8_v3_kaggle"


def _code(src: str, cid: str) -> dict:
    return {"id": cid, "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in src.splitlines()]}


def _md(src: str, cid: str) -> dict:
    return {"id": cid, "cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in src.splitlines()]}


def _strip(code: str) -> str:
    drop = (
        "from metric import", "from models.cox import", "from models.aft import",
        "from models.aft_v2 import", "from models.lgb_surv import", "from models.xgb_surv import",
        "from models.cat_surv import", "from models.nn_surv import", "from models.rf_ipcw import",
    )
    out = []
    for line in code.splitlines():
        if line.strip() == 'if __name__ == "__main__":':
            break
        out.append("# " + line if line.strip().startswith(drop) else line)
    return "\n".join(out)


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
    mod_cells = [_code(_strip(p.read_text(encoding="utf-8")), f"m_{i}") for i, p in enumerate(modules)]

    runner = r'''
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
from scipy.stats import spearmanr

torch.set_num_threads(1)  # prevent CPU thread contention on tiny (916, 125) batches!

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

# Feature views
cfg_clean = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False)
cfg_cnt = FeatureConfig(tables=("PriorMED","PriorSUR","ECOG","VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True)
cfg_rich = FeatureConfig(tables=("PriorMED","PriorRAD","PriorSUR","ECOG","VS","QS1","QS2","ECG"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, ecg_minimal=True, include_artifacts=False, include_counts=True)

X_clean_tr, X_clean_te = build_features(train_df, train_subs, cfg_clean), build_features(test_df, test_subs, cfg_clean)
X_cnt_tr, X_cnt_te = build_features(train_df, train_subs, cfg_cnt), build_features(test_df, test_subs, cfg_cnt)
X_rich_tr, X_rich_te = build_features(train_df, train_subs, cfg_rich), build_features(test_df, test_subs, cfg_rich)

# Log-transformed orthogonal sparse blocks (zero target peeking!)
def add_sparse_block(base_tr, base_te, prefixes):
    cols = [c for c in train_df.columns if c.startswith(prefixes)]
    btr = np.log1p(np.clip(train_df[cols].fillna(0.0).to_numpy(dtype=np.float64), 0.0, None))
    bte = np.log1p(np.clip(test_df[cols].fillna(0.0).to_numpy(dtype=np.float64), 0.0, None))
    df_btr = pd.DataFrame(btr, index=base_tr.index, columns=cols)
    df_bte = pd.DataFrame(bte, index=base_te.index, columns=cols)
    return pd.concat([base_tr, df_btr], axis=1), pd.concat([base_te, df_bte], axis=1)

# Block-only sparse frames (strictly orthogonal to clinical V04!)
def only_sparse_block(prefixes):
    cols = [c for c in train_df.columns if c.startswith(prefixes)]
    btr = np.log1p(np.clip(train_df[cols].fillna(0.0).to_numpy(dtype=np.float64), 0.0, None))
    bte = np.log1p(np.clip(test_df[cols].fillna(0.0).to_numpy(dtype=np.float64), 0.0, None))
    return pd.DataFrame(btr, index=train_df["USUBJID"], columns=cols), pd.DataFrame(bte, index=test_df["USUBJID"], columns=cols)

X_cmatc_tr, X_cmatc_te = add_sparse_block(X_cnt_tr, X_cnt_te, ("CMATC_",))
X_mh_tr, X_mh_te = add_sparse_block(X_cnt_tr, X_cnt_te, ("MHSOC_", "MHHLG_"))
X_ae_tr, X_ae_te = add_sparse_block(X_cnt_tr, X_cnt_te, ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_"))
X_med_tr, X_med_te = add_sparse_block(X_cnt_tr, X_cnt_te, SPARSE_PREFIXES)
X_sp_only_tr, X_sp_only_te = only_sparse_block(SPARSE_PREFIXES)
X_cmatc_only_tr, X_cmatc_only_te = only_sparse_block(("CMATC_",))
X_mh_only_tr, X_mh_only_te = only_sparse_block(("MHSOC_", "MHHLG_"))
X_ae_only_tr, X_ae_only_te = only_sparse_block(("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_"))

# Shift stress test views (thin longitudinal 50% + drop QS/ECG)
X_clean_thin = build_features(train_df, train_subs, FeatureConfig(**{**cfg_clean.__dict__, "thin_longitudinal_keep_prob": 0.5, "stress_seed": 99}))
X_cnt_thin = build_features(train_df, train_subs, FeatureConfig(**{**cfg_cnt.__dict__, "thin_longitudinal_keep_prob": 0.5, "stress_seed": 99}))

def make_cache(Xtr_df, Xte_df, impute=True, scale=True, Xthin_df=None):
    cache = []
    for rep in splits:
        rc = []
        for ti, vi in rep:
            p = FoldPreprocessor(scale=scale, impute=impute).fit(Xtr_df.iloc[ti])
            xth = p.transform(Xthin_df.iloc[vi]) if Xthin_df is not None else None
            rc.append((ti, vi, p.transform(Xtr_df.iloc[ti]), p.transform(Xtr_df.iloc[vi]), p.transform(Xte_df), xth))
        cache.append(rc)
    return cache

c_clean = make_cache(X_clean_tr, X_clean_te, True, True, X_clean_thin)
c_cnt = make_cache(X_cnt_tr, X_cnt_te, True, True, X_cnt_thin)
c_rich = make_cache(X_rich_tr, X_rich_te, True, True)
c_clean_nan = make_cache(X_clean_tr, X_clean_te, False, False, X_clean_thin)
c_cnt_nan = make_cache(X_cnt_tr, X_cnt_te, False, False, X_cnt_thin)
c_cmatc = make_cache(X_cmatc_tr, X_cmatc_te, True, True)
c_mh = make_cache(X_mh_tr, X_mh_te, True, True)
c_ae = make_cache(X_ae_tr, X_ae_te, True, True)
c_med = make_cache(X_med_tr, X_med_te, True, True)
c_sp_only = make_cache(X_sp_only_tr, X_sp_only_te, True, True)
c_cmatc_only = make_cache(X_cmatc_only_tr, X_cmatc_only_te, True, True)
c_mh_only = make_cache(X_mh_only_tr, X_mh_only_te, True, True)
c_ae_only = make_cache(X_ae_only_tr, X_ae_only_te, True, True)

# DeepAFTMLP & LGBMAFTLogistic (proven fast & strong from v2!)
class DeepAFTMLP:
    def __init__(self, dist="logistic", time_shift=0.0, hidden=(32,), dropout=0.6, lr=2.5e-3, wd=0.2, epochs=100, seeds=(42,43,44,45,46)):
        self.dist, self.time_shift, self.hidden, self.dropout, self.lr, self.wd, self.epochs, self.seeds = dist, time_shift, hidden, dropout, lr, wd, epochs, seeds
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
                nll = ev * (ls - z) + (1.0 + ev) * nn.functional.softplus(z)
                nll.mean().backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0)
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

oof_store, test_store, thin_store, registry = {}, {}, {}, []

def eval_save(name, family, view, cache, builder, seeds=None):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr)); te_p = np.zeros((n_rep, n_te))
    has_th = cache[0][0][5] is not None
    oof_th = np.zeros((n_rep, n_tr)) if has_th else None
    for r, rc in enumerate(cache):
        tf = []
        for ti, vi, Xtr, Xva, Xte, Xth in rc:
            if seeds is None:
                m = builder().fit(Xtr, t_all[ti], e_all[ti])
                oof[r, vi] = m.predict(Xva); tf.append(m.predict(Xte))
                if has_th: oof_th[r, vi] = m.predict(Xth)
            else:
                pv = np.zeros(len(Xva)); pt = np.zeros(len(Xte)); pth = np.zeros(len(Xth)) if has_th else None
                for s in seeds:
                    m = builder(s).fit(Xtr, t_all[ti], e_all[ti])
                    pv += m.predict(Xva); pt += m.predict(Xte)
                    if has_th: pth += m.predict(Xth)
                k = float(len(seeds))
                oof[r, vi] = pv / k; tf.append(pt / k)
                if has_th: oof_th[r, vi] = pth / k
        te_p[r] = np.mean(tf, axis=0)
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(te_p))
    ev = evaluate_repeated_oof(train_df, oof)
    th_cv = evaluate_repeated_oof(train_df, oof_th)["mean_repeat_cv"] if has_th else float("nan")
    dt = time.perf_counter() - t0
    meta = {"name": name, "family": family, "view": view, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "thin50": th_cv, "sec": round(dt, 1)}
    registry.append(meta); oof_store[name] = oof; test_store[name] = te_p
    if has_th: thin_store[name] = oof_th
    print(f"{name:30s} | {view:10s} | CV={meta['cv']:.5f} (std={meta['std']:.4f}) | Pool={meta['pooled']:.5f} | Thin={th_cv:.5f} | {dt:4.1f}s", flush=True)

print("=== 1) SPARSE BLOCK ORTHOGONAL SIGNAL SWEEP (LandmarkAFT logistic T-99) ===", flush=True)
for bname, bcache in [("cmatc_only", c_cmatc_only), ("mh_only", c_mh_only), ("ae_only", c_ae_only), ("sp_all_only", c_sp_only), ("cmatc_plus_v04", c_cmatc), ("mh_plus_v04", c_mh), ("ae_plus_v04", c_ae), ("med_plus_v04", c_med)]:
    best_l = (-1.0, 0.0)
    for l2v in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        oof = np.zeros((n_rep, n_tr))
        for r, rc in enumerate(bcache):
            for ti, vi, Xtr, Xva, _, _ in rc:
                oof[r, vi] = LandmarkAFT("logistic", l2v, 99.0).fit(Xtr, t_all[ti], e_all[ti]).predict(Xva)
        cv = evaluate_repeated_oof(train_df, oof)["mean_repeat_cv"]
        if cv > best_l[0]: best_l = (cv, l2v)
    print(f"  Block {bname:16s} -> best CV={best_l[0]:.5f} at l2={best_l[1]}", flush=True)
    eval_save(f"aft_log_{bname}", "aft_sparse", bname, bcache, lambda l=best_l[1]: LandmarkAFT("logistic", l, 99.0))

print("\n=== 2) CORE MULTI-FAMILY MODELS (Slot 1 + Slot 2) ===", flush=True)
# Linear / Non-PH AFT / Direct Rank
eval_save("aft_log_cnt", "aft_param", "cnt", c_cnt, lambda: LandmarkAFT("logistic", 0.5, 99.0))
eval_save("aft_norm_cnt", "aft_param", "cnt", c_cnt, lambda: LandmarkAFT("normal", 1.0, 0.0))
eval_save("aft_log_rich", "aft_param", "rich", c_rich, lambda: LandmarkAFT("logistic", 0.75, 99.0))
eval_save("aft_log_clean", "aft_param", "clean", c_clean, lambda: LandmarkAFT("logistic", 0.5, 99.0))
eval_save("aft_norm_clean", "aft_param", "clean", c_clean, lambda: LandmarkAFT("normal", 1.0, 0.0))
eval_save("smooth_c_cnt", "rank_c", "cnt", c_cnt, lambda: SmoothConcordanceLinear(l2=1.0, tau=1.0))
eval_save("smooth_c_clean", "rank_c", "clean", c_clean, lambda: SmoothConcordanceLinear(l2=1.0, tau=1.0))
eval_save("ridge_cox_cnt", "linear_cox", "cnt", c_cnt, lambda: RidgeCoxPH(l2=2.0))
eval_save("ridge_cox_clean", "linear_cox", "clean", c_clean, lambda: RidgeCoxPH(l2=2.0))
eval_save("enet_cox_meddra", "enet_cox", "med", c_med, lambda: ElasticNetCoxPH(l1=0.04, l2=0.3, max_iter=150, tol=1e-4))
# Neural Nets (torch single-thread = fast!)
eval_save("nn_deepaft_cnt", "nn_aft", "cnt", c_cnt, lambda: DeepAFTMLP("logistic", 0.0, (32,), 0.6, 2.5e-3, 0.2, 100, (42,43,44,45,46,47,48)))
eval_save("nn_deepaft_clean", "nn_aft", "clean", c_clean, lambda: DeepAFTMLP("logistic", 99.0, (32,), 0.6, 2.5e-3, 0.2, 100, (42,43,44,45,46,47,48)))
# GBDT + ExtraTrees (native NaN for Cat/LGB!)
eval_save("cat_aft_d2_cnt", "cat_aft", "cnt", c_cnt_nan, lambda s: CatBoostAFT(params={"iterations":400,"learning_rate":0.025,"depth":2,"l2_leaf_reg":50.0,"random_strength":2.5,"subsample":0.75,"random_seed":s}, dist="Normal", scale=1.0), seeds=(42,43,44,45,46))
eval_save("cat_aft_d1_clean", "cat_aft", "clean", c_clean_nan, lambda s: CatBoostAFT(params={"iterations":450,"learning_rate":0.03,"depth":1,"l2_leaf_reg":40.0,"random_strength":2.0,"subsample":0.75,"random_seed":s}, dist="Normal", scale=1.0), seeds=(42,43,44,45,46))
eval_save("lgb_aft_d1_clean", "lgb_aft", "clean", c_clean_nan, lambda s: LGBMAFTLogistic(1.0, {"seed":s}, 320), seeds=(42,43,44,45,46))
eval_save("et_disc_cnt", "et_disc", "cnt", c_cnt, lambda: ExtraTreesDiscreteSurvival(10, 400, 60, 0.25))

# === 3) STEP 7: ORTHOGONAL MULTI-VIEW ENSEMBLE CHECK ===
print("\n=== 3) MULTI-VIEW ENSEMBLES (COMPARED AGAINST BEST SINGLE aft_log_cnt) ===", flush=True)
best_oof = oof_store["aft_log_cnt"].mean(axis=0)
def z(a): return (a - a.mean()) / max(a.std(), 1e-8)

def check_blend(label, pairs):
    oof = np.zeros((n_rep, n_tr))
    oof_th = np.zeros((n_rep, n_tr))
    has_all_th = all(nm in thin_store for nm, _ in pairs)
    tot = sum(w for _, w in pairs)
    for r in range(n_rep):
        for nm, w in pairs:
            oof[r] += (w / tot) * z(oof_store[nm][r])
            if has_all_th:
                oof_th[r] += (w / tot) * z(thin_store[nm][r])
    ev = evaluate_repeated_oof(train_df, oof)
    th_cv = evaluate_repeated_oof(train_df, oof_th)["mean_repeat_cv"] if has_all_th else float("nan")
    pb = paired_bootstrap_compare(t_all, e_all, oof.mean(axis=0), best_oof, frac=0.65, n_boot=2000, seed=42)
    print(f"  {label:32s} | CV={ev['mean_repeat_cv']:.5f} (std={ev['std_repeat_cv']:.4f}) | Pool={ev['pooled_avg_oof_cv']:.5f} | Thin={th_cv:.5f} | d={pb['mean_diff']:+.5f} P(>best)={pb['prob_a_better']:.3f}", flush=True)
    return {"label": label, "pairs": pairs, "cv": ev["mean_repeat_cv"], "std": ev["std_repeat_cv"], "pooled": ev["pooled_avg_oof_cv"], "thin50": th_cv, "pb": pb}

# Check Spearman correlations of pure sparse blocks with aft_log_cnt!
for b in ["aft_log_cmatc_only", "aft_log_mh_only", "aft_log_ae_only", "aft_log_sp_all_only", "aft_log_cmatc_plus_v04", "aft_log_med_plus_v04"]:
    cr = float(spearmanr(best_oof, oof_store[b].mean(axis=0)).statistic)
    print(f"  corr(aft_log_cnt, {b:22s}) = {cr:.3f}", flush=True)

candidates_b = [
    check_blend("B1_cnt_plus_sp_only_10", [("aft_log_cnt", 0.90), ("aft_log_sp_all_only", 0.10)]),
    check_blend("B2_cnt_plus_cmatc_10", [("aft_log_cnt", 0.90), ("aft_log_cmatc_only", 0.10)]),
    check_blend("B3_cnt_plus_cmatc_v04_50", [("aft_log_cnt", 0.50), ("aft_log_cmatc_plus_v04", 0.50)]),
    check_blend("B4_rich_div_v2_ref", [
        ("aft_log_cnt",0.25),("aft_log_rich",0.20),("smooth_c_cnt",0.12),("enet_cox_meddra",0.08),
        ("nn_deepaft_cnt",0.12),("cat_aft_d2_cnt",0.13),("lgb_aft_d1_clean",0.05),("et_disc_cnt",0.05),
    ]),
    check_blend("B5_multiview_cmatc_div", [
        ("aft_log_cnt",0.20),("aft_log_rich",0.18),("aft_log_cmatc_plus_v04",0.16),("aft_log_cmatc_only",0.06),
        ("smooth_c_cnt",0.10),("nn_deepaft_cnt",0.10),
        ("cat_aft_d2_cnt",0.12),("lgb_aft_d1_clean",0.04),("et_disc_cnt",0.04),
    ]),
    check_blend("B6_multiview_cmatc_mh_enet", [
        ("aft_log_cnt",0.20),("aft_log_rich",0.17),("aft_log_cmatc_plus_v04",0.15),("aft_log_mh_only",0.04),("enet_cox_meddra",0.06),
        ("smooth_c_cnt",0.10),("nn_deepaft_cnt",0.10),("cat_aft_d2_cnt",0.10),("lgb_aft_d1_clean",0.04),("et_disc_cnt",0.04),
    ]),
    check_blend("B7_multiview_cmatc_only_plus", [
        ("aft_log_cnt",0.24),("aft_log_rich",0.18),("aft_log_cmatc_plus_v04",0.14),("enet_cox_meddra",0.05),
        ("smooth_c_cnt",0.11),("nn_deepaft_cnt",0.10),("cat_aft_d2_cnt",0.10),("lgb_aft_d1_clean",0.04),("et_disc_cnt",0.04),
    ]),
    check_blend("B8_multiview_no_ae_noise", [
        ("aft_log_cnt",0.22),("aft_log_rich",0.18),("aft_log_cmatc_plus_v04",0.18),("aft_log_mh_plus_v04",0.06),
        ("smooth_c_cnt",0.10),("nn_deepaft_cnt",0.09),("cat_aft_d2_cnt",0.09),("lgb_aft_d1_clean",0.04),("et_disc_cnt",0.04),
    ]),
    check_blend("SLOT2_clean_safe_only", [
        ("aft_log_clean",0.35),("aft_norm_clean",0.15),("smooth_c_clean",0.15),
        ("ridge_cox_clean",0.10),("nn_deepaft_clean",0.10),("cat_aft_d1_clean",0.10),("lgb_aft_d1_clean",0.05),
    ]),
]

slot1 = max([b for b in candidates_b if b["label"] != "SLOT2_clean_safe_only"], key=lambda x: x["cv"])
slot2 = [b for b in candidates_b if b["label"] == "SLOT2_clean_safe_only"][0]
print(f"\nBEST SLOT 1: {slot1['label']} CV={slot1['cv']:.5f} Pool={slot1['pooled']:.5f} P(>best)={slot1['pb']['prob_a_better']:.3f}", flush=True)
print(f"BEST SLOT 2: {slot2['label']} CV={slot2['cv']:.5f} Pool={slot2['pooled']:.5f} Thin={slot2['thin50']:.5f}", flush=True)

def make_sub(b):
    pred = np.zeros(n_te, dtype=np.float64)
    tot = sum(w for _, w in b["pairs"])
    for nm, w in b["pairs"]:
        om = oof_store[nm].mean(axis=0); tm = test_store[nm].mean(axis=0)
        pred += (w / tot) * ((tm - float(om.mean())) / max(float(om.std()), 1e-8))
    return pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": pred})

s1_df = make_sub(slot1); s2_df = make_sub(slot2)
s1_df.to_csv("submission_slot1_best_cv.csv", index=False)
s2_df.to_csv("submission_slot2_safe_clean.csv", index=False)
s1_df.to_csv("submission.csv", index=False)
print("Val Slot 1:", validate_submission(s1_df, test_df, allow_constant_small=(n_te <= 5)), flush=True)
print("Val Slot 2:", validate_submission(s2_df, test_df, allow_constant_small=(n_te <= 5)), flush=True)

Path("step8_v3_report.json").write_text(json.dumps({"registry": registry, "blends": candidates_b, "slot1": slot1, "slot2": slot2}, indent=2), encoding="utf-8")
np.savez_compressed("oof_v3.npz", **oof_store)
np.savez_compressed("test_v3.npz", **test_store)
print("ALL SAVED CLEANLY.", flush=True)
'''

    nb = {
        "cells": [_md("# Novartis Breast Cancer — Step 6–8 Multi-View Sparse AFT + Final Slot 1/2 Ensemble (Kaggle CPU, Internet OFF)", "intro"), *mod_cells, _code(runner, "run")],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_step8_v3_kaggle.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-step8-v3-multiview",
        "title": "novartis-bc-step8-v3-multiview",
        "code_file": "novartis_step8_v3_kaggle.ipynb",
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
