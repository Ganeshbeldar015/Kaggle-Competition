"""Generate self-contained private Kaggle notebook for Step 6b tuning + Step 7 ensembling + Step 8 submission."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks" / "novartis_step6_7_kaggle"


def _code(src: str, cell_id: str) -> dict:
    return {
        "id": cell_id,
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


def _md(src: str, cell_id: str) -> dict:
    return {
        "id": cell_id,
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.splitlines()],
    }


def _strip_local_imports(code: str) -> str:
    drop_prefixes = (
        "from metric import",
        "from models.cox import",
        "from models.aft import",
        "from models.aft_v2 import",
        "from models.lgb_surv import",
        "from models.xgb_surv import",
        "from models.cat_surv import",
        "from models.nn_surv import",
        "from models.rf_ipcw import",
        "from models.kernel_cox import",
    )
    out = []
    for line in code.splitlines():
        if line.strip() == 'if __name__ == "__main__":':
            break
        if line.strip().startswith(drop_prefixes):
            out.append("# " + line)
        else:
            out.append(line)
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
        SRC_DIR / "models" / "kernel_cox.py",
        SRC_DIR / "models" / "lgb_surv.py",
        SRC_DIR / "models" / "xgb_surv.py",
        SRC_DIR / "models" / "cat_surv.py",
        SRC_DIR / "models" / "nn_surv.py",
        SRC_DIR / "validate_submission.py",
    ]
    module_cells = [_code(_strip_local_imports(p.read_text(encoding="utf-8")), f"mod_{i}") for i, p in enumerate(modules)]

    runner = r'''
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
import xgboost as xgb
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

candidates = [
    Path("/kaggle/input/novartis-breastcancer"),
    Path("/kaggle/input/competitions/novartis-breastcancer"),
    Path("../data"),
    Path("data"),
]
DATA_DIR = next((p for p in candidates if (p / "train.csv").exists()), None)
if DATA_DIR is None:
    raise FileNotFoundError(f"train.csv not found in {candidates}")
print("DATA_DIR:", DATA_DIR, "| torch:", torch.__version__, "| lgb:", lgb.__version__, "| xgb:", xgb.__version__, flush=True)

# 0) Quick self-check: Student-t AFT finite-difference gradient before spending compute
rng0 = np.random.default_rng(7)
X0 = rng0.normal(size=(40, 4))
lt0 = rng0.normal(loc=5.5, scale=0.8, size=40)
e0 = rng0.integers(0, 2, size=40); e0[:10] = 1
p0 = np.concatenate([rng0.normal(scale=0.1, size=4), [5.5, 0.0]])
_, g0 = _aft_v2_nll_and_grad(p0, X0, lt0, e0, dist="student_t", l2=0.25, df=5.0)
ng0 = np.zeros_like(p0)
for j in range(len(p0)):
    pp = p0.copy(); pp[j] += 1e-6
    pm = p0.copy(); pm[j] -= 1e-6
    ng0[j] = (_aft_v2_nll_and_grad(pp, X0, lt0, e0, "student_t", 0.25, 5.0)[0]
              - _aft_v2_nll_and_grad(pm, X0, lt0, e0, "student_t", 0.25, 5.0)[0]) / 2e-6
np.testing.assert_allclose(g0, ng0, rtol=1e-4, atol=1e-6)
print("Student-t AFT gradient check PASSED.", flush=True)

# 1) Load data & build feature views (including ultra-clean shift-safe view)
train_df, train_subs = load_dataset(DATA_DIR, "train")
test_df, test_subs = load_dataset(DATA_DIR, "test")
print(f"train={train_df.shape}, test={test_df.shape}", flush=True)

splits = get_repeated_folds(train_df, n_splits=5, n_repeats=5, seed=42)
t_all = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
e_all = train_df["PROGRESS"].to_numpy(dtype=np.int64)
n_rep = len(splits)
n_tr = len(train_df)
n_te = len(test_df)

cfg_clean = FeatureConfig(
    tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
    include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
    include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False,
)
cfg_cnt = FeatureConfig(
    tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
    include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
    include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True,
)
cfg_rich = FeatureConfig(
    tables=("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS", "QS1", "QS2", "ECG"),
    include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
    include_v3_domain=True, lean_mode=True, qs_polarity_only=True, ecg_minimal=True,
    include_artifacts=False, include_counts=True,
)
cfg_clean_thin = FeatureConfig(**{**cfg_clean.__dict__, "thin_longitudinal_keep_prob": 0.5, "stress_seed": 99})
cfg_cnt_thin = FeatureConfig(**{**cfg_cnt.__dict__, "thin_longitudinal_keep_prob": 0.5, "stress_seed": 99})

X_clean_tr, X_clean_te = build_features(train_df, train_subs, cfg_clean), build_features(test_df, test_subs, cfg_clean)
X_cnt_tr, X_cnt_te = build_features(train_df, train_subs, cfg_cnt), build_features(test_df, test_subs, cfg_cnt)
X_rich_tr, X_rich_te = build_features(train_df, train_subs, cfg_rich), build_features(test_df, test_subs, cfg_rich)

# Ultra-clean shift-safe view: also drop missingness-indicator flags that differ sharply between RWE and clinical trials
miss_ind_cols = {"STAGEINIT_MISSING", "REC_MISSING_ANY", "PMED_REAS2_ANY"}
X_ultra_tr = X_clean_tr.drop(columns=[c for c in miss_ind_cols if c in X_clean_tr.columns])
X_ultra_te = X_clean_te.drop(columns=[c for c in miss_ind_cols if c in X_clean_te.columns])
X_clean_thin_tr = build_features(train_df, train_subs, cfg_clean_thin)
X_cnt_thin_tr = build_features(train_df, train_subs, cfg_cnt_thin)

# Also build raw MedDRA/ATC view for sparse ElasticNet diversity
cfg_med = FeatureConfig(
    tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
    include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
    include_v3_domain=True, lean_mode=True, include_meddra_raw=True,
    include_artifacts=False, include_counts=True,
)
X_med_tr, X_med_te = build_features(train_df, train_subs, cfg_med), build_features(test_df, test_subs, cfg_med)

# Check zero all-NaN in primary train views
for vname, Xv in [("clean", X_clean_tr), ("cnt", X_cnt_tr), ("rich", X_rich_tr), ("ultra", X_ultra_tr)]:
    na_cols = [c for c in Xv.columns if Xv[c].isna().all()]
    assert not na_cols, f"All-NaN in {vname}: {na_cols}"
    print(f"View {vname:6s}: {Xv.shape}", flush=True)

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

c_clean_std = make_cache(X_clean_tr, X_clean_te, True, True, X_clean_thin_tr)
c_cnt_std = make_cache(X_cnt_tr, X_cnt_te, True, True, X_cnt_thin_tr)
c_ultra_std = make_cache(X_ultra_tr, X_ultra_te, True, True, None)
c_rich_std = make_cache(X_rich_tr, X_rich_te, True, True, None)
c_med_std = make_cache(X_med_tr, X_med_te, True, True, None)
c_clean_nan = make_cache(X_clean_tr, X_clean_te, False, False, X_clean_thin_tr)
c_cnt_nan = make_cache(X_cnt_tr, X_cnt_te, False, False, X_cnt_thin_tr)
c_rich_nan = make_cache(X_rich_tr, X_rich_te, False, False, None)

# 2) Define DeepAFTMLP (Log-Logistic / Log-Normal / Student-t neural survival model — NO outer val peeking!)
class DeepAFTMLP:
    def __init__(self, dist="logistic", time_shift=99.0, hidden=(32,), dropout=0.55,
                 lr=2.5e-3, weight_decay=0.15, epochs=110, seeds=(42, 43, 44, 45, 46)):
        self.dist = dist
        self.time_shift = time_shift
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.seeds = seeds
        self.models_ = []

    def fit(self, X_tr, t_tr, e_tr):
        self.models_ = []
        t_adj = np.maximum(t_tr - self.time_shift, 1.0)
        log_t = np.log(t_adj).astype(np.float32)
        mu0 = float(np.median(log_t))
        s0 = float(np.log(max(np.std(log_t), 0.2)))
        xtr = torch.tensor(X_tr, dtype=torch.float32)
        lt = torch.tensor(log_t, dtype=torch.float32)
        ev = torch.tensor(e_tr, dtype=torch.float32)

        for seed in self.seeds:
            _set_seed(seed)
            net = _MLP(X_tr.shape[1], self.hidden, 1, self.dropout)
            # Initialize output bias near median log-time for instant convergence
            with torch.no_grad():
                net.net[-1].bias.fill_(mu0)
            log_sigma = nn.Parameter(torch.tensor(s0, dtype=torch.float32))
            opt = torch.optim.AdamW(list(net.parameters()) + [log_sigma], lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
            for _ in range(self.epochs):
                net.train()
                opt.zero_grad()
                mu = net(xtr).squeeze(-1)
                ls = torch.clamp(log_sigma, -3.0, 3.0)
                sigma = torch.exp(ls)
                z = torch.clamp((lt - mu) / sigma, -20.0, 20.0)
                if self.dist == "logistic":
                    nll = ev * (ls - z) + (1.0 + ev) * nn.functional.softplus(z)
                else:  # normal
                    cdf = 0.5 * (1.0 + torch.erf(z / np.sqrt(2.0)))
                    sf = torch.clamp(1.0 - cdf, min=1e-7)
                    nll = ev * (ls + 0.5 * np.log(2.0 * np.pi) + 0.5 * z * z) + (1.0 - ev) * (-torch.log(sf))
                loss = nll.mean()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
            net.eval()
            self.models_.append(net)
        return self

    def predict(self, X):
        x = torch.tensor(X, dtype=torch.float32)
        out = []
        with torch.no_grad():
            for m in self.models_:
                out.append(-m(x).squeeze(-1).numpy().astype(np.float64))
        return np.mean(out, axis=0)

# Custom Log-Logistic AFT LightGBM (exact gradient + diagonal Hessian, unscaled sum scale!)
class LGBMAFTLogistic:
    def __init__(self, time_shift=0.0, scale=1.0, params=None, num_boost_round=180):
        self.time_shift = time_shift
        self.scale = scale
        self.params = dict(params or {})
        self.num_boost_round = num_boost_round
        self.booster_ = None
        self.mu0_ = 0.0

    def fit(self, X_tr, t_tr, e_tr):
        lt = np.log(np.maximum(t_tr - self.time_shift, 1.0))
        self.mu0_ = float(np.median(lt))
        ev = e_tr.astype(np.float64)
        s = self.scale

        def fobj(preds, dataset):
            del dataset
            mu = preds + self.mu0_
            z = np.clip((lt - mu) / s, -20.0, 20.0)
            sig = 1.0 / (1.0 + np.exp(-z))
            dz = (1.0 + ev) * sig - ev
            grad = -dz / s
            hess = np.maximum((1.0 + ev) * sig * (1.0 - sig) / (s * s), 1e-6)
            return grad, hess

        bp = {
            "learning_rate": 0.03, "num_leaves": 3, "max_depth": 1,
            "min_child_samples": 60, "subsample": 0.75, "subsample_freq": 1,
            "colsample_bytree": 0.45, "reg_alpha": 1.0, "reg_lambda": 40.0,
            "objective": fobj, "metric": "None", "verbose": -1, "n_jobs": 4, "seed": 42,
        }
        bp.update(self.params)
        dtr = lgb.Dataset(X_tr, label=lt, free_raw_data=False)
        self.booster_ = lgb.train(bp, dtr, num_boost_round=self.num_boost_round)
        return self

    def predict(self, X):
        return -(self.booster_.predict(X) + self.mu0_)

# Helper to evaluate & cache any candidate
registry = []
oof_store = {}
test_store = {}

def eval_save(name, family, view_name, cache, fit_pred_fn, save_preds=True):
    t0 = time.perf_counter()
    oof = np.zeros((n_rep, n_tr), dtype=np.float64)
    oof_thin = np.zeros((n_rep, n_tr), dtype=np.float64)
    te_pred = np.zeros((n_rep, n_te), dtype=np.float64)
    has_thin = cache[0][0][5] is not None
    for r, rc in enumerate(cache):
        tf = []
        for fi, (ti, vi, Xtr, Xva, Xte, Xth) in enumerate(rc):
            pv, pt, pth = fit_pred_fn(Xtr, t_all[ti], e_all[ti], Xva, Xte, Xth, r * 10 + fi)
            oof[r, vi] = pv
            tf.append(pt)
            if has_thin and pth is not None:
                oof_thin[r, vi] = pth
        te_pred[r] = np.mean(tf, axis=0)
    assert np.all(np.isfinite(oof)) and np.all(np.isfinite(te_pred)), f"Non-finite in {name}"
    m = evaluate_repeated_oof(train_df, oof)
    thin_cv = evaluate_repeated_oof(train_df, oof_thin)["mean_repeat_cv"] if has_thin else float("nan")
    dt = time.perf_counter() - t0
    meta = {
        "name": name, "family": family, "view": view_name,
        "mean_repeat_cv": m["mean_repeat_cv"], "std_repeat_cv": m["std_repeat_cv"],
        "pooled_avg_oof_cv": m["pooled_avg_oof_cv"], "thin50_cv": thin_cv, "sec": round(dt, 2),
    }
    registry.append(meta)
    if save_preds:
        oof_store[name] = oof
        test_store[name] = te_pred
    print(f"{name:34s} | {family:10s} | {view_name:6s} | CV={m['mean_repeat_cv']:.5f} (std={m['std_repeat_cv']:.4f}) | Pool={m['pooled_avg_oof_cv']:.5f} | Thin={thin_cv:.5f} | {dt:4.1f}s", flush=True)
    return meta

def make_single(builder):
    def fn(Xtr, ttr, etr, Xva, Xte, Xth, _fid):
        m = builder().fit(Xtr, ttr, etr)
        return m.predict(Xva), m.predict(Xte), (m.predict(Xth) if Xth is not None else None)
    return fn

def make_ms(builder, seeds=(42, 43, 44, 45, 46)):
    def fn(Xtr, ttr, etr, Xva, Xte, Xth, _fid):
        pv = np.zeros(len(Xva)); pt = np.zeros(len(Xte))
        pth = np.zeros(len(Xth)) if Xth is not None else None
        for s in seeds:
            m = builder(s).fit(Xtr, ttr, etr)
            pv += m.predict(Xva); pt += m.predict(Xte)
            if pth is not None: pth += m.predict(Xth)
        k = float(len(seeds))
        return pv / k, pt / k, (pth / k if pth is not None else None)
    return fn

print("\n=== PHASE A: PARAMETRIC LANDMARK AFT SWEEP (dist x shift x l2) ===", flush=True)
best_aft = {}
for dist in ("weibull", "normal", "logistic", "student_t"):
    for shift in (0.0, 50.0, 90.0, 99.0):
        best_s = (-1.0, 0.0, 0.0)
        for l2 in (0.15, 0.3, 0.5, 1.0, 2.0, 4.0, 8.0):
            oof = np.zeros((n_rep, n_tr))
            for r, rc in enumerate(c_cnt_std):
                for ti, vi, Xtr, Xva, _, _ in rc:
                    oof[r, vi] = LandmarkAFT(dist=dist, l2=l2, time_shift=shift, df=5.0).fit(Xtr, t_all[ti], e_all[ti]).predict(Xva)
            cv = evaluate_repeated_oof(train_df, oof)["mean_repeat_cv"]
            if cv > best_s[0]: best_s = (cv, l2, shift)
        print(f"  AFT {dist:10s} shift={shift:4.0f} -> best CV={best_s[0]:.5f} at l2={best_s[1]}", flush=True)
        if dist not in best_aft or best_s[0] > best_aft[dist][0]:
            best_aft[dist] = best_s

# Student-t df check at best shift
for df_v in (2.5, 4.0, 8.0, 15.0):
    sh = best_aft["student_t"][2]; l2v = best_aft["student_t"][1]
    oof = np.zeros((n_rep, n_tr))
    for r, rc in enumerate(c_cnt_std):
        for ti, vi, Xtr, Xva, _, _ in rc:
            oof[r, vi] = LandmarkAFT(dist="student_t", l2=l2v, time_shift=sh, df=df_v).fit(Xtr, t_all[ti], e_all[ti]).predict(Xva)
    print(f"  student_t df={df_v:4.1f} shift={sh:4.0f} l2={l2v} -> CV={evaluate_repeated_oof(train_df, oof)['mean_repeat_cv']:.5f}", flush=True)

print("\n=== PHASE B: FULL TUNED MULTI-FAMILY MODEL SUITE ===", flush=True)
# 1) Tuned Parametric AFTs (cnt, clean, ultra, rich)
for dist in ("logistic", "normal", "student_t", "weibull"):
    _, l2v, shv = best_aft[dist]
    eval_save(f"aft_{dist}_cnt", "aft_param", "cnt", c_cnt_std, make_single(lambda d=dist, l=l2v, s=shv: LandmarkAFT(d, l, s, df=4.0)))
    eval_save(f"aft_{dist}_clean", "aft_param", "clean", c_clean_std, make_single(lambda d=dist, l=l2v, s=shv: LandmarkAFT(d, l, s, df=4.0)))
    if dist in ("logistic", "normal"):
        eval_save(f"aft_{dist}_ultra", "aft_param", "ultra", c_ultra_std, make_single(lambda d=dist, l=l2v, s=shv: LandmarkAFT(d, l, s, df=4.0)))
        eval_save(f"aft_{dist}_rich", "aft_param", "rich", c_rich_std, make_single(lambda d=dist, l=l2v*1.5, s=shv: LandmarkAFT(d, l, s, df=4.0)))
        # Also keep unshifted (shift=0) vs shifted (shift=99) diversity
        eval_save(f"aft_{dist}_s0_cnt", "aft_param", "cnt", c_cnt_std, make_single(lambda d=dist, l=l2v: LandmarkAFT(d, l, 0.0)))

# 2) Tuned RidgeCox, ElasticNetCox, SmoothConcordance, IPCW, KernelCox
for label, l2_c in [("ridge_cox_cnt", 2.0), ("ridge_cox_cnt_l5", 5.0)]:
    eval_save(label, "linear_cox", "cnt", c_cnt_std, make_single(lambda l=l2_c: RidgeCoxPH(l2=l)))
eval_save("ridge_cox_clean", "linear_cox", "clean", c_clean_std, make_single(lambda: RidgeCoxPH(l2=2.0)))
eval_save("ridge_cox_ultra", "linear_cox", "ultra", c_ultra_std, make_single(lambda: RidgeCoxPH(l2=2.0)))
eval_save("ridge_cox_rich", "linear_cox", "rich", c_rich_std, make_single(lambda: RidgeCoxPH(l2=3.0)))
eval_save("enet_cox_cnt", "enet_cox", "cnt", c_cnt_std, make_single(lambda: ElasticNetCoxPH(l1=0.02, l2=0.2, max_iter=150, tol=1e-4)))
eval_save("enet_cox_clean", "enet_cox", "clean", c_clean_std, make_single(lambda: ElasticNetCoxPH(l1=0.02, l2=0.2, max_iter=150, tol=1e-4)))
eval_save("enet_cox_meddra", "enet_cox", "meddra", c_med_std, make_single(lambda: ElasticNetCoxPH(l1=0.04, l2=0.3, max_iter=150, tol=1e-4)))

# Smooth concordance sweep
for l2v, tauv in [(0.3, 1.0), (1.0, 1.0), (2.0, 1.0), (0.5, 0.5), (1.0, 2.0)]:
    eval_save(f"smooth_c_l{l2v}_t{tauv}_cnt", "rank_c", "cnt", c_cnt_std, make_single(lambda l=l2v, ta=tauv: SmoothConcordanceLinear(l2=l, tau=ta)))
eval_save("smooth_c_clean", "rank_c", "clean", c_clean_std, make_single(lambda: SmoothConcordanceLinear(l2=1.0, tau=1.0)))

# IPCW Ridge sweep (with stronger alpha + landmark shift)
for alp in (500.0, 1500.0, 5000.0):
    eval_save(f"ipcw_ridge_a{int(alp)}_cnt", "ipcw_reg", "cnt", c_cnt_std, make_single(lambda a=alp: IPCWLogTimeRidge(alpha=a)))

# RBF Kernel Cox sweep (much smoother gamma + stronger l2 than local draft!)
for gam, l2v in [(1.0/2500.0, 1.0), (1.0/1200.0, 2.0), (1.0/1200.0, 5.0), (1.0/600.0, 5.0)]:
    eval_save(f"rbf_kcox_g{int(round(1/gam))}_l{int(l2v)}_cnt", "kernel_cox", "cnt", c_cnt_std, make_single(lambda g=gam, l=l2v: RBFKernelCoxPH(gamma=g, l2=l)))
eval_save("rbf_kcox_g2500_clean", "kernel_cox", "clean", c_clean_std, make_single(lambda: RBFKernelCoxPH(gamma=1.0/2500.0, l2=1.0)))

# 3) Heavily-regularized GBDTs (depth=1 additive stumps & depth=2, native NaN!)
eval_save("cat_aft_log_d1_cnt", "cat_aft", "cnt", c_cnt_nan, make_ms(lambda s: CatBoostAFT(dist="Logistic", scale=1.0, params={"iterations": 450, "learning_rate": 0.03, "depth": 1, "l2_leaf_reg": 40.0, "random_strength": 2.0, "subsample": 0.75, "random_seed": s}), seeds=(42,43,44,45,46)))
eval_save("cat_aft_norm_d1_cnt", "cat_aft", "cnt", c_cnt_nan, make_ms(lambda s: CatBoostAFT(dist="Normal", scale=1.0, params={"iterations": 450, "learning_rate": 0.03, "depth": 1, "l2_leaf_reg": 40.0, "random_strength": 2.0, "subsample": 0.75, "random_seed": s}), seeds=(42,43,44,45,46)))
eval_save("cat_aft_norm_d2_cnt", "cat_aft", "cnt", c_cnt_nan, make_ms(lambda s: CatBoostAFT(dist="Normal", scale=1.0, params={"iterations": 400, "learning_rate": 0.025, "depth": 2, "l2_leaf_reg": 50.0, "random_strength": 2.5, "subsample": 0.75, "random_seed": s}), seeds=(42,43,44,45,46)))
eval_save("cat_aft_norm_d1_clean", "cat_aft", "clean", c_clean_nan, make_ms(lambda s: CatBoostAFT(dist="Normal", scale=1.0, params={"iterations": 450, "learning_rate": 0.03, "depth": 1, "l2_leaf_reg": 40.0, "random_strength": 2.0, "subsample": 0.75, "random_seed": s}), seeds=(42,43,44,45,46)))
eval_save("cat_aft_log_d2_cnt", "cat_aft", "cnt", c_cnt_nan, make_ms(lambda s: CatBoostAFT(dist="Logistic", scale=1.0, params={"iterations": 400, "learning_rate": 0.025, "depth": 2, "l2_leaf_reg": 50.0, "random_strength": 2.5, "subsample": 0.75, "random_seed": s}), seeds=(42,43,44,45,46)))
eval_save("cat_aft_norm_d2_rich", "cat_aft", "rich", c_rich_nan, make_ms(lambda s: CatBoostAFT(dist="Normal", scale=1.0, params={"iterations": 400, "learning_rate": 0.025, "depth": 2, "l2_leaf_reg": 60.0, "random_strength": 2.5, "subsample": 0.75, "random_seed": s}), seeds=(42,43,44)))
eval_save("cat_cox_d1_cnt", "cat_cox", "cnt", c_cnt_nan, make_ms(lambda s: CatBoostCox(params={"iterations": 400, "learning_rate": 0.03, "depth": 1, "l2_leaf_reg": 60.0, "random_strength": 2.0, "subsample": 0.75, "random_seed": s}), seeds=(42,43,44)))

eval_save("lgb_aft_log_d1_cnt", "lgb_aft", "cnt", c_cnt_nan, make_ms(lambda s: LGBMAFTLogistic(time_shift=0.0, scale=1.0, params={"learning_rate": 0.03, "max_depth": 1, "num_leaves": 2, "min_child_samples": 60, "colsample_bytree": 0.4, "reg_lambda": 50.0, "seed": s}, num_boost_round=320)))
eval_save("lgb_aft_log_d1_s99_cnt", "lgb_aft", "cnt", c_cnt_nan, make_ms(lambda s: LGBMAFTLogistic(time_shift=99.0, scale=1.2, params={"learning_rate": 0.03, "max_depth": 1, "num_leaves": 2, "min_child_samples": 60, "colsample_bytree": 0.4, "reg_lambda": 50.0, "seed": s}, num_boost_round=320)))
eval_save("lgb_aft_log_d1_clean", "lgb_aft", "clean", c_clean_nan, make_ms(lambda s: LGBMAFTLogistic(time_shift=0.0, scale=1.0, params={"learning_rate": 0.03, "max_depth": 1, "num_leaves": 2, "min_child_samples": 60, "colsample_bytree": 0.4, "reg_lambda": 50.0, "seed": s}, num_boost_round=320)))
eval_save("lgb_cox_d1_cnt", "lgb_cox", "cnt", c_cnt_nan, make_ms(lambda s: LGBMCox(params={"learning_rate": 0.03, "num_leaves": 2, "max_depth": 1, "min_child_samples": 60, "subsample": 0.75, "colsample_bytree": 0.4, "reg_alpha": 2.0, "reg_lambda": 50.0, "seed": s}, num_boost_round=280)))
eval_save("lgb_disc_d1_cnt", "lgb_disc", "cnt", c_cnt_nan, make_ms(lambda s: LGBMDiscreteSurvival(n_bins=10, params={"learning_rate": 0.03, "num_leaves": 2, "max_depth": 1, "min_child_samples": 100, "subsample": 0.75, "colsample_bytree": 0.4, "reg_alpha": 2.0, "reg_lambda": 50.0, "seed": s}, num_boost_round=260), seeds=(42,43,44)))

eval_save("xgb_aft_log_d1_cnt", "xgb_aft", "cnt", c_cnt_nan, make_ms(lambda s: XGBAFT(params={"aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 1.0, "learning_rate": 0.03, "max_depth": 1, "min_child_weight": 30.0, "subsample": 0.75, "colsample_bytree": 0.4, "reg_alpha": 2.0, "reg_lambda": 60.0, "seed": s}, num_boost_round=350)))
eval_save("xgb_aft_norm_d1_cnt", "xgb_aft", "cnt", c_cnt_nan, make_ms(lambda s: XGBAFT(params={"aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.0, "learning_rate": 0.03, "max_depth": 1, "min_child_weight": 30.0, "subsample": 0.75, "colsample_bytree": 0.4, "reg_alpha": 2.0, "reg_lambda": 60.0, "seed": s}, num_boost_round=350)))
eval_save("xgb_aft_log_d1_clean", "xgb_aft", "clean", c_clean_nan, make_ms(lambda s: XGBAFT(params={"aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 1.0, "learning_rate": 0.03, "max_depth": 1, "min_child_weight": 30.0, "subsample": 0.75, "colsample_bytree": 0.4, "reg_alpha": 2.0, "reg_lambda": 60.0, "seed": s}, num_boost_round=350)))
eval_save("xgb_cox_d1_cnt", "xgb_cox", "cnt", c_cnt_nan, make_ms(lambda s: XGBCox(params={"learning_rate": 0.03, "max_depth": 1, "min_child_weight": 30.0, "subsample": 0.75, "colsample_bytree": 0.4, "reg_alpha": 2.0, "reg_lambda": 60.0, "seed": s}, num_boost_round=280)))
eval_save("xgb_cox_d1_clean", "xgb_cox", "clean", c_clean_nan, make_ms(lambda s: XGBCox(params={"learning_rate": 0.03, "max_depth": 1, "min_child_weight": 30.0, "subsample": 0.75, "colsample_bytree": 0.4, "reg_alpha": 2.0, "reg_lambda": 60.0, "seed": s}, num_boost_round=280)))
eval_save("xgb_aft_log_d2_rich", "xgb_aft", "rich", c_rich_nan, make_ms(lambda s: XGBAFT(params={"aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 1.0, "learning_rate": 0.025, "max_depth": 2, "min_child_weight": 30.0, "subsample": 0.75, "colsample_bytree": 0.35, "reg_alpha": 2.0, "reg_lambda": 80.0, "seed": s}, num_boost_round=300), seeds=(42,43,44)))

# 4) ExtraTrees Discrete-Time Survival (more regularized)
eval_save("et_disc_msl60_cnt", "et_disc", "cnt", c_cnt_std, make_single(lambda: ExtraTreesDiscreteSurvival(n_bins=10, n_estimators=400, min_samples_leaf=60, max_features=0.25)))
eval_save("et_disc_msl60_clean", "et_disc", "clean", c_clean_std, make_single(lambda: ExtraTreesDiscreteSurvival(n_bins=10, n_estimators=400, min_samples_leaf=60, max_features=0.25)))

# 5) PyTorch Neural Nets: DeepAFT (Log-Logistic & Normal!), DeepSurv, DiscreteHazard (fixed epochs, 7 seeds!)
SEEDS7 = (42, 43, 44, 45, 46, 47, 48)
eval_save("nn_deepaft_log_cnt", "nn_aft", "cnt", c_cnt_std, make_single(lambda: DeepAFTMLP("logistic", 99.0, (32,), 0.6, 2.5e-3, 0.2, 100, SEEDS7)))
eval_save("nn_deepaft_log_s0_cnt", "nn_aft", "cnt", c_cnt_std, make_single(lambda: DeepAFTMLP("logistic", 0.0, (32,), 0.6, 2.5e-3, 0.2, 100, SEEDS7)))
eval_save("nn_deepaft_log_clean", "nn_aft", "clean", c_clean_std, make_single(lambda: DeepAFTMLP("logistic", 99.0, (32,), 0.6, 2.5e-3, 0.2, 100, SEEDS7)))
eval_save("nn_deepaft_norm_cnt", "nn_aft", "cnt", c_cnt_std, make_single(lambda: DeepAFTMLP("normal", 99.0, (32,), 0.6, 2.5e-3, 0.2, 100, SEEDS7)))
eval_save("nn_deepsurv_cnt", "nn_cox", "cnt", c_cnt_std, make_single(lambda: DeepSurvMLP(hidden=(32,), dropout=0.6, lr=2.5e-3, weight_decay=0.2, epochs=95, seeds=SEEDS7)))
eval_save("nn_deepsurv_clean", "nn_cox", "clean", c_clean_std, make_single(lambda: DeepSurvMLP(hidden=(32,), dropout=0.6, lr=2.5e-3, weight_decay=0.2, epochs=95, seeds=SEEDS7)))
eval_save("nn_discrete_cnt", "nn_disc", "cnt", c_cnt_std, make_single(lambda: DiscreteHazardMLP(n_bins=10, hidden=(32,), dropout=0.6, lr=2.5e-3, weight_decay=0.2, smooth_l2=0.1, epochs=110, seeds=SEEDS7)))

# Rank models & compute correlation with #1
registry.sort(key=lambda x: -x["mean_repeat_cv"])
best_name = registry[0]["name"]
best_oof = oof_store[best_name].mean(axis=0)
for r in registry:
    r["corr_best"] = float(spearmanr(best_oof, oof_store[r["name"]].mean(axis=0)).statistic)

print("\n=== TOP 20 MODELS ===", flush=True)
for r in registry[:20]:
    print(f"  {r['name']:34s} | {r['family']:10s} | {r['view']:6s} | CV={r['mean_repeat_cv']:.5f} | Pool={r['pooled_avg_oof_cv']:.5f} | Thin={r['thin50_cv']:.5f} | corr={r['corr_best']:.3f}", flush=True)

# === STEP 7: NESTED-CV ENSEMBLING & COMBINATION SPACES ===
print("\n=== STEP 7: ENSEMBLING & NESTED-CV WEIGHT OPTIMIZATION ===", flush=True)

def transform_space(arr_1d, mode="z"):
    if mode == "z":
        sd = float(np.std(arr_1d))
        return (arr_1d - float(np.mean(arr_1d))) / max(sd, 1e-8)
    elif mode == "rank":
        return pd.Series(arr_1d).rank(method="average").to_numpy(dtype=np.float64) / (len(arr_1d) + 1.0)
    elif mode == "probit":
        rk = pd.Series(arr_1d).rank(method="average").to_numpy(dtype=np.float64) / (len(arr_1d) + 1.0)
        return norm.ppf(np.clip(rk, 1e-4, 1.0 - 1e-4))
    raise ValueError(mode)

def fit_simplex_c(mats, t_y, e_y, alpha_ent=0.0):
    # Nelder-Mead / Dirichlet-random + Powell refine on simplex weights (mats: (M, N))
    M = mats.shape[0]
    rng = np.random.default_rng(42)
    best_w = np.ones(M) / M
    best_sc = harrell_c_index(t_y, best_w @ mats, e_y) - alpha_ent * np.sum((best_w - 1/M)**2)
    # Screen random Dirichlet draws + coordinate ascent steps
    for _ in range(400):
        w = rng.dirichlet(np.ones(M) * 0.7)
        sc = harrell_c_index(t_y, w @ mats, e_y) - alpha_ent * np.sum((w - 1/M)**2)
        if sc > best_sc:
            best_sc, best_w = sc, w
    # Greedy local simplex refinement
    for step in (0.1, 0.05, 0.02):
        improved = True
        while improved:
            improved = False
            for i in range(M):
                for j in range(M):
                    if i == j or best_w[j] < step:
                        continue
                    w = best_w.copy()
                    w[i] += step; w[j] -= step
                    sc = harrell_c_index(t_y, w @ mats, e_y) - alpha_ent * np.sum((w - 1/M)**2)
                    if sc > best_sc + 1e-6:
                        best_sc, best_w = sc, w
                        improved = True
    return best_w

def select_diverse_pool(view_filter=None, max_per_family=1, top_k=10):
    chosen = []
    fam_cnt = {}
    for r in registry:
        if view_filter is not None and r["view"] not in view_filter:
            continue
        if r["mean_repeat_cv"] < registry[0]["mean_repeat_cv"] - 0.025:
            continue
        fc = fam_cnt.get(r["family"], 0)
        if fc >= max_per_family:
            continue
        chosen.append(r["name"])
        fam_cnt[r["family"]] = fc + 1
        if len(chosen) >= top_k:
            break
    return chosen

pool_full = select_diverse_pool(view_filter=None, max_per_family=2, top_k=12)
pool_fam1 = select_diverse_pool(view_filter=None, max_per_family=1, top_k=9)
pool_clean = select_diverse_pool(view_filter=("clean", "ultra"), max_per_family=2, top_k=10)
pool_clean1 = select_diverse_pool(view_filter=("clean", "ultra"), max_per_family=1, top_k=8)

print("Pool full (fam<=2):", pool_full, flush=True)
print("Pool fam1 (fam==1):", pool_fam1, flush=True)
print("Pool clean:", pool_clean, flush=True)

def eval_blend(label, names, mode="z", optimize=False, reg=0.0):
    # Note: nested outer-repeat CV! Fit weights on 4 repeats, score held-out repeat.
    oof_blend = np.zeros((n_rep, n_tr), dtype=np.float64)
    w_hist = []
    for r in range(n_rep):
        tr_reps = [k for k in range(n_rep) if k != r]
        # Stack model means over tr_reps (use exact training z-stats for test transform later)
        M_tr = np.vstack([transform_space(oof_store[nm][tr_reps].mean(axis=0), mode) for nm in names])
        M_va = np.vstack([transform_space(oof_store[nm][r], mode) for nm in names])
        if optimize:
            w = fit_simplex_c(M_tr, t_all, e_all, alpha_ent=reg)
        else:
            w = np.ones(len(names)) / len(names)
        w_hist.append(w)
        oof_blend[r] = w @ M_va
    ev = evaluate_repeated_oof(train_df, oof_blend)
    w_mean = np.mean(w_hist, axis=0)
    w_mean = w_mean / w_mean.sum()
    pb = paired_bootstrap_compare(t_all, e_all, oof_blend.mean(axis=0), best_oof, frac=0.65, n_boot=1000, seed=42)
    print(f"  {label:32s} | mode={mode:6s} | CV={ev['mean_repeat_cv']:.5f} (std={ev['std_repeat_cv']:.4f}) | Pool={ev['pooled_avg_oof_cv']:.5f} | d={pb['mean_diff']:+.5f} P(>best)={pb['prob_a_better']:.3f}", flush=True)
    return {
        "label": label, "models": names, "mode": mode, "weights": [float(x) for x in w_mean],
        "mean_repeat_cv": ev["mean_repeat_cv"], "std_repeat_cv": ev["std_repeat_cv"],
        "pooled_avg_oof_cv": ev["pooled_avg_oof_cv"], "paired_boot_vs_best": pb,
        "oof_blend": oof_blend,
    }

blends = []
for lbl, pl in [("eq_full", pool_full), ("eq_fam1", pool_fam1), ("eq_clean", pool_clean), ("eq_clean1", pool_clean1)]:
    for md in ("z", "rank", "probit"):
        blends.append(eval_blend(lbl, pl, md, optimize=False))
for lbl, pl in [("opt_full_r01", pool_full), ("opt_fam1_r005", pool_fam1), ("opt_clean_r01", pool_clean)]:
    for md in ("z", "probit"):
        blends.append(eval_blend(lbl, pl, md, optimize=True, reg=0.05 if "r005" in lbl else 0.1))

# Also test simple top-family weighted blends (robust low-DOF blends!)
top_a = [r["name"] for r in registry if r["family"] == "aft_param"][:2]
top_k = [r["name"] for r in registry if r["family"] == "kernel_cox"][:1]
top_r = [r["name"] for r in registry if r["family"] == "rank_c"][:1]
top_g = [r["name"] for r in registry if r["family"] in ("cat_aft", "lgb_aft", "xgb_aft", "xgb_cox", "lgb_cox")][:3]
top_n = [r["name"] for r in registry if r["family"] in ("nn_aft", "nn_cox", "nn_disc")][:2]
curated_full = list(dict.fromkeys(top_a + top_k + top_r + top_g + top_n))
blends.append(eval_blend("curated_diverse_z", curated_full, "z", optimize=False))
blends.append(eval_blend("curated_diverse_opt", curated_full, "z", optimize=True, reg=0.05))
blends.append(eval_blend("curated_diverse_probit", curated_full, "probit", optimize=False))

# Select Slot 1 (Best CV overall) and Slot 2 (Best Clean/Domain-Invariant CV)
best_blend = max(blends, key=lambda b: b["mean_repeat_cv"])
clean_blends = [b for b in blends if "clean" in b["label"]]
safe_blend = max(clean_blends, key=lambda b: b["mean_repeat_cv"])

print("\n=== SELECTED FINAL CANDIDATES ===", flush=True)
print("SLOT 1 (Best CV):", best_blend["label"], "CV=", round(best_blend["mean_repeat_cv"], 5), "weights=", list(zip(best_blend["models"], [round(w, 3) for w in best_blend["weights"]])), flush=True)
print("SLOT 2 (Safe/Clean):", safe_blend["label"], "CV=", round(safe_blend["mean_repeat_cv"], 5), "weights=", list(zip(safe_blend["models"], [round(w, 3) for w in safe_blend["weights"]])), flush=True)

# Note: for test-time scaling of blended models, scale each model's test prediction using its OOF mean/std
# (NEVER fit z-score on test set alone because hidden batches could be small or single-stratum shifted!)
def make_test_blend(b):
    out = np.zeros(n_te, dtype=np.float64)
    for nm, w in zip(b["models"], b["weights"]):
        if w <= 0:
            continue
        oof_m = oof_store[nm].mean(axis=0)
        te_m = test_store[nm].mean(axis=0)
        if b["mode"] == "z":
            mu = float(np.mean(oof_m)); sd = max(float(np.std(oof_m)), 1e-8)
            z_te = (te_m - mu) / sd
        else:
            # Empirical CDF interpolated from OOF (monotone, safe for ANY test size including 1 row!)
            s_oof = np.sort(oof_m)
            cdf = np.searchsorted(s_oof, te_m, side="right") / (len(s_oof) + 1.0)
            cdf = np.clip(cdf, 1e-4, 1.0 - 1e-4)
            z_te = cdf if b["mode"] == "rank" else norm.ppf(cdf)
        out += w * z_te
    return out

sub1 = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": make_test_blend(best_blend)})
sub2 = pd.DataFrame({"USUBJID": test_df["USUBJID"].values, "prediction": make_test_blend(safe_blend)})
sub1.to_csv("submission_best_cv.csv", index=False)
sub2.to_csv("submission_safe_clean.csv", index=False)
sub1.to_csv("submission.csv", index=False)

s1 = validate_submission(sub1, test_df, allow_constant_small=(n_te <= 5))
s2 = validate_submission(sub2, test_df, allow_constant_small=(n_te <= 5))
print("Validated submission_best_cv.csv:", s1, flush=True)
print("Validated submission_safe_clean.csv:", s2, flush=True)

# Save artifacts (without huge oof_blend inside JSON)
report = {
    "best_single": registry[0],
    "best_aft_sweep": {k: {"cv": float(v[0]), "l2": float(v[1]), "shift": float(v[2])} for k, v in best_aft.items()},
    "registry": registry,
    "blends": [{k: v for k, v in b.items() if k != "oof_blend"} for b in blends],
    "slot1_best_cv": {k: v for k, v in best_blend.items() if k != "oof_blend"},
    "slot2_safe_clean": {k: v for k, v in safe_blend.items() if k != "oof_blend"},
    "submission_stats": {"slot1": s1, "slot2": s2},
}
Path("step6_7_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
np.savez_compressed("oof_predictions.npz", **{k: v for k, v in oof_store.items()})
np.savez_compressed("test_predictions.npz", **{k: v for k, v in test_store.items()})
print("Saved step6_7_report.json, oof_predictions.npz, test_predictions.npz, submission*.csv", flush=True)
'''

    nb = {
        "cells": [
            _md("# Novartis Breast Cancer — Step 6b Tuning + Step 7 Ensembling (Kaggle Compute, Internet OFF)\n\n"
                "Zero validation-fold early-stopping leakage; all tuning, Landmark AFT (`T - shift`, Weibull/Normal/Logistic/Student-t), "
                "RBF Kernel Cox, depth-1/2 regularized GBDTs (`CatBoostAFT`, `LGBMAFTLogistic`, `XGBoost AFT/Cox`), `ExtraTreesDiscreteSurvival`, "
                "`DeepAFTMLP`/`DeepSurvMLP`/`DiscreteHazardMLP`, nested-CV ensembling, and `65%` Private-LB paired bootstrap run directly on Kaggle compute.", "intro"),
            *module_cells,
            _code(runner, "runner"),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path = NB_DIR / "novartis_step6_7_kaggle.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    meta = {
        "id": "ganeshbeldar/novartis-bc-step6-7-ensemble",
        "title": "novartis-bc-step6-7-ensemble",
        "code_file": "novartis_step6_7_kaggle.ipynb",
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
    p = build()
    print("Generated:", p)
