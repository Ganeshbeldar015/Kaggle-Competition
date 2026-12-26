"""Step 6: Multi-family survival model benchmark on locked 5x5 RepeatedStratifiedKFold.

Zero validation-fold leakage:
- FoldPreprocessor is fit strictly on tr_idx.
- NO outer va_idx early stopping for GBDTs or Neural Nets (fixed conservative iterations/epochs).
- GBDTs receive native NaNs (impute=False) so trees can split directly on missingness.
- Saves every model's (5, N_train) OOF and (5, N_test) test predictions for Step 7 ensembling.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv import DEFAULT_N_REPEATS, DEFAULT_N_SPLITS, DEFAULT_SEED, evaluate_repeated_oof, get_repeated_folds
from features import FeatureConfig, FoldPreprocessor, build_features, load_dataset
from models.aft import PenalizedAFT
from models.cat_surv import CatBoostAFT, CatBoostCox
from models.cox import ElasticNetCoxPH, RidgeCoxPH
from models.kernel_cox import RBFKernelCoxPH
from models.lgb_surv import LGBMCox, LGBMDiscreteSurvival
from models.nn_surv import DeepSurvMLP, DiscreteHazardMLP
from models.rf_ipcw import ExtraTreesDiscreteSurvival, IPCWLogTimeRidge, SmoothConcordanceLinear
from models.xgb_surv import XGBAFT, XGBCox

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs" / "models"


def build_views(tr: pd.DataFrame, te: pd.DataFrame, tr_subs: dict, te_subs: dict) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    cfgs = {
        "clean": FeatureConfig(
            tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False,
        ),
        "cnt": FeatureConfig(
            tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True,
        ),
        "rich": FeatureConfig(
            tables=("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS", "QS1", "QS2", "ECG"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, qs_polarity_only=True, ecg_minimal=True,
            include_artifacts=False, include_counts=True,
        ),
        "raw_meddra": FeatureConfig(
            tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, include_meddra_raw=True,
            include_artifacts=False, include_counts=True,
        ),
    }
    views = {}
    for k, cfg in cfgs.items():
        views[k] = (build_features(tr, tr_subs, cfg), build_features(te, te_subs, cfg))
    return views


def make_fold_cache(
    X_tr_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    splits: list[list[tuple[np.ndarray, np.ndarray]]],
    impute: bool = True,
    scale: bool = True,
) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    cache = []
    for rep in splits:
        rc = []
        for ti, vi in rep:
            p = FoldPreprocessor(scale=scale, impute=impute).fit(X_tr_df.iloc[ti])
            rc.append((ti, vi, p.transform(X_tr_df.iloc[ti]), p.transform(X_tr_df.iloc[vi]), p.transform(X_te_df)))
        cache.append(rc)
    return cache


def run_model(
    name: str,
    family: str,
    view_name: str,
    cache: list,
    tr_df: pd.DataFrame,
    te_len: int,
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int], tuple[np.ndarray, np.ndarray]],
) -> tuple[dict, np.ndarray]:
    t0 = time.perf_counter()
    t = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = tr_df["PROGRESS"].to_numpy(dtype=np.int64)
    n_rep = len(cache)
    oof = np.zeros((n_rep, len(tr_df)), dtype=np.float64)
    test_pred = np.zeros((n_rep, te_len), dtype=np.float64)

    for r, rc in enumerate(cache):
        te_folds = []
        for f_idx, (ti, vi, Xtr, Xva, Xte) in enumerate(rc):
            pva, pte = fit_predict_fn(Xtr, t[ti], e[ti], Xva, Xte, r * 10 + f_idx)
            oof[r, vi] = pva
            te_folds.append(pte)
        test_pred[r] = np.mean(te_folds, axis=0)

    assert np.all(np.isfinite(oof)), f"Non-finite OOF in {name}"
    assert np.all(np.isfinite(test_pred)), f"Non-finite test in {name}"

    ev = evaluate_repeated_oof(tr_df, oof)
    dt = time.perf_counter() - t0
    np.save(OUT_DIR / f"{name}_oof.npy", oof)
    np.save(OUT_DIR / f"{name}_test.npy", test_pred)
    meta = {
        "name": name,
        "family": family,
        "view": view_name,
        "mean_repeat_cv": ev["mean_repeat_cv"],
        "std_repeat_cv": ev["std_repeat_cv"],
        "pooled_avg_oof_cv": ev["pooled_avg_oof_cv"],
        "seconds": round(dt, 2),
    }
    print(
        f"{name:28s} | {family:10s} | {view_name:10s} | "
        f"CV={ev['mean_repeat_cv']:.5f} (std={ev['std_repeat_cv']:.5f}) | "
        f"Pooled={ev['pooled_avg_oof_cv']:.5f} | {dt:5.1f}s",
        flush=True,
    )
    return meta, oof.mean(axis=0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr, tr_subs = load_dataset(DATA_DIR, "train")
    te, te_subs = load_dataset(DATA_DIR, "test")
    splits = get_repeated_folds(tr, DEFAULT_N_SPLITS, DEFAULT_N_REPEATS, DEFAULT_SEED)
    views = build_views(tr, te, tr_subs, te_subs)

    print("Precomputing fold caches...", flush=True)
    c_clean_std = make_fold_cache(*views["clean"], splits, impute=True, scale=True)
    c_cnt_std = make_fold_cache(*views["cnt"], splits, impute=True, scale=True)
    c_rich_std = make_fold_cache(*views["rich"], splits, impute=True, scale=True)
    c_raw_std = make_fold_cache(*views["raw_meddra"], splits, impute=True, scale=True)
    c_clean_nan = make_fold_cache(*views["clean"], splits, impute=False, scale=False)
    c_cnt_nan = make_fold_cache(*views["cnt"], splits, impute=False, scale=False)
    c_rich_nan = make_fold_cache(*views["rich"], splits, impute=False, scale=False)

    def multi_seed(builder, seeds=(42, 43, 44)):
        def fn(Xtr, ttr, etr, Xva, Xte, _fid):
            pva = np.zeros(len(Xva), dtype=np.float64)
            pte = np.zeros(len(Xte), dtype=np.float64)
            for s in seeds:
                m = builder(s)
                m.fit(Xtr, ttr, etr)
                pva += m.predict(Xva)
                pte += m.predict(Xte)
            return pva / len(seeds), pte / len(seeds)
        return fn

    def single(builder):
        def fn(Xtr, ttr, etr, Xva, Xte, _fid):
            m = builder()
            m.fit(Xtr, ttr, etr)
            return m.predict(Xva), m.predict(Xte)
        return fn

    specs = [
        # --- Linear / Parametric / IPCW / Concordance / Kernel ---
        ("m01_ridge_cox_clean", "linear_cox", "clean", c_clean_std, single(lambda: RidgeCoxPH(l2=2.0))),
        ("m02_ridge_cox_cnt", "linear_cox", "cnt", c_cnt_std, single(lambda: RidgeCoxPH(l2=2.0))),
        ("m03_enet_cox_cnt", "enet_cox", "cnt", c_cnt_std, single(lambda: ElasticNetCoxPH(l1=0.02, l2=0.2, max_iter=150, tol=1e-4))),
        ("m04_aft_weibull_cnt", "aft_param", "cnt", c_cnt_std, single(lambda: PenalizedAFT(dist="weibull", l2=0.5))),
        ("m05_aft_normal_cnt", "aft_param", "cnt", c_cnt_std, single(lambda: PenalizedAFT(dist="normal", l2=0.5))),
        ("m06_aft_logistic_cnt", "aft_param", "cnt", c_cnt_std, single(lambda: PenalizedAFT(dist="logistic", l2=0.5))),
        ("m07_aft_normal_clean", "aft_param", "clean", c_clean_std, single(lambda: PenalizedAFT(dist="normal", l2=0.5))),
        ("m08_ipcw_ridge_cnt", "ipcw_reg", "cnt", c_cnt_std, single(lambda: IPCWLogTimeRidge(alpha=300.0))),
        ("m09_ipcw_ridge_clean", "ipcw_reg", "clean", c_clean_std, single(lambda: IPCWLogTimeRidge(alpha=300.0))),
        ("m10_smooth_c_cnt", "rank_c", "cnt", c_cnt_std, single(lambda: SmoothConcordanceLinear(l2=0.3, tau=1.0))),
        ("m11_smooth_c_clean", "rank_c", "clean", c_clean_std, single(lambda: SmoothConcordanceLinear(l2=0.3, tau=1.0))),
        ("m12_rbf_kcox_cnt", "kernel_cox", "cnt", c_cnt_std, single(lambda: RBFKernelCoxPH(gamma=1.0 / 250.0, l2=2.0))),
        ("m13_rbf_kcox_clean", "kernel_cox", "clean", c_clean_std, single(lambda: RBFKernelCoxPH(gamma=1.0 / 250.0, l2=2.0))),
        ("m14_ridge_cox_rich", "linear_cox", "rich", c_rich_std, single(lambda: RidgeCoxPH(l2=3.0))),
        ("m15_enet_cox_raw_meddra", "enet_cox", "raw_meddra", c_raw_std, single(lambda: ElasticNetCoxPH(l1=0.04, l2=0.3, max_iter=150, tol=1e-4))),

        # --- LightGBM (native NaN, fixed conservative rounds = zero leakage) ---
        ("m16_lgb_cox_cnt", "lgb_cox", "cnt_nan", c_cnt_nan, multi_seed(lambda s: LGBMCox(
            params={"learning_rate": 0.025, "num_leaves": 5, "max_depth": 2, "min_child_samples": 45, "subsample": 0.75, "colsample_bytree": 0.45, "reg_alpha": 2.0, "reg_lambda": 15.0, "seed": s},
            num_boost_round=160,
        ))),
        ("m17_lgb_cox_clean", "lgb_cox", "clean_nan", c_clean_nan, multi_seed(lambda s: LGBMCox(
            params={"learning_rate": 0.025, "num_leaves": 5, "max_depth": 2, "min_child_samples": 45, "subsample": 0.75, "colsample_bytree": 0.45, "reg_alpha": 2.0, "reg_lambda": 15.0, "seed": s},
            num_boost_round=160,
        ))),
        ("m18_lgb_disc_cnt", "lgb_disc", "cnt_nan", c_cnt_nan, multi_seed(lambda s: LGBMDiscreteSurvival(
            n_bins=10,
            params={"learning_rate": 0.025, "num_leaves": 5, "max_depth": 2, "min_child_samples": 80, "subsample": 0.75, "colsample_bytree": 0.45, "reg_alpha": 2.0, "reg_lambda": 20.0, "seed": s},
            num_boost_round=180,
        ), seeds=(42, 43))),

        # --- XGBoost (native NaN) ---
        ("m19_xgb_cox_cnt", "xgb_cox", "cnt_nan", c_cnt_nan, multi_seed(lambda s: XGBCox(
            params={"learning_rate": 0.025, "max_depth": 2, "min_child_weight": 20.0, "subsample": 0.75, "colsample_bytree": 0.45, "reg_alpha": 2.0, "reg_lambda": 15.0, "seed": s},
            num_boost_round=180,
        ))),
        ("m20_xgb_cox_clean", "xgb_cox", "clean_nan", c_clean_nan, multi_seed(lambda s: XGBCox(
            params={"learning_rate": 0.025, "max_depth": 2, "min_child_weight": 20.0, "subsample": 0.75, "colsample_bytree": 0.45, "reg_alpha": 2.0, "reg_lambda": 15.0, "seed": s},
            num_boost_round=180,
        ))),
        ("m21_xgb_aft_norm_cnt", "xgb_aft", "cnt_nan", c_cnt_nan, multi_seed(lambda s: XGBAFT(
            params={"aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.1, "learning_rate": 0.03, "max_depth": 2, "min_child_weight": 20.0, "subsample": 0.75, "colsample_bytree": 0.45, "reg_alpha": 2.0, "reg_lambda": 15.0, "seed": s},
            num_boost_round=220,
        ))),
        ("m22_xgb_cox_rich", "xgb_cox", "rich_nan", c_rich_nan, multi_seed(lambda s: XGBCox(
            params={"learning_rate": 0.025, "max_depth": 2, "min_child_weight": 20.0, "subsample": 0.75, "colsample_bytree": 0.40, "reg_alpha": 2.0, "reg_lambda": 15.0, "seed": s},
            num_boost_round=180,
        ))),

        # --- CatBoost (oblivious trees, native NaN, AFT baseline fixed) ---
        ("m23_cat_cox_cnt", "cat_cox", "cnt_nan", c_cnt_nan, multi_seed(lambda s: CatBoostCox(
            params={"iterations": 350, "learning_rate": 0.025, "depth": 3, "l2_leaf_reg": 25.0, "random_strength": 2.0, "subsample": 0.75, "random_seed": s},
        ), seeds=(42, 43))),
        ("m24_cat_cox_clean", "cat_cox", "clean_nan", c_clean_nan, multi_seed(lambda s: CatBoostCox(
            params={"iterations": 350, "learning_rate": 0.025, "depth": 3, "l2_leaf_reg": 25.0, "random_strength": 2.0, "subsample": 0.75, "random_seed": s},
        ), seeds=(42, 43))),
        ("m25_cat_aft_norm_cnt", "cat_aft", "cnt_nan", c_cnt_nan, multi_seed(lambda s: CatBoostAFT(
            dist="Normal", scale=1.0,
            params={"iterations": 320, "learning_rate": 0.025, "depth": 3, "l2_leaf_reg": 25.0, "random_strength": 2.0, "subsample": 0.75, "random_seed": s},
        ), seeds=(42, 43))),
        ("m26_cat_cox_rich", "cat_cox", "rich_nan", c_rich_nan, multi_seed(lambda s: CatBoostCox(
            params={"iterations": 350, "learning_rate": 0.025, "depth": 3, "l2_leaf_reg": 25.0, "random_strength": 2.0, "subsample": 0.75, "random_seed": s},
        ), seeds=(42, 43))),

        # --- Bagged Randomized Trees ---
        ("m27_et_disc_cnt", "et_disc", "cnt", c_cnt_std, single(lambda: ExtraTreesDiscreteSurvival(n_bins=10, n_estimators=400, min_samples_leaf=30, max_features=0.3))),
        ("m28_et_disc_clean", "et_disc", "clean", c_clean_std, single(lambda: ExtraTreesDiscreteSurvival(n_bins=10, n_estimators=400, min_samples_leaf=30, max_features=0.3))),

        # --- PyTorch Neural Nets (fixed conservative epochs, 5-seed average, zero outer val leakage) ---
        ("m29_nn_deepsurv_cnt", "nn_cox", "cnt", c_cnt_std, single(lambda: DeepSurvMLP(
            hidden=(48, 24), dropout=0.55, lr=2e-3, weight_decay=0.15, epochs=110, seeds=(42, 43, 44, 45, 46),
        ))),
        ("m30_nn_deepsurv_clean", "nn_cox", "clean", c_clean_std, single(lambda: DeepSurvMLP(
            hidden=(48, 24), dropout=0.55, lr=2e-3, weight_decay=0.15, epochs=110, seeds=(42, 43, 44, 45, 46),
        ))),
        ("m31_nn_discrete_cnt", "nn_disc", "cnt", c_cnt_std, single(lambda: DiscreteHazardMLP(
            n_bins=10, hidden=(48, 24), dropout=0.55, lr=2e-3, weight_decay=0.15, smooth_l2=0.1, epochs=120, seeds=(42, 43, 44, 45, 46),
        ))),
    ]

    results = []
    mean_oofs: dict[str, np.ndarray] = {}
    for name, fam, vname, cache, fn in specs:
        meta, moof = run_model(name, fam, vname, cache, tr, len(te), fn)
        results.append(meta)
        mean_oofs[name] = moof
        (OUT_DIR / "step6_registry.json").write_text(json.dumps(results, indent=2))

    # Spearman correlation matrix against best model
    best_meta = max(results, key=lambda x: x["mean_repeat_cv"])
    best_oof = mean_oofs[best_meta["name"]]
    for r in results:
        r["corr_with_best"] = float(spearmanr(best_oof, mean_oofs[r["name"]]).statistic)
    results.sort(key=lambda x: -x["mean_repeat_cv"])
    (OUT_DIR / "step6_registry.json").write_text(json.dumps(results, indent=2))

    print("\n=== LEADERBOARD (sorted by 5x5 mean_repeat_cv) ===", flush=True)
    for r in results:
        print(f"  {r['name']:28s} | {r['mean_repeat_cv']:.5f} | pooled={r['pooled_avg_oof_cv']:.5f} | corr_best={r['corr_with_best']:.3f}", flush=True)


if __name__ == "__main__":
    main()
