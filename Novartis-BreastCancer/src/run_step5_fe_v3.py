"""Step 5 v3: Test domain-grounded v3 features, lean mode, ElasticNetCoxPH, and inside-fold sparse SVD."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv import DEFAULT_N_REPEATS, DEFAULT_N_SPLITS, DEFAULT_SEED, evaluate_repeated_oof, get_repeated_folds
from features import FeatureConfig, FoldPreprocessor, SPARSE_PREFIXES, build_features, load_dataset
from models.cox import ElasticNetCoxPH, RidgeCoxPH

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

L2_GRID = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)


def eval_ridge_and_enet(
    name: str,
    cfg: FeatureConfig,
    train_df: pd.DataFrame,
    train_subs: dict[str, pd.DataFrame],
    splits: list[list[tuple[np.ndarray, np.ndarray]]],
    svd_k: int = 0,
    svd_prefixes: tuple[str, ...] = SPARSE_PREFIXES,
    run_enet: bool = True,
) -> dict:
    X_df = build_features(train_df, train_subs, cfg)
    cfg_drop = FeatureConfig(**{**cfg.__dict__, "drop_subtables": ("QS1", "QS2", "ECG")})
    cfg_thin = FeatureConfig(**{**cfg.__dict__, "thin_longitudinal_keep_prob": 0.5, "stress_seed": 99})
    X_drop_df = build_features(train_df, train_subs, cfg_drop)
    X_thin_df = build_features(train_df, train_subs, cfg_thin)

    sparse_cols = [c for c in train_df.columns if c.startswith(svd_prefixes)]
    sp_mat = np.log1p(np.clip(train_df[sparse_cols].fillna(0.0).to_numpy(dtype=np.float64), 0.0, None)) if svd_k > 0 and sparse_cols else None

    t = train_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = train_df["PROGRESS"].to_numpy(dtype=np.int64)
    n_rep = len(splits)

    # Precompute fold-preprocessed matrices ONCE for speed
    cache = []
    for r, rep in enumerate(splits):
        rep_c = []
        for tr_idx, va_idx in rep:
            prep = FoldPreprocessor(scale=True).fit(X_df.iloc[tr_idx])
            Xtr = prep.transform(X_df.iloc[tr_idx])
            Xva = prep.transform(X_df.iloc[va_idx])
            Xdr = prep.transform(X_drop_df.iloc[va_idx])
            Xth = prep.transform(X_thin_df.iloc[va_idx])
            if sp_mat is not None:
                svd = TruncatedSVD(n_components=svd_k, random_state=42)
                ztr = svd.fit_transform(sp_mat[tr_idx])
                zva = svd.transform(sp_mat[va_idx])
                mu = ztr.mean(axis=0)
                sd = np.maximum(ztr.std(axis=0), 1e-8)
                ztr = (ztr - mu) / sd
                zva = (zva - mu) / sd
                Xtr = np.hstack([Xtr, ztr])
                Xva = np.hstack([Xva, zva])
                Xdr = np.hstack([Xdr, zva])
                Xth = np.hstack([Xth, zva])
            rep_c.append((tr_idx, va_idx, Xtr, Xva, Xdr, Xth))
        cache.append(rep_c)

    best_r: dict = {"cv": -1.0}
    for l2 in L2_GRID:
        oof = np.zeros((n_rep, len(train_df)), dtype=np.float64)
        oof_d = np.zeros((n_rep, len(train_df)), dtype=np.float64)
        oof_t = np.zeros((n_rep, len(train_df)), dtype=np.float64)
        for r, rep_c in enumerate(cache):
            for tr_idx, va_idx, Xtr, Xva, Xdr, Xth in rep_c:
                m = RidgeCoxPH(l2=l2).fit(Xtr, t[tr_idx], e[tr_idx])
                oof[r, va_idx] = m.predict(Xva)
                oof_d[r, va_idx] = m.predict(Xdr)
                oof_t[r, va_idx] = m.predict(Xth)
        ev = evaluate_repeated_oof(train_df, oof)
        if ev["mean_repeat_cv"] > best_r["cv"]:
            best_r = {
                "cv": ev["mean_repeat_cv"],
                "std": ev["std_repeat_cv"],
                "pooled": ev["pooled_avg_oof_cv"],
                "l2": float(l2),
                "drop": evaluate_repeated_oof(train_df, oof_d)["mean_repeat_cv"],
                "thin50": evaluate_repeated_oof(train_df, oof_t)["mean_repeat_cv"],
            }

    best_en: dict = {"cv": -1.0}
    if run_enet:
        for l1, l2 in ((0.005, 0.3), (0.01, 0.3), (0.02, 0.3), (0.02, 0.05)):
            oof = np.zeros((n_rep, len(train_df)), dtype=np.float64)
            nnz_list = []
            for r, rep_c in enumerate(cache):
                for tr_idx, va_idx, Xtr, Xva, _, _ in rep_c:
                    m = ElasticNetCoxPH(l1=l1, l2=l2, max_iter=120, tol=1e-4).fit(Xtr, t[tr_idx], e[tr_idx])
                    oof[r, va_idx] = m.predict(Xva)
                    nnz_list.append(int((np.abs(m.coef_) > 1e-6).sum()))
            ev = evaluate_repeated_oof(train_df, oof)
            if ev["mean_repeat_cv"] > best_en["cv"]:
                best_en = {
                    "cv": ev["mean_repeat_cv"],
                    "std": ev["std_repeat_cv"],
                    "pooled": ev["pooled_avg_oof_cv"],
                    "l1": l1,
                    "l2": l2,
                    "avg_nnz": float(np.mean(nnz_list)),
                }

    return {
        "name": name,
        "n_features": int(X_df.shape[1] + svd_k),
        "ridge": best_r,
        "enet": best_en,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, train_subs = load_dataset(DATA_DIR, "train")
    splits = get_repeated_folds(train_df, DEFAULT_N_SPLITS, DEFAULT_N_REPEATS, DEFAULT_SEED)

    experiments = [
        ("V00_f02_ref", FeatureConfig(tables=("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_artifacts=False, include_counts=False), 0, SPARSE_PREFIXES),
        ("V01_top3_pmed_psur_ecog", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_artifacts=False, include_counts=False), 0, SPARSE_PREFIXES),
        ("V02_top3_plus_v3_domain", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, include_artifacts=False, include_counts=False), 0, SPARSE_PREFIXES),
        ("V03_top3_v3_lean", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False), 0, SPARSE_PREFIXES),
        ("V04_pmed_psur_ecog_vs_v3_lean", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG", "VS"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False), 0, SPARSE_PREFIXES),
        ("V05_no_ecg_qs_pol_v3_lean", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, include_artifacts=False, include_counts=False), 0, SPARSE_PREFIXES),
        ("V06_no_ecg_prad_v3_lean", FeatureConfig(tables=("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, include_artifacts=False, include_counts=False), 0, SPARSE_PREFIXES),
        ("V07_v05_plus_counts", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, include_artifacts=False, include_counts=True), 0, SPARSE_PREFIXES),
        ("V08_v05_plus_all_svd8", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, include_artifacts=False, include_counts=False), 8, SPARSE_PREFIXES),
        ("V09_v05_plus_cmatc_svd8", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, include_artifacts=False, include_counts=False), 8, ("CMATC_",)),
        ("V10_v05_plus_mhsoc_svd6", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, include_artifacts=False, include_counts=False), 6, ("MHSOC_", "MHHLG_")),
        ("V11_v05_plus_ae_svd6", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, include_artifacts=False, include_counts=False), 6, ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_")),
        ("V12_v06_plus_counts_art", FeatureConfig(tables=("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, include_artifacts=True, include_counts=True), 0, SPARSE_PREFIXES),
        ("V13_full_raw_meddra_enet", FeatureConfig(tables=("PriorMED", "PriorSUR", "ECOG", "VS", "QS1", "QS2"), include_clinical_core=True, include_prior_tx=True, include_longitudinal=True, include_v3_domain=True, lean_mode=True, qs_polarity_only=True, include_meddra_raw=True, include_artifacts=False, include_counts=True), 0, SPARSE_PREFIXES),
    ]

    results = []
    print(f"{'Experiment':28s} | {'F':>3s} | {'RidgeCV':>7s} {'L2':>4s} {'Drop':>7s} {'Thin':>7s} | {'ENetCV':>7s} {'l1/l2':>10s} {'nnz':>5s}", flush=True)
    print("-" * 102, flush=True)
    for name, cfg, svd_k, prefs in experiments:
        r = eval_ridge_and_enet(name, cfg, train_df, train_subs, splits, svd_k=svd_k, svd_prefixes=prefs, run_enet=True)
        results.append(r)
        rg, en = r["ridge"], r["enet"]
        print(
            f"{r['name']:28s} | {r['n_features']:3d} | "
            f"{rg['cv']:7.5f} {rg['l2']:4.1f} {rg['drop']:7.5f} {rg['thin50']:7.5f} | "
            f"{en['cv']:7.5f} {en['l1']:.3f}/{en['l2']:.2f} {en['avg_nnz']:5.1f}",
            flush=True,
        )
        (OUT_DIR / "step5_fe_v3_ablation.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()