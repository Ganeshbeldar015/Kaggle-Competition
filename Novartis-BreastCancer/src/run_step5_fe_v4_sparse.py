"""Step 5 v4: High-L1 sparsity sweep, V04+counts check, and inside-fold Relaxed-Lasso stability check."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv import DEFAULT_N_REPEATS, DEFAULT_N_SPLITS, DEFAULT_SEED, evaluate_repeated_oof, get_repeated_folds
from features import FeatureConfig, FoldPreprocessor, build_features, load_dataset
from models.cox import ElasticNetCoxPH, RidgeCoxPH

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"


def main() -> None:
    tr, subs = load_dataset(DATA_DIR, "train")
    splits = get_repeated_folds(tr, DEFAULT_N_SPLITS, DEFAULT_N_REPEATS, DEFAULT_SEED)
    t = tr["PROGRESSDAY"].to_numpy(dtype=np.float64)
    e = tr["PROGRESS"].to_numpy(dtype=np.int64)
    n_rep = len(splits)

    cfgs = {
        "V04_clean_no_cnt": FeatureConfig(
            tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False,
        ),
        "V04_with_cnt": FeatureConfig(
            tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True,
        ),
        "V04_cnt_and_qs_pol": FeatureConfig(
            tables=("PriorMED", "PriorSUR", "ECOG", "VS", "QS1", "QS2"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, qs_polarity_only=True,
            include_artifacts=False, include_counts=True,
        ),
        "V04_cnt_no_vs": FeatureConfig(
            tables=("PriorMED", "PriorSUR", "ECOG"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=True,
        ),
        "V04_all_raw_meddra": FeatureConfig(
            tables=("PriorMED", "PriorSUR", "ECOG", "VS"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, include_meddra_raw=True,
            include_artifacts=False, include_counts=True,
        ),
        "V04_full_no_cnt_no_qs_ecg": FeatureConfig(
            tables=("PriorMED", "PriorRAD", "PriorSUR", "ECOG", "VS"),
            include_clinical_core=True, include_prior_tx=True, include_longitudinal=True,
            include_v3_domain=True, lean_mode=True, include_artifacts=False, include_counts=False,
        ),
    }

    summary = {}
    for name, cfg in cfgs.items():
        X_df = build_features(tr, subs, cfg)
        cache = []
        for rep in splits:
            rep_c = []
            for ti, vi in rep:
                p = FoldPreprocessor(scale=True).fit(X_df.iloc[ti])
                rep_c.append((ti, vi, p.transform(X_df.iloc[ti]), p.transform(X_df.iloc[vi]), p.feature_names()))
            cache.append(rep_c)

        print(f"\n=== {name} (raw_cols={X_df.shape[1]}) ===", flush=True)
        # Ridge sweep
        best_rg = (-1.0, 0.0, 0.0)
        for l2 in (0.5, 1.0, 2.0, 4.0, 8.0, 15.0):
            oof = np.zeros((n_rep, len(tr)), dtype=np.float64)
            for r, rep_c in enumerate(cache):
                for ti, vi, Xtr, Xva, _ in rep_c:
                    oof[r, vi] = RidgeCoxPH(l2=l2).fit(Xtr, t[ti], e[ti]).predict(Xva)
            ev = evaluate_repeated_oof(tr, oof)
            if ev["mean_repeat_cv"] > best_rg[0]:
                best_rg = (ev["mean_repeat_cv"], l2, ev["pooled_avg_oof_cv"])
        print(f"  Ridge BEST: cv={best_rg[0]:.5f} pooled={best_rg[2]:.5f} l2={best_rg[1]}", flush=True)

        # ElasticNet high-L1 sweep
        best_en = (-1.0, 0.0, 0.0, 0.0, 0.0)
        l1_l2_grid = (
            (0.02, 0.2), (0.03, 0.2), (0.04, 0.2), (0.05, 0.2), (0.06, 0.1), (0.08, 0.1),
            (0.03, 0.02), (0.04, 0.02), (0.05, 0.02), (0.06, 0.02), (0.08, 0.02), (0.10, 0.02),
        )
        best_coefs = None
        for l1, l2 in l1_l2_grid:
            oof = np.zeros((n_rep, len(tr)), dtype=np.float64)
            nnz = []
            coef_accum: dict[str, list[float]] = {}
            for r, rep_c in enumerate(cache):
                for ti, vi, Xtr, Xva, fnames in rep_c:
                    m = ElasticNetCoxPH(l1=l1, l2=l2, max_iter=150, tol=1e-4).fit(Xtr, t[ti], e[ti])
                    oof[r, vi] = m.predict(Xva)
                    nnz.append(int((np.abs(m.coef_) > 1e-6).sum()))
                    for fn, c in zip(fnames, m.coef_):
                        if abs(c) > 1e-6:
                            coef_accum.setdefault(fn, []).append(float(c))
            ev = evaluate_repeated_oof(tr, oof)
            if ev["mean_repeat_cv"] > best_en[0]:
                best_en = (ev["mean_repeat_cv"], l1, l2, float(np.mean(nnz)), ev["pooled_avg_oof_cv"])
                best_coefs = coef_accum
        print(
            f"  ENet  BEST: cv={best_en[0]:.5f} pooled={best_en[4]:.5f} l1={best_en[1]} l2={best_en[2]} avg_nnz={best_en[3]:.1f}",
            flush=True,
        )
        top_feats = sorted(
            [(fn, len(vs), float(np.mean(vs))) for fn, vs in (best_coefs or {}).items()],
            key=lambda x: (-x[1], -abs(x[2])),
        )[:25]
        if name in ("V04_clean_no_cnt", "V04_with_cnt", "V04_all_raw_meddra"):
            print("  Top stability-selected features (name, folds/25, mean_coef):")
            for fn, cnt, mc in top_feats:
                print(f"    {fn:28s} {cnt:2d}/25  {mc:+.4f}")

        summary[name] = {
            "n_raw_features": int(X_df.shape[1]),
            "ridge_best": {"cv": best_rg[0], "l2": best_rg[1], "pooled": best_rg[2]},
            "enet_best": {"cv": best_en[0], "l1": best_en[1], "l2": best_en[2], "avg_nnz": best_en[3], "pooled": best_en[4]},
            "top_features": top_feats,
        }

    (OUT_DIR / "step5_fe_v4_sparse.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()