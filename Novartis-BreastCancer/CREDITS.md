# Novartis — Breast Cancer Progression Prediction — Credits & Reproducibility

- **Competition:** [Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer) (Sponsor: Novartis Pharma GmbH).
- **External Data / Pretrained Models:**
  - `v1–v6`: None used. All models train strictly from the provided competition data (`train.csv` + 8 relational sub-tables) inside offline Kaggle Notebooks (`Internet OFF`).
  - `v7` (`novartis-bc-v7-tabpfn-survival`, optional offline foundation-model upgrade): uses free publicly available pretrained weights attached offline via Kaggle Datasets/Models (`Internet OFF`):
    - `prior-labsai/tabpfn-v2-models/Other/default/1` (TabPFN v2 weights, Prior Labs)
    - `prvsiyan/tabpfn-offline-wheels` (offline Python wheels for TabPFN v2)
    - `leoprovorov/survivalpfn-v01-offline` (SurvivalPFN v0.1 by Shi-ang Qi, Vahid Balazadeh et al., `arXiv:2605.15488`, SHA-256 verified)
- **Core Open-Source Libraries:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `torch` (all pre-installed in the Kaggle Python image).
- **Custom Implementations (all unit-tested in `tests/`):**
  - `src/metric.py`: Exact O(N log N) Fenwick-tree Domain-Stratified Harrell's C-index (tested against naive O(N²) definition across ties/censoring/invariance).
  - `src/models/cox.py`: Vectorized exact Efron-tie `RidgeCoxPH` and FISTA `ElasticNetCoxPH`.
  - `src/models/aft.py` / `src/models/aft_v2.py`: L2-penalized parametric AFT (`weibull`, `normal`, `logistic`, `student_t`) with Day-99 landmark residual shift `max(t - time_shift, min_time)`.
  - `src/models/lgb_surv.py`: Exact unscaled-sum Breslow Cox custom objective and discrete-time logistic-hazard LightGBM.
  - `src/models/rf_ipcw.py`: Kaplan-Meier IPCW Ridge regression, `ExtraTreesDiscreteSurvival`, and `SmoothConcordanceLinear` (pairwise logistic C-index surrogate).
  - `src/models/kernel_cox.py`: Exact RKHS RBF Kernel CoxPH via eigendecomposition.
  - `DeepAFTMLP` & `LGBMAFTLogistic` inside `src/build_step6_7_kaggle.py` / `src/build_step8_v3_kaggle.py`.
- **Key Bugs Caught & Fixed During Development:**
  1. `src/features.py`: `USUBJID` vs `RangeIndex` mismatch silently turned all 44 `train.csv` clinical columns (and 12 derived columns) into `NaN` (`0.59197 → 0.62620`); fixed with `df.set_axis(uids, axis=0)` and locked by `test_main_clinical_alignment_and_no_all_nan`.
  2. `src/features.py`: `hash(name)` non-determinism in visit-thinning stress test replaced with deterministic `SUBTABLES.index(name) * 1009`.
  3. `src/models/cat_surv.py`: `CatBoostRegressor(loss_function="SurvivalAft:...")` returns raw log-time (`RawFormulaVal`), so `-np.log(pred)` was a double-log bug; fixed to `-pred` plus `baseline=median(log(t))` initialization (`CatBoostAFT` jumped to `0.64051` vs `CatBoostCox` `0.62164`).
  4. `src/models/lgb_surv.py`: Dividing Breslow Cox gradients/Hessians by `n_events` shrank leaf updates below `reg_alpha=1.0`, yielding constant `C=0.500`; switched to exact unscaled-sum scale.
  5. `src/build_step6_7_kaggle.py`: Stripped `if __name__ == "__main__":` CLI blocks containing `__file__` before embedding modules into Kaggle notebooks.
