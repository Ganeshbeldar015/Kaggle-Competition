# Novartis — Breast Cancer Progression Prediction (8-Step Plan)

Instantiated from [`COMPETITION_STARTER.md`](../COMPETITION_STARTER.md). Follow Steps 1–8 in order and do not skip a gate.

---

## Competition Brief

| Field | Value |
|---|---|
| Competition Name | Novartis - Breast Cancer Progression Prediction |
| URL / Slug | `https://www.kaggle.com/competitions/novartis-breastcancer` (`novartis-breastcancer`) |
| Sponsor / Prize | Novartis Pharma GmbH (Nuremberg, Germany) — $50,000 (`$12k / $10k / $8k / $5k × 4`) |
| Problem Type | Tabular + Relational Longitudinal Survival Analysis (right-censored PFS, early landmark Day 0–99) |
| Timeline (23:59 UTC) | Start `2026-12-17` · Entry & Team Merger `2027-03-11` · Final Deadline `2027-03-18` |
| Evaluation Metric & Direction | **Domain-Stratified Harrell's C-index ↑**: `0.5 * (C(STUDYTYPE=1) + C(STUDYTYPE=2))`, higher `prediction` = higher risk (shorter expected `PROGRESSDAY`) |
| Train -> Test Split Mechanism | Real-world routine-care training data evaluated across real-world patients and tightly controlled clinical trials (`STUDYTYPE = 1, 2`); **35% Public / 65% Private** stratified across both strata |
| Submission Format | `submission.csv`, UTF-8, exact columns `USUBJID,prediction`, finite numeric values, no NaN/Inf/booleans/missing/duplicate IDs |
| Constraints & Rules | Code Competition (**Kaggle Notebooks only**), **Internet OFF**, CPU/GPU `≤ 9 hours`, **3 submissions/day**, **2 final submissions**, max team size `5`, **Competition Use Only** data, **Non-Exclusive** Winner License |
| External Data / Models | Free publicly available external data & pretrained models allowed (Reasonableness Standard + full disclosure; internal-use license requirement for winners) |
| Compute Plan | Fast local iteration (12 CPUs, RTX 3050 A Laptop GPU) + self-contained offline Kaggle Notebook reproducing training, CV, and inference for every submitted milestone |

---

## Non-ML / Domain-Shift Risk Guardrails

1. **35% / 65% Public-Private Split Shakeup:** With `train.csv` ~596 KB (~1.15 MB total across 9 files), public LB variance is high. Anchor decisions strictly on repeated stratified CV and bootstrap win probability, never public LB chasing.
2. **Real-World -> Clinical Trial Domain Shift:** Routine-care EHR/real-world data and clinical trial data differ sharply in completeness, visit regularity, and recording artifacts. Penalize/audit count, gap, and missingness-artifact features via missingness-masking and structure-shift stress tests.
3. **Landmark Cutoff (Day 99):** Confirm zero records or features leak past day 99 of treatment.
4. **Metric Invariance:** Harrell's C-index inside each `STUDYTYPE` stratum is invariant to additive or strictly monotone shifts across study types; optimize ranking within strata, not cross-stratum calibration offsets.
5. **Data Security:** Never commit, publish, or redistribute competition data outside Kaggle.

---

## The 8-Step Workflow

### 1. Problem and Metric Analysis

**Goal:** Lock exact metric definition, rules, constraints, and split structure before modeling.

- [x] Read overview, evaluation metric, timeline, Code Competition requirements, and full legal rules.
- [x] Record exact Harrell's C-index definition (`lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` inside each `STUDYTYPE`, averaged 50/50; equal-time event pairs excluded; `e_i=1,e_j=0` ties included; `0.5` risk-tie credit).
- [x] Record `35% Public / 65% Private` stratified split and `STUDYTYPE = 1, 2` equal weighting.
- [x] Verify file inventory via read-only Kaggle CLI (`train.csv` + 8 sub-tables: `ECG`, `ECOG`, `PriorMED`, `PriorRAD`, `PriorSUR`, `QS1`, `QS2`, `VS`; matching dummy `test/` + `sample_submission.csv`).
- [ ] Download data into ignored `data/` and verify exact `sample_submission.csv` and `STUDYTYPE` values.

**Gate to Step 2:** Competition Brief, metric formula, rules, and raw data access verified.

---

### 2. Exploratory Data Analysis (EDA)

**Goal:** Understand all 9 tables, missingness, target distribution, day-99 cutoff, duplicates, and domain shift signals.

- [ ] Profile row counts, patient counts, column dtypes, missingness, and value distributions in `train.csv`, `test.csv`, and all 8 sub-tables (`ECG`, `ECOG`, `PriorMED`, `PriorRAD`, `PriorSUR`, `QS1`, `QS2`, `VS`).
- [ ] Inspect `PROGRESS` event rate, `PROGRESSDAY` quantiles, censoring distribution, ties, and values `<= 99` vs `> 99`.
- [ ] Check whether `STUDYTYPE` (and/or study/site/country proxies) exists in `train.csv` and quantify schema/unit/missingness parity vs dummy `test/`.
- [ ] Audit duplicates, constant columns, unit mismatches, anomalies, and any timestamp/visit day `> 99` leakage.
- [ ] Document findings and feature hypotheses in [`RESEARCH.md`](RESEARCH.md).

**Gate to Step 3:** All 9 tables profiled, leakage checked, domain-shift risks documented.

---

### 3. Local Validation Setup

**Goal:** Mirror evaluation metric exactly and establish low-variance, leak-free CV + shift stress tests.

- [ ] Implement exact pure-NumPy `harrell_c_index` and `domain_stratified_c_index` in `src/metric.py` (unit-tested against naive O(N²) definition for all tie/censoring/invariance edge cases).
- [ ] Configure deterministic `RepeatedStratifiedKFold` in `src/cv.py` (stratified on `(STUDYTYPE if >1, PROGRESS, time_quantile)`), fold count/repeats chosen after Step 2 reveals `N` and event count.
- [ ] Add domain-shift stress evaluation (visit masking/thinning, group-holdout if groups exist, artifact-dropped ablation) + 35%/65% stratified bootstrap variance estimator.
- [ ] Enforce strict inside-fold fitting for imputation, scaling, encoding, feature selection, and calibration.
- [ ] Pass `tests/test_metric.py` and `tests/test_cv_leakage.py`.

**Validation Spec:**
- CV scheme & folds: *(TBD after Step 2 EDA)*
- Stratification key: *(TBD after Step 2 EDA)*
- Random seed: `42`
- Metric path: `src/metric.py`

**Gate to Step 4:** Metric unit tests pass and fold splitter is locked and persisted in ignored `data/`.

---

### 4. Fast End-to-End Baseline

**Goal:** Establish anchor CV score and prove the end-to-end offline submission pipeline cleanly.

- [ ] Build clean minimal baseline feature builder (`src/features.py` mode `minimal_baseline`).
- [ ] Train fast regularized baseline (`CoxPH` / `XGBoost survival:cox`) on locked folds, save OOF/test predictions and metrics JSON.
- [ ] Build `src/validate_submission.py` + `tests/test_features_edge_cases.py` + `tests/test_submission.py`.
- [ ] Build self-contained offline Kaggle Notebook (`notebooks/baseline_submit.ipynb`, `Internet OFF`), test locally on dummy `test/` and perturbed edge cases.
- [ ] Record anchor CV and (once pushed/submitted on Kaggle) anchor Public LB in `STATE.md` and Experiment Log below.

**Gate to Step 5:** Baseline verified end-to-end with finite valid `submission.csv` and zero format issues.

---

### 5. Iterative Feature Engineering

**Goal:** Build clinically grounded, domain-invariant features; keep only additions that improve repeated CV without hurting shift robustness.

- [ ] Clinical & static baseline features (demographics, disease/biomarker/metastatic profile, BMI/BSA, ratios).
- [ ] Prior therapy summaries (`PriorMED`, `PriorRAD`, `PriorSUR`): counts, classes, timing/recency, line counts, therapy intervals.
- [ ] Early longitudinal trajectories (Day `<= 99` across `VS`, `ECG`, `ECOG`, `QS1`, `QS2`): baseline, last, min/max/mean/std, delta, slope, worsening flags.
- [ ] Questionnaire normalization (`QS1`, `QS2`): ratios/means over answered items (robust to completeness differences between real-world & trial).
- [ ] Artifact audit: isolate and ablate visit-count, recording-gap, and missingness-indicator features under domain-shift stress test.
- [ ] Log every experiment (hypothesis, CV, std, shift-CV, delta vs best, keep/drop).

**Gate to Step 6:** Curated, CV-proven, shift-tested feature sets finalized (`full`, `robust_no_artifact`).

---

### 6. Model Exploration and Tuning

**Goal:** Train diverse survival model families on identical saved folds and tune with conservative regularization for small N.

- [ ] Statistical survival: Penalized CoxPH (`L2`/ElasticNet, Efron/Breslow), Weibull/Log-Normal/Log-Logistic AFT.
- [ ] `XGBoost`: `survival:cox` and `survival:aft`.
- [ ] `CatBoost`: `Cox` and `SurvivalAft`.
- [ ] `LightGBM`: custom Cox partial-likelihood / discrete-time logistic-hazard / IPCW survival objective.
- [ ] `PyTorch`: regularized `DeepSurv` MLP + discrete-time hazard net (+ longitudinal sequence model if EDA supports it).
- [ ] Multi-seed averaging + Optuna/grid tuning with anti-overfit guards; record pairwise Spearman rank correlations in Model Registry.

**Gate to Step 7:** >= 3 genuinely distinct tuned model families with aligned OOF/test arrays and logged correlation matrix.

---

### 7. Ensembling and Stacking

**Goal:** Combine diverse OOF risk predictions in scale-aligned space using nested CV to beat every single model cleanly.

- [ ] Compare combination spaces: z-score standardized, rank-averaged, probit/logit-rank, within-stratum (only if safe for small batches).
- [ ] Optimize simplex-constrained non-negative weights via nested outer CV.
- [ ] Test regularized meta-stacking (`Ridge` / penalized Cox on standardized OOF risks, nested CV).
- [ ] Prune redundant/zero-weight models; compute paired bootstrap `P(ensemble > best_single)` on 65%-sized resamples.

**Gate to Step 8:** Final ensemble beats best single model reliably across repeats and shift stress tests.

---

### 8. Post-Processing and Submission Selection

**Goal:** Apply only honest metric-aligned optimizations, stress-test final offline notebook, and choose two final submissions.

- [ ] Evaluate horizon aggregation (`-RMST`, median survival, `1 - S(t*)`) for discrete-time / AFT models where non-proportional hazards help.
- [ ] Check outlier damping / blend shrinkage and tie hygiene (finite float64, no accidental rounding ties).
- [ ] Skip cross-stratum additive/monotone shift tuning (metric is invariant).
- [ ] Generate self-contained final Kaggle Notebook (`notebooks/submit_final.ipynb`, `Internet OFF`, deterministic seeds, `< 9h`).
- [ ] Run full automated test suite + synthetic hidden-test perturbation checks.
- [ ] Select **2 Final Submissions**: (1) Best CV, (2) Best CV/LB Balance (conservative / domain-invariant).

---

## Tracking Tables

### Experiment Log

| Exp ID | Step | Hypothesis / Change | Feature Set / Model | Mean Repeat CV | Repeat Std | Shift Stress CV | Δ vs Best | Public LB | Keep? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|:---:|---|

### Model & OOF Registry

| Model ID | Family | Feature Set | Params / Seeds | Mean Repeat CV | Fold Std | Shift Stress CV | Corr w/ Best | Saved Path |
|---|---|---|---|---:|---:|---:|---:|---|

### Final Two Submissions

| Slot | Submission ID | Notebook / Pipeline | Local CV | Public LB | Selection Rationale |
|---|---|---|---:|---:|---|
| 1 — Best CV | *(submit after `00:00 UTC`)* | `ganeshbeldar/novartis-bc-v11-nested-final` v1 (`submission.csv`, `SLOT1_BALANCED_6FAM`) | **Nested `0.65687`** (`Pool=0.65854`, `Thin50=0.65569`, `TPrx=0.67324`, `Elig=0.66209`) | *(prev `v5`: **`0.70`**)* | Unbiased nested inner-4-fold `l2`, 6 families across `CORE_UND`/`CORE_FULL`/`DOM_UND`, `P(>single)=0.674` on 10,000× 65% bootstrap |
| 2 — Best CV/LB Balance | *(submit after `00:00 UTC`)* | `ganeshbeldar/novartis-bc-v11-nested-final` v1 (`submission_slot2_pure_core.csv`, `PURE_COREU_eq3_aft_p2t_add`) | **Nested `0.65650`** (`Pool=0.65785`, `Thin50=0.65531`, `TPrx=0.67349`, `Elig=0.66129`) | *(prev `clean`: `0.69`)* | Equal `1/3` blend on pure 71-col `CORE_UND` (zero counts/therapy/`AEACNRIB`/`QS`/`ECG`/`PriorRAD`/`MedDRA`/artifacts/missing-flags) |
