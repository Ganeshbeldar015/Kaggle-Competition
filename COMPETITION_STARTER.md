# Kaggle Competition Starter Plan (8-Step Workflow)

Use this file **first** before writing modeling code for any new Kaggle competition. Copy it to `<Competition>/PLAN.md`, fill out the Competition Brief, and move through Steps 1 to 8 in order. Do not skip a gate.

```text
cp COMPETITION_STARTER.md "<Competition>/PLAN.md"
```

---

## Competition Brief (Fill Before Step 1)

| Field | Value |
|---|---|
| Competition Name | |
| URL / Slug | |
| Problem Type | Tabular / NLP / CV / Time Series / Multimodal / Optimization |
| Deadline (UTC) | |
| Evaluation Metric & Direction | (e.g., RMSE ↓, LogLoss ↓, AUC ↑, F1 ↑, custom) |
| Train -> Test Split Mechanism | (random / stratified / grouped / temporal / domain) |
| Submission Format | (file name, columns, row count, ID order, precision rules) |
| Constraints & Rules | (daily submissions, runtime limit, internet off, external data/licenses) |
| Compute Plan | (local CPU / Kaggle CPU / Kaggle GPU / TPU) |

---

## Non-ML / Optimization Mapping (Optional)

For combinatorial, geometric, or program-synthesis competitions (like `Santa 2026` or `Squares`), keep the same 8-step discipline with these equivalents:

| Workflow Step | Optimization Equivalent |
|---|---|
| Step 3 (Local Validation) | Exact local verifier/referee mirroring official scoring & constraints |
| Step 4 (Baseline) | Guaranteed-valid constructive baseline submitted end-to-end |
| Step 5 (Feature Engineering) | Domain representations, decompositions, and local move operators |
| Step 6 (Model Exploration) | Diverse solver families (greedy, beam, SA/LNS, MILP, GPU search) |
| Step 7 (Ensembling) | Pool recombination / best-per-instance certified merging |
| Step 8 (Post-Processing) | Final polishing, rounding/certification, exact format check |

---

## The 8-Step Workflow

### 1. Problem and Metric Analysis

**Goal:** Understand exactly what is being scored, what rules apply, and how test differs from train before touching code.

- [ ] Read the competition overview, evaluation page, data description, and rules completely.
- [ ] Write down the exact evaluation metric formula, optimization direction, and any edge cases (class imbalance, ties, clipping, custom weights, metric rounding).
- [ ] Determine how the test set was split from the training set (random, stratified, grouped by entity/user/patient, future time period, unseen groups/domains).
- [ ] Inspect `sample_submission` (exact filename, column names, row count, ID order, dtype, precision/formatting constraints).
- [ ] Note hard limits: daily submission cap, Kaggle notebook runtime, internet restrictions, external data rules, and license obligations (`CREDITS.md` if reusing public assets).

**Output:** Completed Competition Brief above and exact metric specification.

**Gate to Step 2:** You can state the exact metric formula, direction, split type, and submission constraints without guessing.

**Plan Notes:**
- Metric formula & quirks:
- Split hypothesis:
- Key risks / rule traps:

---

### 2. Exploratory Data Analysis (EDA)

**Goal:** Know the data shapes, quality issues, target behavior, and train-vs-test shifts before designing validation or features.

- [ ] Check file sizes, row/column counts, dtypes, memory footprint, and schema parity between train and test.
- [ ] Profile missing values (per column, row-level missingness, MNAR patterns, differences between train and test).
- [ ] Analyze target distribution (mean, std, quantiles, skew, class balance, zero inflation, outliers, target drift over time or groups).
- [ ] Hunt for hidden patterns: exact/near duplicate rows, train-test overlaps, repeated entities, constant/quasi-constant columns, ID ordering/leakage signals.
- [ ] Check distribution shift between train and test (summary stats, unseen categories, time ranges, optional adversarial validation AUC).
- [ ] Record concrete feature ideas and potential data cleaning needs spotted during EDA.

**Output:** Concise EDA summary (script/notebook + key findings below).

**Gate to Step 3:** Duplicates, leakage suspects, missingness patterns, target shape, and train-test shifts are documented.

**Plan Notes:**
- Shapes & dtypes:
- Missingness & anomalies:
- Target distribution:
- Duplicates / leakage / time or group shift:
- Initial feature hypotheses:

---

### 3. Local Validation Setup

**Goal:** Build a Cross-Validation scheme that mirrors the test split so local CV tracks the leaderboard reliably.

- [ ] Choose CV strategy matching Step 1 & 2 findings:
  - Random IID -> `KFold`
  - Imbalanced / classification -> `StratifiedKFold`
  - Entity/user/session leakage -> `GroupKFold` / `StratifiedGroupKFold`
  - Future prediction / temporal drift -> `TimeSeriesSplit` / purged walk-forward split
  - Exact scoring competition -> local exact referee/metric wrapper
- [ ] Fix random seed, generate fold assignments once, and save them to disk so every experiment shares identical folds.
- [ ] Implement the exact evaluation metric locally (and unit-test edge cases against Kaggle's definition).
- [ ] Enforce strict leakage boundaries: fit imputers, scalers, encoders, target encodings, feature selectors, and resamplers **inside each fold only**.
- [ ] Decide fold count and CV reporting format (overall OOF score + per-fold scores/std).

**Output:** Reusable CV splitter, saved fold file (ignored in git if generated data), and verified metric module.

**Gate to Step 4:** Local CV mirrors the test split, metric passes sanity checks, and zero target/test leakage exists across folds.

**Validation Spec:**
- CV scheme & folds:
- Group / time column (if any):
- Random seed:
- Metric implementation path:
- Leakage guardrails:

---

### 4. Fast End-to-End Baseline

**Goal:** Prove the full pipeline from raw data to scored Kaggle submission as fast as possible.

- [ ] Train one simple, fast model (e.g., default LightGBM or linear model) on minimal clean features using the exact Step 3 CV setup.
- [ ] Save out-of-fold (`oof`) predictions, test predictions, and exact per-fold CV scores.
- [ ] Validate the generated submission file (exact columns, row count, ID alignment, no `NaN`/`inf`, sane prediction distribution vs train target).
- [ ] Submit immediately to Kaggle to confirm the submission pipeline works cleanly.
- [ ] Record your anchor baseline CV score and live public LB score.

**Output:** Working reproducible baseline script, verified baseline submission ID, and CV-vs-LB anchor row in the Experiment Log.

**Gate to Step 5:** Baseline submission succeeded on Kaggle with zero format errors and local CV matches expectations.

**Baseline Anchor:**
- Model:
- Local CV (mean / OOF):
- Public LB:
- Submission ID:

---

### 5. Iterative Feature Engineering

**Goal:** Spend the majority of modeling time building domain-meaningful features, keeping only changes that improve local CV.

- [ ] Work in small, isolated iterations (one hypothesis or logical feature group per run).
- [ ] Prioritize high-leverage feature families relevant to this competition:
  - Domain interactions and physics/business formulas
  - Group aggregations (`mean`, `std`, `min`, `max`, `count`, `nunique`, `rank`, `z-score` per entity)
  - Temporal features (lags, diffs, rolling windows, expanding stats, time-since-event, seasonality)
  - Ratios, differences, logs, and interaction pairs
  - Out-of-fold target / frequency encoding (fit strictly inside folds)
  - Missingness flags and row-wise summary stats
  - Text, image, or graph embeddings where applicable
- [ ] Log every run in the Experiment Log below (hypothesis, CV, delta vs best, LB if submitted, keep/drop).
- [ ] Keep only features that reliably improve local CV across folds; prune noisy, redundant, or leaky features.
- [ ] Periodically check feature importances, error slices, and CV-vs-LB correlation to spot overfitting or shift.

**Output:** Curated, CV-proven feature pipeline and complete Experiment Log.

**Gate to Step 6:** Feature gains have plateaued and the feature pipeline is clean, fast, reproducible, and leakage-free.

**Priority Feature Backlog:**
- [ ] Idea 1:
- [ ] Idea 2:
- [ ] Idea 3:

---

### 6. Model Exploration and Tuning

**Goal:** Build multiple strong, diverse model families on the finalized feature set and tune hyperparameters systematically.

- [ ] Train genuinely distinct model families on the **exact same saved folds**:
  - Gradient boosted trees: `LightGBM`, `CatBoost`, `XGBoost`
  - Neural networks: MLP / ResNet / FT-Transformer / sequence or vision backbones
  - Linear / kernel / distance models where competitive: `Ridge`, `LogisticRegression`, `SVM`, `kNN`
- [ ] Tune hyperparameters systematically (e.g., Optuna or staged grid/random search) on CV only after model structure is working.
- [ ] Explore diversity levers: different loss/objective functions, target transforms, alternative feature subsets, and multi-seed averaging.
- [ ] Save every strong model's `oof` predictions, `test` predictions, config/params, seed, and fold scores under a consistent naming scheme.
- [ ] Measure pairwise prediction correlation and residual diversity — a slightly weaker model with low correlation often lifts the ensemble.

**Output:** Diverse pool of tuned models with aligned `oof`/`test` prediction artifacts logged in the Model Registry.

**Gate to Step 7:** At least 2–3 distinct, well-tuned model families have saved, aligned OOF and test predictions.

**Planned Model Families:**
- [ ] Family 1 (e.g., LightGBM):
- [ ] Family 2 (e.g., CatBoost):
- [ ] Family 3 (e.g., XGBoost):
- [ ] Family 4 (e.g., Neural Net / Linear):

---

### 7. Ensembling and Stacking

**Goal:** In the final phase (e.g., final week), combine diverse out-of-fold predictions to beat every single model cleanly on CV.

- [ ] Verify all candidate `oof` and `test` arrays share identical row order, fold alignment, scale, and target transformation.
- [ ] Start simple: weighted average (raw, probability, logit, or rank space), optimizing weights on OOF (e.g., SLSQP, Powell, Nelder-Mead, or Optuna with non-negative/sum-to-1 constraints).
- [ ] Test stacking meta-models on OOF predictions (e.g., `Ridge`, `LogisticRegression`, shallow regularized GBDT/MLP) using cross-validated meta-training so meta-CV is not leaked.
- [ ] Drop redundant or zero-weight models; prefer simpler, lower-variance blends when CV ties.
- [ ] Confirm the ensemble beats the best single model across folds (not just on one fold) and verify test prediction distribution matches OOF.

**Output:** Reproducible ensemble/stacking script, final blended OOF + test predictions, and verified CV lift.

**Gate to Step 8:** Final ensemble outperforms the best individual model reliably on CV with sane test distribution.

**Ensemble Notes:**
- Models included:
- Blending / meta-model method:
- Best single CV vs Ensemble CV:

---

### 8. Post-Processing and Submission Selection

**Goal:** Squeeze out final metric-specific gains honestly and lock in two defensible final submissions.

- [ ] Test metric-aligned post-processing on OOF (fit thresholds/parameters inside CV or nested folds to prevent overfitting):
  - Classification probability thresholds (F1, MCC, balanced accuracy)
  - Clipping extreme values to valid domain/target bounds
  - Rounding / ordinal threshold optimization (e.g., QWK)
  - Calibration (isotonic, Platt, temperature scaling) or group-level constraints
- [ ] Keep a post-processing step only if it improves CV consistently across folds.
- [ ] Run full final submission verification: exact filename, columns, row count, ID order, no `NaN`/`inf`, summary stats compared to train target and baseline, reproducibility check.
- [ ] Verify rules compliance, external data attribution (`CREDITS.md`), and clean repo state before final push.
- [ ] Select **two final submissions**:
  1. **Best CV:** Highest, most trustworthy local validation score.
  2. **Best CV/LB Balance:** Strong local CV with consistent public LB agreement and lower shakeup/overfitting risk.

**Output:** Two selected final submissions logged below plus a short post-mortem after the competition closes.

**Gate (Done):** Both final submissions are selected in Kaggle and verified against the checklist above.

---

## Tracking Tables

### Experiment Log

| Exp ID | Step | Hypothesis / Change | Features / Model | Local CV | Δ vs Best | Public LB | Keep? | Notes |
|---|---|---|---|---:|---:|---:|:---:|---|
| E000 | 4 | Fast baseline | | | — | | Yes | Submission pipeline verified |

### Model & OOF Registry

| Model ID | Family | Feature Set | Params / Seed | Local CV | Fold Std | Corr w/ Best | OOF / Test Path |
|---|---|---|---|---:|---:|---:|---|
| M01 | | | | | | 1.000 | |

### Final Two Submissions

| Slot | Submission ID | Pipeline / Post-Processing | Local CV | Public LB | Selection Rationale |
|---|---|---|---:|---:|---|
| 1 — Best CV | | | | | Highest trustworthy local CV |
| 2 — Best CV/LB Balance | | | | | Strong CV + consistent LB / lower shakeup risk |

---

## Recommended Competition Folder Layout

Matches this repository's `.gitignore` conventions (never commit data, credentials, submissions, kernel outputs, logs, or vendored bundles):

```text
<Competition>/
├── PLAN.md          # Copied from COMPETITION_STARTER.md and filled per step
├── STATE.md         # Live progress, compute rules, verified submission log
├── CREDITS.md       # External datasets/code attributions & licenses (if used)
├── src/             # CV setup, metric, preprocessing, feature, train, ensemble scripts
├── tests/           # Unit tests for metric, validator, leakage/format checks
├── notebooks/       # EDA or standalone Kaggle notebooks
├── data/            # Ignored: raw competition data & saved fold files
├── outputs/         # Ignored: saved OOF/test arrays and trained artifacts
└── submissions/     # Ignored: generated submission CSVs
```
