# Novartis — Breast Cancer Progression Prediction — Research & EDA Notes

## Clinical Context
- Task: Early Progression-Free Survival (PFS) prediction (`PROGRESSDAY`, event `PROGRESS`) in metastatic breast cancer using patient history + first **99 days** of treatment (landmark at Day 99).
- Metric: Domain-Stratified Harrell's C-index `0.5 * (C(STUDYTYPE=1) + C(STUDYTYPE=2))`, higher `prediction` = higher risk.
- Split: `35% Public / 65% Private` stratified across `STUDYTYPE = 1` and `STUDYTYPE = 2`.

## Verified Table Inventory & Target Summary (Step 2)

| Table | Train Shape | Train Patients | Test Shape (dummy) | Key Notes |
|---|---|---:|---|---|
| `train.csv` / `test.csv` | `(1146, 295)` | `1146 / 1146` | `(6, 293)` | **Train has ONLY `STUDYTYPE=2` (real-world)**; dummy test has `3× STUDYTYPE=1`, `3× STUDYTYPE=2`. Cols only in train: `PROGRESS`, `PROGRESSDAY`. |
| `ECG.csv` | `(2324, 9)` | `930 (81.2%)` | `(6, 9)` | `ECGDAY` in `[-236, 99]`. Outliers: `QTCFTIME` up to `952.9`, `QRSINTERV` `7–456`, `PRINTERV` `50–882`, `RRINTERV` `105–1680`. |
| `ECOG.csv` | `(4311, 3)` | `1041 (90.8%)` | `(7, 3)` | `ECOGDAY` in `[0, 99]`, `ECOG` in `0..4`. Median ~4 visits/patient. |
| `PriorMED.csv` | `(1180, 7)` | `622 (54.3%)` | `(4, 7)` | `PTMEDNAM (1..5)`, `PTMEDSET (1..3)`, `PTMEDBRESP (1..4)`, `PTMEDREAS (1..2)`, `START/END <= 78`. |
| `PriorRAD.csv` | `(738, 5)` | `600 (52.4%)` | `(3, 5)` | `RADIOSET (1..3)`, `RADIOLOC (1..6)`, `START/END <= 41`. |
| `PriorSUR.csv` | `(909, 3)` | `725 (63.3%)` | `(4, 3)` | `SURGERYDAY <= -5`, `SURGERYRESIDIS` (`0, 1, 98, 99` -> treat `98/99` as unknown). |
| `QS1.csv` | `(1336, 5)` | `889 (77.6%)` | `(6, 5)` | `QSDAY` in `[-21, 99]`, `SCORE1` (13 levels, 0–100), `SCORE2` (0–100), `SCORE3` (0–94). |
| `QS2.csv` | `(1335, 4)` | `887 (77.4%)` | `(6, 4)` | `QSDAY` in `[-35, 99]`, `SCORE4` (0–85), `SCORE5` (0–100). |
| `VS.csv` | `(4632, 7)` | `1120 (97.7%)` | `(8, 7)` | `VSTESTDAY` in `[-75, 99]`, `HRTRATE`, `DIABP`, `SYSBP`, `WEIGHT`, `HEIGHT`. |

- **Target (`PROGRESS`, `PROGRESSDAY`):**
  - Events (`PROGRESS=1`): `606 / 1146` (`52.9%`), `min=100`, `p25=293.5`, `med=553.5`, `p75=915.8`, `max=2035`.
  - Censored (`PROGRESS=0`): `540 / 1146` (`47.1%`), `min=100`, `p25=576.2`, `med=1424.0`, `p75=1773.8`, `max=2515`.
  - **Landmark cutoff verified:** Zero timestamps `> 99` across all 8 sub-tables; zero `PROGRESSDAY <= 99`.
  - `104` equal-time event groups (max `4`) -> use Efron ties in CoxPH; Harrell's C-index excludes `(1,1)` ties per spec.
- **Data anomalies & coding hygiene:**
  - `NaN` in `CTCSOC_*`/`CTCHLG_*` (`100%`), `MHSOC_*`/`MHHLG_*` (`100%`), and `SAESOC_*`/`SAEHLG_*` (`98.7%`) means **zero count** (`COUNT == 0`), zero partial NaNs inside a row.
  - Special unknown codes: `HISTGRAD = 99`, `ETHNIC = 97/98`, `SURGERYRESIDIS = 98/99` must map to `NaN`/unknown, never numeric extremes.
  - Unseen categories in dummy `test.csv`: `THERAPY5 = 1` (constant `0` in train), `STAGEINIT = 2` (train has `1,3,4,5,6,7,8`). Treat `STAGEINIT` ordinally; drop constant columns (`STUDYTYPE`, `THERAPY5`).
  - `ECG` physiological outliers (`QTCFTIME=952.9`, `QRSINTERV=7`, `PRINTERV=882`, `RRINTERV=105`) need winsorizing + Fridericia check (`QT / (RR/1000)^(1/3)`).

## Top Univariate Signals Found in EDA (Direction: >0.5 higher risk)
- **Prior therapy timing (strongest biological signal — treatment-free interval / resistance):**
  - `PriorMED.PTMEDSTARTDAY_max`: `C = 0.6127` (more recent = much higher risk!)
  - `PriorMED.PTMEDENDDAY_max`: `C = 0.5900`
  - `PriorRAD.RADIOENDDAY_max`: `C = 0.5894`, `RADIOSTARTDAY_max`: `C = 0.5837`
  - `PriorSUR.SURGERYDAY_max`: `C = 0.5530`
  - `PriorMED.PTMEDSET_max`: `C = 0.5491`, `PTMEDREAS_min`: `0.4498`, `has_PriorMED`: `0.5443`
- **Disease burden & demographics:**
  - `METALOC4`: `C = 0.5666` (likely visceral/liver metastasis — major prognostic site)
  - `AGEGROUP`: `C = 0.4464` (older patients lower progression rate in this cohort; `AGEGROUP=2` highest `ev_rate=0.619`)
  - `HISTGRAD`: `C = 0.5346` (monotone Grades 1→4: `0.413 → 0.532 → 0.585 → 0.800`)
  - `THERAPY2`: `0.4742`, `THERAPY1`: `0.5221`
- **Early longitudinal trajectories (Day 0–99):**
  - `VS.SYSBP_mean`: `C = 0.4532` (higher SBP lower risk — correlates with age/non-cachexia)
  - `ECOG`: `first=0.5162` vs `mean=0.5339` vs `last=0.5395` vs **`max=0.5402`** -> **early worsening (`max - first`, `last - first`) is stronger than baseline alone!**
  - `QS1/QS2` (QoL vs Symptom polarity): `SCORE1 (0.465)`, `SCORE2 (0.462)`, `SCORE5 (0.464)` are **functional/QoL** (higher = better); `SCORE3 (0.530)`, `SCORE4 (0.529)` are **symptom burden** (higher = worse).
  - `CMATC_37 (0.531)`, `CMATC_57 (0.529)`, `CMATC_59 (0.525)`, `CMCOUNT (0.522)`.

## Domain-Shift & Artifact Audit (`STUDYTYPE=2 -> STUDYTYPE=1`)
- Because **all 1,146 training patients are `STUDYTYPE=2` (real-world)**, any model over-relying on:
  - Raw visit counts (`ECGDAY_count`, `ECOGDAY_count`, `VSTESTDAY_count`, `QSDAY_count`),
  - Presence/missingness of optional sub-tables (`QS1`, `QS2`, `ECG`, `ECOG`),
  - High-dimensional sparse `SAESOC`/`SAEHLG`/`CTCSOC`/`CTCHLG`/`MHSOC`/`MHHLG`/`CMATC` counts (263 columns on only 606 events!),
  risks **overfitting `STUDYTYPE=2` reporting artifacts and degrading on `STUDYTYPE=1` (clinical trials)**.
- Strategy:
  1. Strong biological/prior-therapy/longitudinal-trajectory core features (`clinical_core`, `longitudinal_clean`).
  2. Test sparse MedDRA/ATC blocks **separately** with strong L1/L2/SVD compression and strict CV gating.
  3. Always evaluate **both** primary `5×5` RepeatedStratifiedKFold CV and a **shift stress test** (randomly dropping/thinning `ECG`, `QS1`, `QS2`, `VS`, `ECOG` visits to simulate completeness mismatch + removing count/presence artifacts).

## Verified Modeling Findings (Steps 4–8, Kaggle Compute)
- **Non-proportional hazards dominate metastatic breast cancer PFS:** Across identical folds and features (`V04_with_cnt`), Log-Logistic (`0.65043`) and Log-Normal (`0.64995`) AFT consistently beat proportional-hazards Weibull AFT (`0.64846`) and CoxPH (`0.64846`). Hazard ratios attenuate over time between rapid early progressors (liver/CNS mets, primary endocrine resistance) and long-term responders.
- **Day-99 landmark shift matters for parametric AFT:** Modeling residual post-landmark survival `max(PROGRESSDAY - 99.0, 1.0)` improved `LandmarkAFT(logistic)` monotonically (`0 → 50 → 90 → 99`: `0.65012 → 0.65009 → 0.65029 → 0.65043`, `Pool=0.65204`) and `weibull` (`0.64773 → 0.64846`).
- **Clinical feature curation beats wide raw tables:**
  - Single-table gain over `main_core`: `PriorMED (+0.0076)`, `ECOG (+0.0066)`, `PriorSUR (+0.0041)`, compressed `QS` polarity (`+0.0019`), whereas raw `QS`, raw `ECG`, raw `VS`, and `PriorRAD` hurt alone.
  - Separating `de novo` (`STAGEINIT=8`, median `STAGEINITDAY=-32d`, `med_t=833d`) from `recurrent` (`STAGEINIT<8`, median `-2623d`, `med_t=717d`) plus non-monotone `PTMEDBRESP` one-hots (`2→80%`, `4→75%` vs `3→61%` event rate) and `lean_mode` jumped CV from `0.63903 → 0.64789` (and `0.64846` with counts).
- **Sparse MedDRA/ATC orthogonal block audit (zero target peeking, Kaggle v3):**
  - `CMATC_*` concomitant medications alone: `0.53007` (`corr=0.165` with clinical AFT) — real orthogonal signal.
  - `MHSOC/MHHLG` alone: `0.51938` (`corr=0.048`).
  - `SAESOC/CTCSOC` alone: `0.49429` — pure noise.
  - L1-sparse `ElasticNetCoxPH` (`enet_cox_meddra`, `0.63851`) added **`+0.0005` to `+0.0010`** when blended at `0.08` weight into `B4_rich_div_v2_ref`, outperforming dense `MedDRA` AFT (`0.64098`).
- **Tree & Neural diversity (zero outer-fold early-stopping leakage):**
  - `DeepAFTMLP` (PyTorch Log-Logistic AFT, 7 seeds): `0.64119` (`Pool=0.64479`, `+0.0048` over earlier `DeepSurvMLP` `0.63635`).
  - `CatBoostAFT` (`Normal`, `d=2`, native NaN, `baseline=median(log t)`): `0.64051` (`Thin50=0.64091`).
  - `LGBMAFTLogistic` (`d=1` stumps, native NaN): `0.63496`; `ExtraTreesDiscreteSurvival`: `0.63419`.
  - Final `B4_rich_div_v2_ref` (Slot 1): **`0.65142` CV / `0.65319` Pooled** (`d=+0.00123`, `P(>best)=0.736` on 65%-sized Private-LB resamples).
  - Final `SLOT2_clean_safe_only` (Slot 2, `LB=0.69`): **`0.65005` CV / `0.65171` Pooled / `0.64944` Thin50**.

## Verified v4–v6 Breakthroughs (Live LB `0.69 → 0.70`, Zero External Data / Zero LB Probing)
- **Registry vs Trial metric decomposition:** Public `0.72–0.73` notebooks report `~0.644` concordance on `STUDYTYPE=2` (registry), lower than our `0.65142` (`B4`, `LB=0.69`) and `0.65456` (`v5`, `LB=0.70`), meaning `STUDYTYPE=1` (clinical trials) scores substantially higher and dominates half the metric. A controlled A/B submission (`60509171` `B4` vs `60509671` `clean`) both scored `0.69`, confirming raw counts/QS/ECG/MedDRA added negligible trial lift on their own.
- **Four high-impact gains verified on locked `5×5` CV + Trial-Proxy (`680/1146` complete-visit subset):**
  1. **`ProbitScale` (inside-fold Rank-Gauss)** + **hyperbolic `fade(days, tau) = 1 / (1 + days / tau)`** (`0.0` naturally when no prior therapy, eliminating median-imputation collision) + liver/HR/PRO-reserve domain interactions.
  2. **Undated shift-safe branch** (dropping `SAE/CTC/MH/CM/AEACNRIB/THERAPY*`): lifted `LandmarkAFT(T-99, logistic)` from `0.65087 → 0.65171` (single) and `0.65322` at tuned `l2=1.5` (`Pool=0.65452`).
  3. **5-view modality dropout ensembling** (`5×full + 2×noVS + 1×noECG + 1×noQS1 + 1×noQS2` / 10): boosted `LandmarkAFT` `+0.00082` (`0.65171 → 0.65253`) and `PolyPairsKernel` `+0.00057` (`0.65197 → 0.65254`).
  4. **`PolyPairsKernel`** (`K = L + 0.3 * L^2` dual logistic pairwise concordance loss) beat linear `q=0.0` by `+0.00131` and combined with `und_aft_5v_l1.5` + `v3_aft_log_cnt` to reach **`0.65456` CV / `0.65599` Pool / `0.66797` TProxy / `0.70` Live Public LB** (`P(>B4)=0.792`).
- **Jackknife RMST pseudo-observations (`src/models/rmst_pseudo.py`, `tau=365/730/1095` post-Day-99):** `rmst_ridge_v3cnt` (`0.64429` alone) lifted Pooled OOF from `0.65599 → 0.65615` and Trial-Proxy from `0.66797 → 0.66848` at `8%` blend weight (`v6_4model_rmst`).
- **Rejected foundation models (verified full `5×5`, T4 GPU + CPU):**
  - `TabPFN v2` (`novartis-bc-v7-tabpfn-survival` v1, full `5×5` on T4 GPU): `tabpfn_clf_und=0.63811`, `tabpfn_clf_cmp=0.63750`, `tabpfn_mart_und=0.63738`, `tabpfn_logt_und=0.63670`, `tabpfn_clf_lm=0.63671`, `tabpfn_rmst_und=0.63260` (`corr_v6=0.879–0.915`). Every 10–30% blend with `v6` lowered CV (`0.65456 → 0.65274–0.65424`).
  - `SurvivalPFN v0.1` (`v7` GPU + `v8` CPU, full `5×5`): `spfn_cmp=0.63641`, `spfn_cmpu=0.63330`, `spfn_lm=0.62609`, `spfn_v3cnt=0.61170`. Lowered CV monotonically at 6–14% (`0.65456 → 0.65445/0.65430/0.65416`), confirming `Repeat 0` was noise and matching `prvsiyan`'s 25-fold negative result.

## Verified v9–v11 Breakthroughs (Centered RKHS Landmark AFT + Pure `CORE_UND` + Nested CV)
- **Feature parsimony (`CORE_UND`, 71 pure biological columns) lifted *every* model family:** Removing `QS`, `ECG`, `PriorRAD`, `SAE/CTC/MH/CM` counts, `THERAPY*`, `AEACNRIB`, artifacts, and missingness-indicator flags (`flags=True` hurt by **`-0.00312`**, `0.65491 → 0.65179`) cut variance sharply on `~485` events/fold:
  - Fixed-`l2` (`v10`): `p2_coreu_p_l012` **`0.65834`** (`Pool=0.65950`, `TPrx=0.67626`, `Elig=0.66312`); `coreu_p_aft_l08` `0.65756`; `add_coref_p_g05_l012` `0.65748`; `V10_simple_top4_views` `0.65813`.
  - `DeepAFTMLP` jumped from `0.630–0.641` → **`0.64998`** (`Pool=0.65214`, `TPrx=0.66644`) on `CORE_UND`.
  - `RMST Ridge` jumped from `0.64429` → **`0.64980`** (`TPrx=0.66803`); `MultiScaleCatAFT` (`rsm=0.30`, 6 scales) jumped from `0.64051` → **`0.64353`** (`TPrx=0.66337`); `RidgeCoxPH` jumped from `0.64846` → **`0.65425`**.
- **Centered RKHS `LandmarkAFT(T-99)` kernel ranking (`v9–v10`):** `poly2` (`L + 0.3 L²`, `student_t df=6`) > `add` (1D additive RBF + linear GAM) > linear > `poly3` > `rbf` (`0.6543`) > `lap` (`0.6396`, dropped). Gentle `ProbitScaler(1e-4, no -4..4 clip)` beat `StandardScaler` by `+0.0025` and clipped `ProbitScalerFlags(-4..4)` by `+0.0024`.
- **Unbiased Nested-CV Final Verification (`v11`, inner 4-fold `l2` selection, 10,000× 65% Private-LB bootstrap):**
  - Stripping hyperparameter-selection optimism lowered `p2_coreu` by only `~0.0021` (`0.65834 → 0.65622`), confirming genuine signal.
  - **`SLOT1_BALANCED_6FAM` (`submission.csv`):** Nested CV **`0.65687`** (`Pool=0.65854`, `Thin50=0.65569`, `TPrx=0.67324`, `Elig=0.66209`, `65% Boot [5/50/95] = 0.635/0.659/0.682`, `P(>single)=0.674`).
  - **`PURE_COREU_eq3_aft_p2t_add` (`submission_slot2_pure_core.csv`):** Nested CV **`0.65650`** (`Pool=0.65785`, `Thin50=0.65531`, `TPrx=0.67349`, `Elig=0.66129`), equal `1/3` weights on pure `CORE_UND`.
  - **Self-check:** `v11` runtime asserted zero `q_/g_/pr_/ther/fulv_/ae_rib/SAE/CTC/MH/CMCOUNT` columns exist in `CORE_UND`.
