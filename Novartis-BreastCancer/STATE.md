# Novartis — Breast Cancer Progression Prediction — State Log

Last updated: `2026-12-26`

## Status
- Current phase: **Steps 1–8 Complete — Ready for Kaggle Code Competition Submission (`Slot 1` & `Slot 2`)**
- Best local/Kaggle 5×5 RepeatedStratifiedKFold CV: **`0.65142` (`std = 0.0043`, Pooled OOF `= 0.65319`, `P(> best single) = 0.736`)**
- Best single model CV: **`0.65043` (`std = 0.0043`, Pooled OOF `= 0.65204`)** — `LandmarkAFT(dist="logistic", l2=0.5, time_shift=99.0)` on `V04_with_cnt`
- Safe domain-invariant CV (Slot 2 — zero counts, QS, ECG, PriorRAD, MedDRA, artifacts): **`0.65005` (`std = 0.0042`, Pooled OOF `= 0.65171`, `Thin50 = 0.64944`)**
- Live Public LB: *(pending user click `Submit to Competition` on the two ready Kaggle Notebooks)*
- Submissions used today: `0 / 3`
- Final deadline: `2027-03-18 23:59 UTC` (Merger/Entry: `2027-03-11 23:59 UTC`)

## Ready Kaggle Notebooks (Private, `Internet OFF`, CPU `≤ 10 min`)
- **Slot 1 (Best CV — `submission.csv` = `B4_rich_div_v2_ref`):** `ganeshbeldar/novartis-bc-step8-v3-multiview` (v2, `COMPLETE`) — `https://www.kaggle.com/code/ganeshbeldar/novartis-bc-step8-v3-multiview`
- **Full Step 6b/7 Benchmark (50+ models, nested-CV simplex weights):** `ganeshbeldar/novartis-bc-step6-7-ensemble` (v2, `COMPLETE`) — `https://www.kaggle.com/code/ganeshbeldar/novartis-bc-step6-7-ensemble`
- **Slot 2 (Best CV/LB Balance / Domain-Invariant):** `ganeshbeldar/novartis-bc-submit-slot2-safe` (standalone `submission.csv` = `SLOT2_clean_safe_only`) — pushed separately below

## Verified Progression Summary (5×5 RepeatedStratifiedKFold, seed=42)

| Stage | Model / Change | Mean Repeat CV | Repeat Std | Pooled OOF | Notes |
|---|---|---:|---:|---:|---|
| Step 4 (initial, bug) | `m00_baseline_cox_l2_0.5` | `0.59197` | `0.0028` | `0.59416` | Index mismatch dropped all `train.csv` clinical columns |
| Step 4 (fixed baseline) | `B04_base_all_with_art` | `0.62620` | `0.0025` | `0.62907` | Caught `E02==E03`, aligned `df.set_axis(uids)` |
| Step 5 v2 | `F02_core_prior_ecog_vs` | `0.63903` | `0.0029` | `0.64181` | Dropped QS/ECG/PriorRAD/counts/artifacts (`Thin50=0.63929`) |
| Step 5 v3 | `V04_pmed_psur_ecog_vs_v3_lean` | `0.64789` | `0.0041` | `0.64950` | Added de novo vs recurrent DFI, `PTMEDBRESP` one-hots, `lean_mode` |
| Step 5 v4 | `V04_with_cnt` (`RidgeCoxPH l2=2.0`) | `0.64846` | `0.0041` | `0.64985` | Added `SAE/CTC/MH/CM` counts |
| Step 6 (Kaggle v2) | `aft_logistic_cnt` (`T - 99.0`, `l2=0.5`) | **`0.65043`** | `0.0043` | **`0.65204`** | Day-99 landmark residual Log-Logistic AFT (non-PH) |
| Step 6 (Kaggle v2) | `smooth_c_l1.0_t1.0_cnt` | `0.64931` | `0.0040` | `0.65052` | Direct smooth pairwise Harrell's C-index objective |
| Step 6 (Kaggle v2) | `nn_deepaft_log_s0_cnt` (7 seeds) | `0.64119` | `0.0038` | `0.64479` | PyTorch Log-Logistic AFT MLP (no outer-val leakage) |
| Step 6 (Kaggle v2) | `cat_aft_norm_d2_cnt` (5 seeds) | `0.64051` | `0.0048` | `0.64268` | CatBoost oblivious-tree AFT (`baseline=median(log t)`, native NaN) |
| Step 7 (Kaggle v2) | `opt_fam1_r005` (nested-CV 9-family) | `0.65052` | `0.0043` | `0.65251` | `d=+0.00062`, `P(>best)=0.594` |
| Step 8 (Kaggle v3) | **`B4_rich_div_v2_ref` (Slot 1)** | **`0.65142`** | `0.0043` | **`0.65319`** | **`d=+0.00123`, `P(>best)=0.736`** (8 diverse families + 4 views) |
| Step 8 (Kaggle v3) | **`SLOT2_clean_safe_only` (Slot 2)** | **`0.65005`** | `0.0042` | **`0.65171`** | **`Thin50=0.64944`**, zero counts/QS/ECG/PriorRAD/MedDRA/artifacts |
