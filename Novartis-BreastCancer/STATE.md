# Novartis — Breast Cancer Progression Prediction — State Log

Last updated: `2026-12-26`

## Status
- Current phase: **Live LB `0.70` achieved (`v5`, `0.65456` CV); `v6` final lean notebook `COMPLETE` & ready for next daily slot**
- Best live Public LB: **`0.70`** (`60510665`, `ganeshbeldar/novartis-bc-v5-champions` v1 — zero external data, zero LB probing)
- Best 5×5 RepeatedStratifiedKFold CV: **`0.65456`** (Pooled `0.65615`, Trial-Proxy `0.66848` in `v6_4model_rmst`)
- Best single model CV: **`0.65322`** (Pooled `0.65452`, Trial-Proxy `0.66526`) — `und_aft_5v_l1.5` (`LandmarkAFT logistic T-99` + `ProbitScale` + `fade()` `v4` undated + 5-view modality dropout)
- Submissions used today: **`3 / 3`** (daily quota reset tomorrow UTC)
- Final deadline: `2027-03-18 23:59 UTC` (Merger/Entry: `2027-03-11 23:59 UTC`)

## Live Submissions & Progression (5×5 RepeatedStratifiedKFold, seed=42)

| Date | Milestone / Sub ID | Kaggle Notebook | Mean CV | Pooled OOF | Trial-Proxy | Public LB | Notes |
|---|---|---|---:|---:|---:|---:|---|
| 2026-12-26 | Step 4 (initial bug) | local `m00_baseline_cox` | `0.59197` | `0.59416` | — | — | `USUBJID` index mismatch dropped `train.csv` clinical cols |
| 2026-12-26 | Step 4 (fixed baseline) | local `B04_base_all_with_art` | `0.62620` | `0.62907` | — | — | Fixed `df.set_axis(uids, axis=0)` |
| 2026-12-26 | Step 5 v4 | local `V04_with_cnt` (`RidgeCox`) | `0.64846` | `0.64985` | — | — | `PriorMED+PriorSUR+ECOG+VS+counts`, `lean_mode` |
| 2026-12-26 | **Sub `60509171` (Slot 1)** | `novartis-bc-step8-v3-multiview` v2 (`B4`) | `0.65142` | `0.65319` | `0.66647` | **`0.69`** | 8 families × 4 views (`cnt`, `rich`, `meddra`, `clean`) |
| 2026-12-26 | **Sub `60509671` (A/B test)** | `novartis-bc-submit-slot2-safe` v1 | `0.65005` | `0.65171` | — | **`0.69`** | Zero counts/QS/ECG/PriorRAD/MedDRA/artifacts (`Thin50=0.64944`) |
| 2026-12-26 | `v4` (`COMPLETE`) | `novartis-bc-v4-multidomain` v2 | `0.65260` | `0.65408` | `0.66523` | — | `ProbitScale` + `fade()` + `PolyPairs` + `undated` + 5-view (`und_aft_log_5view=0.65253`) |
| 2026-12-26 | **Sub `60510665` (`v5`)** | **`novartis-bc-v5-champions` v1** | **`0.65456`** | **`0.65599`** | **`0.66797`** | **`0.70`** | `0.40 und_aft_5v_l1.5 + 0.25 und_poly_5v_l0.015 + 0.35 v3_aft_log_cnt` (`P(>B4)=0.792`) |
| 2026-12-26 | **`v6` (`COMPLETE`, queued)** | **`novartis-bc-v6-final` v1** | **`0.65456`** | **`0.65615`** | **`0.66848`** | *(next slot)* | Lean fast (~3 min) `v6_4model_rmst` (`+8%` jackknife RMST Ridge) & `submission_7model_6fam.csv` backup |
