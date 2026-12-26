# Novartis — Breast Cancer Progression Prediction — State Log

Last updated: `2026-12-27`

## Status
- Current phase: **Final Anti-Overfit `v11` Nested-CV Pipeline `COMPLETE` — Ready for Final Submission Slots (`00:00 UTC` quota reset)**
- Best live Public LB: **`0.70`** (`60510665`, `novartis-bc-v5-champions` v1 — zero external data, zero LB probing)
- Best unbiased **Nested** `5×5` CV: **`0.65687`** (`std=0.0040`, `Pool=0.65854`, `Thin50=0.65569`, `TPrx=0.67324`, `Elig=0.66209`, `65% Boot [5/50/95] = 0.635/0.659/0.682`, `P(>single)=0.674`) — `SLOT1_BALANCED_6FAM` in `novartis-bc-v11-nested-final` v1
- Best pure domain-invariant **Nested** `5×5` CV (Slot 2): **`0.65650`** (`Pool=0.65785`, `Thin50=0.65531`, `TPrx=0.67349`, `Elig=0.66129`) — `PURE_COREU_eq3_aft_p2t_add` (equal `1/3` weights on 71-col `CORE_UND`: zero counts, therapy, `AEACNRIB`, `QS`, `ECG`, `PriorRAD`, `MedDRA`, artifacts, missingness flags)
- Best fixed-`l2` single model CV (`v10`): **`0.65834`** (`Pool=0.65950`, `TPrx=0.67626`, `Elig=0.66312`) — `p2_coreu_p_l012`
- Submissions used on `2026-12-26 UTC`: **`3 / 3`** (resets `2026-12-27 00:00 UTC` / `05:30 IST`)
- Final deadline: `2027-03-18 23:59 UTC` (Merger/Entry: `2027-03-11 23:59 UTC`)

## Live Submissions & Verified Kaggle Progression (`5×5` RepeatedStratifiedKFold, seed=42)

| Date | Milestone / Sub ID | Kaggle Notebook | Mean CV | Pooled OOF | Thin50 | TProxy (680) | Elig (1035) | Public LB | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-12-26 | Step 4 (initial bug) | local `m00_baseline_cox` | `0.59197` | `0.59416` | — | — | — | — | `USUBJID` index mismatch dropped `train.csv` clinical cols |
| 2026-12-26 | Step 4 (fixed) | local `B04_base_all_with_art` | `0.62620` | `0.62907` | — | — | — | — | Fixed `df.set_axis(uids, axis=0)` |
| 2026-12-26 | Step 5 v4 | local `V04_with_cnt` (`RidgeCox`) | `0.64846` | `0.64985` | — | — | — | — | `PriorMED+PriorSUR+ECOG+VS+counts`, `lean_mode` |
| 2026-12-26 | **Sub `60509171`** | `novartis-bc-step8-v3-multiview` v2 (`B4`) | `0.65142` | `0.65319` | — | `0.66647` | — | **`0.69`** | 8 families × 4 views (`cnt`, `rich`, `meddra`, `clean`) |
| 2026-12-26 | **Sub `60509671`** | `novartis-bc-submit-slot2-safe` v1 | `0.65005` | `0.65171` | `0.64944` | — | — | **`0.69`** | Clean A/B test (zero counts/QS/ECG/PRAD/MedDRA) |
| 2026-12-26 | `v4` (`COMPLETE`) | `novartis-bc-v4-multidomain` v2 | `0.65260` | `0.65408` | — | `0.66523` | — | — | `ProbitScale` + `fade()` + `PolyPairs` + `undated` + 5-view |
| 2026-12-26 | **Sub `60510665` (`v5`)** | `novartis-bc-v5-champions` v1 | `0.65456` | `0.65599` | — | `0.66797` | — | **`0.70`** | `0.40 und_aft_5v + 0.25 und_poly_5v + 0.35 v3_aft_cnt` |
| 2026-12-26 | `v6` (`COMPLETE`) | `novartis-bc-v6-final` v1 | `0.65456` | `0.65615` | — | `0.66848` | — | *(superseded)* | Fast (~3 min) `v6_4model_rmst` |
| 2026-12-26 | `v7` GPU (`COMPLETE`, rejected) | `novartis-bc-v7-tabpfn-survival` v1 | `0.65424` | `0.65592` | — | `0.66827` | — | — | Full `5×5` T4 GPU: `TabPFN v2` (`0.6326–0.6381`) & `SurvivalPFN` (`0.6261–0.6333`) hurt `v6` |
| 2026-12-26 | `v8` CPU (`COMPLETE`, rejected) | `novartis-bc-v8-spfn-final` v1 | `0.65445` | `0.65600` | — | `0.66838` | — | — | Full `5×5`: `SurvivalPFN v0.1` lowered CV monotonically at 6–14% |
| 2026-12-27 | `v9` CPU (`COMPLETE`) | `novartis-bc-v9-rkhs-aft` v1 | `0.65569` | `0.65694` | — | `0.67149` | `0.66094` | — | Centered RKHS `LandmarkAFT`: `poly2_domu5v=0.65540`, `add_domu5v=0.65530`; flags hurt (`-0.0031`) |
| 2026-12-27 | `v10` CPU (`COMPLETE`) | `novartis-bc-v10-dom-rkhs` v1 | **`0.65813`** | **`0.65940`** | — | **`0.67476`** | **`0.66352`** | — | `CORE_UND` (71 cols) `p2_coreu_p_l012=0.65834` (`TPrx=0.67626`), `deepaft=0.64876` |
| 2026-12-27 | **`v11` (`COMPLETE`, FINAL)** | **`novartis-bc-v11-nested-final` v1** | **`0.65687`** | **`0.65854`** | **`0.65569`** | **`0.67324`** | **`0.66209`** | *(ready)* | **Unbiased nested inner-4-fold `l2`**; Slot 1 `SLOT1_BALANCED_6FAM` + Slot 2 `PURE_COREU_eq3_aft_p2t_add` (`0.65650`) |
