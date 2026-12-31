# SiClink Mouse Visual Reconstruction BCI Challenge — Competition Notes

- **Slug:** `siclink-mouse-visual-reconstruction-bci-challenge`
- **Deadline:** `2027-01-20 10:00:00 UTC`
- **Prize:** `$10,000 USD` (Community)
- **Ranking:** Best valid public leaderboard score before deadline (no separate held-out private split).
- **Live Top LB (2026-12-31 06:44 UTC):** #1 `gfbeuawfgueg` = `132.36939`, #2 `1145141919810` = `132.02017`, #3 `Little Muscle Dude` = `131.45839`, #4 `liangzuan` = `131.00557`, #5 `SANARCEATE` = `130.78813`.
- **Our Best Live LB:** `110.87472` (`submission_t3_mbr_v2.zip`, ref `60710106`, submitted `2026-12-30 08:37:45 UTC`), gap to #1 = `+21.49467`.
- **Latest Submission:** `105.21685` (`submission_t4_v3_blend50.zip`, ref `60756171`, submitted `2026-12-31 06:05:14 UTC`, `-5.65787` vs best). Diagnostic: pixel cosine vs `answers_task4.npz` peaks at `1.0000` (M1) / `0.9996` (M2), proving no orientation or ID-shift bug; blind 50/50 pixel averaging smears edges and kills OCF directional 2nd-derivative energy, compounded by `v2`-only encoder and `temp` capped at `3.0`.
- **Kaggle Account:** `ganeshbeldar` (CLI: `C:\Users\HP\AppData\Local\Python\pythoncore-3.14-64\Scripts\kaggle.exe`).

## Official Metric (OCF, max = 150)
$$S_{\mathrm{final}} = \frac{S_1 + S_2 + S_3}{3} + 0.5 \times S_4 \in [0, 150]$$
- `N1 = 2,720` (Task 1: unseen characters in `session1`–`session4`, 20 trials/sample)
- `N2 = 5,496` (Task 2: cross-day seen characters in `session5`, 4 trials/sample)
- `N3 = 21,984` (Task 3: single-trial seen characters in `session1`–`session4`, 1 trial/sample)
- `N4 = 600` (Task 4: novel unseen glyphs in `session6`, independently spike-sorted, 20 trials/sample, **worth 50 pts**)
- Predictions: 30,800 rows (`sample_id,prediction`), 64×64 single-channel grayscale PNG (`L`), base64-encoded.
- Scoring: prediction divided by 255 (keeps continuous grayscale `[0, 1]`), reference binarized at `>= 128`. Constrained registration (`theta in [-10,+10]` deg step 2, `t in [-2,+2]` px step 1, smooth displacement field `<=2px`, `||grad u||_F <= 0.45`, 60 steps), directional 2nd-derivative energy at `sigma in {1, 2, 4}`, `phi in {0, 45, 90, 135}`, `delta in {-1, 0, 1}^2`.

## Rules Compliance
- Hosts explicitly permit inferring presentation order **solely from released neural recordings** for **Tasks 1–3** (discussion `770969` / `772036`).
- Hosts explicitly permit public character lists & open-license fonts for Task 1 (discussion `767030`).
- **Task 4 MUST NOT use presentation order** and must train only on training trials (`session1`–`session4` & `session6` train).

## Headroom Breakdown vs `110.87` Baseline
| Task | Max pts | Approx `110.87` | Remaining headroom | Key lever |
|---|---:|---:|---:|---|
| Task 1 (`2,720`) | 33.3 | ~33.2 | ~0.1 | Already 99.6%+ solved via shared order + 340 glyph ID |
| Task 2 (`5,496`) | 33.3 | ~33.0 | ~0.3 | Mouse 1 ~100%, Mouse 2 ~98% |
| Task 3 (`21,984`) | 33.3 | ~27.1 | **~6.2** | Mouse 2 gap (`69.3` vs M1 `93.5` OCF); temporal/BP/ensemble |
| Task 4 (`600`) | 50.0 | ~17.5 | **~32.5** | Forward visual-to-neural encoder, wider prior, exact MBR pixel optimization |
