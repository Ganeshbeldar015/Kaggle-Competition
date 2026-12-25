# Project State: Kaggle `squares-in-squares`

Last updated: 2026-12-25 (Phase 0 -> Phase 1)

## Compute Rule (IMPORTANT)
- User instructed: **"not anyhting run on my system use the kaggle cpmpute"**
- ALL scoring, validation, closure, merging, optimization, and submission generation MUST run inside **Kaggle Kernels** (`kaggle kernels push`).
- Local machine is strictly limited to lightweight file editing, git tracking, and `kaggle` CLI commands.

## Hardware Profile (Local, reference only)
- CPU: Intel Core 5 210H (8 cores / 12 logical)
- RAM: 23.64 GB total (5.29 GB free at start)
- GPU: NVIDIA GeForce RTX 3050 A Laptop GPU (4094 MiB VRAM, CUDA 12.8 available in torch)
- Disk: D: 45.87 GB free, C: 50.32 GB free
- Kaggle CLI: 2.2.4 at `C:\Users\HP\AppData\Local\Python\pythoncore-3.14-64\Scripts\kaggle.exe`
- Auth: `access_token` + `KAGGLE_API_TOKEN` present (never print or commit)
- Daily submissions remaining: 10 (0 lifetime, 0 today). Reserve >=5 per day per Phase 5 rule.

## Reference Leaderboard (2026-12-25)
- #1: Valentin Nikotin — `22.0206152828`
- #2: Tyler Vigen — `22.0206409336`
- #3: Maika Namuo — `22.0207872619`
- #20: Gemstone — `22.0323273332`

## Progress Log
- [x] Phase 0: Hardware reported, Kaggle CLI verified, git repo initialized with `src/ data/ best/ submissions/ logs/`.
- [x] Phase 1: Pulled `metric/squares-in-squares`, built `src/official_metric.py`, `src/score.py`, `src/validate.py`, verified full 1000/1000 on Kaggle CPU (`sis-phase-1-metric-test`), submitted `60442097` (`tiny_test_sub.csv`).
  - Local Kaggle-kernel score: **`28.806684087068227`** (`0` rejected)
  - Live Kaggle LB score: **`28.8066840870`** (exact match, truncated to 10 decimals; diff `< 1e-10`)
  - Confirmed `n=5` raw 17-digit trap: **REJECTED** (`Squares overlap (certified)`)
  - Confirmed `n=5` outward expansion `1e-12` (both str & float64): **ACCEPTED**
  - Kaggle runtime: Python `3.13.18`, `mpmath 1.3.0`, 4 CPUs (full 1000-grid check took 463s)
- [x] Phase 2: Surveyed live LB, top kernels, datasets, discussion threads (`765254`, `772193`, `772419`, `765295`, `772229`), and external repos -> `RESEARCH.md`, `CREDITS.md`, `provenance.json`.
- [x] Phase 3: Built and certified full baseline (`sis-phase3-baseline`, 818s on Kaggle CPU):
  - Step 1 (Grid): `28.9376699166`
  - Step 2 (Exact `n=5`): `28.8066840871`
  - Step 3 (Göbel/Friedman): `28.3377607840` (`33` wins, `0` rejected)
  - Step 4+5 (L-lift + delete closures): `26.6044543436` (`164` L-lifts, `0` deletes)
  - Step 6 (Public merge, verbatim strings): **`22.05023064533009`** (`563` wins from `goodpjw2008`, `0` rejected)
  - Step 7 (Post-merge closures): `22.05023064533009` (`0` new)
  - Final full check: `1000/1000` certified, `500,500` rows, `0` rejected. Saved to `best/current_best.csv`.
  - Submitted to Kaggle! (Check score after processing.)
- [x] Phase 3 LB verified: submission `60443325` scored **`22.0502306453`** on live LB (exact match to local `22.05023064533009`, diff `< 1e-10`).
- [x] Phase 4 Round 1 (CPU unwelded hopper, `sis-phase4-cpu-unwelded`): 16 jobs, 158k trials, 987s -> `0` wins.
- [x] Phase 4 Round 1 (GPU band search, `sis-phase4-gpu-band`): Tesla T4, 1083s, ~11k float32 trajectories -> `0` wins.
- [x] **Phase 4 Round 2 (CPU, `sis-phase4-cpu-r2`): WIN!!**
  - **Exp A (`transplant(304, up) -> n=341`)**: **`18.9417401024 -> 18.93679335783928`** (**`-2.678812e-4` total score!!**)
    - Certified `ok` by exact official metric `mpmath.iv`! Beats public best (`18.941740`) AND Kammonen's `772419` (`18.937974`). Only `0.000358` from all-time LB record `18.936436`!
  - Exp B (angle sweep + FreeComp): `0` wins (65s).
  - Exp C (delete-1 LP screens): uncovered 4 ultra-close starts: `785<-786[1] (+0.00717)`, `602<-603[46] (+0.00754)`, `295<-296[276] (+0.00906)`, `730<-731[241] (+0.00926)`.
  - Saved to `best/current_best.csv` & **submitted** (`3/10` today, `7` remaining)!
- [x] Phase 4 Round 2 (GPU float64 deep, `sis-phase4-gpu-r2`): Tesla T4, 1128s, `0` wins. Logged why: Adam stalls at `min_E = 2e-5..1.9e-4` on sharp SAT cusps (`0` feasible basins on `341, 414, 730`; `6` on `234`). **DROPPED** plain GPU Adam penalty search after 2 fair trials.
- [ ] Phase 4 Round 3 (CPU, `sis-phase4-cpu-r3`): RUNNING (deep Hopper on `n=341` + multi-wave asymmetric transplant sweep across all 563 non-grid sizes + 360s delete-1 Hopper on `785, 602, 295, 730`).
- [ ] Phase 4 Round 5 (CPU, `sis-phase4-cpu-r5`): RUNNING (1-step, 2-step, `T1d`, `T1L` transplant near-miss screen + 180s Hopper on top 16 closest near-misses + cascade).
- [ ] Phase 4 Round 6 (CPU, `sis-phase4-cpu-r6`): RUNNING (fresh delta merge of `goodpjw2008` 11:43 UTC + `nevska` Apache 2.0 + `jinusun` CC BY 4.0 + auto-transplant on every merged/fresh donor + wider-move Hopper + cascade).
- [ ] Phase 4 GPU L-BFGS (`sis-phase4-gpu-lbfgs`): RUNNING on Tesla T4 (batched float64 two-loop L-BFGS w/ Armijo backtracking on `n=341, 785, 730, 602, 295`).

## Current Best Score
- Local verified (Phase 4 R2): **`22.04996276409456`** (`0` rejected, OWN WORK win on `n=341` = `-2.678812e-4`!)
- **Live submitted LB (`60444333`)**: **`22.0499627640`** (**EXACT MATCH**, diff `< 1e-10`; beats best public notebook `22.0502306453` by `-2.679e-4`!)
- Previous submitted LB (`60443325`): `22.0502306453`
- Gap to leader (`22.0206152828`): **`0.0293474812`**
- Submissions today: `3 / 10` (7 remaining; keep >=5 reserve)
