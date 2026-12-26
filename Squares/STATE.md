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
- [x] Phase 4 Round 3 (CPU, `sis-phase4-cpu-r3`): 5432.6s, `1` win: `n=341` `18.936712374391462` (`-9.36e-10` in `L` vs `r6`, `-5.07e-11` total; merge into next kernel, below `1e-6` submit gate). **Findings**: broad asymmetric transplant found `0` other wins (DROP blind sweeps). Delete-1 Hopper (`785<-786[1]` moved `-0.00145` to `+0.00572`, `730<-731[241]` moved `-0.00232` to `+0.00694`) is STILL descending!
- [x] Phase 4 Round 5 (CPU, `sis-phase4-cpu-r5`): 1102s, `0` wins. Mapped razor-close sibling chains (`304<-T1(341,dn)` within `5.9e-8`, `602<-T1(553,up)` gap `0.000169`, `936<-T1(875,up)` within `2.5e-9`, `997<-T1(934,up)` within `2.5e-9`).
- [x] **Phase 4 Round 6 (CPU, `sis-phase4-cpu-r6`): WIN (`-4.405771e-6`)!!**
  - New verified total: **`22.04995835832324`** (`0` rejected, 500,500 rows, verbatim strings kept for untouched rows).
  - Own work: `n=341` `18.9367933578 -> 18.9367123753` (`-4.385e-6`), `n=999` (`-1.385e-8`), `n=978` (`-2.829e-9`), `n=903` (`-1.610e-11`).
  - Public merges (CC BY 4.0): `n=912` (`goodpjw2008`, `-6.21e-11`), `n=852` (`jinusun`, `-6.37e-13`).
  - Copied to `best/current_best.csv` & submitted (`60446360`, LB **`22.0499583583`**, exact match!).
- [x] Phase 4 GPU L-BFGS v1 (`sis-phase4-gpu-lbfgs`): Tesla T4, 2263s, `0` wins (`n=341` hit `min_E=4.66e-10` in 40s).
- [x] Phase 4 Round 8 (CPU, `sis-phase4-cpu-r8`): 4309.1s, 1.33M Hopper trials (`r6`+`r3` merged to `22.04995835827254`). **Findings**: `785<-786[1]` plateaued at `+0.005735` (DROP); `730<-731[241]` jumped `-0.00094` at stage 5 down to `27.513686` (`+0.004484` above `S0`, still inching down at stage 7).
- [x] Phase 4 Round 7 (CPU, `sis-phase4-cpu-r7`): 1382.2s, `3` tiny `free_compact` wins (`903, 978, 999`, `+2.20e-10` total; `0` corner-box/rotated-transplant wins).
- [x] Phase 4 GPU L-BFGS v3 (`sis-phase4-gpu-lbfgs-v3`): Tesla T4, 845.7s, `0` wins (`min_E = 9.26e-6 .. 1.21e-3`). **DROPPED** pure GPU penalty L-BFGS after 3 fair versions (v1/v2/v3).
- [x] **Phase 4 Round 9 (CPU, `sis-phase4-cpu-r9`): HUGE WIN (`-0.001733` total; `-1.081e-4` OWN WORK beyond `goodpjw2008` v317!!)**
  - Base `r6`: `22.0499583583` -> Post-merge `goodpjw2008` v317 (CC BY 4.0, upstream `lucifer19` flagged `other`): `22.0483335584` -> **Own Hopper + FreeComp(MU=0)**: **`22.04822549295071`** (`0` rejected, 500,500 rows)!
  - Own wins beyond v317: `n=414` (`-8.483e-5`), `n=977` (`-1.159e-5`), `n=637` (`-7.975e-6`), `n=743` (`-2.999e-6`), `n=341` (`18.9364397664`, `-5.534e-7`, `0.000004` from WR!), `n=919` (`-9.617e-8`), `n=553` (`-2.329e-8`), `n=857` (`-2.002e-10`).
  - Copied to `best/current_best.csv` & submitted as #5/10 today (`60455864`, LB **`22.0482254929`**, exact match, diff `< 1e-10`; `5` left in reserve).
  - Note: `goodpjw2008` updated at `16:44 UTC` to `22.04812`, plus `alexchilton` (`16:55`), `jinusun` (`15:51`), `akibshaikh07` (`17:41`), `seddiktrk` (`17:32`), `inversion` per-puzzle LB (`17:55`).
- [x] **Phase 4 Round 10 (CPU, `sis-phase4-cpu-r10`): WIN (`-1.15646e-4` total; `-1.43613e-5` OWN WORK beyond merge!!)**
  - Base `r9`: `22.048225492950706` -> Post-merge (`goodpjw2008` `22.04812`, `alexchilton`, `jinusun`, all CC BY 4.0 / Apache 2.0): `22.048124208120544` -> **Own Hopper + FreeComp(MU=0)**: **`22.048109846830226`** (`0` rejected, `500,500` rows / `500,501` lines)!
  - Own wins beyond merge: `n=689` (`-1.3185e-5` in 180s!), `n=806` (`-4.360e-7`), `n=977` (`-4.236e-7`), `n=976` (`-2.439e-7`), `n=414` (`-5.815e-8`), `n=853` (`-1.462e-8`).
  - Saved to `best/current_best.csv` (HOLD submission until `2026-12-26 00:00 UTC` — `5/10` daily reserve limit reached on `2026-12-25 UTC`).
- [x] **Phase 4 Round 11 (CPU, `sis-phase4-cpu-r11`): WEIGHT OPTIMIZATION WIN (`-2.56277e-6` own work beyond `r10`, 3914.9s)!**
  - Controlled ablation (4 hot targets `689, 806, 977, 414`, 120s each, fixed seeds):
    - **#1 `balanced_sqrt`** (`MU=1e-5, alpha=0.5, floor=0.10, max_bar=18, room_p=0.75, eta=[0.05,0.22], rho=[1.3,3.0], cluster=14`): **`-2.4487e-6`** (`4/4` wins, `prom_rate=0.055%`, **`337×` baseline!!**)
    - #2 `uniform_loose` (`MU=1e-4, alpha=0.1, floor=0.25, max_bar=16`): `-2.1492e-6` (`4/4` wins, `7` inner wins, `33,682` trials = `2.3×` throughput, `296×` baseline)
    - #3 `mu0_sharp` (`MU=0.0, alpha=1.5, floor=0.02, max_bar=12`): `-6.8221e-8` (`3/4` wins, **`prom_rate=0.429%` = `61×` baseline!!**)
    - #4 `unweld_wide` (`MU=0.0, alpha=0.7, floor=0.05, max_bar=24`): `-5.7857e-8` (`3/4` wins)
    - #5 `baseline` (stock `sq_engine.py`): `-7.2594e-9` (`3/4` wins, `prom_rate=0.007%`)
  - Stage B (`balanced_sqrt`, 2×240s on 8 targets) added wins on `689, 806, 977, 976, 853, 414` -> `22.048107284062997`. `tight_eps` below `3e-12`: `0` gains (drop).
  - Note: NOT submitted (live LB `60496151` from `C5` is already **`22.0472880056`**). Merged into `r12`!
- [ ] **Phase 4 Round 12 (CPU, `sis-phase4-cpu-r12`): RUNNING** — merges `r11` + `goodpjw2008` `22.04729` (CC BY 4.0) + `alexchilton` (Apache 2.0) + `jinusun` (CC BY 4.0), runs `transplant` on fresh donors (`295, 966, 704, 759, 687, ...`), applies **2-phase Curriculum Hopper** (`balanced_sqrt` 60% -> `mu0_focus` 40% with early-exit on stale `promising=0` targets), removes dead `tight_eps`, and cascades L-lift/delete/corner-box!
- Idea queued for `r13`: Sargis Khachatryan (`avazaku/977-squares-the-cost-of-fixing-overlaps`, `2026-12-26 10:13 UTC`) — **non-monotonic SLP** (follow LP proposals through temporary overlap growth while scoring a separate repaired copy at each step).

## Current Best Score
- **Live submitted LB (`60496151`, `C5` public union)**: **`22.0472880056`** (previous today `60477690`: `22.0478621939`; previous `2026-12-25` `60455864`: `22.0482254929`)
- Local own-work verified (`r11`): `22.048107284062997` (merging into `r12` on top of `22.04729`)
- Leader (#1 Valentin Nikotin, `2026-12-26 08:51 UTC`): `22.0205432099` (#2 Cats and boxes `22.0205432100`, #3 Tyler Vigen `22.0205445610`)
- Gap to leader: **`0.0267447957`**
- Submissions today (`2026-12-26 UTC`): `2 / 10` used (`8` remaining; keep `>=5` in reserve -> up to `3` gated submissions left today)
