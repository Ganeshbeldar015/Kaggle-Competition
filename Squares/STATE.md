# Project State: Kaggle `squares-in-squares`

Last updated: 2026-12-26 (Steps 1–5 `/goal` Complete)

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
- [x] **Phase 4 Round 12 (CPU, `sis-phase4-cpu-r12`): COMPLETE (`1974.1s`)** — merged `r11` + `alexchilton/best_current.csv` (`32` sizes, `+0.00081926`) + `goodpjw2008` `22.04729` (`13` sizes, `+1.96e-8`) -> `22.047288004201047`. `252,367` `st1` (`balanced_sqrt`, `0` prom) + `124,429` `st2` (`MU=0.0` focus, `17` prom on `n=977`, **`0` wins**) -> `own_wins=0`, `cascades=0`. Re-confirmed `MU=0.0` causes false positives inside Hopper!
- [x] **Step 1 Baseline & Validator (`sis-step1-baseline-validator` v2, `610.4s`)**:
  - `grid_baseline_total = 28.937669916550586`; `best_verified_total = 22.047288004201118` (`500,500` rows, `437` grids + `563` non-grid, **`0` rejected** on both `goodpjw2008` `563/563` and `r11` `7/7`).
  - v1 failed `470/563` because `_PLAIN_DECIMAL` missed exponent `([eE][+-]?\d+)?`; fixed in v2 to match `official_metric.py`.
  - Confirmed `n=5` raw 17-digit trap (`overlap certified 0,4`) and `n=5` `eps=1e-12` (`ok`, `L=2.7071067811875476`).
- [x] **Step 2 Research (`RESEARCH.md`, updated `2026-12-26`)**: surveyed DS7, `jlevy/squares`, `GeiserX`, `evand`, `goodpjw2008` `22.04729`, `avazaku/977-squares-the-cost-of-fixing-overlaps`, licence flags (`prvsiyan` CC BY-SA 4.0, `lucifer19` `other`, `joegun` unverified), `Minuii` 404, Kaggle compute limits; disclosed `kaggle competitions pages` CLI did not return full HTML bodies.
- [x] **Step 3 Mathematical Analysis (`sis-step3-math-analysis`, `18.1s`)**: `48` proven optimal skipped (`31` `k^2`, `9` DS7, `8` follow-up), `952` open; `mean_lock_frac_open = 0.0716`, `498` with known LB gap (`sum_known_lb_gap_score = 0.01768049922631104`); generated disjoint `tune_30` and `holdout_50` (`step3_split_30_50.json`).
- [x] **Step 4 Method Benchmark (`sis-step4-method-benchmark`, `551.5s`, `tune_30` × `20s/run`)**: `0` wins across all 6 methods against the tight `22.047288` frontier (`a_sa_xy_angle`: `17,241` sweeps, `0` err; `b_lbfgs_shrink`: `36,947` restarts, `0` err; `c_neighbor_transfer`: `1` pre-check `cand_S - S0 = -1.54e-11` on `n=38` infeasible/rejected; `d_structured_starts`: `+0.171..+0.714` above `S0`; `e_polish_slp_slsqp`: `300` `nm_steps`, `0` `lp_steps`, `4` broadcast/alloc errors on `n=18,30,38,40`; `f_hopper_balanced_sqrt`: `18/30` applicable, `81,318` trials, `1` prom on `n=18`, `0` wins).
  - [x] `sis-step4-gpu-vs-cpu` (Tesla T4 × 2 vs 4-CPU Numba, float64 `batch=32, iters=100`, **`step4_gpu_vs_cpu.json`**):
    - `n=50`: CPU `0.0708s` (`451.74` traj/s) vs GPU `0.1003s` (`318.99` traj/s) -> **`0.71×`** (CPU faster)
    - `n=200`: CPU `0.1364s` (`234.59` traj/s) vs GPU `0.1007s` (`317.88` traj/s) -> **`1.36×`**
    - `n=500`: CPU `0.2727s` (`117.34` traj/s) vs GPU `0.1405s` (`227.82` traj/s) -> **`1.94×`** (raw penalty speed only; CPU exact LP Hopper/SLP still wins on tight basins).
- [x] **Step 5 Out-of-Sample Holdout Validation (`sis-step5-holdout-validation` v2, `662.3s`)**:
  - v1 failed at 37s with `KeyError: 1058` from `alexchilton/couzo_big.csv`; fixed in v2 with `if n not in SIDE: continue` + `square_id` bounds + filename provenance + separate `pub_post_total` / `prior_own_merge_gain`.
  - Baseline `goodpjw2008`: `22.04728800420211` -> `+9` public merges (`alexchilton` / `jinusun`, verbatim `mpmath.iv` certified) -> **`22.04728792602855`** (`public_merge_gain = 7.817356006967202e-8`).
  - `prior_own_merge_gain = 0.0`, **`own_work_holdout_gain = 0.0`** across `50` disjoint held-out `n` × `3` seeds (`150` jobs, `0` errors, `425,735` Hopper trials: `balanced_sqrt` `272,534` trials / `0` prom / `0` wins; `uniform_loose` `153,201` trials / `1` prom on `n=39 s=303` / `0` wins).
  - Saved verified `22.04728792602855` CSV (`500,501` lines) to `best/current_best.csv` (HOLD submit: `-7.96e-8` vs live LB `< 1e-6` gate).
- [x] **Phase 4 Round 13 (CPU, `sis-phase4-cpu-r13`, `3037.8s`, `0` errors): WIN (`22.047277255007703`)!!**
  - Merged latest `goodpjw2008` (`12:35 UTC`, `22.047277255097114`) + `7` from `alexchilton/best_current.csv` + `1` from `jinusun` (`+1.190e-12`).
  - **Own non-monotonic SLP (`avazaku` method, Phase A, `35` jobs, `4/4` `est_dS > 1e-12` converted = `100%`!)**:
    - `n=730` (`27^2+1`): `27.509202425658714` (`+7.718e-11`, `a_r006_s20_ad`)
    - `n=626` (`25^2+1`): `25.51168241371169` (`+1.006e-11`, `a_r002_s24+chain2`)
    - `n=417`: `20.893937587950848` (`+9.842e-13`, `t_r002_s30`)
    - Total own gain: **`+8.8220986e-11`** (exact `mpmath.iv` certified after `repr(float)` round-trip).
  - Phase B (`16` `k^2+1` transfer/del-1/`hop_slp` jobs, `0` errors): `0` wins, `0` cascades.
  - Beats live LB `60496151` (`22.0472880056`) by **`-1.07506e-5`** (`10.7×` above `1e-6` gate); passed `500,501`-line / `0`-bad-row check; copied to `best/current_best.csv` and submitting (`3/10` today UTC).
- Fresh public updates seen `2026-12-26 13:29–16:36 UTC` (not yet pulled into `r14`): `alexchilton` (`16:36`), `seddiktrk` (`16:10`), `leoprovorov` (`15:30`), `proamari` (`15:15`), `prvsiyan` (`15:14`, CC BY-SA 4.0 flag), `goodpjw2008` (`14:52`), `alessandrodaldossi` (`14:34`), `jinusun` (`13:29`).

- [x] **Phase 4 Round 14 (CPU, `sis-phase4-cpu-r14`, `3035.7s`, `0` errors): HUGE CLEAN SLP WIN (`22.04727655313124`)!!**
  - Merged latest `goodpjw2008` (`14:51 UTC`, `22.047276559286967`) + `39` from `alexchilton/best_current.csv` (`16:35 UTC`, `+5.680e-11`) + `2` from `r13` (`626, 730`, `+8.231e-11`) -> `22.047276559147857`.
  - **Pass 1 (`100` jobs, `0` errors, `36 min`, `6` wins, `+5.944e-9`)**: `n=901` (`+3.757e-9`, `a_r006_s24_ad`), `n=965` (`+2.095e-9`, `a_r006_s24_ad`), `n=730` (`+5.877e-11`, `t_r002_s30`), `n=866` (`+2.480e-11`, `a_r006_s24_ad`), `n=762` (`+6.468e-12`, `a_r006_s24_ad`), `n=626` (`+1.863e-12`, `t_r002_s30+chain`).
  - **Pass 2 (`32` jobs, `0` errors, `3` wins, `+7.218e-11`)**: **ALL 3 from `P2_deep`** (`3/3` `100%` converted: `n=730` `+4.596e-11` -> `27.509202422828963`, `n=762` `+2.340e-11`, `n=626` `+2.825e-12`); **`P2_jiggle` got `0/16` wins** (drop noise jiggle!).
  - Total `r14` own gain: **`+6.0166165e-9`** (`68×` `r13`'s own gain!). `0` cascades.
  - Validation: `500,501` lines, `bad_rows=0`. Copied to `best/current_best.csv` (HOLD submit: **`-7.019e-7`** vs live `60509434` is below `1e-6` gate!).

- [x] **Phase 4 Round 15 (CPU, `sis-phase4-cpu-r15`, `9487.2s`, `0` errors): `7` MORE SLP WINS (`22.047276552202675`, `+9.286e-10` own!)**
  - Merged `goodpjw2008` (`14:51 UTC`) + `39` from `alexchilton` (`16:35 UTC`) + `6` from `r14` (`+6.099e-9` prior own) -> `22.04727655313124`.
  - **Pass 1 (`411/493` untouched non-grid swept, `115 min` cap, `6` wins)**: `n=799` (`+5.585e-10`), `n=687` (`+6.668e-11`), `n=753` (`+1.016e-11`), `n=911` (`+5.688e-12`), `n=582` (`+4.590e-13`), `n=966` (`+3.476e-13`).
  - **Pass 2 (`18` targets, 4-stage zero-noise chain, `5` wins — ALL ending at `d4_r0008_s48_tilt`!)**: `n=799` (`+1.727e-10`), `n=730` (`+9.403e-11` -> `27.50920242028834`, 3rd consecutive round shrinking!), `n=966` (`+9.556e-12`), `n=911` (`+7.615e-12`), `n=687` (`+2.901e-12`).
  - Total cumulative own SLP gain (`r13+r14+r15`) above `22.0472765592` public union: **`+7.028e-9`**.
  - Copied verified `500,501`-line CSV to `best/current_best.csv` (HOLD submit: **`-7.028e-7`** vs live `60509434`, below `1e-6` gate).

- [x] **Phase 4 Round 16 (CPU, `sis-phase4-cpu-r16`, `1731.6s`, `0` errors): `5` MORE SLP WINS (`22.047276552058147`, `+1.445e-10` own!)**
  - Completed `100%` screening of all `563/563` non-grid puzzles (`PB`: remaining `82/82` small `n < 500` -> `0` wins).
  - Phase A convergence loop (`13` winners): `n=730` (`+6.964e-11` -> `27.50920241840686`, hit all `8/8` `r=0.0008_tilt` iterations, still descending!), `n=799` (`+5.411e-11`, `it6_r0.0004_tilt`), `n=687` (`+1.874e-11`, `it7_r0.0008_tilt`), `n=901` (`+1.606e-12`, `it2_r0.0004_tilt`), `n=626` (`+4.359e-13`, `it3_r0.0002_tilt`).
  - Cumulative own SLP gain (`r13`–`r16`) above `22.0472765592` public union: **`+7.172e-9`**.
  - Verified `500,501`-line CSV copied to `best/current_best.csv` (HOLD submit: **`-7.029e-7`** vs `60509434`, below `1e-6` gate).
  - Note: `alexchilton/squares-in-squares-starter-kit` updated at `2026-12-26 22:38 UTC` (4 min after `r16` started; not yet merged).

- [x] **Phase 4 Round 17 (`sis-phase4-cpu-r17`, GPU slot 4 CPUs, `2730.5s`, `0` errors): HUGE `-0.000815` JUMP (`22.04646227519458`)!!**
  - Merged `goodpjw2008` (`2026-12-27 03:04 UTC`, `22.04646`) + `alexchilton` (`04:37 UTC`, `76` merges) + `jinusun` -> `22.04646227808589` (`+0.0008150` public jump: `n=602` `+2.68e-4`, `n=653` `+1.86e-4`, `n=413` `+1.25e-4`, `n=547` `+1.12e-4`, `n=378` `+4.71e-5`, `n=553` `+3.62e-5`, `n=412` `+1.58e-5`, `n=966` `+1.15e-5`, ...).
  - Retained `6` prior own wins from `r16` (`+4.993e-10`).
  - **Phase A (`34` jobs, `8` new `mpmath.iv`-certified own SLP wins, `+2.392e-9`)**: `n=852` (`+6.598e-10`), `n=912` (`+4.839e-10`), `n=976` (`+4.402e-10`), `n=978` (`+3.678e-10`), `n=759` (`+2.329e-10`), `n=857` (`+1.442e-10`), `n=913` (`+6.220e-11`), `n=640` (`+9.833e-13`).
  - Phase B (`16` `balanced_sqrt` Hopper jobs, `0` errors): `0` wins, `0` promising. Cascades: `0`.
  - Passed `500,501`-line / `bad_rows=0` gate (`-0.000815` vs `60509434`, `815×` above `1e-6` gate); copied to `best/current_best.csv` and uploading as `1/10` on `2026-12-27 UTC`.

- [x] **Phase 4 Round 18 (CPU, `sis-phase4-cpu-r18`, `2174.8s`, `0` errors): `-0.0001304` JUMP (`22.04633187387579`)!!**
  - Merged `goodpjw2008` (`2026-12-27 09:47 UTC`, `22.0463318763`) + `23` from `alexchilton` + `17` from `jinusun` (`09:05 UTC`) -> `22.04633187627587` (`+0.0001304` vs `r17`: `n=688` `+7.37e-5`, `n=72` `+5.15e-5`, `n=547` `+4.73e-6`, `n=966` `+2.56e-7`, `n=962` `+1.91e-7`, ...).
  - Retained `11` prior own wins from `r17` (`+1.207e-9`).
  - **SLP (`28` jobs, `0` errors, `8` new `mpmath.iv`-certified own wins, `+1.193e-9`)**: `n=912` (`+4.950e-10`), `n=686` (`+4.862e-10`), `n=985` (`+1.183e-10`), `n=977` (`+8.506e-11`), `n=730` (`+5.410e-12`, 5th straight round shrinking!), `n=465` (`+1.175e-12`), `n=819` (`+1.122e-12`), `n=976` (`+7.649e-13`).
  - Cascades: `0`. Passed `500,501`-line / `bad_rows=0` gate (`-0.0001304` vs `60544764`, `130×` above `1e-6` gate); uploading as `2/10` on `2026-12-27 UTC`.

## Current Best Score
- **Live submitted LB (`60555093`, `r18`, `2026-12-27 11:26:16 UTC`)**: **`22.0463318738`** (`COMPLETE`, exact match to local `22.04633187387579`, diff `< 1e-10`, **`-0.0001304013`** vs `60544764` `22.0464622751`)
- **Local verified `best/current_best.csv` (`r18`, `500,501` lines)**: **`22.04633187387579`** (synced with live LB)
- Gap to leader (#1 `Valentin Nikotin`, `22.0204690848`, from `60555093`): **`0.0258627890`**
- Submissions today (`2026-12-27 UTC`): `2 / 10` used (`8` remaining; `3` usable keeping `>=5` reserve)
