# Santa 2026 Research Synthesis & Breakthrough Hypotheses

## What We Verified Directly (2026-12-31)
1. **Why local polishing stalled (`omralinov`, `dabansherwani`, our R53–R54):**
   - Across `v36` (123,583), we verified `dead_steps = 0`, `trailing_steps = 0`, and `recomputes = 1`.
   - Local rewrites on the same basin are exhausted. The public frontier only drops meaningfully when **new lineages / fresh DAG structures** enter the pool.
2. **Where 95.8% of the score lives (`docs/PUZZLE_AUDIT.md`):**
   - `04_large` (33–45b): 283 puzzles, **32,901** ops (26.6%), 40 hit 48 regs.
   - `05_xlarge` (46–54b): 287 puzzles, **40,685** ops (32.9%), 89 hit 48 regs.
   - `06_full` (55–60b): 276 puzzles, **44,844** ops (36.3%), 117 hit 48 regs.
   - Together, **846 puzzles (`>=33b`) = 118,430 / 123,583 (95.8%)**.
   - `<=32b` (154 puzzles) = only **5,153 ops (4.1%)**.
3. **The 48-register wall is real on the hardest puzzles:**
   - **246 / 1,000** puzzles hit all 48 registers live at peak (117 in 55–60b, 89 in 46–54b, 40 in 33–45b).
   - Almost all top-25 slack puzzles (`scored_0183`..`scored_0146`) are 60-bit, 30–32 targets, ~8.0 ops/target, and hit all 48 regs.
4. **How 60-bit `independent` programs actually work (from tracing `scored_0183` & `scored_0051`):**
   - They build a shared 10–35 bit atom pool (`0..34`) first (`{10b: 52, 20b: 58, 30b: 37}` in `scored_0183`).
   - Targets are emitted near the end as `target = (A * B) +/- R` or `target = big_val +/- small_offset` (e.g., last 10 targets in `scored_0051` emit in 15 ops = **1.5 ops/target**!).
   - Division is heavily underused: only **3,110 / 123,583 (2.5%)** ops are `/`.
5. **Hidden base structure (`hjyact`):**
   - `shared`, `multiplicative`, and many `mixed` puzzles hide a latent base `B` where targets sit near small rational multiples `(p/q) * B` detectable via continued-fraction convergents of target pair ratios.
   - `independent` (and `tiny`) have **no planted base** — gains there come strictly from shorter joint arithmetic bases / deeper MITM / multi-target pool co-design.
6. **Available clean-room C++20/CUDA engines in `vendor/cataluna_pkg/`:**
   - `cuda/bilinear_mitm_v4`, `cuda/bilinear_mitm_v5`, `cuda/beam_mitm_gpu`, `cuda/cosynth_gpu`, `cuda/hcub_slp_gpu`, `cuda/rolling_synth_v4`, `cuda/stamppool_gpu`
   - `cpp/d3mitm`, `cpp/horner_mitm`, `cpp/joint_beam_synth`, `cpp/lab_constructive`, `cpp/lab_algebraic`, `cpp/struct_inv`, `cpp/min_peak_sched`
   - Note: local machine has no `g++`/`nvcc`, so C++/CUDA engines compile and run on Kaggle Cloud GPU/CPU kernels. Local machine has `torch 2.11.0+cu128` on RTX 3050 A (4 GB VRAM) + `numpy`/`scipy`/`sympy`.

## Highest-Leverage Breakthrough Hypotheses to Pilot
1. **Fresh-Lineage Bilinear/Quotient-Residue GPU Synthesis (Track A — Kaggle GPU):**
   - On 55–60b `independent`/`mixed` puzzles, current programs spend ~8.0 ops/target with 48-reg saturation. Run fresh multi-seed basin construction (NO warm-start lock-in to the public frontier!) prioritizing high-fanout 20–35b trunks and exact `q*x +/- r` / 2-step MITM covers.
2. **PyTorch/CUDA Vectorized `D2` Pair-Oracle on Large `mixed`/`independent` Puzzles (Track A2):**
   - Our existing `public_pool` gave us **2.78 distinct candidates/puzzle** on average! A fresh **multi-basin cross-lineage splice / pool-union synthesis** can combine the best ~30b atom pools from *different* lineages instead of rewriting one lineage at a time.
3. **Register-Wall Decompression & Min-Peak Rescheduling (Track C):**
   - Specifically attack the **246 puzzles at peak 48 regs**: verify whether shorter unscheduled/near-48 DAGs exist when re-ordered with Belady/min-peak scheduling and optional 1-op rematerialization (only trading if net ops drop).
