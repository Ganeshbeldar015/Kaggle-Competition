# Santa 2026 Strategy

## Problem Reality Check (2026-12-31)
Our best submission (`submissions/submission_merge_v36.csv`) is **123,583**, which is **57** behind the Dec 31 public frontier (**123,526**) and **5,496** behind #1 (**118,087**).

Between Dec 25 and Dec 29, Rounds 1–54 mostly merged the public frontier and ran single-basin local polishers (`pulir`, `gcg`, `splice`, `triwalk`, `vsa`). By Rounds 53–54 those polishers returned **0 gain** after 3,658s (GPU) and 4,464s (CPU):
- `out_round53/summary.json`: `in=123586, final=123586, gain=0, elapsed=3657.9s`
- `out_round54/summary.json`: `in=123586, final=123586, gain=0, elapsed=4464.2s`

Continuing to polish the public frontier will never close a 5,496-instruction gap before 2027-01-28.

## Where the Instructions Live (`submission_merge_v36.csv`)
| Length Bucket | Puzzles | Total Instructions | Share |
| --- | ---: | ---: | ---: |
| `[0, 50)` | 136 | 3,496 | 2.8% |
| `[50, 100)` | 190 | 16,614 | 13.4% |
| `[100, 150)` | 340 | 39,681 | 32.1% |
| `[150, 200)` | 214 | 36,883 | 29.8% |
| `[200, 300)` | 120 | 26,909 | 21.8% |
| **Total** | **1,000** | **123,583** | **100.0%** |

- **674 puzzles** in `[100, 300)` hold **103,473 / 123,583 (83.7%)** of all instructions.
- Total excess over target count (`sum(len - num_targets)`) is **96,681** instructions across 26,902 targets (~3.59 extra ops per target).

## Strategic Pillars
1. **Treat the public frontier as a floor, not the engine.** Automatically pull, verify, and merge new public drops (`tools/sync_and_merge.py`) so we stay at or below the public frontier with minimal effort. Keep a per-puzzle Pareto bank of distinct shortest programs.
2. **Audit before building.** Profile all 1,000 puzzles (`tools/audit_structure.py`) to locate exact algebraic structure, bit-width regimes, hidden bases, register walls, and highest-headroom puzzles.
3. **Shift compute to orthogonal global synthesis:**
   - **Track A (Global Multi-Target Synthesis, C++/CUDA):** Fresh from-scratch / basin-breaking synthesis for `[100, 300)` puzzles using shared trunks, quotient-remainder/base-`b` decompositions, bidirectional meet-in-the-middle, and joint multi-target addition-subtraction-multiplication-division chains.
   - **Track B (Exact / Bounded-Slack Solvers):** Fast exact/beam/IDDFS solvers for small `value_limit` and low-slack instances where exact optima can be certified.
   - **Track C (Register-Pressure Scheduler & Rematerializer):** Re-schedule and optimize 48-register allocation + cross-basin DAG fusion across our multi-solution Pareto bank.
4. **Pilot gate & kill rule:** Every new solver runs a 10–15 minute pilot on a stratified 30-puzzle benchmark before full Kaggle compute. Kill or redesign any approach yielding `< 0.5` instructions/puzzle on target subsets.

## Compute & Submission Discipline
- Local: Intel Core 5 210H (8C/12T), 23.6 GB RAM, RTX 3050 A (4 GB VRAM) — fast prototyping, C++ compilation, structural audits, verification.
- Kaggle CLI: `kaggle.exe` v2.2.4 — batch GPU/CPU runs without starving other active account jobs.
- Auto-submit only strictly better, `src/referee.py`-verified 1,000-row CSVs; conserve daily submission quota for meaningful consolidated drops.
