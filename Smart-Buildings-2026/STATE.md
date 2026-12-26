# State — NeurIPS 2026 Smart Buildings Competition

Last updated: `2026-12-27`

## Status Summary
- **Current Step:** Step 1 complete (docs & repo config). Next: Step 2 (`src/` + pure-NumPy `tests/`) → Step 3 (`k01_eda_baseline` on Kaggle CPU).
- **Entered:** Yes (`userHasEntered = True`, `userRank = 0`).
- **Hard Cutoff:** `2027-01-15 17:59 UTC` (Kaggle API deadline; overview states `23:59 UTC`). Team merger deadline: `2027-01-03 23:59 UTC`.
- **Compute Rule:** **Kaggle CPU/GPU kernels only.** Zero local simulator rollouts, building generation, CMA-ES, or neural training.
- **Exploit Policy:** Zero billing exploits (no Round-1 boiler sawtooth, no open Issue `#14` ASHP `180 kW` cap exploit), zero RNG seed `17321` replay, zero weather-to-calendar matching.
- **Final Slot Strategy:** Both slots optimize pure competition metric; diagnostics also log minimum zone temperature (frost exposure) and sensor-noise degradation.

## Live Environment & Reference Snapshot
- **Competition files refresh:** `2026-11-18` (post PR #1, #2, #3, #5 merges; exact PR #2/#3 activity to be verified by `k01_eda_baseline`).
- **Shipped `baseline_returns.json` status:** Stale (pre-PR #2/#3, Issue `#12`). Fresh references will be recorded here from `k01_eda_baseline`.
- **Public LB Snapshot (`2026-12-26`):** `#1` `0.00761` · `#2` `0.00784` · `#3` `0.00791` · `#4` `0.00798` · `#5` `0.00803` · `#6` `0.00834` · `#30` `0.00845`.
- **Public LB Noise Floor:** `SE ≈ 0.000033` (`2 × SE ≈ 0.000066`).

## Frozen Validation Panels (Private Kaggle Datasets — Pending `k02_ood_panel`)
| Panel | Scenarios | Horizon | Role | Status |
|---|---:|---:|---|---|
| `Public-30` | `30` (`6×5` shipped) | `8,640` steps | Read-only anchor (never tune) | Pending `k01` |
| `OOD-Tune` | TBD (`24+` rescaled) | `8,640` steps | Tuning / CMA-ES | Pending `k02` |
| `OOD-Confirm` | TBD (`24–30` disjoint) | `8,640` steps | Frozen promotion gate | Pending `k02` |
| `Harsh-Cold` | TBD (`12+` cold/winter) | `8,640` steps | Cold-climate stress gate | Pending `k02` |

## Verified Kernel & Submission Log
| Date | Kernel / Ref | Hardware | Role | Public-30 | OOD-Confirm | Harsh-Cold | Public LB | Sub ID | Guarded | Notes |
|---|---|---|---|---:|---:|---:|---:|---|---:|---|
| — | — | — | — | — | — | — | — | — | — | No runs yet |
