# State — NeurIPS 2026 Smart Buildings Competition

Last updated: `2026-12-27`

## Status Summary
- **Current Step:** Step 4 submitted (`60520723`, `PENDING`); `k01b` v5 (fresh `pid_water` reference + metadata dump) and `k04` v1 (full 30-day `ood_confirm` Family A ablation) running on Kaggle CPU.
- **Entered:** Yes (`userHasEntered = True`, `userRank = 0`).
- **Hard Cutoff:** `2027-01-15 17:59 UTC` (Kaggle API deadline; overview states `23:59 UTC`). Team merger deadline: `2027-01-03 23:59 UTC`.
- **Compute Rule:** **Kaggle CPU/GPU kernels only.** Zero local simulator rollouts, building generation, CMA-ES, or neural training.
- **Exploit Policy:** Zero billing exploits (no Round-1 boiler sawtooth, no open Issue `#14` ASHP `180 kW` cap exploit), zero RNG seed `17321` replay, zero weather-to-calendar matching.
- **Final Slot Strategy:** Both slots optimize pure competition metric; diagnostics also log minimum zone temperature (frost exposure) and sensor-noise degradation.

## Live Environment & Verified Simulator State (`k01_eda_baseline`)
- **PR #2 (energy-balanced hot-water tank):** LIVE (`boiler.py`: `has_energy_balance=true`, `has_apply_heat_draw=true`).
- **PR #3 (airflow-weighted return-air mixing):** LIVE (`simulator_flexible_floor_plan.py`: `has_recirculation_temps=true`, `has_apply_heat_draw=true`).
- **Heating plant in shipped 30 scenarios:** `boiler=30, ashp=0` (`simulator_flexible_floor_plan.py` does not import `AirSourceHeatPump`).
- **Shipped building generator scale (for rescaled OOD panel):** `width=318..430`, `height=188..301`, `num_floors=2..4`, `min_room_size=25..35`, `max_room_size=36..51`, `num_ahus=3..9`, `occupants_per_zone=1..2`.
- **Unused shipped weather strips (18 total):** `atlanta_{4,7}`, `denver_{1,4}`, `fairbanks_{3,6}`, `phoenix_{2,7}`, `singapore_{2,5}`, `minneapolis_{1..8}`.
- **Public LB Snapshot (`2026-12-26`):** `#1` `0.00761` · `#2` `0.00784` · `#3` `0.00791` · `#4` `0.00798` · `#5` `0.00803` · `#6` `0.00834` · `#30` `0.00845`.
- **Public LB Noise Floor:** `SE ≈ 0.000033` (`2 × SE ≈ 0.000066`).

## Frozen Validation Panels (Generated Inside Kaggle CPU Kernels)
| Panel | Scenarios | Horizon | Role | Status |
|---|---:|---:|---|---|
| `Public-30` | `30` (`6×5` shipped) | `8,640` steps | Read-only anchor (never tune) | `k01b` v5 running |
| `OOD-Tune` | `14` rescaled (`seeds 1100+`) | `8,640` steps | Tuning / CMA-ES (`HELD_OUT_TUNE_WEATHERS`) | Ready |
| `OOD-Confirm` | `14` disjoint rescaled (`seeds 2200+`) | `8,640` steps | Frozen promotion gate (`HELD_OUT_CONFIRM_WEATHERS`) | `k04` v1 running |
| `Harsh-Cold` | `16` (`4×4` cold/winter) | `8,640` steps | Cold-climate stress gate | Ready (`k05`) |

## Verified Kernel & Submission Log
| Date | Kernel / Ref | Hardware | Role | Interactive Check | Public LB | Sub ID | Status | Notes |
|---|---|---|---|---:|---:|---|---|---|
| `2026-12-27` | `sb26-k01-eda-baseline` v1 | CPU | Simulator PR #2/#3 + schema audit | — | — | — | `COMPLETE` | Verified PR #2/#3 live, `boiler=30/30`, exact shipped ranges |
| `2026-12-27` | `sb26-k01b-sim-inspect` v5 | CPU | Fresh `pid_water` 30-scenario ref + meta dump | — | — | — | `RUNNING` | Dumped full simulator physics (`sim_src_dump.txt`) |
| `2026-12-27` | `sb26-k03-submit-baseline` v2 | CPU | Step 4 anchor (`A0` clean `HBDPolicy`) | `atlanta_2 = 0.002696` (`-23.30`) | Pending | `60520723` | `PENDING` | `8.9×` better than `pid_water` (`-208.21`), `8641` steps in `801s` |
| `2026-12-27` | `sb26-k04-ab-family-a` v1 | CPU | `A0` vs `A1` vs `A2` vs `A3` on `OOD-Confirm` | — | — | — | `RUNNING` | `14×4 = 56` full 30-day runs |
