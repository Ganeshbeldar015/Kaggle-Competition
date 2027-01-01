# State — NeurIPS 2026 Smart Buildings Competition

Last updated: `2026-12-27`

## Status Summary
- **Current Step:** Step 7 (`k25`+`k26`) **CONFIRMED `4/4/0` (zero regressions)** — **`A33_regime`** (`cold={bm:0.01,msig:1.5,rel_c:8.0}`, `mild={bm:0.03,msig:2.2893,rel_c:4.9}`, `threshold_c=2.0`, `hysteresis_k=4.0`) beat `A29_base` **`4/0/0` (`-0.16%`)** on `true_winter_4` and **tied `0/4/0` (`0.00%`)** on `confirm_4_k08` (**`-0.11%` combined `0.006598`, cumulative `-1.24%` vs `A20_base`**). Pushing `E006 A33_regime` (`sb26-k03f-submit-a33`).
- **Entered:** Yes (`userHasEntered = True`, `userRank = 0`).
- **Hard Cutoff:** `2027-01-15 17:59 UTC` (Kaggle API deadline; overview states `23:59 UTC`). Team merger deadline: `2027-01-03 23:59 UTC`.
- **Compute Rule:** **Kaggle CPU/GPU kernels only.** Zero local simulator rollouts, building generation, CMA-ES, or neural training.
- **Exploit Policy:** Zero billing exploits (no Round-1 boiler sawtooth, no open Issue `#14` ASHP `180 kW` cap exploit), zero RNG seed `17321` replay, zero weather-to-calendar matching.
- **Final Slot Strategy:** Both slots optimize pure competition metric; diagnostics also log minimum zone temperature (frost exposure) and sensor-noise degradation.

## Live Environment & Verified Simulator State (`k01` + `k01b` v5)
- **PR #2 (energy-balanced hot-water tank):** LIVE (`boiler.py`: `has_energy_balance=true`, `has_apply_heat_draw=true`).
- **PR #3 (airflow-weighted return-air mixing):** LIVE (`simulator_flexible_floor_plan.py`: `has_recirculation_temps=true`, `has_apply_heat_draw=true`).
- **Fresh `pid_water` 30-scenario reference (`8,640` steps, PR #2/#3 live):** **`0.0578715`** (`building_train_1/atlanta_2 = -212.35 / 0.02458`, `fairbanks_1 = -2607.41 / 0.30178`).
- **Exact `config.gin` physics constants (`k01c` + `k01d` v2):** `cv_size_cm=20` (`0.04 m²`/cell), `floor_height_cm=300.0`, `convection_coefficient=19.1`, `interior_cv: k=50.0, rho=1.2, cp=1005.0`, `interior_mass_cv: k=15.0, cp=1000.0, rho∈[10,40]`, `interior_wall_cv_heat_capacity=900.0`, `internal_gain_w_per_m2=10.0`, `standby_fraction=0.2` (`2.0 W/m²`), `occupant_sensible_heat_w=70.0`, `comfort_window=[294.0, 297.0]`, `morning=6, evening=19`, `cooling_cop=3.5`, `ahu.max_air_flow_rate=20.0`, `boiler={V=1.5 m³, heat_rate=0.5 K/min, L=2.0, R=0.5, insul_k=0.067, t=0.06, h=5.6}` (`UA_tank ≈ 6.25 W/K`), `pump_power = flow_m3s * dP_bar * 1e5 / 0.98`.
- **Exact reward normalizers & marginal weights (`k01d` v2):** across all 30 scenarios, `max_electricity_rate = 80,000 W/AHU`, `max_natural_gas_rate = 205,000 W/AHU`, flat cost (`elec=0.01333/kW`, `gas=0.002209/kW`), diurnal grid carbon (`0.00732` at 01:00 to `0.00873` at 15:00) → exact `elec_over_gas_weight = 1.948` at 06:00 (rising to `~2.04` at 15:00).
- **Room-label parity verified (`k01d` v2):** `building_utils.py` uses `cv2.connectedComponents(..., connectivity=4)` in row-major order, matching `extract_floor_components` component counts on all 6 shipped buildings (`39/39, 85/85, 54/54, 79/79, 36/36, 30/30`, `has_label_map=True`). Note: `k04` v1 and `k05` v1 ran *before* the `cfg_dir` `zone_map` fix; only `k06` v1 onward carries real `zone_map`.
- **Heating plant in shipped 30 scenarios:** `boiler=30, ashp=0`.
- **Shipped building generator scale:** `width=318..430`, `height=188..301`, `num_floors=2..4`, `min_room_size=25..35`, `max_room_size=36..51`, `num_ahus=3..9`, `occupants_per_zone=1..2`.
- **Runtime benchmark (without `BLAS=1`):** `k01b` took `9,767 s` (`2h 43m`) for 30 × 8,640-step runs across 4 workers (`~326 s` amortized/run; `building_train_1..5 ~18 min/ep`, `7..8 ~4–5 min/ep`). `k03` gRPC single scenario (`atlanta_2`) took `801 s` (`13.3 min`). **Rule:** cap future CPU kernels to `≤ 40` full 30-day runs and always pin `BLAS/OMP=1` (`98a1131`).
- **Public LB Snapshot (`2026-12-31`):** `#1` `0.00754` · `#2` `0.00760` · `#3` `0.00761` · `#4` `0.00762` · `#5` `0.00762` · `#6` `0.00768` · `#7` `0.00775` · `#11` `0.00834` · `#16` `0.00837`. (`SE ≈ 0.000033`, `2×SE ≈ 0.000066`).

## Frozen Validation Panels (Inside Kaggle CPU Kernels)
| Panel | Scenarios | Horizon | Role | Status |
|---|---:|---:|---|---|
| `Public-30` | `30` (`6×5` shipped) | `8,640` steps | Read-only anchor (never tune) | `pid_water = 0.057872` |
| `OOD-Tune` | `14` rescaled (`seeds 1100+`) | `8,640` steps | Tuning / CMA-ES (`HELD_OUT_TUNE_WEATHERS`) | Ready |
| `OOD-Confirm` | `14` disjoint rescaled (`seeds 2200+`) | `8,640` steps | Frozen promotion gate (`HELD_OUT_CONFIRM_WEATHERS`) | `k04` v1 + `k05` v1 running |
| `Harsh-Cold` | `16` (`4×4` cold/winter) | `8,640` steps | Cold-climate stress gate | `k05` v1 running |

## Verified Kernel & Submission Log
| Date | Kernel / Ref | Hardware | Role | Local / Interactive | Public LB | Sub ID | Status | Notes |
|---|---|---|---|---:|---:|---|---|---|
| `2026-12-27` | `sb26-k01-eda-baseline` v1 | CPU | Simulator PR #2/#3 + schema audit | — | — | — | `COMPLETE` | Verified PR #2/#3 live, `boiler=30/30` |
| `2026-12-27` | `sb26-k01b-sim-inspect` v5 | CPU | Fresh `pid_water` 30-scenario ref | **`0.057872`** | — | — | `COMPLETE` | `9767s`, matches Issue `#12` (`0.0579`) |
| `2026-12-27` | `sb26-k01c-meta-probe` v1 | CPU | `config.gin`, `zone_map.npy`, `BLAS=1` speed | `300st=21.9s` | — | — | `COMPLETE` | Caught `cfg_dir` `zone_map` bug + `1.77×` `BLAS=1` speedup |
| `2026-12-27` | `sb26-k01d-physics-probe` v2 | CPU | `room_dict`, reward rates, `pump.py`, `building_utils.py` | `w_e/w_g=1.948` | — | — | `COMPLETE` | Confirmed `cv2` row-major room match (6/6), `10/2 W/m²` gains |
| `2026-12-27` | `sb26-k01e-weather-stats` v1 | CPU | Exact 30-day window temps for all 48 weather strips | `mpls_1=-8.6C`, `fb_3=-1.7C` | — | — | `COMPLETE` | Found `fb_6`/`mpls_5/6` were summer strips; true winter = `mpls_1/2, fb_3, den_1` |
| `2026-12-27` | `sb26-k03-submit-baseline` v2 | CPU | Step 4 anchor (`A0` clean `HBDPolicy`) | `atlanta_2 = 0.002696` | **`0.00958`** | `60520723` | `COMPLETE` | `6.0×` better than `pid_water` (`0.057872`), `~6h 10m` scorer |
| `2026-12-27` | `sb26-k03b-submit-a3` v1 | CPU | `E002 A3_hbd_full` (+ fixed `holiday_safe_lead`) | `atlanta_2 = 0.002530` | **`0.00923`** | `60540065` | `COMPLETE` | **`-3.65%` (`-0.00035`, `10.6× SE`) vs `E001` `0.00958`!** |
| `2026-12-27` | `sb26-k03c-submit-a12` v1 | CPU | `E003 A12_hwadapt` (`4/0/0` true-winter winner) | `atlanta_2 = 0.002512` | **`0.00922`** | `60565436` | `COMPLETE` | `-0.00001` vs `E002`, `-0.00036` vs `E001` (`0.00958`) |
| `2026-12-29` | `sb26-k03d-submit-a24` v1 | CPU | `E004 A24_k13_full` (`7/0/1`, `-0.66%` full 30-day confirm) | `atlanta_2 = 0.002483` | **`0.00911`** | `60678508` | `COMPLETE` | **`-0.00011` (`-1.19%`) vs `E003 0.00922`, `-0.00047` vs `E001 0.00958`!** |
| `2027-01-01` | `sb26-k03e-submit-a29` v1 | CPU | `E005 A29_k19_rel49` (`7/0/1`, `-0.47%` vs `A24` full 30-day) | `atlanta_2 = 0.002510` | Pending | `60787695` | `PENDING` | Exact `k20+k21` winner (`bm=0.03, rel_c=4.9`), `808s` |
| `2027-01-01` | `sb26-k03f-submit-a33` v1 | CPU | `E006 A33_regime` (`4/4/0`, `-0.11%` vs `A29`, `-1.24%` vs `A20`) | `atlanta_2 = 0.002510` | Pending | `60796745` | `PENDING` | Exact `k25+k26` winner (`EMA climate_regime`), `780s` |
| `2026-12-27` | `sb26-k04-ab-family-a` v1 | CPU | `A0..A3` on `OOD-Confirm` (`56` runs, *no `zone_map`*) | `A3=0.003140` vs `A0=0.003338` (`-5.95%`, `14/0/0`) | — | — | `COMPLETE` | `24176s`, `p_rev=0.0`, `g=0`, `minT=4.3C`; `cap=2` missed Bayes release! |
| `2026-12-27` | `sb26-k05-ab-families` v1 | CPU | `A3` vs `B0` vs `C0` (`90` runs, *no `zone_map`*) | `ood_confirm`: `A3=0.003140`, `B0=0.003140`, `C0=0.003141` (`W=2/14`) | — | — | `ERROR` | Corner-CV `PicklingError` after `ood_confirm` finished |
| `2026-12-27` | `sb26-k06-fast-parity-ab` v1 | CPU | `A0` vs `A3` vs `B1` (`confirm_6`, `18` runs, `BLAS=1`) | `A3<A0` 3/3 (-2.7 to -8.9%); `B1` 0.00194 vs 0.00092 on `fb_6` | — | — | `ERROR` | Corner-CV bug in `ood_c6_4409/4410`; fixed validator + `twin_bias` + `0.90*rc_rmse` gate |
| `2026-12-27` | `sb26-k07-physics-upgrades-ab` v1 | CPU | `A4/A5/A6/B2/C1` on `confirm_6` (`30` runs) | `hw350` `0/4` worse (+0.3 to +4.3%); `B2` `0.00100` vs `B1` `0.00194` (`fb_6`) | — | — | `ERROR` | Corner-CV `4409/4410`; rejected `hw_active=350`; `C1` tied `A5` `3/3` |
| `2026-12-27` | `sb26-k08-safe-parity-ab` v1 | CPU | `A3` vs `A6` vs gated `B3` (`confirm_6`, `18` runs) | `A3=0.003336`, `A6=0.003353` (+0.53%), `B3=0.003385` (+1.49%) | — | — | `COMPLETE` | `8734s`, `topo=1` 6/6, `tw_rmse=0.009-0.034K`; `B3` beat `A3` on `phx_7` (-0.49%); caught `mass_w_per_m2k=5.0` fallback penalty (+1.4% `sg_5`, +1.2% `den_4` w/ `tw_act=0`) |
| `2026-12-27` | `sb26-k09-cap2-and-cold-ab` v1 | CPU | `A3/A7/A8/A9` on `cap2_winter_4` (`16` runs, `/tmp`) | `A7/A8=0.002909` (`2/2/0` vs `A3`); `A9(hw350)=0.002920` (+0.38%) | — | — | `COMPLETE` | `8058s`, weather ranker fell back to `999.0` (need `k01e`) |
| `2026-12-27` | `sb26-k10-hw-and-fdm-ab` v1 | CPU | `hw_active` `314/322/332` + `B4_fdm_322` (`cap2_winter_4`, `16` runs) | `322=0.002907`, `314=0.002910` (wins warm!), `332=0.002910` (wins cold!), `B4=0.002929` | — | — | `COMPLETE` | `7897s`; **HUGE:** `B4` w/ `mass_w=5.0` (`tw=0`) hit **`3.7×` rel** (`21,544` vs `5,827`) & **`-0.46%`** on `atl_4 cap=2`! |
| `2026-12-27` | `sb26-k11-mass-and-fdm-ab` v1 | CPU | `mass_w` `8/12/16` + `B5_fdm_m8` (`confirm_4_k08`, `16` runs) | `M8=0.003781`, `M12=0.003804` (+0.62%), `M16=0.003831` (+1.35%), `B5=0.003781` | — | — | `COMPLETE` | `8272s`; monotonic `mass_w` law (`16->12->8->5` unlocks `cap=2` `dep`: `0->0->547->665`!) |
| `2026-12-27` | `sb26-k12-true-winter-ab` v1 | CPU | `A3/A12/A13/A14` on `true_winter_4` (`16` runs) | `A12=0.009590` (`4/0/0` vs `A3=0.009607`); `A13=+0.91%` (`0/0/4`) | — | — | `COMPLETE` | `8341s`; LB-scale match (`0.0096` vs `0.0092`); caught `-14.9 C` freeze (`sf=403k K`)! |
| `2026-12-27` | `sb26-k13-cmaes-ood-tune` v1 | CPU | Step 6 Family D `SimpleCMAES` (10 params, 9-day `cmaes_tune_4`) | `0.006550` vs `0.006673` (`-1.84%`) | — | — | `COMPLETE` | `25862s`; hit upper bounds on `mass_w=9.91, spread=0.55, d_rate=0.80, g_rate=0.12` |
| `2026-12-27` | `sb26-k14-winter-recovery-ab` v1 | CPU | `A12/lead6/l10_hw348/idle_hold` (`true_winter_4`, `16` runs) | `lead6`: `1/3/0` (`mpls_1 maxD 5.54->3.90K`); `idle_hold=+9.48%` (`0/0/4`) | — | — | `COMPLETE` | `8341s`; keep `lead_max=6.0`, `hw_adaptive_max=338`; reject `idle_hold`! |
| `2026-12-27` | `sb26-k15-lead-and-recirc-ab` v1 | CPU | `A15/lhpk16/lhpk22/exact_recirc` (`true_winter_4`, `16` runs) | `exact_recirc=0.009585` (`4/0/0`, `-0.04%`); `lhpk16/22` lost | — | — | `COMPLETE` | `8375s`; keep `exact_recirc=True`, `lead_hours_per_k=0.11` |
| `2026-12-27` | `sb26-k16-exact-reward-ab` v1 | CPU | `A15/exact_cp/alltemp/rel49` (`true_winter_4`, `16` runs) | `rel49=0.009584` (`3/0/1`, `-0.05%`); `alltemp=+0.17%` | — | — | `COMPLETE` | `7633s`; keep `occ_release_cold=4.9`, reject `alltemp` |
| `2026-12-29` | `sb26-k17-cmaes-confirm-winter` v1 | CPU | Full 30-day confirm of `k13` CMA-ES (`true_winter_4`, `16` runs) | `A24=0.009528` (`4/0/0`, `-0.60%` vs `A20=0.009585`) | — | — | `COMPLETE` | `7653s`; `CI=[-0.000093,-0.000021]`, `g=0`, `fb_3 -1.01%`, `mpls_1 -0.64%` |
| `2026-12-29` | `sb26-k18-cmaes-confirm-mild` v1 | CPU | Full 30-day confirm of `k13` CMA-ES (`confirm_4_k08`, `16` runs) | `A24=0.003746` (`3/0/1`, `-0.82%`); `A26=0.003734` (`4/0/0`, `-1.14%`) | — | — | `COMPLETE` | `7896s`; `den_4 dep 437->1369`, `phx_7 -2.13%`, `fb_6 -2.34%` |
| `2026-12-29` | `sb26-k19-cmaes-r2-ood-tune` v1 | CPU | Round-2 `SimpleCMAES` (8 params, widened bounds, 9-day `cmaes_tune_4`) | `0.006525` vs `0.006551` (`-0.40%`) | — | — | `COMPLETE` | `25324s`; converged 7/8 interior (`spread=0.60, d_rate=0.80, g_rate=0.10, mw=9.16, bm=0.03`) |
| `2027-01-01` | `sb26-k20-r2-confirm-winter` v1 | CPU | Full 30-day confirm of `k19` (`true_winter_4`, `16` runs) | `A29=0.009488` (`3/0/1`, `-0.41%` vs `A24=0.009528`) | — | — | `COMPLETE` | `7800s`; `CI=[-0.000062,-0.000014]`, `bm=0.03` beat `0.06` (`+0.53%`) |
| `2027-01-01` | `sb26-k21-r2-confirm-mild` v1 | CPU | Full 30-day confirm of `k19` (`confirm_4_k08`, `16` runs) | `A29=0.003723` (`4/0/0`, `-0.62%` vs `A24=0.003746`) | — | — | `COMPLETE` | `8694s`; `den_4 -1.16%`, `fb_6 -0.78%`, `phx_7 -0.46%`, `sg_5 -0.44%` |
| `2027-01-01` | `sb26-k22-robustness-audit` v1 | CPU | Key-shuffle + `0.05 K` sensor noise audit of `A24` (`confirm_4_k08`) | `0.004629` vs `0.003746` (`+23.57%`, `g=0`, `dep=0`) | — | — | `COMPLETE` | `2311s`; fail-safe (`0` false releases, `0` crashes), `d_rate=0.8` amplifies noise |
| `2027-01-01` | `sb26-k23-margin-rel-winter` v1 | CPU | `bm 0.03/0.01/0.00`, `msig 2.29/1.5/1.0`, `rel_c 4.9/8.0` (`true_winter_4`) | `A31_rel80=0.009474` (`4/0/0`, `-0.15%`); `bm00=+0.22%` (`0/0/4`) | — | — | `COMPLETE` | `7916s`; cold prefers tighter `bm=0.01, msig=1.5, rel_c=8.0` |
| `2027-01-01` | `sb26-k24-margin-rel-mild` v1 | CPU | Same 4 arms on `confirm_4_k08` (`16` runs) | `A29_base=0.003723` (`4/0/0`); `bm01=+0.36%`, `bm00=+1.92%` (`0/0/4`) | — | — | `COMPLETE` | `8601s`; **100% opposite sign** -> launch `climate_regime` (`k25`/`k26`) |
| `2027-01-01` | `sb26-k25-regime-winter` v1 | CPU | `climate_regime` (`cold={bm:0.01,msig:1.5,rel_c:8}`, `mild={bm:0.03/0.04}`) | `A33=0.009474` (`4/0/0`, `-0.16%` vs `A29=0.009488`) | — | — | `COMPLETE` | `6953s`; `CI=[-0.000020,-0.000008]`, zero losses |
| `2027-01-01` | `sb26-k26-regime-mild` v1 | CPU | Same 3 arms on `confirm_4_k08` (`12` runs) | `A33=0.003723` (`0/4/0`, exact tie); `A34=+0.04%` (`1/0/3`) | — | — | `COMPLETE` | `6763s`; **combined `4/4/0` zero-regression win!** |
