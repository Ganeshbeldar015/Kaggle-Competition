# Smart Buildings Competition (NeurIPS 2026) — 8-Step Plan

Copied and adapted from [`COMPETITION_STARTER.md`](../COMPETITION_STARTER.md). Full research synthesis lives in [`RESEARCH.md`](RESEARCH.md); live run/submission tracking lives in [`STATE.md`](STATE.md); upstream licenses and attributions live in [`CREDITS.md`](CREDITS.md).

---

## Competition Brief

| Field | Value |
|---|---|
| Competition Name | NeurIPS 2026 Smart Buildings Competition (`University of Washington - SMART Buildings`) |
| URL / Slug | `https://www.kaggle.com/competitions/neurips-2026-smart-buildings` (`neurips-2026-smart-buildings`) |
| Problem Type | Cross-building zero-shot HVAC optimal control (hybrid discrete + continuous, variable-dimension MDP) |
| Entry / Team Merger | `2027-01-03 23:59 UTC` (already entered: `userHasEntered = True`) |
| Final Deadline (UTC) | **Hard cutoff: `2027-01-15 17:59 UTC`** (Kaggle API value; overview page notes `23:59 UTC` — lock 12h+ early) |
| Evaluation Metric & Direction | Mean absolute error vs `0` of per-scenario mean per-step reward: $\text{score} = \frac{1}{|S|}\sum_{s\in S} |\bar{r}_s| = -\frac{1}{|S|}\sum_{s\in S}\bar{r}_s$, **↓ lower is better** |
| Step Reward | $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$ ($p_t$: occupancy-weighted comfort regret, linear `≤ 5 K`, quadratic unbounded `> 5 K`; $c_t$: normalized electricity+gas cost; $e_t$: normalized carbon) |
| Train → Test Split Mechanism | `6` shipped buildings × `5` stations (`30` scenarios, `8,640` steps = 30 days) → `6` unseen buildings × `5` unseen weather stations (`30` scenarios, deterministic, ~33% public / ~67% private) |
| Submission Format | Kaggle Notebook serving `smart_buildings_inference_server` (`Policy` subclass with `__init__(building_meta_data, action_spec)` and `get_action(obs) -> {"continuous_action": float32[3K+2+2V], "discrete_action": int32[K+1]}`) |
| Constraints & Rules | Notebooks only, CPU/GPU `≤ 9h`, **Internet OFF**, `5` submissions/day, `2` final slots, max team `5`, winner license `CC-BY 4.0`, data `CC-BY-NC-SA 4.0`, free public external data allowed |
| Compute Plan | **Kaggle CPU/GPU kernels only.** Zero local simulator rollouts, OOD building generation, CMA-ES, or neural training on user PC. |
| Fair-Play Policy | **No exploits:** no Round-1 boiler sawtooth (fixed in PR #2), no open Issue `#14` ASHP 180 kW billing cap exploit, no occupancy RNG seed `17321` replay, no weather-to-calendar holiday lookup. |

---

## Control / Optimization Mapping

| Workflow Step | Control Equivalent in Smart Buildings |
|---|---|
| Step 3 (Local Validation) | Disjoint **30-day (`8,640`-step)** rescaled unseen OOD panels on Kaggle CPU + First-Law conservation ledger + shuffled-metadata & sensor-noise audits |
| Step 4 (Baseline) | Verified `smart_buildings_inference_server` submission of Family A clean baseline (`guarded == 0`) + fresh `pid_water` / `fixed_setpoint` reference on live PR #2/#3 simulator |
| Step 5 (Feature / Physics Engineering) | Order-invariant metadata parsing, `float32` `day_of_week` fix, delay-compensated 2-node air+mass observer, exact coil/damper/pump physics, optimal start, holiday detector, night flush, strict 70 W departure release |
| Step 6 (Model / Controller Exploration) | Diverse families: **A** Heat-Balance Dispatch (`HBD`), **B** Floor-Plan Finite-Difference Reduced-Order Twin (`FDM Twin`), **C** Multi-Step Receding-Horizon MPC + Gated Storage-ARX, **D** OOD-only CMA-ES distribution tuning, **E** *(optional GPU)* Differentiable-Twin pathwise refinement |
| Step 7 (Ensembling / Arbitration) | Physics-consistent supervisory switching / observer-error-gated arbitration & bumpless state handover (never naive action averaging) |
| Step 8 (Post-Processing & Selection) | Quantization guard (`np.nextafter`), `Sanitizer`/`GuardedPolicy`, noise/key-shuffle/uncapped-ASHP stress tests, lock 2 final pure-metric slots |

---

## The 8-Step Workflow

### 1. Problem and Metric Analysis
- [x] Read overview, evaluation metric, rules, starter-kit PRs `#1/#2/#3/#5`, and open Issues `#6/#7/#12/#14`.
- [x] Document exact reward formula, normalization (`205 kW` gas / `80 kW` electricity per AHU), optimization direction (↓), and deterministic rollout semantics.
- [x] Verify split risk: ~33% public / ~67% private; `SE ≈ 0.000033` (differences `< 0.000066` are noise/ties); weather period × building drives `68–69%` of `log(M)` variance.
- [x] Note all rules & anti-exploit boundaries (`CC-BY 4.0` winner license, no Issue `#14` exploit, no seed `17321` replay, no calendar matching).
- **Gate to Step 2:** Passed. Exact metric, constraints, and live simulator state documented in [`RESEARCH.md`](RESEARCH.md).

### 2. Exploratory Data Analysis (EDA — Kaggle CPU `k01_eda_baseline`)
- [ ] Verify live Kaggle dataset timestamp (`2026-11-18`) and confirm PR #2 (`energy_balance=True`) and PR #3 (`_recirculation_temps`) are active.
- [ ] Inspect `building_meta_data` schema, exact field names, `ahu_zone_assignments`, `zone_action_indices`, `water_indices`, `floor_plan`, occupancy/schedule flags, and Kaggle relay serialization behavior.
- [ ] Re-run `fixed_setpoint`, `pid`, `pid_water` on the live PR #2/#3 simulator (replacing stale `baseline_returns.json` from Issue `#12`).
- [ ] Profile ASHP vs Boiler prevalence across shipped buildings/scenarios and verify First-Law billed-vs-delivered energy ratio.
- [ ] Profile zone areas, room counts (`V=28..85`), AHU counts (`K=3..9`), and floor-area-per-AHU distribution so our OOD generator matches competition scale (avoiding the `2.3×` default generator trap).
- **Gate to Step 3:** Simulator revision, metadata contract, fresh baselines, and building scale ranges are logged in [`STATE.md`](STATE.md).

### 3. Local (Kaggle-CPU) Validation Setup (`k02_ood_panel`)
- [ ] Build **strictly disjoint** 30-day (`8,640`-step) evaluation tiers on Kaggle CPU (saved privately on Kaggle, never committed to git):
  - **`Public-30` (anchor only, never tune):** the 30 shipped training scenarios (`6 buildings × 5 stations`).
  - **`OOD-Tune` (24 scenarios):** rescaled fresh generated buildings (`K=3..9`, `V=28..85`, matching shipped area/AHU distribution) × held-out weather strips (incl. unused `minneapolis` + extra strips from kit stations; later optional NOAA 2023 airports).
  - **`OOD-Confirm` (24–30 frozen scenarios):** completely disjoint building seeds AND weather strips, untouched during tuning/design.
  - **`Harsh-Cold` (12+ scenarios):** cold Fairbanks/Minneapolis/winter strips (cold weather drives `~40%` of total loss).
- [ ] Enforce **full `8,640`-step episodes** for every promotion gate (short `2–7` day Sunday-start runs only for crash smoke tests!).
- [ ] Implement paired stats (`d_i = M_A - M_B`, win count, random-half reversal probability, building-clustered bootstrap 95% CI), First-Law energy ledger, frost/min-temp monitor, and `guarded == 0` check.
- **Gate to Step 4:** Frozen OOD panel generated on Kaggle and verified with reproducible baseline scores.

### 4. Fast End-to-End Baseline (`k03_submit_baseline`)
- [ ] Ship clean Family A baseline (`HeatBalanceDispatchPolicy` with `metadata.py` + `safety.py`, `guarded == 0`) via `smart_buildings_inference_server`.
- [ ] Verify Kaggle submission succeeds (`Internet OFF`, zero gateway errors, `guarded == 0`) and record live Public LB anchor in [`STATE.md`](STATE.md).
- **Gate to Step 5:** End-to-end submission pipeline is proven on live Kaggle scorer.

### 5. Iterative Physics & Feature Engineering (Family A Ablations)
Work one isolated hypothesis per Kaggle paired A/B run (keep only if `OOD-Confirm` + `Harsh-Cold` improve without hurting hot climates disproportionately):
- [ ] **A1 — Foundations:** `float32` `day_of_week` rounding fix (Saturday bug), natural-key metadata indexing, delay compensation, tightened gain clamps `[0.55, 1.80]`.
- [ ] **A2 — Plant & Pump Precision:** `308.15 K` reheat cap peak-airflow limit, near-min hydronic pump pressure (`1.001` safety + `np.nextafter` upward float32 guard), heating-only AHU static pressure cap.
- [ ] **A3 — Continuous Stage-2 Cooling & Economizer:** continuous SAT refinement (`±0.75, ±1.5 K`), exact continuous economizer recirculation `r*`, zero-chiller economizer sweep.
- [ ] **A4 — Just-In-Time Optimal Start & End-of-Day:** per-AHU adaptive ramp ending *exactly* at opening time, back-loaded preheat test, skip final step of occupied day.
- [ ] **A5 — Holiday Detection:** sequential head-count empty-morning detector (no calendar lookup).
- [ ] **A6 — Climate-Aware Night Flushing:** cool outdoor-air mass pre-cool before working days when fan cost < chiller savings (never near heating).
- [ ] **A7 — Occupancy Departure Release:** strict `70 W` single-departure tracker + mild-weather single-seat Bayesian odds release (`≥ 1000:1`, released zones stop voting, multi-seat caution, disable on anomaly).
- **Gate to Step 6:** Clean Family A beats baseline across climates on frozen `OOD-Confirm` and `Harsh-Cold` with First-Law ratio `≈ 1.00` and `guarded == 0`.

### 6. Diverse Controller Families (Break Past `0.0084` → `0.0076–0.0080` Legitimately)
- [ ] **Family B — Floor-Plan Finite-Difference Reduced-Order Twin (`policy_fdm_twin.py`):** reconstruct FD operator from floor-plan metadata, project to ~4–6 modes/zone, fit 5 envelope constants + 1 film coefficient during empty hours (`≤ 1.3%` error target), noise-aware acceptance test falling back to Family A. Drives exact residual `70 W` occupancy sensing + multi-step morning/night planning.
- [ ] **Family C — Receding-Horizon MPC + Causally-Gated Storage-ARX (`policy_mpc_arx.py`):** parallel 6-feature bounded-RLS Storage-ARX (`arx_err < 0.90 * rc_err`, conditional forgetting) + multi-step morning recovery trajectory optimizer including pump + fan + coil + ventilation tax.
- [ ] **Family D — OOD-Only Distribution-Robust CMA-ES:** tune ~12–20 interpretable constants strictly on `OOD-Tune` (+ optional public 2023 NOAA ISD airports); evaluate once on frozen `OOD-Confirm` & `Harsh-Cold`. Accept only if CIs hold across climates.
- [ ] **Family E *(optional Kaggle GPU stretch)*:** differentiable reduced-order twin + pathwise gradient optimization / small permutation-invariant residual actor, strictly energy-balanced with zero billing exploits.
- **Gate to Step 7:** Multiple distinct families benchmarked head-to-head on identical frozen 30-day panels.

### 7. Physics-Consistent Hybrid / Arbitration
- [ ] Never average raw actions (breaks discrete on/off + coupled VAV physics).
- [ ] Test **certified observer/controller arbitration**: e.g., `FDM Twin` when empty-hour fit certificate passes → bumpless handover to `HBD`/`ARX`, plus candidate-level cost arbitration on the exact same physical objective.
- [ ] Verify hybrid beats best single family across frozen `OOD-Confirm` & `Harsh-Cold` (not just one weather station).
- **Gate to Step 8:** Best single vs best hybrid CV/OOD gain confirmed with paired bootstrap CI.

### 8. Robustness Audit & Final Two Submissions
- [ ] **Shuffled metadata keys test** (simulates Kaggle relay key reordering).
- [ ] **Sensor noise perturbation test** (`0.01 K`, `0.05 K`, `0.10 K` Gaussian noise on zone temp) to quantify brittle vs robust controllers for Slot 2.
- [ ] **First-Law energy conservation & uncapped-ASHP counterfactual check** (confirms zero dependence on Issue `#14` or any unbilled energy).
- [ ] **Extreme geometry test** (`K=3` small vs `K=9` large vs default-generator oversized building).
- [ ] **Lock two final pure-metric submissions before `2027-01-15 05:59 UTC`:**
  1. **Slot 1 — Best OOD-Confirmed:** strongest paired score across `OOD-Confirm` + `Harsh-Cold` (likely `FDM Twin` + tuned dispatch/hybrid).
  2. **Slot 2 — Most Robust / Diverse:** lower sensitivity to sensor noise, building-scale shifts, and potential simulator patches (conservative `HBD` / fallback-hardened hybrid).

---

## Tracking Tables

### Experiment Log

| Exp ID | Step | Hypothesis / Change | Family / Kernel | Public-30 | OOD-Confirm | Harsh-Cold | Δ vs Best (OOD) | Public LB | Keep? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|:---:|---|
| E000 | 2 | Fresh `pid_water` reference (PR #2/#3 live) | `k01_eda_baseline` | — | — | — | — | — | Ref | Re-run at live HEAD (Issue `#12`) |
| E001 | 4 | Family A clean baseline submission | `k03_submit_baseline` | — | — | — | — | — | Pending | Pipeline anchor |

### Model / Controller Registry

| ID | Family | Key Mechanism | OOD-Confirm | Harsh-Cold | Public-30 | Min Temp (°C) | Guarded | Kernel / Version |
|---|---|---|---:|---:|---:|---:|---:|---|
| A0 | HBD Base | 2-node air+mass, dispatch grid, strict 70 W occ, safety wrapper | — | — | — | — | — | — |
| B0 | FDM Twin | Floor-plan FD reduced-order twin, 6-param online ID | — | — | — | — | — | — |
| C0 | MPC + ARX | Multi-step morning MPC + gated Storage-ARX | — | — | — | — | — | — |
| D0 | CMA-ES | OOD-Tune distribution-robust constants | — | — | — | — | — | — |

### Final Two Submissions

| Slot | Submission ID | Pipeline / Policy | OOD-Confirm | Harsh-Cold | Public LB | Selection Rationale |
|---|---|---|---:|---:|---:|---|
| 1 — Best OOD | — | — | — | — | — | Strongest frozen OOD + Harsh-Cold paired score |
| 2 — Most Robust | — | — | — | — | — | Lower noise/shift variance, clean independent fallback |
