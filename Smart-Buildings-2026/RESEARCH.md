# Research Synthesis — NeurIPS 2026 Smart Buildings Challenge

Snapshot date: `2026-12-27`. Sources: competition overview/rules, `smart-buildings-2026/starter-kit` (README, `transfer_policy.py`, PRs `#1/#2/#3/#5`, Issues `#6/#7/#12/#14`), OpenReview SB26 Workshop Round One synthesis (`ge2oYMt92x`) and key papers (`ep8MPN9Ulf`, `no0DAzj2ur`, `7Ccmt0hXsL`, `VbIrlxVNRN`, `eZHStF08K5`), `neelsirivara/neurips2026-smart-buildings` `DEEP_DIVE.md`, `BuddieBear/Smart-Building-Kaggle`, and 12 pulled Round-2 public Kaggle notebooks.

---

## 1. Exact Problem Physics & Mathematical Formulas

### 1.1 Evaluation & Step Reward
- Episode length: $T = 8{,}640$ steps × `5 min` (`300 s`) = **30 days**. Every step scored (no warmup).
- Step reward (always $\le 0$):
  $$r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t$$
  - $p_t \le 0$: occupancy-weighted comfort regret across occupied zones (linear up to `5 K` outside `[T_heat, T_cool]`, quadratic and unbounded beyond `5 K`). Empty zones cost **0**.
  - $c_t \ge 0$: energy cost (electricity + gas) normalized by reference power **per AHU** (`80 kW` electricity, `205 kW` gas per AHU) priced at the same instant.
  - $e_t \ge 0$: carbon emissions normalized by the same per-AHU reference rates.
- Competition score (lower is better):
  $$\text{score} = \frac{1}{|S|}\sum_{s \in S} |\bar{r}_s - 0| = -\frac{1}{|S|}\sum_{s \in S} \bar{r}_s, \qquad \bar{r}_s = \frac{1}{8640}\sum_{t=1}^{8640} r_{s,t}$$

### 1.2 Action & Observation Geometry (Variable Per Building)
For a building with $K$ air handlers (`3..9` in shipped set) and $V$ VAV boxes/zones (`28..85` in shipped set):
- `discrete_action`: `int32`, shape `(K + 1,)` — on/off per AHU + central hot-water pump.
- `continuous_action`: `float32`, shape `(3K + 2 + 2V,)` in `[-1, 1]`, **interleaved** (`[temp_0, pressure_0, recirc_0, temp_1, ...]`, then 2 water-system setpoints, then `2V` zone entries).
- **Critical trap:** `0.0` is the **midpoint** of each normalized range (half-open damper/valve), NOT off. Always populate every slot explicitly via `building_meta_data["temp_indices"]`, `["pressure_indices"]`, `["recirculation_indices"]`, `["water_indices"]`, `["zone_action_indices"]`, and `["ahu_zone_assignments"]`.

### 1.3 Simulator Plant Constants & Key Equations
| Constant / Equation | Value / Formula | Strategic Consequence |
|---|---|---|
| Air heat capacity rate | $C_{\text{air}} = \rho c_p = 1.2 \times 1006 \approx 1207.2\;\text{W/(K}\cdot\text{m}^3/\text{s)}$ | Fast zone air node ($\sim 3620\;\text{J/(m}^2\cdot\text{K)}$ at 3 m ceiling) |
| Coil water heat capacity rate | $4180 \times 1000 \times 0.108 / 3600 = 125.4\;\text{W/K}$ per unit valve at 1 bar | Pump pressure × valve sets coil flow |
| Reheat discharge cap | $T_{\text{dis,max}} = 308.15\;\text{K}\;(35^\circ\text{C})$ | Delivered heat peaks at closed-form airflow; **excess airflow cools cold zones** |
| Recirculation cap | $r \le 0.70$ | At least **30% outdoor air** whenever an AHU runs |
| Minimum damper / pressure | `damper ≥ 0.10`, `P ≥ 200 Pa` (`P_design = 2000 Pa`) | Cannot "close everything" while AHU runs; square-root law $\dot{V} \propto d \sqrt{P/P_{\text{design}}}$ |
| Fan power & efficiency | $\eta_{\text{fan}} = 0.90$, fan power scales $\propto P^{1.5}$ | Static pressure reset is high leverage; cap $P$ during heating-only steps |
| Cooling-only AHU | $T_{\text{sa}} = \min(T_{\text{mix}}, T_{\text{sp}})$, $T_{\text{sp}} \ge 285\;\text{K}$, $\text{COP} = 3.5$ | $T_{\text{sp}}$ is **inert below `-6.8 °C`** (`31.5%` of Fairbanks hours; `3.8%` Denver) |
| Ventilation tax multiplier | $g = 1 + \frac{T_z - T_{\text{mix}}}{T_{\text{dis}} - T_z}$ | At `-26 °C` outside, holding `294 K` gives `g ≈ 2.0` vs `1.2` at `270 K` → **night setback + morning burst beats continuous hold** |
| Occupant sensible load | $Q_{\text{occ}} = 70\;\text{W}$ per occupant (no latent/moisture!) | Dry-bulb economizer is optimal; single departure creates a detectable `70 W` heat-balance dip |
| Electric vs gas exchange | $1\;\text{W}_{\text{elec}} \approx 1.9\text{–}2.1\;\text{W}_{\text{gas}}$ in reward | Exact reward-weighted comparison across fan, chiller, pump, and boiler |
| Normalization distortion | `205 kW` gas & `80 kW` elec **per AHU** | `1 kWh` gas hurts `2.25×` more in a 4-AHU building than a 9-AHU building |
| Time-of-use damping | Denominator priced at the same instant | `25%` price step → only `7.5–8.7%` effective weight change; TOU price shifting failed (`+1.6%` to `+20.8%`) |

### 1.4 Inert Supply-Air Temperature Share (from `transfer_policy.py`)
| Station | Ambient Range | Hours `T_sa` Setpoint Is Inert |
|---|---|---:|
| Singapore | `22.9 to 34.0 °C` | `0.0%` |
| Phoenix | `0.4 to 45.6 °C` | `0.0%` |
| Atlanta | `-3.9 to 35.0 °C` | `0.0%` |
| Denver | `-21.1 to 37.2 °C` | `3.8%` |
| Fairbanks | `-42.0 to 28.9 °C` | `31.5%` |

---

## 2. Simulator Revision, Bug & Exploit Audit

| Item | Date / Status | Effect | Our Policy |
|---|---|---|---|
| **PR #1** — Tracker occupancy query fix | Merged `2026-10-19` | Stopped logging queries from creating phantom occupants / shifting RNG | Live on Kaggle |
| **PR #2** — Energy-balanced hot-water tank | Merged `2026-11-16` (Kaggle data refreshed `2026-11-18`) | Closes Round-1 boiler setpoint sawtooth (which faked `0.0048–0.0068` scores; 20–54% artificial gain) | Live on Kaggle — confirm in `k01` |
| **PR #3** — Airflow-weighted return-air mixing | Merged `2026-11-16` | Eliminates mixing-box negative entropy / artificial heat (`43 kW` on PID) | Live on Kaggle — confirm in `k01` |
| **PR #5** — Floor generator `<20 m²` skip | Merged `2026-11-16` | Skips invalid floor-plan seeds cleanly | Use for OOD generation |
| **Issue #12** — Stale `baseline_returns.json` | Open `2026-12-08` | Shipped `pid_water` `0.0541` vs **`0.0579`** at HEAD (`+43–44%` worse in Fairbanks) | Re-run fresh baselines in `k01` |
| **Issue #14** — `AirSourceHeatPump` `180 kW` billing cap | Open `2026-12-14` | Heat `> 180 kW` delivered free of electrical billing in `air_source_heat_pump.py` | **NEVER exploit.** Audit uncapped `Q_req/COP` before promoting |
| **Kaggle relay metadata key order** | Active Kaggle-only quirk | Dict iteration order lost across gRPC relay → drives wrong AHUs! | Always index by explicit name & natural sort (`_natural`) |
| **`float32` `day_of_week` rounding** | Active | Saturday decodes as `4.999999999` → triggers false weekday morning recovery (`+1.2–1.5%` loss) | `round()` decoded day-of-week before weekend check |
| **1–2 step sensor delay & AHU echo** | Active | Zone temp & head count arrive delayed; AHU sensors echo previous setpoint | Predict forward 1 step with thermal observer; never copy echoed setpoints |
| **US Holiday vs comfort schedule mismatch** | Active (`23/30` train strips contain a holiday) | Occupancy follows US federal holidays; comfort schedule flags do NOT | Sequential head-count empty-morning test (`< 6e-6` false alarm after 1 h empty, `≥36` occ). **Never** match weather dates! |
| **Fixed occupancy RNG seed (`17321`)** | Reported active | Allows replaying future arrivals | **BANNED** (disqualifying / expected to change) |
| **No frost penalty** | Active | Empty zones can drop below `-10 to -25 °C`; `5 °C` frost guard costs `1.8–6.9%` | Pure metric for both slots; log min zone temp for awareness |
| **Gateway terminal step (`8,641` vs `8,640`)** | Noted in Round 1 | One extra step scored | Policy handles arbitrary horizon cleanly |

---

## 3. Literature & Top Public Notebook Synthesis

### 3.1 Live Leaderboard Landscape (`2026-12-26`, Post-PR #2/#3)
- `#1` `Samim Shafayi`: **`0.00761`**
- `#2` `zzzc`: **`0.00784`**
- `#3` `Lululu Huang`: **`0.00791`**
- `#4` `Agents`: **`0.00798`**
- `#5` `Zaman Arnob`: **`0.00803`**
- `#6` `Chris Favre`: **`0.00834`**
- `#7–#30`: `0.00835–0.00845` (tight cluster; Round-2 public lineage climbs from `0.00981 → 0.00953 → 0.00946 → 0.00913 → ~0.0084`)

### 3.2 Key OpenReview Papers (`SB26_Challenge`)
| Paper | Core Idea | Reported Result | Takeaway for Us |
|---|---|---|---|
| **Round-1 Synthesis** (`ge2oYMt92x`) | Meta-analysis of 163 papers | 117 structured beat 25 learned in paired comparisons; energy/carbon = `96–99%` of loss; Fairbanks `~40%`; `04:00–08:00` = `39–50%` of gas | Focus effort on physics, morning recovery, cold climates, and `70 W` departure sensing |
| **The Floor Plan Is the Model** (`no0DAzj2ur`, Sirchabesan) | Assemble FD thermal operator from floor plan metadata, project to ~5 modes/zone, fit 5 envelope constants + 1 film coeff during empty hours (`≤1.3%` error) | `-18.1%` vs tuned rules on 70 unseen scenarios (35 buildings); **`-0.3%` change under PR #2/#3**; `0.00900` Round-1 honest LB | **Top Family B architecture** — potential bridge from `0.0084` toward `0.0076–0.0080` |
| **Seventy Watts** (`7Ccmt0hXsL`, Dolhopolov) | Floor-plan heat balance + online correction (`0.003–0.011 K` RMS) + `70 W` departure attribution | `0 / 2,465,373` released zone-steps occupied across 78 scenarios; drops to baseline at `0.1 K` sensor noise | Confirms `70 W` sensing works sharply in noiseless sim; verify noise guardrails for Slot 2 |
| **Read the Reward, Invert the Plant** (`VbIrlxVNRN`, Çırak) | 3 regimes (float, recover just-in-time, hold cheap band edge) + 12 constants tuned via CMA-ES on held-out buildings | Held-out gains (`-2.8%`, `-6.7%`) matched LB (`-2.7%`, `-6.6%`); `+3.2%` better under PR #2/#3 | **Top Family D template** for leak-free distribution tuning |
| **Scenario Variance & Ranking** (`ep8MPN9Ulf`, Chu Te) | ANOVA on `log(M)` across 374 full 30-day runs | Weather period×building = `68–69%`, building = `20%`, station = `11–12%`; public LB **`SE ≈ 0.000033`** | Ignore LB deltas `< 0.000066`; judge strictly by **paired** comparisons |
| **Critic-Free Pathwise Learning** (`eZHStF08K5`, Aihara & Tsuruoka) | Recurrent GNN actor + critic-free pathwise grads through differentiable surrogate (`0.06%` match to sim) + inference-time allocator | Beat PPO in `508/508` unseen scenarios (Round-1 score confounded by billing logic) | **Optional Family E (Kaggle GPU)** only if strictly energy-balanced |

### 3.3 Key Round-2 Public Notebooks Analyzed
| Notebook | Key Contributions |
|---|---|
| `nmindui/smartbuildingbynmindui` (Apache-2.0) | Clean `HeatBalanceDispatchPolicy` foundation: 2-node air+mass observer, `9×10×4 = 360`-point AHU search, closed-form coil/damper solver, strict `70 W` departure detector |
| `elreyleon/other-init-seeds-might-help` & `alifeofavibecoder` | Regime-switched constants (mild vs cold at `-16 °C` EMA, `4 K` hysteresis), `ZoneHeat` tracker, `FlushHBD` night outdoor-air flushing, `Sanitizer` + `SafePolicy` wrapper |
| `vitorhugobarbedo/start-just-in-time-and-notice-who-left` | Tighter learned-gain clamp `[0.55, 1.80]` (`-2.2%` Atlanta), Bayesian single-seat odds release (`1000:1`) in mild weather, simultaneous multi-departure rule (`3×` gap), per-AHU ramp ending *exactly* at opening time (1 step late = `+10.6%` Atlanta!), skip last command of day, night air flush (`-3.5%` Denver, `-0.9%` Phoenix) |
| `anhtuan299/smart-buildings` (`V4 Fused`) | Near-min hydronic pump pressure (`1.001` safety) + upward `float32` `np.nextafter` quantization guard, continuous Stage-2 cooling/economizer `r*` polish, parallel causally-gated Bounded-RLS Storage-ARX (`arx_err < 0.90 * rc_err`, conditional forgetting), bumpless climate handover, `NaN`-hardened `GuardedPolicy` |
| `BuddieBear/Smart-Building-Kaggle` (`v5_v12_safe`, LB `0.00913`) | Pontryagin back-loaded morning preheat, arrival-cap dual-zero, gain clamp, 36+36 OOD panel & LB-canary design; **explicit negative results** (see below) |
| `jeromeleto/smart-buildings-mpc-dispatch-v6` | Demand-driven hot-water reset (`320 K` active / `314 K` idle) + pump off when no coil used |

---

## 4. Known Negative Results (Do NOT Repeat)
- **End-to-end RL / BC / offline RL / LLMs:** lost to structured physics controllers in paired comparisons (`ge2oYMt92x`). Small residual RL was flat or negative on strong physics bases.
- **Removing slow thermal mass node:** `+62%` to `+94%` worse (`1.78×` on LB).
- **Widening comfort margin (`0.06 → 0.20 K`):** `+1.7%` overall (`+6%` Atlanta).
- **Dividing preheat back-loading by `lead_scale`:** `+0.00002` LB regression (`BuddieBear`).
- **72-hour hot-water hold / precharge / tank cycling after PR #2:** `0%` to `+0.00005–0.00006` LB regression (`ge2oYMt92x`, `BuddieBear`).
- **Price-based / TOU load shifting & morning chiller pre-cooling:** `+1.6%` to `+22.3%` (time-of-use ratio is damped by denominator). Only **free cool outdoor night air** flushing works.
- **Unguarded occupancy release:** `5%` false setbacks turn `-7.2%` gain into `+16.7%` loss (`ge2oYMt92x`); loose release hurt unseen Denver by `+3.6%` (`vitorhugobarbedo`).
- **Short evaluation windows (`2–7 days`):** Sunday start biases weekday/weekend recovery and inflates setback gains up to `5×`. Always gate on **full `8,640` steps (30 days)**.
- **Default `run_floor_generator.py` sizes:** creates `~2.3×` larger floor area per AHU (`10,300` vs `4,200` cells/zone) — gains flip sign on LB unless rescaled to shipped ranges!
- **Tuning on Public-30:** under-predicts Kaggle (`~0.72×`) and over-weights mild/hot climates; building features fingerprint shipped 6 buildings (`AUC = 1.000`).

---

## 5. Anti-Overfitting Protocol (33% Public → 67% Private)
1. **Strict data separation:** `Public-30` is read-only anchor; `OOD-Tune` (rescaled fresh buildings + unused `minneapolis` / held-out strips / optional NOAA 2023 airports) is for tuning; `OOD-Confirm` (disjoint building seeds + disjoint weather strips) and `Harsh-Cold` are frozen gates.
2. **Paired statistics only:** report mean paired diff $\bar{d} = M_A - M_B$, win rate (`W/N`), random-half reversal probability (`20,000` splits), and **building-clustered bootstrap 95% CI**.
3. **Cross-climate check:** inspect Fairbanks, Denver, Atlanta, Phoenix, and Singapore separately — never let one cold outlier mask a hot-climate regression.
4. **Public LB discipline:** ignore LB shifts `< 0.000066` (`2 × SE`). Keep final submission selection anchored to frozen OOD + Harsh-Cold + robustness audits.
5. **Runtime safety:** every submission passes shuffled metadata keys, `NaN` observation checks, First-Law energy ratio `≈ 1.00`, uncapped-ASHP counterfactual check, and `guarded == 0`.
