# Kaggle Competitions

[![Kaggle](https://img.shields.io/badge/Platform-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Compute](https://img.shields.io/badge/Compute-Kaggle%20CPU%20%26%20GPU%20Kernels-4B5563)](https://www.kaggle.com/code)

Source code, exact validators, experiment logs, workflow notebooks, and Kaggle kernel pipelines for optimization and tabular survival competitions. Competition datasets, generated solutions, submission CSVs, kernel outputs, third-party bundles, logs, and credentials are intentionally excluded via [`.gitignore`](.gitignore). For new competitions, start from [`COMPETITION_STARTER.md`](COMPETITION_STARTER.md) to run the reusable 8-step workflow.

## Competitions at a Glance

| Competition | Domain | Current Verified Milestone | Code & Docs |
|---|---|---|---|
| **Santa 2026 — The Elf Calculator** | Register-constrained program synthesis / DAG optimization | Strict local referee, `v1–v4` constructive solvers, **41** Kaggle kernels (up to Round 28), **6** workflow notebooks | [Section below](#santa-2026--the-elf-calculator) |
| **Squares in Squares** | Exact-certified geometric packing (`mpmath.iv`) | Live LB **`22.0472772550`** (`60509434`, `r13`); local verified **`22.04727655313124`** (`r14`, `2026-12-26`) | [Section below](#squares-in-squares) · [`STATE.md`](Squares/STATE.md) · [`RESEARCH.md`](Squares/RESEARCH.md) · [`CREDITS.md`](Squares/CREDITS.md) |
| **Novartis — Breast Cancer Progression Prediction** | Right-censored clinical survival (early PFS, Day 0–99) | Live Public LB **`0.70`** (`60510665`, `v5`); unbiased Nested `5×5` CV **`0.65687`** (`v11`, `2026-12-27`) | [Section below](#novartis--breast-cancer-progression-prediction) · [`PLAN.md`](Novartis-BreastCancer/PLAN.md) · [`STATE.md`](Novartis-BreastCancer/STATE.md) · [`CREDITS.md`](Novartis-BreastCancer/CREDITS.md) |
| **Smart Buildings (NeurIPS 2026)** | Cross-building zero-shot HVAC optimal control (hybrid discrete+continuous) | Research & docs complete; Kaggle CPU/GPU pipeline next (`2026-12-27`) | [`PLAN.md`](Smart-Buildings-2026/PLAN.md) · [`RESEARCH.md`](Smart-Buildings-2026/RESEARCH.md) · [`STATE.md`](Smart-Buildings-2026/STATE.md) · [`CREDITS.md`](Smart-Buildings-2026/CREDITS.md) |

---

## Repository Structure

```text
Kaggle-Competition/
├── .gitignore                              # Excludes data, submissions, outputs, vendor bundles, logs, secrets
├── AGENTS.md                               # Repo-scoped Git commit/push workflow rules
├── COMPETITION_STARTER.md                  # Reusable 8-step Kaggle competition playbook
├── README.md
├── Novartis-BreastCancer/
│   ├── src/                                # Metric, CV, feature engineering, survival models, notebook builders
│   ├── tests/                              # 5 unittest suites (metric, CV leakage, features, models, submission)
│   ├── notebooks/                          # 13 offline Kaggle notebooks (baseline through v11_nested_final)
│   └── PLAN.md, STATE.md, RESEARCH.md, CREDITS.md
├── Santa 2026/
│   ├── src/                                # Referee, DAG, store, baselines, solvers (v1–v4), LNS, recombination
│   ├── tests/                              # 2 unittest suites (DAG cleanup/allocation, strict referee)
│   ├── notebooks/                          # 6 workflow notebooks (step1_baseline .. step6_scale_up)
│   └── kaggle_*/                           # 41 CPU & GPU Kaggle kernel directories (v1–v6, rounds 3–28, steps 4–6)
└── Squares/
    ├── src/                                # Official mpmath.iv metric copy, scoring wrapper, CSV validator
    ├── kernels/                            # 23 Kaggle kernels (Phase 1, 3, and 4 CPU rounds 2–15 + GPU)
    ├── notebooks/                          # 5 standalone Step 1–5 Kaggle notebooks
    └── STATE.md, RESEARCH.md, CREDITS.md, provenance.json
└── Smart-Buildings-2026/
    ├── src/                                # Order-invariant metadata, safety wrapper, HBD/FDM-Twin/MPC policies
    ├── tests/                              # Lightweight pure-NumPy unit tests (zero local simulator compute)
    ├── kernels/                            # Kaggle CPU/GPU kernels (EDA, OOD panel, A/B, CMA-ES, audits)
    ├── notebooks/                          # Offline Kaggle submission notebooks
    └── PLAN.md, RESEARCH.md, STATE.md, CREDITS.md
```

---

## Santa 2026 — The Elf Calculator

Optimize straight-line arithmetic programs under hardware constraints enforced by [`Santa 2026/src/referee.py`](Santa%202026/src/referee.py):
- **Allowed operations:** `+`, `-`, `*`, `/`
- **Registers:** 48 active registers
- **Limits:** `≤ 4,096` instructions per puzzle, value bound `10^18`, `≤ 128 KiB` per submission cell
- **Split:** 1,000 scored puzzles + 200 practice puzzles

### Core Modules (`Santa 2026/src/`)

| Module | Responsibility |
|---|---|
| `referee.py` | Strict validator/referee enforcing op, register, instruction, value, and cell-byte limits |
| `dag.py` | DAG representation, dead-code/duplicate elimination, and 48-register allocation |
| `store.py` | Atomic, verified best-solution store and submission CSV exporter |
| `analyze_data.py` | Exploratory analysis for scored puzzles, practice puzzles, and sample submission |
| `baseline.py` | Guaranteed-valid constructive baseline using shared powers of 2 |
| `exact_tiny.py` | Exact BFS solver for small puzzles (proves optimality when solved) |
| `solver_fast.py` | Active register pool + 1–3 step MITM + Euclidean/ratio/diff decomposition |
| `solver_v2.py` | Cached 1-step pool `P1` with exact leaf-set protection (valid by construction) |
| `solver_v3.py` | Faster search with future-aware register eviction |
| `solver_v4.py` | Target-relation cluster pinning, exact residual search (`P0 ∪ P1`), factor-aware reduction |
| `lns.py` | DAG Large Neighborhood Search (LNS) and exact local rewrites |
| `recombine.py` | DAG pool recombination merging recipes across candidate solutions |
| `run_parallel.py` | Parallel multi-strategy runner with atomic checkpoints and CSV export |

### Tests (`Santa 2026/tests/`)
- `test_dag.py` — DAG cleanup and register allocation tests
- `test_referee.py` — referee validation edge-case tests

### Kaggle Kernels (`Santa 2026/kaggle_*/`, 41 directories)

| Group | Count | Kernels | Hardware | Focus |
|---|---:|---|---|---|
| Diagnostics & C++ Solvers | 7 | `kaggle_diag`, `kaggle_kernel`, `kaggle_kernel_v2`–`v5`, `kaggle_own_v6` | CPU | Diagnostics, standalone C++17 solvers (`v1–v5`), PoolC + Depth4 LNS (`v6`) |
| Polishers | 2 | `kaggle_polisher`, `kaggle_polisher_v2` | CPU | Mega Polish `v1` and Deep LNS `v2` |
| Search & Cascade (R3–R10) | 10 | `kaggle_round3_hyper`, `kaggle_round4_atakan`, `kaggle_round5_sniper`, `kaggle_round6_cobeam`, `kaggle_round7a_fresh`, `kaggle_round7b_nonwall`, `kaggle_round7c_nonwall2`, `kaggle_round8_cascade`, `kaggle_round9_cascade`, `kaggle_round10_cobeam_polish` | CPU | Hyperwalk, sniper, co-beam from scratch, non-wall search, cascade & polish |
| Decomposition (R11–R15) | 5 | `kaggle_round11_gpu_gloria`, `kaggle_round12_gpu_cataluna`, `kaggle_round13_cpu_cataluna`, `kaggle_round14_tw10_freed`, `kaggle_round15_gpu_decomp` | GPU (11, 12, 15) / CPU (13, 14) | GPU basin-hopping/CUDA decomposition and freed-register CPU search |
| Cold Basins & Structural (R16–R23) | 8 | `kaggle_round16_gpu_cold_basins`, `kaggle_round17_cpu_struct_trunk`, `kaggle_round18_cpu_tw10_midlow`, `kaggle_round19_gpu_cosynth_rolling`, `kaggle_round20_cpu_horner_lns2`, `kaggle_round21_cpu_sd2_milp`, `kaggle_round22_cpu_fixed4`, `kaggle_round23_gpu_fixed` | GPU (16, 19, 23) / CPU (17, 18, 20–22) | Disjoint cold basins, `struct_inv`/`trunk_sa_v3`, `triwalk_v10`, `cosynth_gpu`/`rolling_synth_v4`/`hcub_slp_gpu`, `horner_mitm`, `struct_lns_v2`, HiGHS MILP Steiner basins |
| `pulir` & Dual-Splice (R24–R28) | 5 | `kaggle_round24_gpu_pulir`, `kaggle_round25_cpu_dual_splice`, `kaggle_round26_gpu_pulir_gaps`, `kaggle_round27_gpu_pulir_regime_a`, `kaggle_round28_cpu_pulir_splice` | GPU (24, 26, 27) / CPU (25, 28) | GPU NVRTC Bloom `pulir` walks, gap & Regime-A targeting, `long.cpp` dual-trajectory slow-cooling + cut splice feeding `pulir` basins |
| Benchmark, Holdout & Scale-Up | 4 | `kaggle_gpu_swap_bench`, `kaggle_step4_bench`, `kaggle_step5_holdout`, `kaggle_step6_scaleup` | GPU (swap bench) / CPU (steps 4–6) | T4 vs 4-core CPU swap micro-bench, `step4_20` 6-method benchmark, `step5_50` 3-seed holdout, checkpointed 11h30m scale-up |

### Workflow Notebooks (`Santa 2026/notebooks/`)
- `step1_baseline.ipynb`, `step2_research.ipynb`, `step3_data_analysis.ipynb`, `step4_benchmark_methods.ipynb`, `step5_holdout_validation.ipynb`, `step6_scale_up.ipynb`

---

## Squares in Squares

Pack `n = 1 … 1000` unit squares into the smallest bounding square (`Σ (L_n / √n − 1)`, lower is better), strictly certified with interval arithmetic (`mpmath.iv`, zero interior overlap). Per [`Squares/STATE.md`](Squares/STATE.md), all scoring, closure, merging, optimization, and submission generation run on **Kaggle Kernels**.

### Verified Progression

Snapshot date: `2026-12-26` (full log in [`Squares/STATE.md`](Squares/STATE.md) and [`Squares/provenance.json`](Squares/provenance.json)).

| Milestone | Sub ID | Local Verified Score | Live LB | Highlights |
|---|---|---:|---:|---|
| Phase 1 — Grid + exact `n=5` metric test | `60442097` | `28.806684087068227` | `28.8066840870` | Verified exact `mpmath.iv` metric (`0` rejected) and `1e-12` outward margin |
| Phase 3 — Baseline + closures + public merge | `60443325` | `22.05023064533009` | `22.0502306453` | `1000/1000` certified, `500,500` rows, verbatim strings |
| Phase 4 R2 — `transplant(304, up)` → `n=341` | `60444333` | `22.04996276409456` | `22.0499627640` | Own `n=341` win (`-2.678812e-4` total) |
| Phase 4 R6 — `n=341, 999, 978, 903` + merge | `60446360` | `22.04995835832324` | `22.0499583583` | Own wins + CC BY 4.0 merges (`-4.405771e-6`) |
| Phase 4 R9 — Hopper + `FreeComp(MU=0)` | `60455864` | `22.04822549295071` | `22.0482254929` | `-1.081e-4` own work beyond `goodpjw2008` v317 |
| Phase 4 R11 — Hopper weight ablation | — | `22.048107284062997` | *(merged)* | `balanced_sqrt` achieved `337×` stock baseline gain |
| Phase 4 R13 — Non-monotonic SLP + merge | `60509434` | `22.047277255007703` | **`22.0472772550`** | Own SLP wins on `730, 626, 417` (`+8.822e-11`); `-1.075e-5` vs prior LB `60496151` |
| Phase 4 R14 — Scaled all-angle SLP | *(held)* | **`22.04727655313124`** | *(held)* | `+6.017e-9` own gain (`901, 965, 730, 866, 762, 626`); held under `1e-6` submit gate |

Reference LB #1 on `2026-12-26`: `22.0205432099` (gap from live `60509434`: `0.0267340451`).

### Modules, Kernels & Notebooks
- **Core modules (`Squares/src/`):** `official_metric.py` (verbatim `metric/squares-in-squares` evaluator), `score.py`, `validate.py`
- **Kernels (`Squares/kernels/`, 23 directories):**
  - Phase 1 (2, CPU): `phase1_fast`, `phase1_metric_test`
  - Phase 3 (1, CPU): `phase3_baseline`
  - Phase 4 CPU (15): `phase4_cpu_unwelded`, `phase4_cpu_round2`–`phase4_cpu_round15`
  - Phase 4 GPU (5): `phase4_gpu_band`, `phase4_gpu_r2`, `phase4_gpu_lbfgs`, `phase4_gpu_lbfgs_v2`, `phase4_gpu_lbfgs_v3`
- **Workflow notebooks (`Squares/notebooks/`, 5):** `step1_baseline_validator`, `step3_math_analysis`, `step4_method_benchmark`, `step4_gpu_vs_cpu`, `step5_holdout_validation`

---

## Novartis — Breast Cancer Progression Prediction

Predict early progression risk (`Day 0–99` landmark) across `train.csv` + 8 relational clinical sub-tables using **Domain-Stratified Harrell's C-index ↑** (`0.5 × (C(STUDYTYPE=1) + C(STUDYTYPE=2))`). Constraints: **Kaggle Notebooks only**, **Internet OFF**, `≤ 9h` runtime, `3` submissions/day, `2` final slots, deadline `2027-03-18 23:59 UTC`. Full plan in [`Novartis-BreastCancer/PLAN.md`](Novartis-BreastCancer/PLAN.md).

### Verified Progression (`5×5` RepeatedStratifiedKFold, seed=42)

Snapshot date: `2026-12-27` (full log in [`Novartis-BreastCancer/STATE.md`](Novartis-BreastCancer/STATE.md)).

| Milestone / Sub ID | Kaggle Notebook | Mean CV | Pooled OOF | Thin50 | TProxy (680) | Public LB | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Step 4 (fixed alignment) | local `B04_base_all_with_art` | `0.62620` | `0.62907` | — | — | — | Fixed `USUBJID` index alignment bug (`0.59197 → 0.62620`) |
| Step 5 v4 | local `V04_with_cnt` (`RidgeCox`) | `0.64846` | `0.64985` | — | — | — | `PriorMED+PriorSUR+ECOG+VS+counts`, `lean_mode` |
| Sub `60509171` | `novartis-bc-step8-v3-multiview` v2 | `0.65142` | `0.65319` | — | `0.66647` | `0.69` | 8 families × 4 views (`cnt`, `rich`, `meddra`, `clean`) |
| Sub `60509671` | `novartis-bc-submit-slot2-safe` v1 | `0.65005` | `0.65171` | `0.64944` | — | `0.69` | Clean A/B (zero counts/`QS`/`ECG`/`PRAD`/`MedDRA`) |
| `v4` | `novartis-bc-v4-multidomain` v2 | `0.65260` | `0.65408` | — | `0.66523` | — | `ProbitScale` + `fade()` + `PolyPairs` + undated + 5-view |
| **Sub `60510665` (`v5`)** | `novartis-bc-v5-champions` v1 | `0.65456` | `0.65599` | — | `0.66797` | **`0.70`** | `0.40 und_aft_5v + 0.25 und_poly_5v + 0.35 v3_aft_cnt` |
| `v7` / `v8` (rejected) | `novartis-bc-v7-tabpfn-survival`, `novartis-bc-v8-spfn-final` | `0.65424` / `0.65445` | `0.65592` / `0.65600` | — | `0.66827` / `0.66838` | — | Pretrained `TabPFN v2` & `SurvivalPFN v0.1` lowered CV vs `v6` |
| `v9` CPU | `novartis-bc-v9-rkhs-aft` v1 | `0.65569` | `0.65694` | — | `0.67149` | — | Centered RKHS `LandmarkAFT`; missingness flags hurt (`-0.0031`) |
| `v10` CPU | `novartis-bc-v10-dom-rkhs` v1 | **`0.65813`** | **`0.65940`** | — | **`0.67476`** | — | `CORE_UND` (71 cols) `p2_coreu_p_l012=0.65834` (fixed `l2`) |
| **`v11` (final)** | `novartis-bc-v11-nested-final` v1 | **`0.65687`** | **`0.65854`** | **`0.65569`** | **`0.67324`** | *(ready)* | **Unbiased nested inner-4-fold `l2`**; Slot 1 `SLOT1_BALANCED_6FAM` + Slot 2 `PURE_COREU_eq3_aft_p2t_add` (`0.65650`) |

### Modules, Tests & Notebooks
- **Core source (`Novartis-BreastCancer/src/`):** `metric.py` (O(N log N) Fenwick C-index), `cv.py`, `features.py`, `validate_submission.py`, `eda*.py`, `run_step*.py`, notebook builders (`build_*.py`), and `models/` (`cox.py`, `aft.py`, `aft_v2.py`, `cat_surv.py`, `lgb_surv.py`, `xgb_surv.py`, `rf_ipcw.py`, `kernel_cox.py`, `rmst_pseudo.py`, `nn_surv.py`)
- **Tests (`Novartis-BreastCancer/tests/`, 5):** `test_metric.py`, `test_cv_leakage.py`, `test_features_edge_cases.py`, `test_models.py`, `test_submission.py`
- **Notebooks (`Novartis-BreastCancer/notebooks/`, 13 `.ipynb`):** `submit_baseline.ipynb` plus 12 Kaggle notebook bundles (`novartis_step6_7_kaggle`, `novartis_step8_v3_kaggle`, `novartis_submit_slot2_safe`, `novartis_v4_kaggle`, `novartis_v5_kaggle`, `novartis_v6_final`, `novartis_v7_cpu_screen`, `novartis_v7_tabpfn`, `novartis_v8_spfn_final`, `novartis_v9_rkhs_aft`, `novartis_v10_dom_rkhs`, `novartis_v11_nested_final`)

---

## Getting Started

```bash
git clone https://github.com/Ganeshbeldar015/Kaggle-Competition.git
cd Kaggle-Competition
```

### Run Local Unit Tests
```bash
# Santa 2026
cd "Santa 2026"
python -m unittest discover -s tests

# Novartis — Breast Cancer Progression Prediction
cd ../Novartis-BreastCancer
python -m unittest discover -s tests
```

### Push Kaggle Kernels
1. Install and authenticate the Kaggle CLI locally (`kaggle.json` or `KAGGLE_API_TOKEN` — **never commit credentials**).
2. Download competition data only into ignored `data/` folders when local inspection or testing is needed.
3. Push any kernel or notebook directory directly to Kaggle compute:
   ```bash
   kaggle kernels push -p "Santa 2026/kaggle_round28_cpu_pulir_splice"
   kaggle kernels push -p "Squares/kernels/phase4_cpu_round15"
   kaggle kernels push -p "Novartis-BreastCancer/notebooks/novartis_v11_nested_final"
   ```

---

## Data, Artifacts & `.gitignore` Policy

Intentionally excluded locally via [`.gitignore`](.gitignore) and per-project `.gitignore` files:
- **Credentials & secrets:** `.env`, `kaggle.json`, `access_token`, `*.pem`, `*.key`, `*.pfx`, `*.p12`
- **Competition datasets & third-party bundles:** `Santa 2026/{data,vendor,public_pool,public_ref,public_research}/`, `Squares/data/`, `Novartis-BreastCancer/data/`
- **Outputs, models & caches:** `solutions/`, `submissions/`, `outputs/`, `out_*/`, `best/*.csv`, `logs/`, `catboost_info/`, `*.log`, `*.zip`, `*.pt`, `*.cbm`, `__pycache__/`, C++/CUDA/CMake build artifacts

## Credits, Licenses & Workflow

- **Squares in Squares** upstream attributions, exact provenance, and license flags (including `CC BY-SA 4.0` on `prvsiyan/squares-verified-best-of-1105` and `other` on `lucifer19`) are tracked in [`Squares/CREDITS.md`](Squares/CREDITS.md) and [`Squares/provenance.json`](Squares/provenance.json).
- **Novartis** competition disclosures, offline pretrained model references (`v7`/`v8`), custom model implementations, and bug-fix notes are tracked in [`Novartis-BreastCancer/CREDITS.md`](Novartis-BreastCancer/CREDITS.md).
- Repo-scoped section-wise commit and push conventions are documented in [`AGENTS.md`](AGENTS.md).
