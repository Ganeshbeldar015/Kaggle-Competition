# Kaggle Competitions

[![Kaggle](https://img.shields.io/badge/Platform-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Compute](https://img.shields.io/badge/Compute-Kaggle%20CPU%20%26%20GPU%20Kernels-4B5563)](https://www.kaggle.com/code)

Source code, exact validators, research notes, and Kaggle kernel pipelines for optimization competitions. Large datasets, generated solutions, submission CSVs, kernel outputs, third-party bundles, and credentials are intentionally excluded via [`.gitignore`](.gitignore). For any new competition, start from [`COMPETITION_STARTER.md`](COMPETITION_STARTER.md) to build a competition-specific plan following the 8-step workflow.

## Competitions at a Glance

| Competition | Type | Key Highlights | Docs |
|---|---|---|---|
| **Santa 2026 — The Elf Calculator** | Program synthesis / register-constrained DAG optimization | Strict local referee, constructive solvers (`v1–v4`), DAG LNS & recombination, C++/CUDA Kaggle kernels across 15+ experiment rounds | [Section below](#santa-2026--the-elf-calculator) |
| **Squares in Squares** | Exact-certified geometric packing | Exact `mpmath.iv` official metric wrapper, full 1,000-grid baseline, live LB **`22.0499627640`** (beating public frontier `22.0502306453` via own `n=341` win) | [`STATE.md`](Squares/STATE.md) · [`RESEARCH.md`](Squares/RESEARCH.md) · [`CREDITS.md`](Squares/CREDITS.md) |
| **Novartis — Breast Cancer Progression Prediction** | Survival analysis (early PFS, Day 0–99) | Domain-Stratified Harrell's C-index (`STUDYTYPE = 1, 2`), 9 relational clinical tables, offline Kaggle Code Competition pipeline | [`PLAN.md`](Novartis-BreastCancer/PLAN.md) · [`STATE.md`](Novartis-BreastCancer/STATE.md) · [`RESEARCH.md`](Novartis-BreastCancer/RESEARCH.md) |

---

## Repository Structure

```text
Kaggle-Competition/
├── .gitignore                          # Excludes data, submissions, outputs, vendor bundles, logs, secrets
├── AGENTS.md                           # Repo-scoped Git workflow rules
├── COMPETITION_STARTER.md              # Reusable 8-step Kaggle competition playbook
├── README.md
├── Novartis-BreastCancer/              # Early breast cancer PFS survival pipeline (8-step plan)
├── Santa 2026/
│   ├── src/                            # Referee, DAG representation, solvers (v1-v4), LNS, recombination, store
│   ├── tests/                          # Unit tests for DAG cleanup/allocation and strict referee
│   ├── kaggle_diag/                    # Diagnostic kernel
│   ├── kaggle_kernel*/                 # C++17 solver kernels (v1-v5) & PoolC/Depth4 LNS (v6)
│   ├── kaggle_polisher*/               # Mega Polish v1 & Deep LNS v2 kernels
│   └── kaggle_round*/                  # Iterative CPU & GPU search, cascade, and decomposition kernels (rounds 3-15)
└── Squares/
    ├── src/                            # Official metric copy, scoring wrapper, CSV round-trip validator
    ├── kernels/                        # Phase 1, 3, and 4 Kaggle CPU & GPU kernels
    ├── STATE.md                        # Progress log, compute rules, and verified LB scores
    ├── RESEARCH.md                     # Frontier survey, literature review, and method comparison
    ├── CREDITS.md                      # Upstream attributions and license compatibility notes
    └── provenance.json                 # Machine-readable source provenance and own improvements
```

---

## Santa 2026 — The Elf Calculator

Optimize straight-line arithmetic programs under strict hardware limits enforced by [`Santa 2026/src/referee.py`](Santa%202026/src/referee.py):
- **Allowed ops:** `+`, `-`, `*`, `/`
- **Registers:** 48 active registers
- **Limits:** `≤ 4,096` instructions per puzzle, value bound `10^18`, `≤ 128 KiB` per submission cell
- **Dataset split:** 1,000 scored puzzles + 200 practice puzzles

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
| `solver_v2.py` | Cached 1-step pool `P1` with exact leaf-set protection (guaranteed valid by construction) |
| `solver_v3.py` | ~8–10× faster search with future-aware register eviction |
| `solver_v4.py` | Target-relation cluster pinning, exact residual search (`P0 ∪ P1`), and factor-aware reduction |
| `lns.py` | DAG Large Neighborhood Search (LNS) and exact local rewrites |
| `recombine.py` | DAG pool recombination merging recipes across candidate solutions |
| `run_parallel.py` | Parallel multi-strategy runner with atomic checkpoints and CSV export |

### Tests (`Santa 2026/tests/`)
- `test_dag.py` — DAG cleanup and register allocation tests
- `test_referee.py` — referee validation edge-case tests

### Kaggle Kernels (`Santa 2026/kaggle_*/`)

| Group | Kernels | Hardware | Focus |
|---|---|---|---|
| Diagnostics & C++ Solvers | `kaggle_diag`, `kaggle_kernel` (`v1`), `kaggle_kernel_v2`–`v5`, `kaggle_own_v6` | CPU | Diagnostics, standalone C++17 solvers (`v1–v5`), PoolC + Depth4 LNS (`v6`) |
| Polishers | `kaggle_polisher`, `kaggle_polisher_v2` | CPU | Mega Polish `v1` and Deep LNS `v2` |
| Search & Cascade (Rounds 3–10) | `kaggle_round3_hyper`, `kaggle_round4_atakan`, `kaggle_round5_sniper`, `kaggle_round6_cobeam`, `kaggle_round7a_fresh`, `kaggle_round7b_nonwall`, `kaggle_round7c_nonwall2`, `kaggle_round8_cascade`, `kaggle_round9_cascade`, `kaggle_round10_cobeam_polish` | CPU | Hyperwalk, targeted sniper, co-beam from scratch, non-wall search, cascade & polish rounds |
| GPU & CPU Decomposition (Rounds 11–15) | `kaggle_round11_gpu_gloria`, `kaggle_round12_gpu_cataluna`, `kaggle_round13_cpu_cataluna`, `kaggle_round14_tw10_freed`, `kaggle_round15_gpu_decomp` | GPU (11, 12, 15) / CPU (13, 14) | GPU basin-hopping/CUDA decomposition and freed-register CPU search |

---

## Squares in Squares

Pack `n = 1 … 1000` unit squares into the smallest bounding square, certified strictly with interval arithmetic (`mpmath.iv`). All scoring, closure, merging, optimization, and submission generation run on **Kaggle Kernels** (see compute rule in [`Squares/STATE.md`](Squares/STATE.md)).

### Verified Progression

Snapshot date: `2026-12-25` (full details in [`Squares/STATE.md`](Squares/STATE.md) and [`Squares/provenance.json`](Squares/provenance.json)).

| Milestone | Submission ID | Local Verified Score | Live LB Score | Notes |
|---|---:|---:|---:|---|
| Phase 1 — Grid + exact `n=5` metric test | `60442097` | `28.806684087068227` | `28.8066840870` | Verified exact metric (`0` rejected) & float64 outward expansion |
| Phase 3 — Baseline + closures + public merge | `60443325` | `22.05023064533009` | `22.0502306453` | `1000/1000` certified, `500,500` rows, verbatim strings |
| Phase 4 R2 — Own `n=341` improvement | `60444333` | **`22.04996276409456`** | **`22.0499627640`** | `transplant(304, up=True)` improved `n=341` from `18.9417401024` → `18.93679335783928` (`-2.678812e-4` total) |

Reference #1 on 2026-12-25: `22.0206152828` (gap: `0.0293474812`).

### Core Modules (`Squares/src/`)

| Module | Responsibility |
|---|---|
| `official_metric.py` | Verbatim copy of Kaggle's official `metric/squares-in-squares` interval-arithmetic evaluator |
| `score.py` | Wrapper returning per-`n` scores, total score, and rejected instances |
| `validate.py` | Strict submission validator simulating Kaggle's CSV round-trip |

### Kaggle Kernels (`Squares/kernels/`)
- **Phase 1 (CPU):** `phase1_metric_test`, `phase1_fast` — metric certification & `n=5` rounding checks
- **Phase 3 (CPU):** `phase3_baseline` — Grid → exact `n=5` → Göbel/Friedman → L-lift/delete closures → certified public merge
- **Phase 4 (CPU & GPU):** `phase4_cpu_unwelded`, `phase4_gpu_band`, `phase4_cpu_round2`–`round5`+, `phase4_gpu_r2`+ — unwelded hopper, transplant/delete-1 sweeps, and GPU soft-to-rigid / continuation experiments

---

## Getting Started

```bash
git clone https://github.com/Ganeshbeldar015/Kaggle-Competition.git
cd Kaggle-Competition
```

### Running Santa 2026 Tests Locally
```bash
cd "Santa 2026"
python -m unittest discover -s tests
```

### Running Kaggle Kernels
1. Install and authenticate the Kaggle CLI locally (`kaggle.json` or `KAGGLE_API_TOKEN` — **never commit credentials**).
2. Download competition data locally into each project's ignored `data/` directory (only needed for local inspection/testing).
3. Push any kernel directory directly to Kaggle compute:
   ```bash
   kaggle kernels push -p "Squares/kernels/phase4_cpu_round2"
   # or
   kaggle kernels push -p "Santa 2026/kaggle_round15_gpu_decomp"
   ```

---

## Data, Artifacts & `.gitignore` Policy

The following are intentionally kept local and ignored by [`.gitignore`](.gitignore):
- **Credentials & secrets:** `.env`, `kaggle.json`, `access_token`, keys/certificates
- **Competition datasets & third-party bundles:** `Santa 2026/data/`, `vendor/`, `public_pool/`, `public_ref/`, `Squares/data/`
- **Generated outputs & caches:** `solutions/`, `submissions/`, `out_*/`, `best/*.csv`, `logs/`, `*.log`, `*.zip`, `__pycache__/`, C++/CUDA/CMake build artifacts

## Credits & License Notes

External datasets, kernels, repositories, and license flags for **Squares in Squares** (including the `CC BY-SA 4.0` ShareAlike flag on upstream `prvsiyan/squares-verified-best-of-1105` data) are tracked transparently in [`Squares/CREDITS.md`](Squares/CREDITS.md) and [`Squares/provenance.json`](Squares/provenance.json).

For the repo-specific commit/push convention, see [`AGENTS.md`](AGENTS.md).
