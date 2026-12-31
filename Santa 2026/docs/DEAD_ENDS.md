# Santa 2026 Dead Ends & Exhausted Approaches

Log approaches that returned zero or negligible gain so we do not repeat them.

| Date | Approach | Compute | Result | Why It Stalled / Lesson |
| --- | --- | --- | --- | --- |
| 2026-12-29 | `kaggle_round53_gpu_pulir_v35` (local GPU polish on `v35`) | 3,658s GPU | `123586 -> 123586` (0) | Same basin; 39 basins explored, 0 shorter than input. |
| 2026-12-29 | `kaggle_round54_cpu_gcg_v35` (4-thread CPU GCG reheat, 40 jobs x 420s) | 4,464s CPU | `123586 -> 123586` (0) | 16M+ add/remove tries per puzzle without escaping the local optimum. |
| 2026-12-31 | `kaggle_round55_gpu_wide_frontier` (T4 GPU `pulir` on 18 longest 60b puzzles, 180s each) | 3,328s GPU | `123523 -> 123523` (0) | **Kill rule triggered:** 411–457 queries/puzzle produced 0 new basins. Stop warm-start `pulir`/`gcg` polishing on 123,523. |
| 2026-12-31 | Local RTX 3050 A PyTorch `tools/gpu_mitm_5op.py` + `tools/apply_gpu_mitm_wins.py` (top 200 puzzles, `a*b ± r ± s` w/ `D1(S)`) | 217s local GPU | `123523 -> 123523` (0) | 30 raw hits before acyclicity/48-reg check; 0 verified after excluding `bad_nodes` (self/removed deps) and scheduling into 48 regs. |
| 2026-12-31 | `kaggle_round56_cpu_fresh_beam` (single-trajectory greedy 1-op rollout pilot on 5 hardest 50–60b puzzles) | 713.6s CPU | `0/250` solved on all 5 | Greedy 1-step residual heuristic ignores whether quotient `q` is reachable and does no actual beam/MITM search; cannot cover 32 independent 60b targets from scratch. |
| 2026-12-31 | `kaggle_round57_cpu_fresh_jbs_d3rs` (`joint_beam_synth` + `d3_rolling_synth` fresh from-scratch on 12 stratified puzzles, v37 sum=2101) | 1,082.7s CPU | `jbs=14,873` (12/12), `d3rs=5/12` (`rc=1`) | Fresh CPU beam/D3-rolling without GPU Bloom scale-matching falls 6x–9x behind v37 on 33–60b puzzles. Do not scale up directly. |
| 2026-12-31 | `kaggle_round58_gpu_synth_v2_pilot` (`gpu_synth_v2` cold-only on 12 stratified puzzles, T4 GPU, 60s/puz, v37 sum=2101) | 754.4s GPU | `2,761` (12/12, `+660` vs v37) | Strongest cold basin generator so far (+31..+77 ops above v37 in 60s from scratch, emits 3 distinct elites/puz), but not competitive standalone without downstream polishing/crossover. |
| 2026-12-31 | `kaggle_round59_gpu_bmv5_full` (full-mode `bilinear_mitm_v5`, NO `--lean`: K8/K9/K10 + `windowed-d3` ON, 10 GiB Bloom, 45s/puz) | 1,141.0s GPU | `armA(v37)=2,101` (0), `armB(R58)=2,556` (`-205` vs R58) | Full-mode `bmv5` warm-start on `v37` is still 0 gain (basin exhausted). On fresh R58 cold basins it cut `2,761 -> 2,556` (`-205`), bringing disjoint basins to `+22..+57` vs `v37`. |
| 2026-12-29 | Repeated public-frontier-only warm-start polishing | Multiple hours | 0 to -3 / round | Cannot bridge the 5,436-instruction gap to #1 (118,087). Need fresh global synthesis, better representations, and register/DAG restructuring. |
