# Santa 2026 Dead Ends & Exhausted Approaches

Log approaches that returned zero or negligible gain so we do not repeat them.

| Date | Approach | Compute | Result | Why It Stalled / Lesson |
| --- | --- | --- | --- | --- |
| 2026-12-29 | `kaggle_round53_gpu_pulir_v35` (local GPU polish on `v35`) | 3,658s GPU | `123586 -> 123586` (0) | Same basin; 39 basins explored, 0 shorter than input. |
| 2026-12-29 | `kaggle_round54_cpu_gcg_v35` (4-thread CPU GCG reheat, 40 jobs x 420s) | 4,464s CPU | `123586 -> 123586` (0) | 16M+ add/remove tries per puzzle without escaping the local optimum. |
| 2026-12-29 | Repeated public-frontier-only warm-start polishing | Multiple hours | 0 to -3 / round | Cannot bridge the 5,496-instruction gap to #1 (118,087). Need fresh global synthesis, better representations, and register/DAG restructuring. |
