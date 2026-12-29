# SiClink Mouse Visual Reconstruction BCI — Experiments Log

| Version | Scope | Local CV / Audit | Public LB | Delta vs Prev | Status | Notes |
|---|---|---|---|---|---|---|
| Baseline v1 | All 4 tasks (`30,800` rows) | T1-T3 `100%` match; T3 reh `81.4` OCF; T4 reh M1 `38.0` / M2 `30.5`; SHA-256 `4e0f8f1575cc...` | blocked (1/day cap) | — | `VERIFIED_READY` | Reproduces `moranzavdi` `110.87`; next UTC submit slot opens `2026-12-30 00:00 UTC` |
| Track A v1 (`t3-mbr-gpu-v1`) | Task 2 & 3 uncertain trials | Continuous grayscale diff-OCF MBR vs binary argmax (official CUDA OCF) | pending | pending | `RUNNING_GPU` | `ganeshbeldar/siclink-t3-mbr-gpu-v1`; only modifies buckets with strict `+0.25` OCF gain |
| Track B v1 (`t4-enc-gpu-v1`) | Task 4 (`600` glyphs, 50 pts) | `rc12_ns` + `anscombe` + causal pre-stim `[0-35ms]` denoise + 3-arch ensemble + direct pixel inversion | pending | pending | `QUEUED_GPU` | `kaggle_t4_enc_v1`; waiting for 1 of 2 batch GPU slots to free |
