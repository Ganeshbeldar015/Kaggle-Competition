# SiClink Mouse Visual Reconstruction BCI — Experiments Log

| Version | Scope | Local CV / Audit | Public LB | Delta vs Prev | Status | Notes |
|---|---|---|---|---|---|---|
| Baseline v1 | All 4 tasks (`30,800` rows) | T1-T3 `100%` match; T3 reh `81.4` OCF; T4 reh M1 `38.0` / M2 `30.5`; SHA-256 `4e0f8f1575cc...` | — | — | `VERIFIED_READY` | Reproduces `moranzavdi` `110.87` |
| Track A v2 (`siclink-t3-pixel-mbr-gpu`) | All 4 tasks (`30,800` rows), pixel-OCF MBR on 208 uncertain T3 trials | `est_t3_gain=+0.0009`, `est_lb_delta=+0.0003` over `110.87` base; SHA-256 `7aaca3e96fbe...`; `15,774s` | **`110.87472`** (ref `60710106`) | **`+65.09548`** vs `45.77924` | `COMPLETE` | Submitted `2026-12-30 08:37 UTC` (`0` remaining today) |
| Track B v1 (`siclink-t4-enc-gpu-v1`) | Task 4 (`600` glyphs, 50 pts) | Held-out FEV: `rot` `(0.4533, 0.4776)`, `se_res` `(0.3879, 0.3469)`, `gabor` `(0.4686, 0.4990)`, **ens `(0.5129, 0.5470)`**; raw direct-inv OCF `1.957 / 1.902` | — | — | `COMPLETE` | Proved `+0.044/+0.048` ensemble FEV jump; `se_res` dropped & raw pixel-MSE inversion replaced with Bayesian MBR |
| Track B v2 (`siclink-t4-mbr-gpu-v2`) | Task 4 (`600` glyphs, 50 pts) | 6-model ens FEV **`(0.5248, 0.5651)`**; 55.7k pool MBR CV: M1 **`32.628`** (`t=2.5, nu=0`, `+2.21` vs best img), M2 **`26.571`** (`t=3.5, nu=0`, `+3.45` vs best img); `5,968.5s` | — (held, `< 38.0/30.5`) | — | `COMPLETE` | Missing external CJK font pool + honest `H H^T` error cov; `t4_models_v2.pt` saved for `v3` MBR |
