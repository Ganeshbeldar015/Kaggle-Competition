# Research Survey: Kaggle `squares-in-squares`

Snapshot date: 2026-12-25.

## Live Leaderboard & Frontier Context
- All-grid baseline: ~`28.94` (exact value computed on Kaggle in Phase 1/3)
- Leader (#1, Valentin Nikotin, 2026-12-25): `22.0206152828`
- #2 (Tyler Vigen, 2026-12-25): `22.0206409336`
- #3 (Maika Namuo, 2026-12-25): `22.0207872619`
- Best public notebook (`goodpjw2008/squares-in-squares-hopper-records-lb-22-05023`, v312, 2026-12-25): `22.0502306453`
- Gap from best public to #1: **`~0.0296`** (concentrated in ~260 structured sizes: `k^2+1`, `k^2+2`, `k^2-c`, and stale medium layouts like `n=234, 261, 332, 341, 367, 378, 491, 602, 786, 997`).

## External Repositories & Literature Surveyed
| Source | URL / Ref | Licence | Winner-compatible? | Key takeaway / measured gain | Compute cost |
|---|---|---|---|---|---|
| `jlevy/squares` (The Squares Project) | `github.com/jlevy/squares` | Code: MIT; certs/docs: CC BY 4.0 (some 3P certs keep own license) | Yes (MIT / CC BY 4.0) | Canonical catalog of best-known exact certificates & methods survey (SAT cells, fixed-angle LP, rotational SLP, interval certification) | Low (data reuse) |
| `GeiserX/squares-in-squares` | `github.com/GeiserX/squares-in-squares` | Apache 2.0 + CC BY 4.0 (MUST retain `NOTICE` & credit Sergio Fernández Rubio) | Yes | Rank-29 notes + `floatsafe.py` writer verifying packings survive float64 rounding | Low |
| `Minuii/squares-in-squares` | `github.com/Minuii/squares-in-squares` | Not publicly found (404 / typo / private on search 2026-12-25) | Flagged / unused | Could not locate repo via search; skipped | N/A |
| Erich Friedman, DS7 | *Electr. J. Combin.* DS7 (1998–2009) | Academic reference | Ideas/math free | Classic bounds & exact constructions (`s(5)=2+1/sqrt(2)`, `s(10)`, `s(26)`, `s(29)`, `s(37)`, `s(50)`, etc.), Göbel diagonal blocks | Low |
| Arslanov, Mustafin & Shangitbayev (2021) | `doi.org/10.37236/8586` | Academic paper | Ideas/math free | Tilted constructions beating the grid for `n = m^2 - m`, `m >= 12` | Low |
| `evand/square-packing` (Evan Daniel) | `github.com/evand/square-packing` | MIT | Yes | `fq` exact/fast quenching engine & rational certificate format (`x y tan(theta/2)`) | CPU |
| Ostashev / Nakajima | `ostashev.ai/square-packing/` | Research writeup | Ideas | Structured seeds + GPU soft-to-rigid band search + local polishing + exact checks | GPU |

## Top Kaggle Public Notebooks, Datasets & Discussions
| Asset | Author | Licence | Score / Role | Notes |
|---|---|---|---|---|
| `goodpjw2008/squares-in-squares-hopper-records-lb-22-05023` + dataset `squares-in-squares-union-register-packings` | `goodpjw2008` | Dataset: CC BY 4.0 | **`22.0502306453`** | Union of 338 public files + force-guided LP hopper records (`n=654` jump `25.990086->25.987843` via delete-1 + LP compact + hopper). Contains `submission.csv`, `per_n.csv`, `targets.csv`, `NOTES.md`. |
| `rosswade/growing-packings-code-and-data` | Ross Wade | CC BY 4.0 | `sq_engine.py` + `highspy` wheels | Force-guided LP hopper & compactor (contact-force duals pick loaded squares instead of random moves). Offline `highspy` wheels work with internet disabled! |
| `jonathan1506/joegun-squares-packings` | JoeGun (`jonathan1506`) | Check dataset card | `22.05055` | Fault-line DP, `fq`, stretch, `board.json`, `gaps.json`, `methods.json`. |
| `alessandrodaldossi/a-few-hints-from-1000-square-packings` | Alessandro Daldossi | Kaggle notebook | `22.0502306505` | Describes `stretch` (transfer across sizes), `forge` (tighten reusable modules), `graft` (splice two layouts). |
| `akibshaikh07/squares-in-squares-22-050232-contact-search` | Akib Shaikh | Kaggle notebook | `22.050232` | Contact search improvements on `986, 978, 794, 912`. |
| `prvsiyan/a-square-deal-research-to-verified-packings` | `prvsiyan` | Code: Apache 2.0; note dataset `squares-verified-best-of-1105` is **CC BY-SA 4.0** (**FLAG**) | `22.0652+` | `square_polish.py` contact polish; flag CC BY-SA 4.0 compatibility with winner terms. |
| `sigmaborov/squares-in-squares-certified-contact-polish` | `sigmaborov` | Code: Apache 2.0 | Certified SLP polish | Sparse fixed-angle LP + bounded rotational SLP; verbatim string preservation. |
| `malyshevdanil/squares-in-squares-living-atlas-of-tight-packings` | Malyshev Danil | Kaggle notebook | Atlas + CUDA L-BFGS | Adapted CUDA L-BFGS / SAT continuation / contact LP from `lightningv08` (Apache 2.0). |
| `jazivxt/boxed-in` | `jazivxt` | Apache 2.0 | Major topology breakthroughs | Visual optimizer, soft-to-rigid (MIT license file inside), C++ DP/fault helpers. |
| `alexchilton/squares-in-squares-starter-kit` | Alex Chilton | Apache 2.0 | Fault-line DP starter | Great reference for DP composition & float64 lessons. |
| Discussion `765254` (Contact-Graph Audit) | `qiuqiuh` | Public post | Frontier diagnosis | **CRITICAL**: 557/559 KKT-tight; closed under 2-continent fault-line DP (16,839 gadgets, 0 wins); **Welded-Band Lock freezes 30–71% of tilted squares**; **393/1000 float64 re-normalization trap**. |
| Discussion `772419` (Christmas present `n=341`) | Juhana Kammonen | Public post | `n=341`: `18.937974` | GPU soft-to-rigid band search beat `18.941857` -> `18.938910`, then hopper -> `18.937974`! Proof that GPU band search + hopper STILL beats the public frontier! |
| Discussion `772193` (float64 vs full precision) | Tyler Vigen (#2) | Public post | Precision insight | All-numeric CSVs get cast to float64; text row on `n=1` unlocks 100-char decimals, worth only `~4e-12` total. Prefer clean float64-safe literals. |

## Methods Comparison (What Pays vs What Is Saturated)
| Method | Measured Gain on Current Frontier | Compute Cost | Decision |
|---|---|---|---|
| **All-grid -> Gobel/Friedman -> L-lift + Delete closure** | Massive vs grid (`28.94 -> ~22.x` with merges) | Seconds on Kaggle CPU | **Phase 3 baseline (mandatory)** |
| **Public frontier merge (certified, verbatim strings)** | `28.94 -> 22.05023` | ~2-4 min on Kaggle CPU | **Phase 3 step 6 (credit everything, flag CC BY-SA 4.0)** |
| **Plain 2-continent fault-line DP** | 0 wins on 16,839 gadgets (qiuqiuh) | Hours CPU | **SKIP** (saturated) |
| **Plain welded-band hopper on unchanged sizes** | 0 wins in 2.33M trials (qiuqiuh), <4e-9 (goodpjw2008) | Hours CPU | **SKIP** unless paired with new topology/unwelding |
| **GPU soft-to-rigid band search (Nakajima/Ostashev) + Hopper** | **`-0.00388` on `n=341` TODAY** (Kammonen, `772419`!) | Minutes on Kaggle T4/P100 GPU | **HIGH PRIORITY in Phase 4** |
| **Delete-1 + LP hole-squeeze screen -> top-3 starts -> Hopper** | **`-0.00224` on `n=654`** (goodpjw2008) | ~10 min CPU per target | **HIGH PRIORITY in Phase 4** |
| **Selective dual-force bar unwelding in hopper** | Untested breakthrough idea (qiuqiuh `765254`) | Moderate CPU (`highspy`) | **HIGH PRIORITY in Phase 4** |
| **Zero-margin free-angle Joint-SLP + exact margin contraction** | 4 wins across 559 non-grid sizes (qiuqiuh) + `2.5e-9` sweeps (goodpjw2008) | Fast CPU | **Run as final polish after every discovery** |
| **Co-optimizing tilted `(2,5)` ribbon angle + curved seam (`k^2+1`)** | Potentially `~1e-3+` across `730, 842, 901, 962` | Moderate GPU/CPU | **HIGH PRIORITY in Phase 4** |

## Compatibility Note on Rules (Hard Rule 2)
- `prvsiyan/squares-verified-best-of-1105` (cited upstream in `sigmaborov` and possibly in `goodpjw2008` history) is marked **CC BY-SA 4.0**. Because Kaggle winners must license under **CC BY 4.0** or **Apache 2.0**, `CC BY-SA 4.0` ShareAlike terms are **FLAGGED** as potentially incompatible if claiming a prize directly on that data without host clarification (see open unanswered forum threads `765295`, `772229`).
- For our **own-work** track in Phase 4, any new packing discovered by our own Kaggle GPU/CPU optimizer scripts is cleanly ours (separable from public rows in `provenance.json` and `CREDITS.md`).
