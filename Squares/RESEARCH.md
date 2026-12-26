# Research Survey (Step 2): Kaggle `squares-in-squares`

Updated: 2026-12-26 (verified against live Kaggle frontier & literature).

## Competition & Compute Snapshot (2026-12-26)
- **Score formula**: $\sum_{n=1}^{1000} \left(\frac{L_n}{\sqrt{n}} - 1\right)$, lower is better. Missing/invalid/infeasible puzzles score the plain grid ceiling $L = \lceil\sqrt{n}\rceil$.
- **All-grid baseline**: `28.937669916550586` (verified in Kaggle kernel `sis-phase-1-metric-test`).
- **Live LB #1 (`2026-12-26 08:51 UTC`)**: Valentin Nikotin — `22.0205432099` (#2 `Cats and boxes` `22.0205432100`, #3 Tyler Vigen `22.0205445610`).
- **Our live LB (`60496151`, `2026-12-26 11:02 UTC`)**: `22.0472880056` (gap to #1: `0.0267447957`).
- **Best public notebook (`2026-12-26 11:03 UTC`)**: `goodpjw2008` `22.04729` (CC BY 4.0 dataset).
- **Kaggle rules & limits**: max `10` submissions/day (we keep `>=5` in reserve), `1` final selection, winners must license code & submission under **CC BY 4.0** or **Apache 2.0**.
- **Kaggle Notebook compute limits (free tier, 2026)**: `4` vCPUs, `~29–30 GB` RAM, `~20 GB` disk (`/kaggle/working`), `12h` max continuous session (`Save & Run All`), `T4 x2` GPUs with `~30 GPU hours/week` (resets Saturdays `00:00 UTC`), `20-min` idle timeout in interactive mode.
- **Overlap tolerance**: **strictly zero interior overlap**, verified in `mpmath.iv` escalating `[50, 100, 200, 500]` dps; touching edges allowed, exact floating-point rounding traps rejected (`eps ~ 1e-12..3e-12` outward margin or float64-safe literals required).

## Access / Readability Disclosure
- Readable via Kaggle CLI / API: `metric/squares-in-squares`, `sample_submission.csv` metadata, public datasets/notebooks metadata & outputs, discussion topics `751633, 765254, 765295, 772193, 772229, 772419`.
- **Could NOT open directly**:
  - `github.com/Minuii/squares-in-squares` (not found / 404 / private on search).
  - Raw HTML bodies of Kaggle `Overview / Evaluation / Data / Rules` pages via `kaggle` CLI v2.2.4 (`pages list --content` printed page names `rules, Description, Timeline, Evaluation, data-description, abstract, Prizes` without content); rules/formula/limits were confirmed via web search summaries and `metric/squares-in-squares` exact source code.

## External Literature & GitHub Repositories
| Source | URL / Ref | Licence | Winner-Compatible? | Core Idea & Measured Gain | Runtime / Cost |
|---|---|---|---|---|---|
| Erich Friedman, DS7 | *Electr. J. Combin.* DS7 (`combinatorics.org`) | Academic paper | Ideas/math free | Surveys $s(n)$, Göbel diagonal strips, unavoidable-point optimality proofs (`n=k^2`, plus `2,3,5,7,8,14,15,24,35`; follow-up proofs cited for `6,10,11,13,22,23,33,34`). | Low |
| `jlevy/squares` | `https://github.com/jlevy/squares` | MIT (code) / CC BY 4.0 (certs/docs); 3P certs keep own terms | Yes | Canonical catalog of best-known unit square packings & exact Witness/v2 certificates. | Low (reuse) |
| `GeiserX/squares-in-squares` | `https://github.com/GeiserX/squares-in-squares` | Apache 2.0 / CC BY 4.0 (must retain `NOTICE` & credit Sergio Fernández Rubio) | Yes | Rank-29 research notes + `floatsafe.py` round-trip safe writer. | Low |
| `evand/square-packing` | `https://github.com/evand/square-packing` | MIT | Yes | `fq` fast/exact quenching engine + rational certificate format (`x y tan(theta/2)`). | CPU |
| Arslanov, Mustafin & Shangitbayev (2021) | `doi.org/10.37236/8586` | Academic paper | Ideas/math free | Tilted constructions beating the grid for $n = m^2 - m$, $m \ge 12$. | Low |
| Ostashev / Nakajima | `ostashev.ai/square-packing/` | Research writeup | Ideas | Structured seeds + GPU soft-to-rigid band search + local polishing. | GPU |
| `Minuii/squares-in-squares` | `github.com/Minuii/squares-in-squares` | Unknown (404) | Unused | Could not locate repo publicly. | N/A |

## Top Public Kaggle Notebooks, Datasets & Discussions (2026-12-26)
| Asset | Author | Licence | Score / Role | Core Method & Measured Gain |
|---|---|---|---|---|
| `goodpjw2008/squares-in-squares-union-register-packings` | `goodpjw2008` (+338 upstream) | **CC BY 4.0** (upstream history includes flagged `prvsiyan`/`lucifer19` rows) | **`22.04729`** (v328/v329) | Union of public files + Ross Wade force-guided Hopper + delete-1 + contact polish (`n=654`: `-2.24e-3`; `v317`: `-1.9e-3`; `v325`: `-5.5e-4`). |
| `rosswade/growing-packings-code-and-data` | Ross Wade | **CC BY 4.0** | `sq_engine.py` + `highspy` | Contact-force dual LP `Hopper` + `Compactor` + `transplant` + offline `highspy` cp313 wheels. |
| `nevska/squares-in-squares-explorer-files` | Nevska (Jeoffrey Dewever) | **Apache 2.0** (code/frontier) / **Apache 2.0 or CC BY 4.0** (101 packings) | Clean exact rationals | 101 world-record rational packings (`n=304` unlocked our `transplant->341` `-2.72e-4` win!). |
| `jazivxt/boxed-in` & `boxed-in-sub` | `jazivxt` | **Apache 2.0** (Soft-to-Rigid MIT) | Major topology jumps | `295 (-3.3e-4)`, `966 (-1.1e-4)`, `704 (-6.8e-5)`, `759 (-4.5e-5)`, `553/976/919` (`-1.5e-4` each). |
| `lucifer19/think-select-reclose-snapshots` | Krizso Gergely | **`other` (FLAGGED!)** | Major topology jumps | `341 (-2.9e-4)`, `414 (-2.6e-4)`, `977`, `743`, `637`, `986`. Verify licence before prize claim! |
| `avazaku/977-squares-the-cost-of-fixing-overlaps` | Sargis Khachatryan | Kaggle notebook | Non-monotonic SLP | Follow LP steps through temporary overlap while scoring a separate repaired copy (saves `977, 976, 689, 370, 759`). |
| `jinusun/squares-in-squares-bank-merge-hopper` | `jinusun` | **CC BY 4.0** | Bank merge + Hopper | Fresh improvements on `999, 871, 918, 976, 644, 852`. |
| `alexchilton/squares-in-squares-starter-kit` | Alex Chilton | **Apache 2.0** | Starter + Fault DP | Reference DP composition + curated Apache 2.0 frontier (`806: -6.2e-6` in `r10`). |
| `akibshaikh07/squares-in-squares-22-047288-contact-search` | Akib Shaikh | Kaggle notebook | `22.047288` | Contact search improvements (`976, 977, 637, 743, 966, 903, 912`). |
| `sigmaborov/squares-in-squares-certified-contact-polish` | `sigmaborov` | **Apache 2.0** | Certified SLP | Sparse fixed-angle LP + bounded rotational SLP + verbatim writer. |
| `prvsiyan/squares-verified-best-of-1105` | `prvsiyan` | **CC BY-SA 4.0 (FLAGGED!)** | `687 (-1.8e-4)`, `457`, `743`, `640` | Code Apache 2.0, dataset ShareAlike (incompatible with strict CC BY 4.0 / Apache 2.0 winner terms). |
| `jonathan1506/joegun-squares-packings` | JoeGun | **Unverified (FLAGGED)** | `22.05055` | Fault DP, `fq`, stretch. |
| Discussion `765254` | `qiuqiuh` | Public forum | Contact-graph audit | Welded-band lock freezes 30–83% of tilted squares; 393/1000 float64 re-normalization trap; 2-continent fault DP saturated. |
| Discussion `772419` | Juhana Kammonen | Public forum | `n=341`: `18.937974` | GPU band search + Hopper broke `n=341` (`-0.00388`); verify licence before reusing attachment directly. |
| Discussion `772193` | Tyler Vigen (#2) | Public forum | Precision note | Text row on `n=1` unlocks 100-char decimals (`~4e-12` total gain only). |

## Verified Methods Comparison (Our Own Kaggle Experiments, 2026-12-25–26)
| Method | Measured Gain | Compute Cost | Verdict |
|---|---|---|---|
| Grid -> Göbel/Friedman -> L-lift/delete -> public merge | `28.94 -> 22.04729` | ~14 min CPU | Mandatory baseline |
| `transplant` across fresh donors + `FreeComp(MU=0)` | **`-2.72e-4`** (`304->341`) | 30s–20m CPU | **High EV on fresh donors** |
| Weight-optimized Hopper **`balanced_sqrt`** (`MU=1e-5, alpha=0.5, floor=0.10, max_bar=18`) | **`337×` stock `baseline`** (`-2.45e-6` vs `-7.26e-9`, `4/4` targets, `50%` LP conversion) | 120s/target CPU | **BEST Hopper weights** |
| **`uniform_loose`** (`MU=1e-4, alpha=0.1, floor=0.25, max_bar=16`) | **`296×` stock `baseline`**, `2.3×` faster throughput, `50%` LP conversion | 120s/target CPU | **BEST fast companion to `balanced_sqrt`** |
| `MU=0.0` *inside* Hopper (`mu0_sharp`) | Only `2.2%` LP-to-win conversion (`97.8%` false positives!), `10×` slower | Wastes CPU | **DROP inside Hopper** (keep `MU=0` only in final `FreeComp`) |
| GPU Adam SAT-penalty (R1 f32, R2 f64) | `0` wins (`min_E ~ 2e-5..1.9e-4`) | ~18 min T4 | **DROPPED** |
| GPU batched f64 L-BFGS v1–v3 | `0` wins (`min_E ~ 1.5e-12..1e-3`) | ~6–38 min T4 | **DROPPED** for direct shrink |
| Blind asymmetric transplant / corner-box / `tight_eps < 3e-12` | `0` wins | 20–76 min CPU | **DROPPED** |
| Non-monotonic SLP (`avazaku/977`) | Untested by us yet | Fast CPU | **Testing in Step 4!** |
