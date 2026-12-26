# Credits and Provenance

This file separates **own work** from **public external data and code**, recording source URL, author, and licence for every reused asset.

> **Licence Warning (Hard Rule 2):** Competition winners must licence under **CC BY 4.0** or **Apache 2.0**.
> Any upstream asset carrying **CC BY-SA 4.0** (ShareAlike) or an unverified licence is explicitly **FLAGGED** below.
> Note also open forum threads `765295` and `772229` regarding Rule C.14(a) vs B.6 (unanswered by hosts as of 2026-12-25).

## Official Competition Metric
- Source: `metric/squares-in-squares` (Kaggle)
- Author: Competition hosts
- Usage: Exact feasibility certification and scoring (`src/official_metric.py`)

## Public External Sources (Surveyed / Planned for Reuse)
- **`nevska/squares-in-squares-explorer-files`** (dataset)
  - Author: Nevska (Jeoffrey Dewever)
  - Licence: **Apache 2.0** (code/texts/tables/public frontier); Nevska's 101 packings **Apache 2.0 or CC BY 4.0** (compatible!)
  - URL: `https://www.kaggle.com/datasets/nevska/squares-in-squares-explorer-files`
- **`jinusun/squares-in-squares-bank-merge-hopper`** (dataset)
  - Author: `jinusun`
  - Licence: **CC BY 4.0** (compatible; updated 2026-12-25 11:33 UTC)
  - URL: `https://www.kaggle.com/datasets/jinusun/squares-in-squares-bank-merge-hopper`
- **`goodpjw2008/squares-in-squares-union-register-packings`** (dataset) & notebook `goodpjw2008/squares-in-squares-hopper-records-lb-22-05023`
  - Author: `goodpjw2008` (aggregating 338 public files; full per-n credits inside dataset's `per_n.csv` and `NOTES.md`)
  - Licence: **CC BY 4.0** (compatible). **FLAG:** upstream history includes rows from various public notebooks including `prvsiyan` (see CC BY-SA 4.0 flag below).
  - URL: `https://www.kaggle.com/datasets/goodpjw2008/squares-in-squares-union-register-packings`
- **`rosswade/growing-packings-code-and-data`** (dataset)
  - Author: Ross Wade
  - Licence: **CC BY 4.0** (compatible)
  - Assets: `sq_engine.py` (force-guided LP hopper & compactor), `highspy` offline wheels, `per_puzzle_lb_20261126.csv`
  - URL: `https://www.kaggle.com/datasets/rosswade/growing-packings-code-and-data`
- **`jonathan1506/joegun-squares-packings`** (dataset)
  - Author: JoeGun (`jonathan1506`)
  - Licence: Verify dataset card before prize submission (**FLAG: unverified**)
  - URL: `https://www.kaggle.com/datasets/jonathan1506/joegun-squares-packings`
- **`lucifer19/think-select-reclose-snapshots`** (via `goodpjw2008` union v317)
  - Author: Krizso Gergely (`lucifer19`)
  - Licence: **`other`** on dataset card (**FLAG: verify explicit licence before prize submission!**)
  - URL: `https://www.kaggle.com/datasets/lucifer19/think-select-reclose-snapshots`
- **`jazivxt/boxed-in`** (dataset)
  - Author: `jazivxt`
  - Licence: **Apache 2.0** (compatible; Soft-to-Rigid component MIT)
  - URL: `https://www.kaggle.com/datasets/jazivxt/boxed-in`
- **`alexchilton/squares-in-squares-starter-kit`** (dataset)
  - Author: Alex Chilton
  - Licence: **Apache 2.0** (compatible)
  - URL: `https://www.kaggle.com/datasets/alexchilton/squares-in-squares-starter-kit`
  - Usage: `r12` merged `32` sizes from `best_current.csv` (`+0.00081926`); Step 5 v2 merged `9` sizes across `alexchilton` CSVs / `jinusun` (`+7.817e-8`, verbatim `mpmath.iv` certified).
- **`prvsiyan/a-square-deal-research-to-verified-packings`** & **`prvsiyan/squares-verified-best-of-1105`**
  - Author: `prvsiyan`
  - Licence: Code **Apache 2.0**; dataset `squares-verified-best-of-1105` is **CC BY-SA 4.0** (**FLAG: incompatible ShareAlike for CC BY 4.0 / Apache 2.0 winner terms**)
- **`lightningv08/22-0744554119-contact-qp-cuda-v24-baseline`**
  - Author: Vladislav Lavrentev (`lightningv08`)
  - Licence: **Apache 2.0** (compatible)
- **`jlevy/squares`** (The Squares Project)
  - Author: Joshua Levy & contributors
  - Licence: Code **MIT**; certificates/docs **CC BY 4.0** (some embedded 3P certs carry own licence)
  - URL: `https://github.com/jlevy/squares`
- **`GeiserX/squares-in-squares`**
  - Author: Sergio Fernández Rubio (GeiserX)
  - Licence: **Apache 2.0 / CC BY 4.0** (retain `NOTICE` if any code/layout is copied!)
  - URL: `https://github.com/GeiserX/squares-in-squares`
  - Required credit text: *"Sergio Fernández Rubio (GeiserX), https://github.com/GeiserX/squares-in-squares"*
- **`evand/square-packing`**
  - Author: Evan Daniel
  - Licence: **MIT** (compatible)
  - URL: `https://github.com/evand/square-packing`
- **`avazaku/977-squares-the-cost-of-fixing-overlaps`** & **`avazaku/square-packing-999-squares-108-wide-lp-steps`** (Kaggle notebooks)
  - Author: Sargis Khachatryan (`avazaku`)
  - Licence: Public Kaggle notebook (**FLAG: verify explicit Apache 2.0 / CC BY 4.0 licence if claiming a prize**)
  - Usage: `contact_step`, `clear_contacts`, and `damped_path` non-monotonic dual-copy trust-region SLP adapted in `kernels/phase4_cpu_round13/phase4_cpu_r13.py`.
  - URL: `https://www.kaggle.com/code/avazaku/977-squares-the-cost-of-fixing-overlaps`
- **Topic `772419` Christmas present (`n=341`)**
  - Author: Juhana Kammonen
  - Licence: Public forum post (**FLAG: verify explicit licence before prize submission**)
  - URL: `https://www.kaggle.com/competitions/squares-in-squares/discussion/772419`

## Own Work
- **Phase 4 R14 Scaled All-Angle Non-Monotonic SLP wins (`sis-phase4-cpu-r14`, `+6.017e-9` own delta on `goodpjw2008` `14:51` + `alexchilton` `16:35` + `r13` `22.0472765591`)**:
  - `n=901` (`30^2+1`): `30.503223270692324` (`+3.757e-9`, `P1 a_r006_s24_ad`)
  - `n=965`: `31.547506345064065` (`+2.095e-9`, `P1 a_r006_s24_ad`)
  - `n=730` (`27^2+1`): `27.509202422828963` (`+5.877e-11` P1 + `+4.596e-11` P2 `d_r0015_s36_tilt`)
  - `n=762`: `27.9955847268283` (`+6.468e-12` P1 + `+2.340e-11` P2 `d_r008_s36_all`)
  - `n=866`: `29.8660045494733` (`+2.480e-11`, `P1 a_r006_s24_ad`)
  - `n=626` (`25^2+1`): `25.51168241359438` (`+1.863e-12` P1 + `+2.825e-12` P2 `d_r004_s36_all`)
  - Public merges retained verbatim in `r14`: `goodpjw2008` (`14:51 UTC`, `22.047276559286967`) + `39` from `alexchilton/best_current.csv` (`+5.680e-11`).
- **Phase 4 R13 Non-Monotonic SLP wins (`sis-phase4-cpu-r13`, `+8.822e-11` own delta on `goodpjw2008` `12:35` + `alexchilton`/`jinusun` `22.0472772551`)**:
  - `n=730` (`27^2+1`): `27.509202425658714` (`+7.718e-11`, `a_r006_s20_ad`)
  - `n=626` (`25^2+1`): `25.51168241371169` (`+1.006e-11`, `a_r002_s24+chain2`)
  - `n=417`: `20.893937587950848` (`+9.842e-13`, `t_r002_s30`)
  - Public merges retained verbatim in `r13`: `goodpjw2008` (`12:35 UTC`, `22.047277255097114`), `7` from `alexchilton/best_current.csv`, `1` from `jinusun` (`+1.190e-12`).
- **Phase 4 R11 Weight Optimization wins (`sis-phase4-cpu-r11`, `balanced_sqrt` `337×` baseline, `-2.56277e-6` own delta on `r10`)**:
  - `n=689`: `26.7419792521 -> 26.7419172009` (`-2.364e-6`)
  - `n=806`: `28.8407545215 -> 28.8407522857` (`-7.873e-8`)
  - `n=977`: `31.7348319563 -> 31.7348298200` (`-6.835e-8`)
  - `n=414`: `20.8320082040 -> 20.8320076878` (`-2.537e-8`)
  - `n=853`: `29.6955014468 -> 29.6955009965` (`-1.542e-8`)
  - `n=976`: `31.7172333911 -> 31.7172330502` (`-1.091e-8`)
- **Phase 4 R10 Hopper + FreeComp(`MU=0`) wins on top of `goodpjw2008` `22.04812` / `alexchilton` / `jinusun` (`sis-phase4-cpu-r10`, `-1.43613e-5` own delta!)**:
  - `n=689`: `26.7423253420 -> 26.741979252088623` (`-1.3185e-5`)
  - `n=806`: `28.8407668990 -> 28.840754521456628` (`-4.360e-7`)
  - `n=977`: `31.7348451978 -> 31.73483195634688` (`-4.236e-7`)
  - `n=976`: `31.7172410119 -> 31.71723339112477` (`-2.439e-7`)
  - `n=414`: `20.8320093871 -> 20.832008204007952` (`-5.815e-8`)
  - `n=853`: `29.6955018739 -> 29.69550144683984` (`-1.462e-8`)
  - Public merges retained verbatim in `r10` (CC BY 4.0 / Apache 2.0): `goodpjw2008` `22.04812` (16 sizes), `alexchilton/squares-in-squares-starter-kit` (9 sizes), `jinusun/squares-in-squares-bank-merge-hopper` (2 sizes).
- **Phase 4 R9 Hopper + FreeComp(`MU=0`) wins on top of `goodpjw2008` v317 (`sis-phase4-cpu-r9`, `-1.08065e-4` own delta!)**:
  - `n=414`: `20.8338422604 -> 20.83211632134229` (`-8.483e-5`)
  - `n=977`: `31.7352734500 -> 31.73491108150943` (`-1.159e-5`)
  - `n=637`: `25.7426369570 -> 25.74243567299441` (`-7.975e-6`)
  - `n=743`: `27.7484334177 -> 27.74835167789536` (`-2.999e-6`)
  - `n=341`: `18.9364499853 -> 18.936439766415425` (`-5.534e-7`, `0.000004` from WR `18.936436`!)
  - `n=919`: `30.7817311206 -> 30.781728205153836` (`-9.617e-8`)
  - `n=553`: `23.9579489884 -> 23.957948440686543` (`-2.329e-8`)
  - `n=857`: `29.7525783737 -> 29.75257836786005` (`-2.002e-10`)
  - Upstream note: these 8 base geometries came from `goodpjw2008` v317 (CC BY 4.0); `341, 414, 977, 743, 637` originated in `lucifer19` (**FLAG: dataset card `other`**) and `919, 553, 857` in `jazivxt` (Apache 2.0).
- **`n=341`**: `18.9417401024` -> `18.93679335783928` (`sis-phase4-cpu-r2`, `-2.678812e-4`) -> **`18.93671237532772`** (`sis-phase4-cpu-r6`, **`-4.385e-6` more**, total **`-2.72266e-4`**!)
  - Method: `sq_engine.transplant(304, up=True)` + `FreeComp(MU=0)` (Ross Wade `sq_engine.py`, CC BY 4.0) applied to `Nevska`'s `n=304` (from `goodpjw2008` union v312, CC BY 4.0)
  - Verified: exact official metric `mpmath.iv` (`ok`, `0` rejected); beats public best `18.941740` and Kammonen `772419` (`18.937974`); `0.000276` from WR `18.936436`.
- **`n=999`**, **`n=978`**, **`n=903`** (`sis-phase4-cpu-r6`, `fresh_hopper`):
  - `n=999`: `31.9924293015 -> 31.992428863610968` (`+1.385e-8` own gain over `jinusun` CC BY 4.0)
  - `n=978`: `31.7437958991 -> 31.743795810644546` (`+2.829e-9` own gain over `goodpjw2008` CC BY 4.0)
  - `n=903`: `30.5316924710 -> 30.531692470466776` (`+1.610e-11` own gain over `goodpjw2008` CC BY 4.0)
  - Note: `r6` also merged public rows on `n=912` (`goodpjw2008`, `+6.21e-11`) and `n=852` (`jinusun`, `+6.37e-13`), both CC BY 4.0.
