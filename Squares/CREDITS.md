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
- **`jazivxt/boxed-in`** (dataset)
  - Author: `jazivxt`
  - Licence: **Apache 2.0** (compatible; Soft-to-Rigid component MIT)
  - URL: `https://www.kaggle.com/datasets/jazivxt/boxed-in`
- **`alexchilton/squares-in-squares-starter-kit`** (dataset)
  - Author: Alex Chilton
  - Licence: **Apache 2.0** (compatible)
  - URL: `https://www.kaggle.com/datasets/alexchilton/squares-in-squares-starter-kit`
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
- **Topic `772419` Christmas present (`n=341`)**
  - Author: Juhana Kammonen
  - Licence: Public forum post (**FLAG: verify explicit licence before prize submission**)
  - URL: `https://www.kaggle.com/competitions/squares-in-squares/discussion/772419`

## Own Work
- **`n=341`**: `18.9417401024` -> **`18.93679335783928`** (**`-2.678812e-4` total score**!)
  - Method: `sq_engine.transplant(304, up=True)` (Ross Wade `sq_engine.py`, CC BY 4.0) applied to `Nevska`'s `n=304` (from `goodpjw2008` union v312, CC BY 4.0)
  - Kernel: `ganeshbeldar/sis-phase4-cpu-r2` (2026-12-25)
  - Verified: exact official metric `mpmath.iv` (`ok`, `0` rejected); beats public best `18.941740` and Kammonen `772419` (`18.937974`).
