# Santa 2026 Leaderboard Log

All scores are exact total instruction counts across the 1,000 puzzles in `data/puzzles.csv` (lower is better).

## Initial Verified Snapshot (2026-12-31)
- **Active teams:** 8,283
- **Our rank:** 1,846
- **Our best submission:** `submission_merge_v36.csv` = **123,583** (ref `60665142`, submitted 2026-12-29 12:31 UTC)
- **Public frontier (Dec 31 kernels):** **123,526** (`ozertuu`, `siemmebrahtu`, `goodpjw2008`, `sefacicek46`, `katsudonchan`, `gamerdsinghvi`)
- **Gap to public frontier:** +57 instructions
- **Gap to #1:** +5,496 instructions

### Top 20 Teams (2026-12-31)
| Rank | Team | Submission Date (UTC) | Score |
| ---: | --- | --- | ---: |
| 1 | Cong Lu | 2026-12-29 12:29 | 118,087 |
| 2 | Isaiah @ Tufa Labs | 2026-12-29 12:27 | 118,088 |
| 3 | KaizaburoChubachi | 2026-12-31 04:00 | 119,000 |
| 4 | Yash & Aneesh & PJ & Sato | 2026-12-31 03:42 | 119,026 |
| 5 | wata | 2026-12-23 00:51 | 119,117 |
| 6 | 67 | 2026-12-29 05:21 | 119,136 |
| 7 | fshindo | 2026-12-30 03:54 | 119,409 |
| 8 | yicheng guang | 2026-12-30 19:22 | 119,684 |
| 9 | Smart Santa | 2026-12-30 19:21 | 119,851 |
| 10 | racket | 2026-12-30 12:20 | 119,858 |
| 11 | Los Santas | 2026-12-31 06:05 | 119,992 |
| 12 | Ilmari Vahteristo | 2026-12-30 23:16 | 120,050 |
| 13 | Roberto Manea | 2026-12-25 23:19 | 120,130 |
| 14 | Ushimaru | 2026-12-30 15:31 | 120,192 |
| 15 | Tao He | 2026-12-25 11:47 | 120,200 |
| 16 | Elias & Luis & Steven & Egor | 2026-12-28 18:53 | 120,200 |
| 17 | thoth | 2026-12-25 22:10 | 120,288 |
| 18 | Rauru | 2026-12-24 15:24 | 120,313 |
| 19 | Give Us Emerald Medals Team | 2026-12-23 03:13 | 120,324 |
| 20 | Santa's TOY | 2026-12-31 05:10 | 120,329 |

## Automated Monitor Snapshots
| UTC Timestamp | #1 Score | #10 Score | #20 Score | Public Frontier | Our Best | Gap to #1 | Note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-31T06:25:00Z | 118087 | 119858 | 120329 | 123526 | 123583 | 5496 | initial baseline |
| 2026-12-31T06:30:00Z | 118087 | 119858 | 120329 | 123526 | 123523 | 5436 | submitted submission_merge_v37.csv (merge_v37: 123523 exact-verified (public 123526 + own wins -3; -60 vs v36 across 32 puzzles)) |
| 2026-12-31T07:30:56Z | 118087 | 119858 | 120329 | 123526 | 123523 | 5436 | post-R55 (R55 gain=0, kill rule triggered for warm-start pulir) |
| 2026-12-31T19:49:45Z | 118087 | 119669 | 120325 | 123521 | 123518 | 5431 | submitted submission_merge_v38.csv (merge_v38: 123518 exact-verified (public 123521 + own wins -3; -5 vs v37 across 0508/0587/0622/0836)) |
| 2027-01-01T06:11:00Z | 118087 | 119669 | 120325 | 123518 | 123515 | 5428 | submitted submission_merge_v40.csv (ref 60802726; public 123518 + cross-merge -3 on 0441/0621/0853 from avazaku/bytetraveller) |
| 2027-01-01T10:49:03Z | 117976 | 119600 | 120325 | 123268 | 123267 | 5291 | submitted submission_merge_v44.csv (ref 60812445; public 123268 + own win -1; -248 vs v40 across 94 puzzles) |
| 2027-01-01T18:06:29Z | 117976 | 119599 | 120311 | - | 123267 | 5291 | snapshot |
| 2027-01-01T18:10:38Z | 117976 | 119599 | 120311 | 123246 | 123245 | 5269 | submitted submission_merge_v47.csv (merge_v47: 123245 exact-verified (public 123246 + own win -1; -22 vs v44 across 14 puzzles)) |
| 2027-01-01T18:46:10Z | 117976 | 119599 | 120311 | 123245 | 123244 | 5268 | submitted submission_merge_v48.csv (merge_v48: 123244 exact-verified (R70 cpp/triwalk fresh-102 win: scored_0666 134->133, -1 below 123245 frontier)) |
| 2027-01-01T19:59:29Z | 117976 | 119569 | 120311 | 123244 | 123243 | 5267 | submitted submission_merge_v49.csv (merge_v49: 123243 exact-verified (public 123244 scored_0105 133->132 + own R70 win scored_0666 134->133; -1 below frontier)) |
