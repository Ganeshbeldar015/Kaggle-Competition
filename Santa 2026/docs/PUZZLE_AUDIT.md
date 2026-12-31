# Santa 2026 Structural Puzzle Audit

Source submission: `submission_merge_v37.csv` (**123523** instructions, **1000** puzzles)

## Global Program Anatomy
| Metric | Value | Notes |
| --- | ---: | --- |
| Total instructions | 123,523 | 100.0% |
| Distinct non-start targets | 26,898 | Hard floor (1 op per new value) |
| Total slack (`len - need_targets`) | 96,625 | 78.2% of score |
| Recomputed values (same value produced again) | 1 | Potential rematerialization/register-wall signal |
| Unused non-target steps | 0 | Should be 0 if pruned cleanly |
| Trailing steps after last target | 0 | Should be 0 |
| Op mix: `+` / `-` / `*` / `/` | 42,846 / 38,874 / 38,684 / 3,119 | 2.5% div, 31.3% mul |
| Puzzles hitting all 48 regs live | 113 | Register-pressure ceiling |
| Puzzles with `gcd(targets) > 1` | 4 | Immediate common-factor trunk |
| Puzzles with `recomputes > 0` | 1 | Re-synthesis/scheduling candidates |

## Breakdown by `value_limit` Bit-Width
| Bucket | Puzzles | Total Len | Share | Avg Len | Avg Slack | Avg Ratio | Avg Recomp | Regs=48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_tiny(<=10b)` | 16 | 57 | 0.0% | 3.6 | 1.0 | 1.52 | 0.0 | 0 |
| `02_small(11-20b)` | 17 | 382 | 0.3% | 22.5 | 13.9 | 2.71 | 0.0 | 0 |
| `03_med(21-32b)` | 121 | 4,714 | 3.8% | 39.0 | 25.9 | 3.14 | 0.0 | 0 |
| `04_large(33-45b)` | 283 | 32,883 | 26.6% | 116.2 | 87.2 | 4.03 | 0.0 | 14 |
| `05_xlarge(46-54b)` | 287 | 40,648 | 32.9% | 141.6 | 111.6 | 4.72 | 0.0 | 38 |
| `06_full(55-60b)` | 276 | 44,839 | 36.3% | 162.5 | 132.4 | 5.41 | 0.0 | 61 |

## Breakdown by `len(starting_values)`
| Starts | Puzzles | Total Len | Avg Len | Avg Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 39 | 6,184 | 158.6 | 5.57 |
| 2 | 226 | 26,581 | 117.6 | 4.30 |
| 3 | 236 | 28,815 | 122.1 | 4.37 |
| 4 | 246 | 29,553 | 120.1 | 4.31 |
| 5 | 197 | 23,719 | 120.4 | 4.24 |
| 6 | 48 | 8,281 | 172.5 | 6.04 |
| 7 | 7 | 348 | 49.7 | 4.01 |
| 8 | 1 | 42 | 42.0 | 2.80 |

## Top 25 Highest-Slack Puzzles
| ID | Len | Targets | Slack | Ratio | Bits | Recomp | Regs | Ops (+ - * /) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `scored_0183` | 264 | 32 | 232 | 8.25 | 60 | 0 | 48 | 84/91/87/2 |
| `scored_0218` | 260 | 32 | 228 | 8.12 | 60 | 0 | 47 | 94/74/91/1 |
| `scored_0051` | 259 | 32 | 227 | 8.09 | 60 | 1 | 48 | 91/92/74/2 |
| `scored_0069` | 259 | 32 | 227 | 8.09 | 60 | 0 | 48 | 96/79/79/5 |
| `scored_0405` | 256 | 31 | 225 | 8.26 | 60 | 0 | 48 | 88/81/82/5 |
| `scored_0744` | 257 | 32 | 225 | 8.03 | 60 | 0 | 48 | 94/82/76/5 |
| `scored_0269` | 256 | 32 | 224 | 8.00 | 60 | 0 | 48 | 96/73/83/4 |
| `scored_0321` | 256 | 32 | 224 | 8.00 | 60 | 0 | 48 | 73/103/78/2 |
| `scored_0450` | 256 | 32 | 224 | 8.00 | 60 | 0 | 48 | 85/93/75/3 |
| `scored_0729` | 256 | 32 | 224 | 8.00 | 60 | 0 | 48 | 90/83/76/7 |
| `scored_0774` | 256 | 32 | 224 | 8.00 | 60 | 0 | 48 | 90/71/92/3 |
| `scored_0258` | 254 | 31 | 223 | 8.19 | 60 | 0 | 48 | 95/73/82/4 |
| `scored_0255` | 255 | 32 | 223 | 7.97 | 60 | 0 | 48 | 94/77/80/4 |
| `scored_0168` | 253 | 31 | 222 | 8.16 | 60 | 0 | 48 | 79/95/76/3 |
| `scored_0982` | 252 | 31 | 221 | 8.13 | 60 | 0 | 48 | 90/85/74/3 |
| `scored_0129` | 252 | 32 | 220 | 7.88 | 60 | 0 | 48 | 85/70/94/3 |
| `scored_0610` | 249 | 31 | 218 | 8.03 | 60 | 0 | 48 | 89/78/77/5 |
| `scored_0370` | 248 | 31 | 217 | 8.00 | 60 | 0 | 48 | 86/76/82/4 |
| `scored_0762` | 248 | 31 | 217 | 8.00 | 60 | 0 | 48 | 82/85/79/2 |
| `scored_0638` | 247 | 31 | 216 | 7.97 | 60 | 0 | 48 | 89/78/77/3 |
| `scored_0067` | 245 | 30 | 215 | 8.17 | 60 | 0 | 48 | 83/76/81/5 |
| `scored_0690` | 245 | 30 | 215 | 8.17 | 60 | 0 | 48 | 77/83/81/4 |
| `scored_0058` | 245 | 31 | 214 | 7.90 | 60 | 0 | 48 | 79/82/79/5 |
| `scored_0682` | 245 | 31 | 214 | 7.90 | 60 | 0 | 48 | 91/74/78/2 |
| `scored_0146` | 243 | 30 | 213 | 8.10 | 60 | 0 | 48 | 81/85/74/3 |

## Top 25 Highest-Recompute Puzzles (Register-Wall / Scheduler Targets)
| ID | Len | Recomp | Slack | Bits | Regs | Overwrites |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scored_0051` | 259 | 1 | 227 | 60 | 48 | 213 |
| `scored_0183` | 264 | 0 | 232 | 60 | 48 | 217 |
| `scored_0218` | 260 | 0 | 228 | 60 | 47 | 214 |
| `scored_0069` | 259 | 0 | 227 | 60 | 48 | 215 |
| `scored_0744` | 257 | 0 | 225 | 60 | 48 | 212 |
| `scored_0269` | 256 | 0 | 224 | 60 | 48 | 211 |
| `scored_0321` | 256 | 0 | 224 | 60 | 48 | 212 |
| `scored_0405` | 256 | 0 | 225 | 60 | 48 | 209 |
| `scored_0450` | 256 | 0 | 224 | 60 | 48 | 213 |
| `scored_0729` | 256 | 0 | 224 | 60 | 48 | 210 |
| `scored_0774` | 256 | 0 | 224 | 60 | 48 | 211 |
| `scored_0255` | 255 | 0 | 223 | 60 | 48 | 212 |
| `scored_0258` | 254 | 0 | 223 | 60 | 48 | 208 |
| `scored_0168` | 253 | 0 | 222 | 60 | 48 | 207 |
| `scored_0129` | 252 | 0 | 220 | 60 | 48 | 210 |
| `scored_0982` | 252 | 0 | 221 | 60 | 48 | 205 |
| `scored_0610` | 249 | 0 | 218 | 60 | 48 | 203 |
| `scored_0370` | 248 | 0 | 217 | 60 | 48 | 206 |
| `scored_0762` | 248 | 0 | 217 | 60 | 48 | 202 |
| `scored_0638` | 247 | 0 | 216 | 60 | 48 | 203 |
| `scored_0058` | 245 | 0 | 214 | 60 | 48 | 202 |
| `scored_0067` | 245 | 0 | 215 | 60 | 48 | 200 |
| `scored_0682` | 245 | 0 | 214 | 60 | 48 | 203 |
| `scored_0690` | 245 | 0 | 215 | 60 | 48 | 199 |
| `scored_0146` | 243 | 0 | 213 | 60 | 48 | 199 |

## Top 20 Puzzles with `gcd(targets) > 1`
| ID | Len | Targets | GCD | Bits |
| --- | ---: | ---: | ---: | ---: |
| `scored_0401` | 24 | 6 | 2 | 26 |
| `scored_0901` | 17 | 6 | 3 | 18 |
| `scored_0887` | 3 | 1 | 8 | 4 |
| `scored_0485` | 2 | 1 | 2 | 4 |
