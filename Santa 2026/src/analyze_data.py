"""Dataset analysis for Santa 2026 puzzles, practice puzzles, and sample submission."""

from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import Counter

from src.referee import load_puzzles, validate_submission_csv


def pcts(vals: list[float]) -> str:
    s = sorted(vals)
    n = len(s)
    def p(q: float) -> float:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        return s[idx]
    return f"min={s[0]:.3g} p10={p(0.1):.3g} med={p(0.5):.3g} p90={p(0.9):.3g} max={s[-1]:.3g} mean={statistics.mean(s):.3g}"


def summarize_puzzles(name: str, path: str) -> None:
    puzzles = load_puzzles(path)
    print(f"\n=== {name} ({path}): {len(puzzles)} puzzles ===")
    print(f"IDs: {puzzles[0].puzzle_id} .. {puzzles[-1].puzzle_id}")
    print(f"Registers: {Counter(p.registers for p in puzzles)}")

    sv_lens = [len(p.starting_values) for p in puzzles]
    sv_vals = [v for p in puzzles for v in p.starting_values]
    sv_has_1 = sum(1 for p in puzzles if 1 in p.starting_values)
    sv_dups = sum(1 for p in puzzles if len(p.starting_values) != len(set(p.starting_values)))
    print(f"Starting count: {Counter(sv_lens)} | has_1={sv_has_1} | with_dup_sv={sv_dups}")
    print(f"Starting values: {pcts([float(v) for v in sv_vals])}")
    sv_max_per_p = [max(p.starting_values) for p in puzzles]
    print(f"Max starting val/puzzle: {pcts([float(v) for v in sv_max_per_p])}")
    gcds = [math.gcd(*p.starting_values) for p in puzzles]
    print(f"GCD of starting values: gcd>1 count={sum(1 for g in gcds if g > 1)} | max_gcd={max(gcds)}")

    tg_lens = [len(p.targets) for p in puzzles]
    tg_dups = sum(1 for p in puzzles if len(p.targets) != len(set(p.targets)))
    tg_in_sv = sum(len(set(p.targets) & set(p.starting_values)) for p in puzzles)
    tg_gt_48 = sum(1 for p in puzzles if len(p.targets) > 48)
    print(f"Target count: {pcts([float(x) for x in tg_lens])} | dup_targets_puzzles={tg_dups} | targets_in_sv={tg_in_sv} | targets>48={tg_gt_48}")
    print(f"Target count dist (top 10): {Counter(tg_lens).most_common(10)}")

    tg_vals = [v for p in puzzles for v in p.targets]
    tg_log10 = [math.log10(v) for v in tg_vals]
    vl_log10 = [math.log10(p.value_limit) for p in puzzles]
    print(f"Target log10: {pcts(tg_log10)}")
    print(f"Value limit log10: {pcts(vl_log10)}")
    print(f"Max value_limit: {max(p.value_limit for p in puzzles)} (<=1e18: {max(p.value_limit for p in puzzles) <= 10**18})")
    ratios = [p.value_limit / max(p.targets) for p in puzzles]
    print(f"value_limit / max(target): {pcts(ratios)}")
    exact_lim = sum(1 for p in puzzles if p.value_limit == max(p.targets))
    print(f"value_limit == max(target): {exact_lim}")

    # Check if targets have common structure: gcd of targets, parity, small factors
    tg_gcds = [math.gcd(*p.targets) for p in puzzles]
    print(f"GCD of all targets > 1: {sum(1 for g in tg_gcds if g > 1)} | max={max(tg_gcds)}")
    # Check close pairs of targets
    close_diff_lt_10k = 0
    close_diff_lt_1m = 0
    total_pairs = 0
    for p in puzzles:
        s = sorted(p.targets)
        for a, b in zip(s, s[1:]):
            total_pairs += 1
            if b - a < 10_000:
                close_diff_lt_10k += 1
            if b - a < 1_000_000:
                close_diff_lt_1m += 1
    print(f"Adjacent sorted target diffs: <10k: {close_diff_lt_10k}/{total_pairs}, <1M: {close_diff_lt_1m}/{total_pairs}")

    # Distribution of max target magnitude buckets
    buckets = Counter()
    for p in puzzles:
        m = math.log10(max(p.targets))
        b = f"1e{int(math.floor(m))}"
        buckets[b] += 1
    print(f"Max target magnitude buckets: {dict(sorted(buckets.items()))}")

    if any(p.family is not None for p in puzzles):
        print(f"Practice families: {Counter(p.family for p in puzzles)}")
        print(f"Practice tiers: {Counter(p.design_tier for p in puzzles)}")
        lb_sum = sum(p.lower_bound for p in puzzles if p.lower_bound is not None)
        lb_eq_tg = sum(1 for p in puzzles if p.lower_bound == len(p.targets))
        print(f"Practice lower_bound sum={lb_sum} | eq_target_count={lb_eq_tg}/{len(puzzles)}")
        for fam in sorted({p.family for p in puzzles if p.family}):
            sub = [p for p in puzzles if p.family == fam]
            print(
                f"  family={fam:16s} n={len(sub):3d} "
                f"sv_len={statistics.mean(len(p.starting_values) for p in sub):.1f} "
                f"sv_max_med={statistics.median(max(p.starting_values) for p in sub):.0f} "
                f"tg_med={statistics.median(len(p.targets) for p in sub):.0f} "
                f"max_t_log10_med={statistics.median(math.log10(max(p.targets)) for p in sub):.1f} "
                f"vl_ratio_med={statistics.median(p.value_limit/max(p.targets) for p in sub):.2f} "
                f"lb_sum={sum(p.lower_bound or 0 for p in sub)}"
            )


def main() -> None:
    summarize_puzzles("SCORED", "data/puzzles.csv")
    summarize_puzzles("PRACTICE", "data/practice_puzzles.csv")

    print("\n=== SAMPLE SUBMISSION VALIDATION ===")
    ok, score, errs, lens = validate_submission_csv("data/sample_submission.csv", "data/puzzles.csv")
    print(f"valid={ok} total_score={score} n_puzzles={len(lens)} errors={len(errs)}")
    if errs:
        for e in errs[:10]:
            print("  -", e)
    if lens:
        print(f"Program length: {pcts([float(v) for v in lens.values()])}")

    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))
    cell_sizes = []
    with open("data/sample_submission.csv", "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            cell_sizes.append(len(row[1].encode("utf-8")))
    print(f"Sample cell bytes: {pcts([float(x) for x in cell_sizes])}")


if __name__ == "__main__":
    main()
