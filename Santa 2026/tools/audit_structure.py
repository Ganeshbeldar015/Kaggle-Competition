"""Deep structural and program-anatomy audit of all 1,000 Santa 2026 puzzles."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.referee import load_puzzles, parse_program_json


def _bit_bucket(val: int) -> str:
    b = val.bit_length()
    if b <= 10:
        return "01_tiny(<=10b)"
    if b <= 20:
        return "02_small(11-20b)"
    if b <= 32:
        return "03_med(21-32b)"
    if b <= 45:
        return "04_large(33-45b)"
    if b <= 54:
        return "05_xlarge(46-54b)"
    return "06_full(55-60b)"


def _analyze_program(p, prog: list) -> dict:
    regs: list[int | None] = [None] * p.registers
    for idx, val in enumerate(p.starting_values):
        regs[idx] = val
    target_set = set(p.targets)
    remaining = set(target_set)
    seen_vals = set(p.starting_values)
    val_created_step: dict[int, int] = {v: -1 for v in p.starting_values}
    step_uses: list[int] = [0] * len(prog)
    op_counts = Counter()
    max_live_regs = len(p.starting_values)
    overwrite_count = 0
    recompute_count = 0
    target_hit_steps = []
    last_target_step = -1

    # Track which step produced the current value in each register
    reg_producer: list[int] = [-1] * p.registers

    for s, (op, i, j, d) in enumerate(prog):
        op_counts[op] += 1
        a = regs[i]
        b = regs[j]
        pi, pj = reg_producer[i], reg_producer[j]
        if pi >= 0:
            step_uses[pi] += 1
        if pj >= 0 and pj != pi:
            step_uses[pj] += 1
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        else:
            res = a // b
        if regs[d] is not None:
            overwrite_count += 1
        if res in seen_vals:
            recompute_count += 1
        seen_vals.add(res)
        regs[d] = res
        reg_producer[d] = s
        live = sum(1 for x in regs if x is not None)
        if live > max_live_regs:
            max_live_regs = live
        if res in remaining:
            remaining.remove(res)
            target_hit_steps.append(s)
            last_target_step = s

    dead_steps = 0
    # Mark steps that produced a target on first hit
    target_steps = set(target_hit_steps)
    # Count steps never read AND not a first-hit target
    for s, u in enumerate(step_uses):
        if u == 0 and s not in target_steps:
            dead_steps += 1

    # Estimate simple information-theoretic lower bound:
    # must emit at least len(targets - starting_values) distinct values
    need_targets = len(target_set - set(p.starting_values))
    max_target_bits = max((t.bit_length() for t in p.targets), default=1)
    max_start_bits = max((x.bit_length() for x in p.starting_values), default=1)
    # Even with doubling, reaching max_target requires at least ceil(log2(log2(t/s)))? No, squaring reaches 2^(2^k),
    # so naive LB is just need_targets (each op creates at most 1 new value!).
    slack = len(prog) - need_targets
    trailing = len(prog) - 1 - last_target_step if last_target_step >= 0 else len(prog)

    # Check target GCD / pair ratios
    t_sorted = sorted(target_set)
    g = 0
    for t in t_sorted:
        g = math.gcd(g, t)
    exact_pairs = 0
    t_set_fast = set(t_sorted)
    for idx, t in enumerate(t_sorted):
        if t * 2 in t_set_fast:
            exact_pairs += 1
    small_diffs = sum(1 for a, b in zip(t_sorted, t_sorted[1:]) if b - a <= 1000)

    return {
        "id": p.puzzle_id,
        "len": len(prog),
        "n_starts": len(p.starting_values),
        "n_targets": len(p.targets),
        "need_targets": need_targets,
        "slack": slack,
        "ratio": len(prog) / max(1, need_targets),
        "limit_bits": p.value_limit.bit_length(),
        "bucket": _bit_bucket(p.value_limit),
        "max_target_bits": max_target_bits,
        "max_start_bits": max_start_bits,
        "op_add": op_counts["+"],
        "op_sub": op_counts["-"],
        "op_mul": op_counts["*"],
        "op_div": op_counts["/"],
        "max_live_regs": max_live_regs,
        "overwrites": overwrite_count,
        "recomputes": recompute_count,
        "dead_steps": dead_steps,
        "trailing_steps": trailing,
        "target_gcd": g,
        "small_diffs": small_diffs,
        "starts": list(p.starting_values),
        "value_limit": p.value_limit,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="submissions/submission_merge_v37.csv")
    ap.add_argument("--out-md", default="docs/PUZZLE_AUDIT.md")
    ap.add_argument("--out-json", default="docs/puzzle_audit.json")
    args = ap.parse_args()

    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))
    puzzles = load_puzzles(ROOT / "data" / "puzzles.csv")
    sub_path = ROOT / args.sub
    if not sub_path.exists():
        sub_path = ROOT / "submissions" / "submission_merge_v36.csv"

    progs = {}
    with open(sub_path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r)
        for pid, raw in r:
            obj, err = parse_program_json(raw)
            if err is None:
                progs[pid] = obj

    rows = [_analyze_program(p, progs[p.puzzle_id]) for p in puzzles]
    total_len = sum(r["len"] for r in rows)
    total_need = sum(r["need_targets"] for r in rows)
    total_slack = sum(r["slack"] for r in rows)
    total_recomp = sum(r["recomputes"] for r in rows)
    total_dead = sum(r["dead_steps"] for r in rows)
    total_trail = sum(r["trailing_steps"] for r in rows)

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_bucket[r["bucket"]].append(r)

    by_nstarts: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_nstarts[r["n_starts"]].append(r)

    op_tot = {
        k: sum(r[f"op_{k}"] for r in rows) for k in ("add", "sub", "mul", "div")
    }

    md = [
        f"# Santa 2026 Structural Puzzle Audit",
        f"",
        f"Source submission: `{sub_path.name}` (**{total_len}** instructions, **{len(rows)}** puzzles)",
        f"",
        f"## Global Program Anatomy",
        f"| Metric | Value | Notes |",
        f"| --- | ---: | --- |",
        f"| Total instructions | {total_len:,} | 100.0% |",
        f"| Distinct non-start targets | {total_need:,} | Hard floor (1 op per new value) |",
        f"| Total slack (`len - need_targets`) | {total_slack:,} | {100*total_slack/total_len:.1f}% of score |",
        f"| Recomputed values (same value produced again) | {total_recomp:,} | Potential rematerialization/register-wall signal |",
        f"| Unused non-target steps | {total_dead:,} | Should be 0 if pruned cleanly |",
        f"| Trailing steps after last target | {total_trail:,} | Should be 0 |",
        f"| Op mix: `+` / `-` / `*` / `/` | {op_tot['add']:,} / {op_tot['sub']:,} / {op_tot['mul']:,} / {op_tot['div']:,} | {100*op_tot['div']/total_len:.1f}% div, {100*op_tot['mul']/total_len:.1f}% mul |",
        f"| Puzzles hitting all 48 regs live | {sum(1 for r in rows if r['max_live_regs'] >= 48)} | Register-pressure ceiling |",
        f"| Puzzles with `gcd(targets) > 1` | {sum(1 for r in rows if r['target_gcd'] > 1)} | Immediate common-factor trunk |",
        f"| Puzzles with `recomputes > 0` | {sum(1 for r in rows if r['recomputes'] > 0)} | Re-synthesis/scheduling candidates |",
        f"",
        f"## Breakdown by `value_limit` Bit-Width",
        f"| Bucket | Puzzles | Total Len | Share | Avg Len | Avg Slack | Avg Ratio | Avg Recomp | Regs=48 |",
        f"| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in sorted(by_bucket):
        xs = by_bucket[b]
        n = len(xs)
        sl = sum(x["len"] for x in xs)
        md.append(
            f"| `{b}` | {n} | {sl:,} | {100*sl/total_len:.1f}% | {sl/n:.1f} | "
            f"{sum(x['slack'] for x in xs)/n:.1f} | {sum(x['ratio'] for x in xs)/n:.2f} | "
            f"{sum(x['recomputes'] for x in xs)/n:.1f} | {sum(1 for x in xs if x['max_live_regs']>=48)} |"
        )

    md += [
        f"",
        f"## Breakdown by `len(starting_values)`",
        f"| Starts | Puzzles | Total Len | Avg Len | Avg Ratio |",
        f"| ---: | ---: | ---: | ---: | ---: |",
    ]
    for ns in sorted(by_nstarts):
        xs = by_nstarts[ns]
        n = len(xs)
        sl = sum(x["len"] for x in xs)
        md.append(
            f"| {ns} | {n} | {sl:,} | {sl/n:.1f} | {sum(x['ratio'] for x in xs)/n:.2f} |"
        )

    # Top 25 highest slack puzzles
    top_slack = sorted(rows, key=lambda r: (-r["slack"], -r["ratio"]))[:25]
    md += [
        f"",
        f"## Top 25 Highest-Slack Puzzles",
        f"| ID | Len | Targets | Slack | Ratio | Bits | Recomp | Regs | Ops (+ - * /) |",
        f"| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in top_slack:
        md.append(
            f"| `{r['id']}` | {r['len']} | {r['need_targets']} | {r['slack']} | "
            f"{r['ratio']:.2f} | {r['limit_bits']} | {r['recomputes']} | {r['max_live_regs']} | "
            f"{r['op_add']}/{r['op_sub']}/{r['op_mul']}/{r['op_div']} |"
        )

    # Top 25 highest recompute puzzles (register-pressure victims)
    top_recomp = sorted(rows, key=lambda r: (-r["recomputes"], -r["len"]))[:25]
    md += [
        f"",
        f"## Top 25 Highest-Recompute Puzzles (Register-Wall / Scheduler Targets)",
        f"| ID | Len | Recomp | Slack | Bits | Regs | Overwrites |",
        f"| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in top_recomp:
        md.append(
            f"| `{r['id']}` | {r['len']} | {r['recomputes']} | {r['slack']} | "
            f"{r['limit_bits']} | {r['max_live_regs']} | {r['overwrites']} |"
        )

    # Top 20 puzzles with non-trivial target GCD
    gcd_rows = sorted((r for r in rows if r["target_gcd"] > 1), key=lambda r: (-r["len"], -r["target_gcd"]))[:20]
    md += [
        f"",
        f"## Top 20 Puzzles with `gcd(targets) > 1`",
        f"| ID | Len | Targets | GCD | Bits |",
        f"| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in gcd_rows:
        md.append(f"| `{r['id']}` | {r['len']} | {r['need_targets']} | {r['target_gcd']} | {r['limit_bits']} |")

    out_md = ROOT / args.out_md
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    out_json = ROOT / args.out_json
    out_json.write_text(
        json.dumps(
            {
                "submission": sub_path.name,
                "total_len": total_len,
                "total_slack": total_slack,
                "total_recomputes": total_recomp,
                "total_dead": total_dead,
                "total_trailing": total_trail,
                "op_totals": op_tot,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[AUDIT] Wrote {out_md.name} and {out_json.name} (total={total_len}, slack={total_slack}, recomp={total_recomp}, dead={total_dead}, trail={total_trail})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
