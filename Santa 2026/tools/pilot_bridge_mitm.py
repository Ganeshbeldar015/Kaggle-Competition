"""Cross-lineage DAG pool-union & exact 1-op/2-op target bridge scanner (local pilot).

Checks whether any target in a puzzle can be reached in fewer ops using values
collected from *other* distinct lineages in public_pool, or via exact D1/D2
value substitutions across the program's own reachable values.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.referee import load_puzzles, parse_program_json, validate_program


def trace_program(p, prog: list) -> tuple[list[int], list[tuple[int, int, str, int, int]]]:
    """Return list of produced values (including starts) and step dependency tuples."""
    regs: list[int | None] = [None] * p.registers
    for i, v in enumerate(p.starting_values):
        regs[i] = v
    steps = []
    vals = list(p.starting_values)
    for s, (op, i, j, d) in enumerate(prog):
        a, b = regs[i], regs[j]
        res = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = res
        vals.append(res)
        steps.append((a, b, op, res, s))
    return vals, steps


def find_direct_bridges(target: int, pool: set[int], pool_sorted: list[int], limit: int) -> list[tuple[str, int, int]]:
    """Find 1-op ways to produce target from pool values."""
    hits = []
    for a in pool_sorted:
        if a < target:
            b = target - a
            if b in pool and a <= b:
                hits.append(("+", a, b))
        if a > target:
            b = a - target
            if b in pool:
                hits.append(("-", a, b))
        if target % a == 0:
            b = target // a
            if b in pool and a <= b:
                hits.append(("*", a, b))
        if a <= limit // target:
            b = a * target
            if b in pool:
                hits.append(("/", b, a))
        if len(hits) >= 8:
            break
    return hits


def find_private_cost(p, prog: list) -> tuple[dict[int, set[int]], dict[int, int]]:
    """For each target, find the set of steps exclusively used to compute it (no other target/step reads them)."""
    regs: list[int | None] = [None] * p.registers
    reg_prod = [-1] * p.registers
    for i, v in enumerate(p.starting_values):
        regs[i] = v
    tset = set(p.targets)
    parents: list[tuple[int, int]] = []
    step_val: list[int] = []
    target_step: dict[int, int] = {}
    for s, (op, i, j, d) in enumerate(prog):
        a, b = regs[i], regs[j]
        res = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        parents.append((reg_prod[i], reg_prod[j]))
        step_val.append(res)
        regs[d] = res
        reg_prod[d] = s
        if res in tset and res not in target_step:
            target_step[res] = s

    # Reverse reachability: for each step, which targets depend on it?
    dep_targets: list[set[int]] = [set() for _ in range(len(prog))]
    for t, ts in target_step.items():
        dep_targets[ts].add(t)
    for s in range(len(prog) - 1, -1, -1):
        if not dep_targets[s]:
            continue
        pi, pj = parents[s]
        if pi >= 0:
            dep_targets[pi].update(dep_targets[s])
        if pj >= 0:
            dep_targets[pj].update(dep_targets[s])

    private_steps: dict[int, set[int]] = {t: set() for t in target_step}
    for s, dts in enumerate(dep_targets):
        if len(dts) == 1:
            t = next(iter(dts))
            private_steps[t].add(s)
    return private_steps, target_step


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="submissions/submission_merge_v37.csv")
    ap.add_argument("--pool-dir", default="")
    ap.add_argument("--min-bits", type=int, default=40)
    ap.add_argument("--max-puzzles", type=int, default=60)
    args = ap.parse_args()

    t0 = time.time()
    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))
    puzzles = load_puzzles(ROOT / "data" / "puzzles.csv")
    pmap = {p.puzzle_id: p for p in puzzles}

    # Load base programs
    base_progs = {}
    with open(ROOT / args.base, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r)
        for pid, raw in r:
            obj, err = parse_program_json(raw)
            if err is None:
                base_progs[pid] = obj

    # Pick hardest high-bit puzzles sorted by length descending
    cand_puzzles = [
        p for p in puzzles
        if p.value_limit.bit_length() >= args.min_bits and p.puzzle_id in base_progs
    ]
    cand_puzzles.sort(key=lambda p: -len(base_progs[p.puzzle_id]))
    cand_puzzles = cand_puzzles[: args.max_puzzles]

    # Collect extra programs from latest public_pool folder
    pool_dir = Path(args.pool_dir) if args.pool_dir else None
    if pool_dir is None:
        fresh = sorted((ROOT / "public_pool").glob("fresh_*"), key=lambda d: d.stat().st_mtime, reverse=True)
        pool_dir = fresh[0] if fresh else None

    target_ids = {p.puzzle_id for p in cand_puzzles}
    alt_vals: dict[str, set[int]] = defaultdict(set)
    alt_sources = 0
    if pool_dir and pool_dir.exists():
        for cf in sorted(pool_dir.rglob("*.csv")):
            if "sample" in cf.name.lower():
                continue
            try:
                with open(cf, "r", encoding="utf-8", newline="") as f:
                    r = csv.reader(f)
                    hdr = next(r, None)
                    if not hdr or hdr[0] != "id":
                        continue
                    alt_sources += 1
                    for row in r:
                        if len(row) < 2 or row[0] not in target_ids:
                            continue
                        obj, err = parse_program_json(row[1])
                        if err is None:
                            vals, _ = trace_program(pmap[row[0]], obj)
                            alt_vals[row[0]].update(vals)
            except Exception:
                continue

    print(f"[PILOT] Base={args.base} | Puzzles={len(cand_puzzles)} | AltCSV={alt_sources} from {pool_dir.name if pool_dir else 'none'}")

    private_cost_ge2 = 0
    private_cost_ge3 = 0
    direct_own_hits = 0
    direct_alt_hits = 0
    opportunities = []

    for p in cand_puzzles:
        pid = p.puzzle_id
        prog = base_progs[pid]
        vals, _ = trace_program(p, prog)
        own_pool = set(vals)
        own_sorted = sorted(own_pool)
        priv_steps, t_step = find_private_cost(p, prog)

        # Count targets with private chain >= 2 (meaning they own >= 1 helper step!)
        for t, ps in priv_steps.items():
            cost = len(ps)
            if cost >= 2:
                private_cost_ge2 += 1
                # Check if target is directly 1-op from own pool (excluding its own private helpers)
                priv_vals = set()
                # Quick check: steps not in ps
                regs = [None] * p.registers
                for i, v in enumerate(p.starting_values):
                    regs[i] = v
                shared_pool = set(p.starting_values)
                for s, (op, i, j, d) in enumerate(prog):
                    a, b = regs[i], regs[j]
                    res = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
                    regs[d] = res
                    if s not in ps:
                        shared_pool.add(res)
                hits_own = find_direct_bridges(t, shared_pool, sorted(shared_pool), p.value_limit)
                if hits_own:
                    direct_own_hits += 1
                    opportunities.append((pid, len(prog), t, cost, "OWN_1OP", hits_own[0]))
            if cost >= 3:
                private_cost_ge3 += 1
                union_pool = own_pool | alt_vals[pid]
                hits_alt = find_direct_bridges(t, union_pool - {t}, sorted(union_pool - {t}), p.value_limit)
                # Filter out trivial hits already using own private values? Keep summary count.
                if hits_alt:
                    direct_alt_hits += 1

    print(f"[STATS] elapsed={time.time()-t0:.2f}s")
    print(f"  Targets with private cost >= 2 (own >=1 helper): {private_cost_ge2}")
    print(f"  Targets with private cost >= 3 (own >=2 helpers): {private_cost_ge3}")
    print(f"  Direct 1-op shortcut from shared own pool (cost>=2 -> 1!): {direct_own_hits}")
    print(f"  Direct 1-op bridge across cross-lineage union (cost>=3): {direct_alt_hits}")
    for opp in opportunities[:15]:
        print("  OPP:", opp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
