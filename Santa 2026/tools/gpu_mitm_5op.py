"""Local RTX 3050 A GPU meet-in-the-middle 5-op bridge scanner for high-slack puzzles.

Searches for strictly shorter replacements for targets with private_ops >= 6:
  Form 1 (5 ops): t = a * b ± s1 ± s2   (a, b in D1(S); s1, s2 in S)
  Form 2 (4 ops): t = a * b ± s1        (a, b in D1(S); s1 in S) [checked as bonus]
  Form 3 (5 ops): t = a * b ± r         (a in S, b in D1(S), r in D1(S) - cost 4;
                                         or a, b in D1(S), r in D1(S) - cost 5)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.referee import load_puzzles


def analyze_puzzle_shared(p, prog: list):
    regs = [None] * p.registers
    reg_prod = [-1] * p.registers
    for i, v in enumerate(p.starting_values):
        regs[i] = v
    vals, parents = [], []
    tset = set(p.targets)
    t_step = {}
    for s, (op, i, j, d) in enumerate(prog):
        a, b = regs[i], regs[j]
        res = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        vals.append(res)
        parents.append((reg_prod[i], reg_prod[j]))
        regs[d] = res
        reg_prod[d] = s
        if res in tset and res not in t_step:
            t_step[res] = s
    dep_t = [set() for _ in range(len(prog))]
    for t, ts in t_step.items():
        dep_t[ts].add(t)
    for s in range(len(prog) - 1, -1, -1):
        pi, pj = parents[s]
        if pi >= 0:
            dep_t[pi].update(dep_t[s])
        if pj >= 0:
            dep_t[pj].update(dep_t[s])
    S_set = set(p.starting_values)
    for s in range(len(prog)):
        if len(dep_t[s]) >= 2 or vals[s] in tset:
            S_set.add(vals[s])
    priv_by_t = {}
    for t, ts in t_step.items():
        priv_by_t[t] = [s for s in range(len(prog)) if dep_t[s] == {t}]
    return S_set, priv_by_t


def build_d1(S: list[int], limit: int) -> list[int]:
    D1 = set(S)
    n = len(S)
    for i in range(n):
        a = S[i]
        for j in range(i, n):
            b = S[j]
            s = a + b
            if s <= limit:
                D1.add(s)
            d = b - a
            if d >= 1:
                D1.add(d)
            if a <= limit // b:
                D1.add(a * b)
    return sorted(D1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="submissions/submission_merge_v37.csv")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--min-priv", type=int, default=6)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[GPU-MITM] device={device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'cpu'})")

    pmap = {p.puzzle_id: p for p in load_puzzles(ROOT / "data" / "puzzles.csv")}
    progs = {}
    with open(ROOT / args.sub, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r)
        for pid, raw in r:
            progs[pid] = json.loads(raw)

    cands = sorted(pmap.values(), key=lambda p: -len(progs[p.puzzle_id]))[: args.top_k]
    t0 = time.time()
    total_checked = 0
    total_wins = 0

    for p in cands:
        pid = p.puzzle_id
        prog = progs[pid]
        S_set, priv_by_t = analyze_puzzle_shared(p, prog)
        S = sorted(S_set)
        D1_all = build_d1(S, p.value_limit)
        D1_set = set(D1_all)
        D1_b = [x for x in D1_all if 2 <= x and x.bit_length() <= 40]
        b_t = torch.tensor(D1_b, dtype=torch.int64, device=device)
        # Precompute target pairs for lookup: D1_all sorted tensor for searchsorted
        d1_lookup_t = torch.tensor(D1_all, dtype=torch.int64, device=device)
        n_d1 = d1_lookup_t.numel()

        # Precompute shifted small+big sums s1 ± s2? No, keep s1 in S, check r in D1_all (covers s1 ± s2 AND s1 * s2!)
        S_all = sorted(S_set)
        big_S = [x for x in S_all if x.bit_length() >= 40]
        if not big_S:
            big_S = S_all[-20:]

        # Filter D1_a for products with D1_b: keep 15..36b values
        D1_a = [x for x in D1_b if 15 <= x.bit_length() <= 35]
        p_wins = 0
        p_targets = [(t, len(ps)) for t, ps in priv_by_t.items() if len(ps) >= args.min_priv]
        if not p_targets:
            continue

        tp = time.time()
        for t, old_c in p_targets:
            total_checked += 1
            # Test offsets v = t - s_big and t + s_big (for s_big in S_all, especially >=40b)
            # For each v, find nearest b in D1_b to v // a for all a in D1_a (vectorized on GPU)
            # Compute r = |v - a * b|, check membership in D1_all via searchsorted!
            found = False
            # Also include s_big = 0 -> Form 3: t = a * b ± r (r in D1_all)
            offsets = [(0, "+")] + [(s, "+") for s in big_S if s != t] + [(s, "-") for s in big_S if s != t and t + s <= p.value_limit]
            a_t = torch.tensor(D1_a, dtype=torch.int64, device=device)
            for s_val, sign in offsets:
                v = t - s_val if sign == "+" else t + s_val
                if v <= 1 or v > p.value_limit:
                    continue
                # Vectorized q_est = v // a_t
                q_est = torch.div(v, a_t, rounding_mode="floor")
                idx = torch.searchsorted(b_t, q_est)
                idx0 = torch.clamp(idx - 1, 0, b_t.numel() - 1)
                idx1 = torch.clamp(idx, 0, b_t.numel() - 1)
                for ii in (idx0, idx1):
                    bv = b_t[ii]
                    safe = bv <= (p.value_limit // a_t)
                    prod = torch.where(safe, a_t * bv, torch.zeros_like(bv))
                    r_abs = torch.abs(v - prod)
                    # Check r_abs in D1_all (if r_abs == 0, cost is even lower!)
                    pos = torch.searchsorted(d1_lookup_t, r_abs)
                    pos_c = torch.clamp(pos, 0, n_d1 - 1)
                    hit = safe & (r_abs > 0) & (r_abs <= p.value_limit) & (d1_lookup_t[pos_c] == r_abs)
                    if hit.any():
                        hit_idxs = torch.nonzero(hit, as_tuple=False).flatten().tolist()
                        for hi in hit_idxs[:5]:
                            av = int(a_t[hi].item())
                            bval = int(bv[hi].item())
                            rv = int(r_abs[hi].item())
                            pv = av * bval
                            ca = 0 if av in S_set else 1
                            cb = 0 if bval in S_set else 1
                            cr = 0 if rv in S_set else 1
                            cs = 0 if s_val == 0 else (0 if s_val in S_set else 1)
                            # Total ops: ca + cb + 1(mul) + cr + 1(±r) + (0 if s_val==0 else cs+1)
                            new_c = ca + cb + 1 + cr + 1 + (0 if s_val == 0 else cs + 1)
                            if new_c < old_c:
                                r_sgn = "+" if (v - pv) > 0 else "-"
                                print(f"  WIN {pid} t={t} old={old_c} -> new={new_c}: {av}*{bval} {r_sgn} {rv} {sign} {s_val}")
                                p_wins += 1
                                total_wins += 1
                                found = True
                                break
                        if found:
                            break
                if found:
                    break
        print(f"[DONE] {pid} len={len(prog)} |targets(priv>={args.min_priv})|={len(p_targets)} |S|={len(S)} |D1|={len(D1_all)} wins={p_wins} ({time.time()-tp:.2f}s)")

    print(f"\n[SUMMARY] checked={total_checked} targets | total_wins={total_wins} | elapsed={time.time()-t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
