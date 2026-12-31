"""GPU MITM 5-op/4-op bridge optimizer with strict acyclicity, 48-reg scheduling, and exact referee verification."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.referee import (
    load_puzzles,
    serialize_program,
    validate_program,
    validate_submission_csv,
)


def trace_dag(p, prog: list):
    """Return node list [(val, op, pi, pj)] where index < n_s are starting values."""
    n_s = len(p.starting_values)
    regs = [None] * p.registers
    reg_node = [-1] * p.registers
    nodes: list[tuple[int, str | None, int, int]] = []
    for i, v in enumerate(p.starting_values):
        regs[i] = v
        reg_node[i] = i
        nodes.append((v, None, -1, -1))
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        res = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        ni, nj = reg_node[i], reg_node[j]
        nid = len(nodes)
        nodes.append((res, op, ni, nj))
        regs[d] = res
        reg_node[d] = nid
    return nodes, n_s


def compute_deps_and_private(nodes, n_s: int, target_set: set[int]):
    """Compute target dependencies and private nodes for each target."""
    N = len(nodes)
    t_node: dict[int, int] = {}
    for nid, (val, op, _, _) in enumerate(nodes):
        if val in target_set and val not in t_node:
            t_node[val] = nid
    dep_t: list[set[int]] = [set() for _ in range(N)]
    for t, tn in t_node.items():
        if tn >= n_s:
            dep_t[tn].add(t)
    for nid in range(N - 1, n_s - 1, -1):
        if not dep_t[nid]:
            continue
        _, _, pi, pj = nodes[nid]
        if pi >= n_s:
            dep_t[pi].update(dep_t[nid])
        if pj >= n_s:
            dep_t[pj].update(dep_t[nid])

    # Nodes that depend on target t (descendants of t's node)
    desc_of_t: dict[int, set[int]] = {}
    for t, tn in t_node.items():
        if tn < n_s:
            continue
        bad = {tn}
        for nid in range(tn + 1, N):
            _, _, pi, pj = nodes[nid]
            if pi in bad or pj in bad:
                bad.add(nid)
        desc_of_t[t] = bad

    priv_by_t = {t: [nid for nid in range(n_s, N) if dep_t[nid] == {t}] for t in t_node}
    return t_node, dep_t, desc_of_t, priv_by_t


def schedule_dag_48(p, nodes: list[tuple[int, str | None, int, int]], n_s: int, keep_targets: set[int]) -> list[list] | None:
    """Schedule a value DAG into p.registers using Belady farthest-next-use eviction.

    Returns valid program list or None if it exceeds p.registers live values at any step.
    """
    N = len(nodes)
    # Prune dead nodes (keep only ancestors of targets)
    need = [False] * N
    t_seen = set()
    for nid in range(N):
        if nodes[nid][0] in keep_targets and nodes[nid][0] not in t_seen:
            t_seen.add(nodes[nid][0])
            if nid >= n_s:
                need[nid] = True
    for nid in range(N - 1, n_s - 1, -1):
        if need[nid]:
            _, _, pi, pj = nodes[nid]
            if pi >= n_s:
                need[pi] = True
            if pj >= n_s:
                need[pj] = True

    active = [nid for nid in range(N) if nid < n_s or need[nid]]
    pos_map = {nid: idx for idx, nid in enumerate(active)}
    order = [nid for nid in active if nid >= n_s]

    # Compute last use index in `order` for every active node
    last_use = {nid: -1 for nid in active}
    for step, nid in enumerate(order):
        _, _, pi, pj = nodes[nid]
        last_use[pi] = step
        last_use[pj] = step

    regs: list[int | None] = [None] * p.registers
    node_to_reg: dict[int, int] = {}
    for i in range(n_s):
        regs[i] = i
        node_to_reg[i] = i

    prog: list[list] = []
    for step, nid in enumerate(order):
        _, op, pi, pj = nodes[nid]
        if pi not in node_to_reg or pj not in node_to_reg:
            return None
        ri = node_to_reg[pi]
        rj = node_to_reg[pj]

        # Find a free register: prefer dead operand (ri/rj), then any dead reg, then empty reg
        dest = -1
        for cand_n in (pi, pj):
            if last_use[cand_n] == step:
                dest = node_to_reg[cand_n]
                break
        if dest < 0:
            for r in range(p.registers):
                occ = regs[r]
                if occ is None:
                    dest = r
                    break
                if last_use[occ] < step:
                    dest = r
                    break
        if dest < 0:
            return None

        prog.append([op, ri, rj, dest])
        old_n = regs[dest]
        if old_n is not None and old_n in node_to_reg:
            del node_to_reg[old_n]
        regs[dest] = nid
        node_to_reg[nid] = dest

    vr = validate_program(p, prog, check_serialized_size=True)
    return prog if vr.valid else None


def optimize_puzzle(p, prog: list, device: str, min_priv: int = 5) -> tuple[list, int]:
    """Try GPU MITM replacements strictly preserving acyclicity and 48-reg validity."""
    nodes, n_s = trace_dag(p, prog)
    target_set = set(p.targets)
    t_node, dep_t, desc_of_t, priv_by_t = compute_deps_and_private(nodes, n_s, target_set)

    # First verify whether any target has priv >= min_priv
    cands = [(t, len(ps)) for t, ps in priv_by_t.items() if len(ps) >= min_priv and t_node[t] >= n_s]
    if not cands:
        return prog, 0

    best_prog = prog
    best_len = len(prog)
    gains = 0

    for t, old_c in sorted(cands, key=lambda x: -x[1]):
        # Re-trace current best_prog if previous gain modified it
        nodes, n_s = trace_dag(p, best_prog)
        t_node, dep_t, desc_of_t, priv_by_t = compute_deps_and_private(nodes, n_s, target_set)
        if t not in t_node or t_node[t] < n_s:
            continue
        ps = priv_by_t[t]
        old_c = len(ps)
        if old_c < min_priv:
            continue
        bad_nodes = desc_of_t[t] | set(ps)

        # Build safe node set S: every node NOT in bad_nodes (starting values + earlier/unrelated nodes)
        val_to_node: dict[int, int] = {}
        for nid, (val, _, _, _) in enumerate(nodes):
            if nid not in bad_nodes and val not in val_to_node:
                val_to_node[val] = nid
        S = sorted(val_to_node.keys())
        S_set = set(S)

        # Build D1(S): val -> (op, node_a, node_b)
        d1_recipe: dict[int, tuple[str, int, int]] = {}
        n_S = len(S)
        for i in range(n_S):
            a = S[i]
            na = val_to_node[a]
            for j in range(i, n_S):
                b = S[j]
                nb = val_to_node[b]
                s_val = a + b
                if s_val <= p.value_limit and s_val not in S_set and s_val not in d1_recipe:
                    d1_recipe[s_val] = ("+", na, nb)
                d_val = b - a
                if d_val >= 1 and d_val not in S_set and d_val not in d1_recipe:
                    d1_recipe[d_val] = ("-", nb, na)
                if a <= p.value_limit // b:
                    m_val = a * b
                    if m_val not in S_set and m_val not in d1_recipe:
                        d1_recipe[m_val] = ("*", na, nb)

        D1_all = sorted(S_set | set(d1_recipe.keys()))
        D1_b = [x for x in D1_all if 2 <= x and x.bit_length() <= 40]
        D1_a = [x for x in D1_b if 15 <= x.bit_length() <= 35]
        if not D1_a or not D1_b:
            continue

        b_t = torch.tensor(D1_b, dtype=torch.int64, device=device)
        a_t = torch.tensor(D1_a, dtype=torch.int64, device=device)
        d1_lookup_t = torch.tensor(D1_all, dtype=torch.int64, device=device)
        n_d1 = d1_lookup_t.numel()

        big_S = [x for x in S if x.bit_length() >= 40 and x != t]
        if not big_S:
            big_S = [x for x in S[-20:] if x != t]
        offsets = [(0, "+")] + [(s, "+") for s in big_S] + [(s, "-") for s in big_S if t + s <= p.value_limit]

        found_plan = None
        for s_val, sign in offsets:
            v = t - s_val if sign == "+" else t + s_val
            if v <= 1 or v > p.value_limit:
                continue
            q_est = torch.div(v, a_t, rounding_mode="floor")
            idx = torch.searchsorted(b_t, q_est)
            for ii in (torch.clamp(idx - 1, 0, b_t.numel() - 1), torch.clamp(idx, 0, b_t.numel() - 1)):
                bv = b_t[ii]
                safe = bv <= (p.value_limit // a_t)
                prod = torch.where(safe, a_t * bv, torch.zeros_like(bv))
                r_abs = torch.abs(v - prod)
                pos = torch.clamp(torch.searchsorted(d1_lookup_t, r_abs), 0, n_d1 - 1)
                hit = safe & (r_abs > 0) & (r_abs <= p.value_limit) & (d1_lookup_t[pos] == r_abs)
                if not hit.any():
                    continue
                for hi in torch.nonzero(hit, as_tuple=False).flatten().tolist()[:10]:
                    av = int(a_t[hi].item())
                    bval = int(bv[hi].item())
                    rv = int(r_abs[hi].item())
                    pv = av * bval
                    ca = 0 if av in S_set else 1
                    cb = 0 if bval in S_set else 1
                    cr = 0 if rv in S_set else 1
                    new_c = ca + cb + 1 + cr + 1 + (0 if s_val == 0 else 1)
                    if new_c >= old_c:
                        continue
                    r_op = "+" if (v - pv) > 0 else "-"
                    # Build spliced DAG: append helper nodes for av, bval, rv, pv, pv±rv, (pv±rv)±s_val
                    new_nodes = list(nodes)
                    def ensure(val_x: int) -> int:
                        if val_x in val_to_node:
                            return val_to_node[val_x]
                        op_x, nx1, nx2 = d1_recipe[val_x]
                        nid_x = len(new_nodes)
                        new_nodes.append((val_x, op_x, nx1, nx2))
                        val_to_node[val_x] = nid_x
                        return nid_x

                    na = ensure(av)
                    nb = ensure(bval)
                    nr = ensure(rv)
                    # Check intermediate bounds
                    if pv < 1 or pv > p.value_limit:
                        continue
                    npv = len(new_nodes)
                    new_nodes.append((pv, "*", na, nb))
                    mid_val = pv + rv if r_op == "+" else pv - rv
                    if mid_val < 1 or mid_val > p.value_limit:
                        continue
                    nmid = len(new_nodes)
                    new_nodes.append((mid_val, r_op, npv, nr) if r_op == "+" else (mid_val, "-", npv, nr))
                    if s_val == 0:
                        if mid_val != t:
                            continue
                        new_t_node = nmid
                    else:
                        ns = val_to_node[s_val]
                        final_val = mid_val + s_val if sign == "+" else mid_val - s_val
                        if final_val != t:
                            continue
                        new_t_node = len(new_nodes)
                        new_nodes.append((final_val, sign, nmid, ns))

                    # Redirect any remaining non-removed node that used old t_node[t] -> new_t_node
                    old_tn = t_node[t]
                    remapped = []
                    for nid, (val_x, op_x, pi_x, pj_x) in enumerate(new_nodes):
                        if nid >= n_s and nid != new_t_node:
                            if pi_x == old_tn:
                                pi_x = new_t_node
                            if pj_x == old_tn:
                                pj_x = new_t_node
                        remapped.append((val_x, op_x, pi_x, pj_x))

                    # Quick check: schedule into 48 regs and validate
                    # Note: must insert new_nodes before descendants of old_tn
                    cand_prog = schedule_dag_48(p, remapped, n_s, target_set)
                    if cand_prog is not None and len(cand_prog) < best_len:
                        found_plan = (cand_prog, len(cand_prog), f"{av}*{bval}{r_op}{rv}{sign}{s_val}")
                        break
                if found_plan:
                    break
            if found_plan:
                break

        if found_plan:
            cand_prog, new_len, desc = found_plan
            delta = best_len - new_len
            print(f"  [VERIFIED WIN!] {p.puzzle_id} t={t}: {best_len} -> {new_len} (-{delta}) via {desc}")
            best_prog = cand_prog
            best_len = new_len
            gains += delta

    return best_prog, gains


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="submissions/submission_merge_v37.csv")
    ap.add_argument("--out", default="submissions/submission_merge_v38.csv")
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--min-priv", type=int, default=5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[APPLY-MITM] device={device} base={args.base} top_k={args.top_k} min_priv={args.min_priv}")

    puzzles = load_puzzles(ROOT / "data" / "puzzles.csv")
    progs = {}
    with open(ROOT / args.base, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r)
        for pid, raw in r:
            progs[pid] = json.loads(raw)

    base_total = sum(len(v) for v in progs.values())
    cands = sorted(puzzles, key=lambda p: -len(progs[p.puzzle_id]))[: args.top_k]

    t0 = time.time()
    total_gains = 0
    win_puzzles = 0
    for idx, p in enumerate(cands, 1):
        new_prog, g = optimize_puzzle(p, progs[p.puzzle_id], device, args.min_priv)
        if g > 0:
            progs[p.puzzle_id] = new_prog
            total_gains += g
            win_puzzles += 1
        if idx % 25 == 0:
            print(f"  [PROGRESS] {idx}/{len(cands)} puzzles | wins={win_puzzles} saved=-{total_gains} ({time.time()-t0:.1f}s)")

    out_path = ROOT / args.out
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for p in puzzles:
            w.writerow([p.puzzle_id, serialize_program(progs[p.puzzle_id])])

    ok, verified_score, errors, _ = validate_submission_csv(out_path, ROOT / "data" / "puzzles.csv")
    assert ok, f"Invalid output: {errors[:5]}"
    print(f"\n=== APPLY-MITM DONE ===")
    print(f"Base={base_total} -> Final={verified_score} (gain=-{base_total - verified_score}, puzzles_improved={win_puzzles}, elapsed={time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
