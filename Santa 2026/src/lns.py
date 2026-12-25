"""DAG Large Neighborhood Search (LNS) + exact local rewrite for Santa 2026."""

from __future__ import annotations

import bisect
import math
import random
import time
from collections import defaultdict
from typing import Any

from src.dag import ValueDAG, compile_dag, program_to_dag
from src.referee import Puzzle, validate_program


def _build_children(dag: ValueDAG) -> dict[int, set[int]]:
    ch: dict[int, set[int]] = defaultdict(set)
    for v, (_, a, b) in dag.ops.items():
        ch[a].add(v)
        ch[b].add(v)
    return ch


def _descendants(root: int, children: dict[int, set[int]]) -> set[int]:
    seen: set[int] = set()
    stack = [root]
    while stack:
        x = stack.pop()
        for c in children.get(x, ()):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return seen


def _exclusive_cone(targets_to_drop: set[int], dag: ValueDAG) -> ValueDAG:
    """Return a cloned DAG with targets_to_drop removed and dead nodes cleaned up."""
    sv = dag.sv_set
    keep_targets = dag.required - targets_to_drop
    needed: set[int] = set()
    stack = list(keep_targets)
    while stack:
        v = stack.pop()
        if v in sv or v in needed:
            continue
        spec = dag.ops.get(v)
        if spec is None:
            continue
        needed.add(v)
        _, a, b = spec
        if a not in sv and a not in needed:
            stack.append(a)
        if b not in sv and b not in needed:
            stack.append(b)
    return ValueDAG(
        starting_values=dag.starting_values,
        targets=dag.targets,
        value_limit=dag.value_limit,
        registers=dag.registers,
        ops={v: dag.ops[v] for v in needed},
    )


def _find_exact_chain_small(
    t: int,
    avail_list: list[int],
    avail_set: set[int],
    vl: int,
    max_ops: int,
) -> dict[int, tuple[str, int, int]] | None:
    """Find a <= max_ops (0..3) exact addition of nodes from avail_set hitting t."""
    if t in avail_set:
        return {}
    if max_ops <= 0:
        return None

    # 1 op: a op b == t
    # Check +, -, *, /
    for a in avail_list:
        b = t - a
        if b in avail_set and b >= a:
            return {t: ("+", a, b)}
        b = a - t
        if b in avail_set and b > 0:
            return {t: ("-", a, b)}
        if a > 1:
            if t % a == 0:
                q = t // a
                if q in avail_set and q >= a:
                    return {t: ("*", a, q)}
            if a > t and a % t == 0:
                q = a // t
                if q in avail_set:
                    return {t: ("/", a, q)}
    # Check a / a == 1
    if t == 1 and avail_list:
        a = avail_list[0]
        return {1: ("/", a, a)}

    if max_ops <= 1:
        return None

    # Build bounded P1 for 2..3 op checks (keep fast even when avail_list is large)
    sub = avail_list
    if len(sub) > 100:
        # Keep smallest 25 + largest 25 + 50 evenly spaced (or closest to t)
        s = sorted(avail_list)
        idx = bisect.bisect_left(s, t)
        pick = set(s[:25]) | set(s[-25:]) | set(s[max(0, idx - 15):min(len(s), idx + 15)])
        step = max(1, len(s) // 40)
        pick |= set(s[::step])
        sub = sorted(pick)

    p1: dict[int, tuple[str, int, int]] = {}
    n = len(sub)
    for i in range(n):
        a = sub[i]
        v = a + a
        if v <= vl and v not in avail_set and v not in p1:
            p1[v] = ("+", a, a)
        v = a * a
        if v <= vl and v not in avail_set and v not in p1:
            p1[v] = ("*", a, a)
        if 1 not in avail_set and 1 not in p1:
            p1[1] = ("/", a, a)
        for j in range(i + 1, n):
            b = sub[j]
            v = a + b
            if v <= vl and v not in avail_set and v not in p1:
                p1[v] = ("+", a, b)
            v = b - a
            if v not in avail_set and v not in p1:
                p1[v] = ("-", b, a)
            if a > 1:
                v = a * b
                if v <= vl and v not in avail_set and v not in p1:
                    p1[v] = ("*", a, b)
                if b % a == 0:
                    v = b // a
                    if v not in avail_set and v not in p1:
                        p1[v] = ("/", b, a)

    # 2 ops: p1 op a or a op p1
    for a in avail_list:
        x = t - a
        if x in p1:
            return {x: p1[x], t: ("+", x, a)}
        x = t + a
        if x <= vl and x in p1:
            return {x: p1[x], t: ("-", x, a)}
        if a > t:
            x = a - t
            if x in p1:
                return {x: p1[x], t: ("-", a, x)}
        if a > 1:
            if t % a == 0:
                x = t // a
                if x in p1:
                    return {x: p1[x], t: ("*", x, a)}
            x = t * a
            if x <= vl and x in p1:
                return {x: p1[x], t: ("/", x, a)}

    if max_ops <= 2:
        return None

    # 3 ops: p1 op p1'
    for u, su in p1.items():
        if u < t:
            v = t - u
            sv = p1.get(v)
            if sv is not None:
                out = {u: su, v: sv, t: ("+", u, v)} if u != v else {u: su, t: ("+", u, u)}
                return out
            if u > 1 and u * u <= t and t % u == 0:
                q = t // u
                sq = p1.get(q)
                if sq is not None:
                    out = {u: su, q: sq, t: ("*", u, q)} if u != q else {u: su, t: ("*", u, u)}
                    return out
        v = t + u
        if v <= vl:
            sv = p1.get(v)
            if sv is not None:
                return {u: su, v: sv, t: ("-", v, u)}
        if u > t:
            v = u - t
            sv = p1.get(v)
            if sv is not None:
                return {u: su, v: sv, t: ("-", u, v)}
        if u > 1:
            prod = t * u
            if prod <= vl:
                sp = p1.get(prod)
                if sp is not None:
                    return {u: su, prod: sp, t: ("/", prod, u)}

    return None


def lns_improve(
    puzzle: Puzzle,
    program: list[list[Any]],
    *,
    time_budget: float = 0.5,
    max_iters: int = 200,
    seed: int = 0,
    accept_equal_prob: float = 0.25,
) -> tuple[list[list[Any]], dict[str, int]]:
    """Improve a valid program via DAG destroy-and-rebuild + 1-node/target bypass."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    vl = puzzle.value_limit
    sv_set = set(puzzle.starting_values)

    cur_dag = program_to_dag(puzzle, program)
    cur_prog = compile_dag(cur_dag)
    if cur_prog is None:
        cur_prog = program
    else:
        vr = validate_program(puzzle, cur_prog)
        if not vr.valid or vr.length > len(program):
            cur_prog = program

    best_prog = cur_prog
    best_len = len(best_prog)
    cur_len = cur_dag.size()

    stats = {"iters": 0, "accepted": 0, "improved": 0, "reg_reject": 0}
    req_list = sorted(cur_dag.required)
    if not req_list or cur_len <= len(req_list):
        return best_prog, stats

    for it in range(max_iters):
        if time.perf_counter() - t0 >= time_budget:
            break
        stats["iters"] += 1

        # Alternate between:
        # (1) Single-target exclusive-cone destroy & rebuild (exact 0..3 ops)
        # (2) Random internal node bypass (rewrite a single consumer or node in 1..2 ops)
        if rng.random() < 0.7:
            t = rng.choice(req_list)
            base_dag = _exclusive_cone({t}, cur_dag)
            saved = cur_dag.size() - base_dag.size()
            if saved <= 1:
                continue
            avail_set = sv_set | set(base_dag.ops.keys())
            avail_list = sorted(avail_set)
            # Try to rebuild t in <= saved ops (3 ops max here for speed)
            max_new = min(3, saved)
            new_ops = _find_exact_chain_small(t, avail_list, avail_set, vl, max_ops=max_new)
            if new_ops is None:
                continue
            new_len = base_dag.size() + len(new_ops)
            if new_len > cur_len:
                continue
            if new_len == cur_len and rng.random() > accept_equal_prob:
                continue
            cand_dag = base_dag.clone()
            cand_dag.ops.update(new_ops)
            cand_dag.cleanup()
            if not cand_dag.is_complete():
                continue
            cand_prog = compile_dag(cand_dag)
            if cand_prog is None:
                stats["reg_reject"] += 1
                continue
            cur_dag = cand_dag
            cur_len = cur_dag.size()
            stats["accepted"] += 1
            if len(cand_prog) < best_len:
                vr = validate_program(puzzle, cand_prog)
                if vr.valid and vr.length < best_len:
                    best_prog = cand_prog
                    best_len = vr.length
                    stats["improved"] += 1
        else:
            # Pick a non-target internal node v and try to re-express v's children or v itself
            nodes = list(cur_dag.ops.keys())
            if not nodes:
                continue
            v = rng.choice(nodes)
            children = _build_children(cur_dag)
            desc = _descendants(v, children)
            forbidden = desc | {v}
            avail_set = (sv_set | set(cur_dag.ops.keys())) - forbidden
            if not avail_set:
                continue
            # Can we re-express v itself in 1 op differently (plateau move) OR bypass v for all its children?
            direct_children = list(children.get(v, ()))
            if not direct_children or len(direct_children) > 3:
                continue
            # Check if every direct child can be rewritten without v using 1 op from avail_set
            avail_list = sorted(avail_set)
            replacements: dict[int, tuple[str, int, int]] = {}
            ok_all = True
            for c in direct_children:
                if c in avail_set:
                    continue
                res = _find_exact_chain_small(c, avail_list, avail_set, vl, max_ops=1)
                if res is None:
                    ok_all = False
                    break
                replacements.update(res)
            if not ok_all:
                continue
            cand_dag = cur_dag.clone()
            cand_dag.ops.update(replacements)
            cand_dag.cleanup()
            if cand_dag.size() > cur_len:
                continue
            if cand_dag.size() == cur_len and rng.random() > accept_equal_prob:
                continue
            if not cand_dag.is_complete():
                continue
            cand_prog = compile_dag(cand_dag)
            if cand_prog is None:
                stats["reg_reject"] += 1
                continue
            cur_dag = cand_dag
            cur_len = cur_dag.size()
            stats["accepted"] += 1
            if len(cand_prog) < best_len:
                vr = validate_program(puzzle, cand_prog)
                if vr.valid and vr.length < best_len:
                    best_prog = cand_prog
                    best_len = vr.length
                    stats["improved"] += 1

    return best_prog, stats
