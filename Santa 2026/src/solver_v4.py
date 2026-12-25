"""Constructive solver v4: adds target-relation cluster pinning, exact residual
product/divisor search (r in P0 U P1), and factor-aware reduction on top of solver_v3.
"""

from __future__ import annotations

import bisect
import math
import random
from collections import defaultdict
from typing import Any

from src.exact_tiny import solve_exact_small
from src.referee import Puzzle
from src.solver_v3 import (
    _PoolState,
    _build_p1,
    _build_target_from_fresh,
    _closest_products,
    _expr_leaves,
    _find_short_expr,
    _seed_initial_basis,
)


def _analyze_target_clusters(puzzle: Puzzle) -> tuple[dict[int, list[int]], set[int], dict[int, int]]:
    """Find cheap target-to-target edges (close diffs & near small multiples).

    Returns:
      - children_of[u]: targets v that are cheaply derivable from u
      - anchor_bonus: set of targets that unlock >= 1 cheap child
      - best_parent_cost[v]: estimated log-size of residual from best parent
    """
    ts = sorted(set(puzzle.targets) - set(puzzle.starting_values))
    children_of: dict[int, list[int]] = defaultdict(list)
    best_parent_cost: dict[int, int] = {}
    anchor_bonus: set[int] = set()

    n = len(ts)
    for i in range(n):
        u = ts[i]
        for j in range(i + 1, n):
            v = ts[j]
            diff = v - u
            # Close additive difference (e.g. < 10^6, or < 0.1% of v)
            if diff < 1_000_000 or diff * 1000 < v:
                children_of[u].append(v)
                anchor_bonus.add(u)
                d_bits = diff.bit_length()
                if v not in best_parent_cost or d_bits < best_parent_cost[v]:
                    best_parent_cost[v] = d_bits
                continue
            # Near small multiple: v = q * u +/- r with q <= 5000 and r tiny
            q, r = divmod(v, u)
            if 2 <= q <= 5000:
                rem = min(r, u - r)
                if rem == 0 or rem < 100_000 or rem * 10000 < u:
                    children_of[u].append(v)
                    anchor_bonus.add(u)
                    r_bits = rem.bit_length() + q.bit_length()
                    if v not in best_parent_cost or r_bits < best_parent_cost[v]:
                        best_parent_cost[v] = r_bits

    return children_of, anchor_bonus, best_parent_cost


def _find_exact_4op_residual(
    t: int,
    p0_list: list[int],
    p0: set[int],
    p1: dict[int, tuple[str, int, int]],
    all_sorted: list[int],
    vl: int,
) -> tuple[int, Any] | None:
    """Fast check for exact 3..4-op formulas:
    - t = (a * b) +/- r   with a in p0, b in p0 U p1, r in p0 U p1
    - t = p1 +/- (p0 * b)
    - t = (a * b) +/- r   from top-40 closest products a*b (a, b in p0 U p1)
    """
    def node_cost(v: int) -> int:
        return 0 if v in p0 else 1

    def node_expr(v: int) -> Any:
        return v if v in p0 else p1[v]

    # 1. Exact t = d * q +/- r where d in p0, r in p0, q in p1 (cost 2..3!)
    for d in p0_list:
        if d <= 1:
            continue
        for r in p0_list:
            if r < t and (t - r) % d == 0:
                q = (t - r) // d
                if q in p0 or q in p1:
                    return (2 + node_cost(q), ("+", ("*", node_expr(q), d), r))
            if t + r <= vl and (t + r) % d == 0:
                q = (t + r) // d
                if q in p0 or q in p1:
                    return (2 + node_cost(q), ("-", ("*", node_expr(q), d), r))

    # 2. Exact t = d * q +/- r where d in p0, q in p1, r in p1 (cost 3..4!)
    best: tuple[int, Any] | None = None
    for d in p0_list:
        if d <= 1:
            continue
        q0 = t // d
        iq = bisect.bisect_left(all_sorted, q0)
        for k in range(max(0, iq - 4), min(len(all_sorted), iq + 5)):
            b = all_sorted[k]
            p = d * b
            if p > vl or p == t:
                continue
            rem = abs(t - p)
            if rem in p0 or rem in p1:
                c = 2 + node_cost(b) + node_cost(rem)
                if best is None or c < best[0]:
                    op = "+" if p < t else "-"
                    best = (c, (op, ("*", d, node_expr(b)), node_expr(rem)))

    # 3. Top-40 closest products a * b (a, b in p0 U p1), check if |t - a*b| in p0 U p1
    for p, a, b in _closest_products(all_sorted, t, vl, top_k=40):
        rem = abs(t - p)
        if rem == 0:
            c = 1 + node_cost(a) + node_cost(b)
            if best is None or c < best[0]:
                best = (c, ("*", node_expr(a), node_expr(b)))
        elif rem in p0 or rem in p1:
            c = 2 + node_cost(a) + node_cost(b) + node_cost(rem)
            if best is None or c < best[0]:
                op = "+" if p < t else "-"
                best = (c, (op, ("*", node_expr(a), node_expr(b)), node_expr(rem)))

    return best


def _best_approx_step_v4(
    t: int,
    p0_list: list[int],
    p0: set[int],
    p1: dict[int, tuple[str, int, int]],
    all_sorted: list[int],
    vl: int,
    *,
    top_k_mul: int = 24,
) -> tuple[float, int, Any, int] | None:
    def node_cost(v: int) -> int:
        return 0 if v in p0 else 1

    def node_expr(v: int) -> Any:
        return v if v in p0 else p1[v]

    best_score = float("inf")
    best_cand: tuple[int, Any, int] | None = None

    def consider(approx_val: int, op_cost: int, expr: Any) -> None:
        nonlocal best_score, best_cand
        if approx_val == t:
            sc = float(op_cost)
            if sc < best_score:
                best_score = sc
                best_cand = (approx_val, expr, 0)
            return
        err = abs(t - approx_val)
        if err >= t:
            return
        if err in p0:
            rem_cost = 0.0
        elif err in p1:
            rem_cost = 1.0
        else:
            # Slightly sharper entropy estimate
            rem_cost = 1.2 + 0.29 * math.log2(err)
        sc = op_cost + 1.0 + rem_cost
        if sc < best_score:
            best_score = sc
            best_cand = (approx_val, expr, t - approx_val)

    # 1. Single closest value in all_sorted
    idx = bisect.bisect_left(all_sorted, t)
    for k in (idx - 2, idx - 1, idx, idx + 1):
        if 0 <= k < len(all_sorted):
            u = all_sorted[k]
            consider(u, node_cost(u), node_expr(u))

    # 2. Exact multiplication t = q * d (d in p0)
    for d in p0_list:
        if d > 1 and t % d == 0:
            q = t // d
            if q in p0 or q in p1:
                consider(t, 1 + node_cost(q), ("*", node_expr(q), d))

    # 3. O(|all|) two-pointer closest a * b (wider top_k!)
    for p, a, b in _closest_products(all_sorted, t, vl, top_k=top_k_mul):
        c = 1 + node_cost(a) + node_cost(b)
        consider(p, c, ("*", node_expr(a), node_expr(b)))

    # 4. Closest a * b with a in p0, b in all_sorted (wider window!)
    for a in p0_list:
        if a <= 1:
            continue
        q = t // a
        iq = bisect.bisect_left(all_sorted, q)
        for k in range(max(0, iq - 2), min(len(all_sorted), iq + 3)):
            b = all_sorted[k]
            p = a * b
            if p <= vl:
                consider(p, 1 + node_cost(b), ("*", a, node_expr(b)))

    # 5. Also check p0[i] + p1[j] closest? Usually covered by step 1/3/4,
    #    but checking largest anchor a in p0 where t/a is near small p0 value helps ratios:
    if best_cand is None:
        return None
    return (best_score, best_cand[0], best_cand[1], best_cand[2])


def _build_target_v4(
    st: _PoolState,
    t: int,
    p0_list: list[int],
    p0: set[int],
    p1: dict[int, tuple[str, int, int]],
    all_sorted: list[int],
    *,
    top_k_mul: int = 24,
) -> None:
    vl = st.puzzle.value_limit
    # First check exact 3-4 op residual hit!
    ex4 = _find_exact_4op_residual(t, p0_list, p0, p1, all_sorted, vl)
    if ex4 is not None and ex4[0] <= 4:
        st.ensure_expr(ex4[1], set())
        return

    # Otherwise check if exact 5-op residual beats greedy approx
    cur_t = t
    terms: list[tuple[int, Any]] = []
    sign = 1
    for _ in range(12):
        if cur_t in p0:
            terms.append((sign, cur_t))
            cur_t = 0
            break
        if cur_t in p1:
            terms.append((sign, p1[cur_t]))
            cur_t = 0
            break
        res = _best_approx_step_v4(cur_t, p0_list, p0, p1, all_sorted, vl, top_k_mul=top_k_mul)
        if res is None:
            break
        _, _, expr, rem = res
        terms.append((sign, expr))
        if rem == 0:
            cur_t = 0
            break
        if rem > 0:
            cur_t = rem
        else:
            cur_t = -rem
            sign = -sign

    if cur_t != 0:
        if 1 not in st.val_to_reg:
            r0 = st.current_values()[0]
            st.emit_value("/", r0, r0, set())
        if cur_t == 1:
            terms.append((sign, 1))
        else:
            terms.append((sign, ("__BIN__", cur_t, 0)))

    # If ex4 exists and is strictly cheaper than terms estimate, use ex4!
    if ex4 is not None:
        # Rough op count of terms: count non-p0 nodes
        def est_ops(e: Any) -> int:
            if isinstance(e, int):
                return 0
            if isinstance(e, tuple) and e[0] == "__BIN__":
                return e[1].bit_length()
            return 1 + est_ops(e[1]) + est_ops(e[2])
        t_cost = max(0, len(terms) - 1) + sum(est_ops(e) for _, e in terms)
        if ex4[0] <= t_cost:
            st.ensure_expr(ex4[1], set())
            return

    def eval_term(e: Any) -> int:
        if isinstance(e, int):
            return e
        op, l, r = e
        if op == "__BIN__":
            return l
        if op == "+":
            return eval_term(l) + eval_term(r)
        if op == "-":
            return eval_term(l) - eval_term(r)
        if op == "*":
            return eval_term(l) * eval_term(r)
        return eval_term(l) // eval_term(r)

    def mat_term(e: Any, prot: set[int]) -> int:
        if isinstance(e, tuple) and e[0] == "__BIN__":
            val = e[1]
            if val in st.val_to_reg:
                return val
            prot_c = prot | {1}
            cur = 1
            for b in range(val.bit_length() - 2, -1, -1):
                cur = st.emit_value("+", cur, cur, prot_c)
                if (val >> b) & 1:
                    cur = st.emit_value("+", cur, 1, prot_c)
            return cur
        return st.ensure_expr(e, prot)

    pos_terms = [e for s, e in terms if s > 0]
    neg_terms = [e for s, e in terms if s < 0]

    all_term_leaves: set[int] = set()
    for e in pos_terms + neg_terms:
        if not (isinstance(e, tuple) and e[0] == "__BIN__"):
            _expr_leaves(e, all_term_leaves)

    if len(all_term_leaves) > st.puzzle.registers - 6:
        v0 = mat_term(pos_terms[0], set())
        if v0 == t:
            return
        if v0 < t:
            rem_t = t - v0
            _build_target_from_fresh(st, rem_t, {v0})
            st.emit_value("+", v0, rem_t, set())
        else:
            rem_t = v0 - t
            _build_target_from_fresh(st, rem_t, {v0})
            st.emit_value("-", v0, rem_t, set())
        return

    pos_with_val = sorted(((eval_term(e), e) for e in pos_terms), key=lambda x: x[0], reverse=True)
    neg_with_val = sorted(((eval_term(e), e) for e in neg_terms), key=lambda x: x[0], reverse=True)

    running_val: int | None = None
    pi = 0
    ni = 0
    while pi < len(pos_with_val) or ni < len(neg_with_val):
        prot = set(all_term_leaves)
        if running_val is not None:
            prot.add(running_val)
        if running_val is None:
            _, te = pos_with_val[pi]
            pi += 1
            running_val = mat_term(te, prot)
            continue
        did = False
        if pi < len(pos_with_val) and running_val + pos_with_val[pi][0] <= vl:
            _, te = pos_with_val[pi]
            pi += 1
            v = mat_term(te, prot)
            running_val = st.emit_value("+", running_val, v, prot - {v})
            did = True
        elif ni < len(neg_with_val) and running_val - neg_with_val[ni][0] >= 1:
            _, te = neg_with_val[ni]
            ni += 1
            v = mat_term(te, prot)
            running_val = st.emit_value("-", running_val, v, prot - {v})
            did = True
        if not did:
            found_idx = None
            for k in range(pi, len(pos_with_val)):
                if running_val + pos_with_val[k][0] <= vl:
                    found_idx = ("+", k)
                    break
            if found_idx is None:
                for k in range(ni, len(neg_with_val)):
                    if running_val - neg_with_val[k][0] >= 1:
                        found_idx = ("-", k)
                        break
            if found_idx is None:
                break
            if found_idx[0] == "+":
                k = found_idx[1]
                pos_with_val[pi], pos_with_val[k] = pos_with_val[k], pos_with_val[pi]
                _, te = pos_with_val[pi]
                pi += 1
                v = mat_term(te, prot)
                running_val = st.emit_value("+", running_val, v, prot - {v})
            else:
                k = found_idx[1]
                neg_with_val[ni], neg_with_val[k] = neg_with_val[k], neg_with_val[ni]
                _, te = neg_with_val[ni]
                ni += 1
                v = mat_term(te, prot)
                running_val = st.emit_value("-", running_val, v, prot - {v})

    assert running_val == t, f"Expected {t}, got {running_val}"


def _build_target_v4_simple(st: _PoolState, t: int, protect: set[int]) -> int:
    if t in st.val_to_reg:
        return t
    vl = st.puzzle.value_limit
    p0_list = st.current_values()
    p0 = set(p0_list)
    p1 = _build_p1(p0_list, p0, vl)
    short = _find_short_expr(t, p0_list, p0, p1, vl, max_depth=2)
    if short is not None:
        return st.ensure_expr(short[1], protect)
    return _build_target_from_fresh(st, t, protect)


def solve_v4(
    puzzle: Puzzle,
    *,
    seed_basis: str = "logspread",
    top_k_mul: int = 24,
    rng_seed: int = 0,
) -> list[list[Any]]:
    if puzzle.value_limit <= 500 and len(set(puzzle.targets) - set(puzzle.starting_values)) <= 8:
        ex, _ = solve_exact_small(puzzle, max_states=100_000, max_depth=10)
        if ex is not None:
            return ex

    _ = random.Random(rng_seed)
    st = _PoolState.from_puzzle(puzzle, evict_mode="future")
    if not st.remaining:
        return []

    vl = puzzle.value_limit
    children_of, anchor_bonus, _ = _analyze_target_clusters(puzzle)
    _seed_initial_basis(st, seed_basis)

    while st.remaining:
        # Dynamically pin values that are anchors for STILL-UNBUILT targets (capped to <= 12 pins!)
        pins = {1} if 1 in st.val_to_reg else set()
        for u in anchor_bonus:
            if u in st.val_to_reg and any(c in st.remaining for c in children_of[u]):
                pins.add(u)
                if len(pins) >= 12:
                    break
        st.pinned = pins

        p0_list = st.current_values()
        p0 = set(p0_list)
        p1 = _build_p1(p0_list, p0, vl)

        # 1. Grab ANY target reachable in 0..3 ops immediately
        best_cheap: tuple[int, int, Any] | None = None
        for t in sorted(st.remaining):
            res = _find_short_expr(t, p0_list, p0, p1, vl, max_depth=3)
            if res is not None:
                c, expr = res
                if best_cheap is None or c < best_cheap[0]:
                    best_cheap = (c, t, expr)
                    if c <= 1:
                        break
        if best_cheap is not None:
            _, t, expr = best_cheap
            st.ensure_expr(expr, set())
            continue

        all_sorted = sorted(p0 | set(p1.keys()))
        rem_list = sorted(st.remaining)

        # 2. Pick next target: lowest estimated cost, with cluster-unlock bonus!
        best_sc = float("inf")
        next_t = rem_list[0]
        for t in rem_list:
            approx = _best_approx_step_v4(t, p0_list, p0, p1, all_sorted, vl, top_k_mul=top_k_mul)
            sc = approx[0] if approx is not None else float(t.bit_length())
            # Prefer building targets that immediately unlock close/multiple children!
            n_children = sum(1 for c in children_of.get(t, ()) if c in st.remaining)
            if n_children:
                sc -= 1.5 * min(3, n_children)
            if sc < best_sc:
                best_sc = sc
                next_t = t

        _build_target_v4(st, next_t, p0_list, p0, p1, all_sorted, top_k_mul=top_k_mul)

    return st.prog
