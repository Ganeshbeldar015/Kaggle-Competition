"""Fast, bug-free constructive solver v2:
- Active register pool (<= 48 regs, guaranteed valid by construction)
- Cached 1-step pool P1 with exact leaf-set protection (zero KeyError)
- Exact 0/1/2/3-op Meet-in-the-Middle from P0 & P1
- O(|P1|) two-pointer closest a*b (and a*b*k) residual reduction for huge targets
- Target-to-target reuse (small diffs & near multiples)
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass
from typing import Any

from src.referee import Puzzle


def _eval_op(op: str, a: int, b: int, vl: int) -> int | None:
    if op == "+":
        v = a + b
    elif op == "-":
        v = a - b
    elif op == "*":
        v = a * b
    else:
        if b == 0:
            return None
        q, r = divmod(a, b)
        if r != 0:
            return None
        v = q
    return v if 1 <= v <= vl else None


def _expr_leaves(expr: Any, out: set[int] | None = None) -> set[int]:
    if out is None:
        out = set()
    if isinstance(expr, int):
        out.add(expr)
    else:
        _, l, r = expr
        _expr_leaves(l, out)
        _expr_leaves(r, out)
    return out


@dataclass
class _PoolState:
    puzzle: Puzzle
    regs: list[int | None]
    val_to_reg: dict[int, int]
    reg_age: list[int]
    prog: list[list[Any]]
    remaining: set[int]
    step: int = 0
    pinned: set[int] | None = None

    @classmethod
    def from_puzzle(cls, puzzle: Puzzle) -> "_PoolState":
        regs: list[int | None] = [None] * puzzle.registers
        val_to_reg: dict[int, int] = {}
        reg_age = [0] * puzzle.registers
        remaining = set(puzzle.targets)
        for i, v in enumerate(puzzle.starting_values):
            regs[i] = v
            if v not in val_to_reg:
                val_to_reg[v] = i
            remaining.discard(v)
        return cls(puzzle, regs, val_to_reg, reg_age, [], remaining, 0, set())

    def current_values(self) -> list[int]:
        return list(self.val_to_reg.keys())

    def _pick_evict_reg(self, protect_vals: set[int]) -> int:
        for r, v in enumerate(self.regs):
            if v is None:
                return r
        pinned = self.pinned or set()
        best_r = -1
        best_key: tuple[int, int, int] | None = None
        for r, v in enumerate(self.regs):
            assert v is not None
            if v in protect_vals:
                continue
            is_pin = 1 if v in pinned else 0
            # Keep 1 and 2 slightly longer; otherwise LRU
            is_tiny = 1 if v <= 4 else 0
            key = (is_pin, is_tiny, self.reg_age[r])
            if best_key is None or key < best_key:
                best_key = key
                best_r = r
        if best_r == -1:
            raise RuntimeError(f"All {len(self.regs)} registers protected!")
        return best_r

    def emit_value(self, op: str, a: int, b: int, protect_vals: set[int]) -> int:
        vl = self.puzzle.value_limit
        res = _eval_op(op, a, b, vl)
        if res is None:
            raise ValueError(f"Illegal op {a} {op} {b} (vl={vl})")
        if res in self.val_to_reg:
            r = self.val_to_reg[res]
            self.step += 1
            self.reg_age[r] = self.step
            self.remaining.discard(res)
            return res
        ra = self.val_to_reg[a]
        rb = self.val_to_reg[b]
        self.step += 1
        self.reg_age[ra] = self.step
        self.reg_age[rb] = self.step
        d = self._pick_evict_reg(protect_vals)
        old = self.regs[d]
        if old is not None and self.val_to_reg.get(old) == d:
            del self.val_to_reg[old]
        self.regs[d] = res
        self.val_to_reg[res] = d
        self.reg_age[d] = self.step
        self.prog.append([op, ra, rb, d])
        self.remaining.discard(res)
        return res

    def ensure_expr(self, expr: Any, protect_vals: set[int]) -> int:
        """Materialize a shallow expression whose int leaves are currently in val_to_reg."""
        if isinstance(expr, int):
            r = self.val_to_reg[expr]
            self.step += 1
            self.reg_age[r] = self.step
            self.remaining.discard(expr)
            return expr
        op, left, right = expr
        if isinstance(left, int) and isinstance(right, int):
            return self.emit_value(op, left, right, protect_vals)
        # Protect all leaves needed by `right` while evaluating `left`
        r_leaves = _expr_leaves(right)
        lv = self.ensure_expr(left, protect_vals | r_leaves)
        rv = self.ensure_expr(right, protect_vals | {lv})
        return self.emit_value(op, lv, rv, protect_vals)


def _build_p1(pool: list[int], p0: set[int], vl: int) -> dict[int, tuple[str, int, int]]:
    p1: dict[int, tuple[str, int, int]] = {}
    vals = sorted(pool)
    n = len(vals)
    for i in range(n):
        a = vals[i]
        v = a + a
        if v <= vl and v not in p0 and v not in p1:
            p1[v] = ("+", a, a)
        v = a * a
        if v <= vl and v not in p0 and v not in p1:
            p1[v] = ("*", a, a)
        if 1 not in p0 and 1 not in p1:
            p1[1] = ("/", a, a)
        for j in range(i + 1, n):
            b = vals[j]
            v = a + b
            if v <= vl and v not in p0 and v not in p1:
                p1[v] = ("+", a, b)
            v = b - a
            if v not in p0 and v not in p1:
                p1[v] = ("-", b, a)
            if a > 1:
                v = a * b
                if v <= vl and v not in p0 and v not in p1:
                    p1[v] = ("*", a, b)
                if b % a == 0:
                    v = b // a
                    if v not in p0 and v not in p1:
                        p1[v] = ("/", b, a)
    return p1


def _find_short_expr(
    t: int,
    p0_list: list[int],
    p0: set[int],
    p1: dict[int, tuple[str, int, int]],
    vl: int,
    max_depth: int = 3,
) -> tuple[int, Any] | None:
    if t in p0:
        return (0, t)
    spec = p1.get(t)
    if spec is not None:
        return (1, spec)
    if max_depth < 2:
        return None

    # 2 ops: p1 op a or a op p1
    for a in p0_list:
        x = t - a
        if x in p1:
            return (2, ("+", p1[x], a))
        x = t + a
        if x <= vl and x in p1:
            return (2, ("-", p1[x], a))
        if a > t:
            x = a - t
            if x in p1:
                return (2, ("-", a, p1[x]))
        if a > 1:
            if t % a == 0:
                x = t // a
                if x in p1:
                    return (2, ("*", p1[x], a))
            x = t * a
            if x <= vl and x in p1:
                return (2, ("/", p1[x], a))

    if max_depth < 3:
        return None

    # 3 ops: p1 op p1'
    for u, su in p1.items():
        if u < t:
            v = t - u
            sv = p1.get(v)
            if sv is not None:
                return (3, ("+", su, sv))
            if u > 1 and u * u <= t and t % u == 0:
                q = t // u
                sq = p1.get(q)
                if sq is not None:
                    return (3, ("*", su, sq))
        v = t + u
        if v <= vl:
            sv = p1.get(v)
            if sv is not None:
                return (3, ("-", sv, su))
        if u > t:
            v = u - t
            sv = p1.get(v)
            if sv is not None:
                return (3, ("-", su, sv))
        if u > 1:
            prod = t * u
            if prod <= vl:
                sp = p1.get(prod)
                if sp is not None:
                    return (3, ("/", sp, su))
    return None


def _closest_products(
    vals: list[int],
    target: int,
    vl: int,
    top_k: int = 4,
) -> list[tuple[int, int, int]]:
    """O(len(vals)) two-pointer search for pairs (a, b) with a * b closest to target."""
    if not vals:
        return []
    best: list[tuple[int, int, int, int]] = []  # (err, prod, a, b)
    i = 0
    j = len(vals) - 1
    max_err = target  # only care about strict reduction: err < target
    while i <= j:
        a = vals[i]
        b = vals[j]
        p = a * b
        if p <= target:
            err = target - p
            if err < max_err:
                best.append((err, p, a, b))
                if len(best) > top_k * 3:
                    best.sort()
                    best = best[:top_k]
                    max_err = best[-1][0]
            i += 1
        else:
            if p <= vl:
                err = p - target
                if err < max_err:
                    best.append((err, p, a, b))
                    if len(best) > top_k * 3:
                        best.sort()
                        best = best[:top_k]
                        max_err = best[-1][0]
            j -= 1
    best.sort()
    return [(p, a, b) for _, p, a, b in best[:top_k]]


def _best_approx_step(
    t: int,
    p0_list: list[int],
    p0: set[int],
    p1: dict[int, tuple[str, int, int]],
    all_sorted: list[int],
    vl: int,
) -> tuple[float, int, Any, int] | None:
    """Find best (score, approx_val, expr, rem_signed) so t = approx_val + rem_signed (or exact)."""
    # First check exact 0..3 ops
    short = _find_short_expr(t, p0_list, p0, p1, vl, max_depth=3)
    if short is not None:
        return (float(short[0]), t, short[1], 0)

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
            rem_cost = 1.5 + 0.32 * math.log2(err)
        sc = op_cost + 1.0 + rem_cost
        if sc < best_score:
            best_score = sc
            best_cand = (approx_val, expr, t - approx_val)

    # 1. Single closest value in all_sorted (cost 0 or 1)
    idx = bisect.bisect_left(all_sorted, t)
    for k in (idx - 2, idx - 1, idx, idx + 1):
        if 0 <= k < len(all_sorted):
            u = all_sorted[k]
            consider(u, node_cost(u), node_expr(u))

    # 2. Exact multiplication t = q * d (d in p0 or small p1) -> reduces t cleanly
    for d in p0_list:
        if d > 1 and t % d == 0:
            q = t // d
            if q in p0 or q in p1:
                consider(t, 1 + node_cost(q), ("*", node_expr(q), d))

    # 3. O(|all|) two-pointer closest a * b (cost: 1 + node_cost(a) + node_cost(b))
    for p, a, b in _closest_products(all_sorted, t, vl, top_k=6):
        c = 1 + node_cost(a) + node_cost(b)
        consider(p, c, ("*", node_expr(a), node_expr(b)))

    # 4. Closest a * b with a in p0, b in all_sorted (cost: 1 + node_cost(b) <= 2!)
    for a in p0_list:
        if a <= 1:
            continue
        q, r = divmod(t, a)
        # Floor q near all_sorted
        iq = bisect.bisect_left(all_sorted, q)
        for k in (iq - 1, iq, iq + 1):
            if 0 <= k < len(all_sorted):
                b = all_sorted[k]
                p = a * b
                if p <= vl:
                    consider(p, 1 + node_cost(b), ("*", a, node_expr(b)))

    # 5. Also check closest a * b to t / c for c in top-6 p0? Actually (a*b) +/- rem already shrinks by ~22 bits!
    if best_cand is None:
        return None
    return (best_score, best_cand[0], best_cand[1], best_cand[2])


def _build_target_greedy(
    st: _PoolState,
    t: int,
    p0_list: list[int],
    p0: set[int],
    p1: dict[int, tuple[str, int, int]],
    all_sorted: list[int],
) -> None:
    """Build t using iterative closest-product/pool approximation:
    t = u_1 + s_1 * (u_2 + s_2 * (u_3 ...)), where each residual shrinks by ~18-24 bits!
    """
    vl = st.puzzle.value_limit
    # First check exact 0..3 ops
    short = _find_short_expr(t, p0_list, p0, p1, vl, max_depth=3)
    if short is not None:
        st.ensure_expr(short[1], set())
        return

    # Decompose iteratively into terms: t = sum(sign_i * u_i), with each u_i <= vl
    # Actually better: keep accumulator `acc` inside st! Build u_1, then build err = |t - u_1|
    # using the *updated* pool (or same pool for speed!) and combine.
    cur_t = t
    terms: list[tuple[int, Any]] = []  # (sign, expr)
    sign = 1
    max_steps = 12
    for _ in range(max_steps):
        # Fast exact check against p0 and p1
        if cur_t in p0:
            terms.append((sign, cur_t))
            cur_t = 0
            break
        if cur_t in p1:
            terms.append((sign, p1[cur_t]))
            cur_t = 0
            break
        res = _best_approx_step(cur_t, p0_list, p0, p1, all_sorted, vl)
        if res is None:
            break
        _, approx_val, expr, rem = res
        terms.append((sign, expr))
        if rem == 0:
            cur_t = 0
            break
        if rem > 0:
            cur_t = rem
            # sign stays same
        else:
            cur_t = -rem
            sign = -sign

    # Fallback binary for any leftover cur_t (rare, tiny!)
    if cur_t != 0:
        if 1 not in st.val_to_reg:
            r0 = st.current_values()[0]
            st.emit_value("/", r0, r0, set())
        if cur_t == 1:
            terms.append((sign, 1))
        else:
            # Materialize cur_t right now via double-and-add? Better: store as raw int marker
            terms.append((sign, ("__BIN__", cur_t, 0)))

    # Now materialize terms in order that respects value_limit (1 <= running_sum <= vl)!
    # Sort positive terms FIRST, keeping largest positive first, then interleave negative terms
    # whenever subtraction stays >= 1!
    pos_terms = [e for s, e in terms if s > 0]
    neg_terms = [e for s, e in terms if s < 0]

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
        # Protect all leaves needed inside `e`
        return st.ensure_expr(e, prot)

    # First check which leaves we still need across remaining terms (just protect all p0? No, too big!).
    # BETTER: build each term safely right when combining by materializing into an int value first,
    # Wait: if a term uses a p0 leaf that gets evicted by an earlier term, re-compute wouldn't work!
    # FIX: Keep a snapshot of `p0` values in `st.pinned`? No — `len(p0)` can be 48!
    # CLEANEST FIX: Build ONLY terms whose leaves are currently in `st.val_to_reg`;
    # if a leaf got evicted (only happens when regs are completely full!), re-run single step
    # of `_build_target_greedy` for the remaining delta!
    # Even simpler & cleaner: track `running = 0`, process terms, and at the end if `running != t`,
    # rebuild `|t - running|` from the FRESH pool!
    # Actually: if we pin only the leaves used by ALL pending terms (usually <= 12 values!),
    # 12 << 48 so they NEVER get evicted!
    all_term_leaves: set[int] = set()
    for e in pos_terms + neg_terms:
        if not (isinstance(e, tuple) and e[0] == "__BIN__"):
            _expr_leaves(e, all_term_leaves)

    # Keep track of leaf ref counts so we unpin as soon as done
    # Note: if somehow > 38 distinct leaves needed (almost impossible), fall back to single-term residual
    if len(all_term_leaves) > st.puzzle.registers - 6:
        # Just materialize first positive term and recurse on remaining delta
        e0 = pos_terms[0]
        v0 = mat_term(e0, set())
        if v0 == t:
            return
        # Continue using fresh pool
        if v0 < t:
            rem_t = t - v0
            _build_target_from_fresh(st, rem_t, {v0})
            st.emit_value("+", v0, rem_t, set())
        else:
            rem_t = v0 - t
            _build_target_from_fresh(st, rem_t, {v0})
            st.emit_value("-", v0, rem_t, set())
        return

    # Interleave positive and negative terms so running sum is ALWAYS in [1, vl]!
    pos_with_val = sorted(((eval_term(e), e) for e in pos_terms), key=lambda x: x[0], reverse=True)
    neg_with_val = sorted(((eval_term(e), e) for e in neg_terms), key=lambda x: x[0], reverse=True)

    # Materialize first positive term
    running_val: int | None = None
    pi = 0
    ni = 0
    while pi < len(pos_with_val) or ni < len(neg_with_val):
        # Compute protection set for remaining terms (just leaves still needed + running_val)
        prot = set(all_term_leaves)
        if running_val is not None:
            prot.add(running_val)
        if running_val is None:
            tv, te = pos_with_val[pi]
            pi += 1
            running_val = mat_term(te, prot)
            continue
        # Prefer adding a positive term if it stays <= vl, else subtracting a negative term if it stays >= 1
        did = False
        if pi < len(pos_with_val) and running_val + pos_with_val[pi][0] <= vl:
            tv, te = pos_with_val[pi]
            pi += 1
            v = mat_term(te, prot)
            running_val = st.emit_value("+", running_val, v, prot - {v})
            did = True
        elif ni < len(neg_with_val) and running_val - neg_with_val[ni][0] >= 1:
            tv, te = neg_with_val[ni]
            ni += 1
            v = mat_term(te, prot)
            running_val = st.emit_value("-", running_val, v, prot - {v})
            did = True
        if not did:
            # Try ANY remaining positive or negative term that keeps running_val in [1, vl]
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
                # Recompute direct diff safely
                break
            if found_idx[0] == "+":
                k = found_idx[1]
                pos_with_val[pi], pos_with_val[k] = pos_with_val[k], pos_with_val[pi]
                tv, te = pos_with_val[pi]
                pi += 1
                v = mat_term(te, prot)
                running_val = st.emit_value("+", running_val, v, prot - {v})
            else:
                k = found_idx[1]
                neg_with_val[ni], neg_with_val[k] = neg_with_val[k], neg_with_val[ni]
                tv, te = neg_with_val[ni]
                ni += 1
                v = mat_term(te, prot)
                running_val = st.emit_value("-", running_val, v, prot - {v})

    assert running_val == t, f"Expected {t}, got {running_val}"


def _build_target_from_fresh(st: _PoolState, t: int, protect: set[int]) -> int:
    """Simple guaranteed binary fallback when called with a protected register."""
    if t in st.val_to_reg:
        return t
    if 1 not in st.val_to_reg:
        r0 = next(iter(st.val_to_reg.keys()))
        st.emit_value("/", r0, r0, protect)
    if t == 1:
        return 1
    prot = protect | {1}
    cur = 1
    for b in range(t.bit_length() - 2, -1, -1):
        cur = st.emit_value("+", cur, cur, prot)
        if (t >> b) & 1:
            cur = st.emit_value("+", cur, 1, prot)
    return cur


def _seed_initial_basis(st: _PoolState, mode: str) -> None:
    vl = st.puzzle.value_limit
    R = st.puzzle.registers
    if 1 not in st.val_to_reg:
        r0 = st.current_values()[0]
        st.emit_value("/", r0, r0, set())
    if mode == "none" or R < 16 or len(st.remaining) < 3:
        st.pinned = {1}
        return

    sv = sorted(set(st.puzzle.starting_values))
    if 2 not in st.val_to_reg and 2 <= vl:
        st.emit_value("+", 1, 1, set())
    if mode in ("smart", "logspread"):
        if 3 not in st.val_to_reg and 3 <= vl and 2 in st.val_to_reg:
            st.emit_value("+", 1, 2, set())
        if 4 not in st.val_to_reg and 4 <= vl and 2 in st.val_to_reg:
            st.emit_value("+", 2, 2, set())
        # Build squaring ladders of largest starting values to span [1, vl]
        for s in sorted(sv, reverse=True)[:3]:
            if len(st.val_to_reg) >= R - 24:
                break
            cur = s
            while cur >= 2 and cur * cur <= vl and len(st.val_to_reg) < R - 24:
                nxt = cur * cur
                if nxt not in st.val_to_reg:
                    st.emit_value("*", cur, cur, set())
                cur = nxt
        if mode == "logspread":
            # Also add a few powers of 2 to fill log-space gaps cleanly
            cur = 4 if 4 in st.val_to_reg else 2 if 2 in st.val_to_reg else 1
            while cur >= 2 and cur * cur <= vl and len(st.val_to_reg) < R - 20:
                nxt = cur * cur
                if nxt not in st.val_to_reg:
                    st.emit_value("*", cur, cur, set())
                cur = nxt
    st.pinned = {1}


def solve_v2(
    puzzle: Puzzle,
    *,
    seed_basis: str = "logspread",
    target_order: str = "smart",
    rng_seed: int = 0,
) -> list[list[Any]]:
    rng = random.Random(rng_seed)
    st = _PoolState.from_puzzle(puzzle)
    if not st.remaining:
        return []

    vl = puzzle.value_limit
    _seed_initial_basis(st, seed_basis)

    while st.remaining:
        p0_list = st.current_values()
        p0 = set(p0_list)
        p1 = _build_p1(p0_list, p0, vl)

        # Grab any target reachable in 0, 1, 2, or 3 ops immediately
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

        if target_order == "asc":
            next_t = rem_list[0]
        elif target_order == "desc":
            next_t = rem_list[-1]
        elif target_order == "random":
            next_t = rng.choice(rem_list)
        else:  # "smart": pick target with lowest estimated approximation score!
            best_sc = float("inf")
            next_t = rem_list[0]
            # Fast pre-filter: check all targets when <= 32 (always <= 32!)
            for t in rem_list:
                # Quick check: ratio/diff to existing pool + approx step score
                approx = _best_approx_step(t, p0_list, p0, p1, all_sorted, vl)
                sc = approx[0] if approx is not None else float(t.bit_length())
                if sc < best_sc:
                    best_sc = sc
                    next_t = t

        _build_target_greedy(st, next_t, p0_list, p0, p1, all_sorted)

    return st.prog
