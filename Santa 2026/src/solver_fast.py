"""Fast constructive solver: active register pool + 1..3-step MITM + Euclidean/ratio/diff decomposition."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from src.referee import Puzzle, validate_program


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


@dataclass
class _PoolState:
    """Tracks exact register file contents (guaranteed valid by construction)."""

    puzzle: Puzzle
    regs: list[int | None]
    val_to_reg: dict[int, int]
    reg_age: list[int]  # step when last written or used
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
        return cls(
            puzzle=puzzle,
            regs=regs,
            val_to_reg=val_to_reg,
            reg_age=reg_age,
            prog=[],
            remaining=remaining,
            step=0,
            pinned=set(),
        )

    def current_values(self) -> list[int]:
        return list(self.val_to_reg.keys())

    def _pick_evict_reg(self, protect_vals: set[int]) -> int:
        # 1. Empty register first
        for r, v in enumerate(self.regs):
            if v is None:
                return r
        # 2. Prefer evicting non-pinned, non-protected, oldest (LRU) register
        pinned = self.pinned or set()
        best_r = -1
        best_key: tuple[int, int, int] | None = None
        for r, v in enumerate(self.regs):
            assert v is not None
            if v in protect_vals:
                continue
            is_pin = 1 if v in pinned else 0
            # Slightly prefer keeping 1 and small values? age handles LRU nicely
            is_small = 1 if v <= 20 else 0
            key = (is_pin, is_small, self.reg_age[r])
            if best_key is None or key < best_key:
                best_key = key
                best_r = r
        if best_r == -1:
            # Emergency fallback: evict oldest non-protected
            for r, v in enumerate(self.regs):
                if v not in protect_vals:
                    return r
            return 0
        return best_r

    def emit_value(self, op: str, a: int, b: int, protect_vals: set[int]) -> int:
        """Compute a op b into a register and return its value. Reuses if already present."""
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
        """Materialize a nested expression tree: int (must be in regs) or (op, left, right)."""
        if isinstance(expr, int):
            if expr not in self.val_to_reg:
                raise KeyError(f"Leaf value {expr} missing from registers!")
            r = self.val_to_reg[expr]
            self.step += 1
            self.reg_age[r] = self.step
            return expr
        op, left, right = expr
        # Evaluate left, protect its result while evaluating right
        if isinstance(left, int) and isinstance(right, int):
            return self.emit_value(op, left, right, protect_vals)
        # Evaluate deeper/harder side first? Just left then protect
        lv = self.ensure_expr(left, protect_vals)
        prot2 = protect_vals | {lv}
        rv = self.ensure_expr(right, prot2)
        return self.emit_value(op, lv, rv, protect_vals)


def _expr_cost(expr: Any, p0: set[int]) -> int:
    """Count distinct non-p0 nodes in an expression tree (approximate op count)."""
    seen: set[int] = set()

    def _walk(e: Any) -> int:
        if isinstance(e, int):
            return 0
        # Tuple (op, l, r, val) or (op, l, r)
        if len(e) == 4:
            _, l, r, val = e
            if val in p0 or val in seen:
                return 0
            seen.add(val)
            return 1 + _walk(l) + _walk(r)
        _, l, r = e
        return 1 + _walk(l) + _walk(r)

    return _walk(expr)


def _strip_val(expr: Any) -> Any:
    if isinstance(expr, int):
        return expr
    if len(expr) == 4:
        op, l, r, _ = expr
        return (op, _strip_val(l), _strip_val(r))
    op, l, r = expr
    return (op, _strip_val(l), _strip_val(r))


def _build_p1(pool: list[int], p0: set[int], vl: int) -> dict[int, tuple[str, int, int]]:
    """Build 1-step reachable values not already in p0."""
    p1: dict[int, tuple[str, int, int]] = {}
    n = len(pool)
    vals = sorted(pool)
    for i in range(n):
        a = vals[i]
        # self ops
        v = a + a
        if v <= vl and v not in p0 and v not in p1:
            p1[v] = ("+", a, a)
        v = a * a
        if v <= vl and v not in p0 and v not in p1:
            p1[v] = ("*", a, a)
        if 1 not in p0 and 1 not in p1:
            p1[1] = ("/", a, a)
        for j in range(i + 1, n):
            b = vals[j]  # b > a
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
    """Exact search for 0, 1, 2, or 3-op expression hitting t from p0."""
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

    # 3 ops: p1 op p1' (check +, -, *, /)
    # Limit check size if p1 is huge (typically 1000-2500 -> super fast!)
    p1_items = p1
    for u, su in p1_items.items():
        if u < t:
            v = t - u
            sv = p1_items.get(v)
            if sv is not None:
                return (3, ("+", su, sv))
            # multiplication (only when u <= sqrt(t))
            if u > 1 and u * u <= t and t % u == 0:
                q = t // u
                sq = p1_items.get(q)
                if sq is not None:
                    return (3, ("*", su, sq))
        v = t + u
        if v <= vl:
            sv = p1_items.get(v)
            if sv is not None:
                return (3, ("-", sv, su))
        if u > t:
            v = u - t
            sv = p1_items.get(v)
            if sv is not None:
                return (3, ("-", su, sv))
        if u > 1:
            prod = t * u
            if prod <= vl:
                sp = p1_items.get(prod)
                if sp is not None:
                    return (3, ("/", sp, su))

    # Also check 3-op linear chains: (p1 op a) op2 b? Wait: that covers u = p1 op a
    return None


def _estimate_cost(x: int, p0: set[int], p1: dict[int, tuple[str, int, int]]) -> float:
    """Fast heuristic cost estimate to build x from p0."""
    if x in p0:
        return 0.0
    if x in p1:
        return 1.0
    if x <= 1:
        return 1.0
    # Rough entropy estimate: log_1000(x) * 2
    return 1.5 + 0.35 * math.log2(x)


def _find_best_reduction(
    t: int,
    p0_list: list[int],
    p0: set[int],
    p1: dict[int, tuple[str, int, int]],
    vl: int,
    p1_sorted: list[int],
) -> Any:
    """Pick an exact decomposition of t into simpler sub-targets (with depth <= 1 recursive cost).

    Always guaranteed to make strict progress toward smaller/easier values.
    """
    # Check 0..3 ops first
    short = _find_short_expr(t, p0_list, p0, p1, vl, max_depth=3)
    if short is not None:
        return short[1]

    # Build candidate pool of divisors/anchors: p0 U top/diverse sample of p1
    # Check exact factors from p0 and p1 first
    best_cost = float("inf")
    best_expr: Any = None

    def expr_of(v: int) -> Any:
        if v in p0:
            return v
        return p1[v]

    def consider(cost: float, expr: Any) -> None:
        nonlocal best_cost, best_expr
        if cost < best_cost:
            best_cost = cost
            best_expr = expr

    # 1. Exact division/multiplication by p0 or p1
    # t = q * d where d in p0 U p1
    for d in p0_list:
        if d > 1 and t % d == 0:
            q = t // d
            if q < t:
                est = 1.0 + _estimate_cost(q, p0, p1)
                consider(est, ("*", q, d))
    for d in p1_sorted:
        if d > 1 and d * d <= t and t % d == 0:
            q = t // d
            c_q = _estimate_cost(q, p0, p1)
            consider(2.0 + c_q, ("*", q, p1[d]))
            c_d = _estimate_cost(q, p0, p1)  # symmetric
            if q in p1 or q in p0:
                consider(2.0, ("*", expr_of(q), p1[d]))

    # 2. Check t = q * d ± r for d in p0 (and a smart subset of p1!)
    # This handles BOTH exact small-remainder hits (r in p0/p1) AND general large-t reduction!
    cand_ds: list[tuple[int, int]] = [(d, 0) for d in p0_list if 2 <= d <= t]
    # Add diverse p1 divisors: near sqrt(t), near t/p0, and largest <= t
    if p1_sorted:
        import bisect
        sqrt_t = math.isqrt(t)
        idx_sq = bisect.bisect_left(p1_sorted, sqrt_t)
        lo = max(0, idx_sq - 40)
        hi = min(len(p1_sorted), idx_sq + 40)
        seen_d = set(d for d, _ in cand_ds)
        # Also sample across log scales and top
        step = max(1, len(p1_sorted) // 160)
        sample_indices = set(range(lo, hi)) | set(range(0, len(p1_sorted), step)) | set(range(max(0, len(p1_sorted) - 40), len(p1_sorted)))
        for idx in sample_indices:
            d = p1_sorted[idx]
            if 2 <= d <= t and d not in seen_d:
                cand_ds.append((d, 1))
                seen_d.add(d)

    for d, cd in cand_ds:
        q, r = divmod(t, d)
        if q == 0:
            continue
        # Floor: t = q * d + r
        if r == 0:
            est = 1.0 + cd + _estimate_cost(q, p0, p1)
            consider(est, ("*", q, expr_of(d)))
        else:
            if q < t and r < t:
                est = 2.0 + cd + _estimate_cost(q, p0, p1) + _estimate_cost(r, p0, p1)
                # Bonus when r is already in p0 or p1, or q is already in p0 or p1!
                if r in p0:
                    est -= 0.5
                if q in p0:
                    est -= 0.5
                if est < best_cost:
                    consider(est, ("+", ("*", q, expr_of(d)), r))
        # Ceil: t = (q + 1) * d - (d - r), if (q+1)*d <= vl
        if r > 0:
            q1 = q + 1
            r1 = d - r
            if q1 * d <= vl and q1 < t and r1 < t:
                est = 2.0 + cd + _estimate_cost(q1, p0, p1) + _estimate_cost(r1, p0, p1)
                if r1 in p0:
                    est -= 0.5
                if q1 in p0:
                    est -= 0.5
                if est < best_cost:
                    consider(est, ("-", ("*", q1, expr_of(d)), r1))

    # 3. Direct add/sub from largest close element in p0 or p1
    import bisect
    for src_val, src_c in [(v, 0) for v in p0_list]:
        if src_val == t:
            continue
        if src_val < t:
            diff = t - src_val
            if diff < t:
                consider(1.0 + src_c + _estimate_cost(diff, p0, p1), ("+", src_val, diff))
        elif src_val > t:
            diff = src_val - t
            if diff < t:
                consider(1.0 + src_c + _estimate_cost(diff, p0, p1), ("-", src_val, diff))
    if p1_sorted:
        idx = bisect.bisect_left(p1_sorted, t)
        for j in range(max(0, idx - 5), min(len(p1_sorted), idx + 5)):
            u = p1_sorted[j]
            if u < t:
                diff = t - u
                if diff < t:
                    consider(2.0 + _estimate_cost(diff, p0, p1), ("+", p1[u], diff))
            elif u > t:
                diff = u - t
                if diff < t:
                    consider(2.0 + _estimate_cost(diff, p0, p1), ("-", p1[u], diff))

    # Guaranteed fallback: binary split t = 2*(t//2) + (t%2) (if 1 and 2 available)
    if best_expr is None:
        if t == 1:
            return ("/", p0_list[0], p0_list[0])
        h = t // 2
        if t % 2 == 0:
            return ("+", h, h)
        return ("+", ("+", h, h), 1)
    return best_expr


def _materialize_recursive(
    st: _PoolState,
    t: int,
    protect: set[int],
    *,
    depth: int = 0,
) -> int:
    """Build t into st's registers recursively, always maintaining <= R registers."""
    if t in st.val_to_reg:
        st.remaining.discard(t)
        return t

    vl = st.puzzle.value_limit
    p0_list = st.current_values()
    p0 = set(p0_list)
    p1 = _build_p1(p0_list, p0, vl)

    # Check 0..3 ops directly!
    short = _find_short_expr(t, p0_list, p0, p1, vl, max_depth=3)
    if short is not None:
        # Materialize the short expression tree (depth <= 2) safely
        return st.ensure_expr(short[1], protect)

    # Safeguard against excessive recursion or missing 1
    if depth >= 16 or t <= 1:
        if 1 not in st.val_to_reg:
            st.emit_value("/", p0_list[0], p0_list[0], protect)
        if t == 1:
            return 1
        # Binary double-and-add for t
        bits = [b for b in range(t.bit_length()) if (t >> b) & 1]
        cur = st.emit_value("+", 1, 1, protect) if bits[-1] > 0 else 1
        cur = 1
        prot_c = protect | {1}
        for b in range(t.bit_length() - 2, -1, -1):
            cur = st.emit_value("+", cur, cur, prot_c)
            if (t >> b) & 1:
                cur = st.emit_value("+", cur, 1, prot_c)
        return cur

    # Choose best reduction t = op(left, right)
    # Wait: p1 values might reference p0 values that could be evicted during deep recursion,
    # so materialize the expression with leaves as ints only (build p1 sub-exprs AFTER subtargets!)
    p1_sorted = sorted(p1.keys())
    expr = _find_best_reduction(t, p0_list, p0, p1, vl, p1_sorted)

    def build_node(e: Any, prot: set[int]) -> int:
        if isinstance(e, int):
            if e in st.val_to_reg:
                r = st.val_to_reg[e]
                st.step += 1
                st.reg_age[r] = st.step
                return e
            return _materialize_recursive(st, e, prot, depth=depth + 1)
        op, l, r = e
        # Build harder/deeper sub-node first while protecting fewer things!
        lv = build_node(l, prot)
        rv = build_node(r, prot | {lv})
        # Ensure lv is still present (could only happen if prot failed, which it won't)
        return st.emit_value(op, lv, rv, prot)

    return build_node(expr, protect)


def solve_mitm_greedy(
    puzzle: Puzzle,
    *,
    seed_basis: str = "smart",
    target_order: str = "smart",
    rng_seed: int = 0,
) -> list[list[Any]]:
    """Constructive solver with shared basis, active register pool, MITM 1-3 ops, and Euclidean reduction."""
    rng = random.Random(rng_seed)
    st = _PoolState.from_puzzle(puzzle)
    if not st.remaining:
        return []

    vl = puzzle.value_limit
    R = puzzle.registers

    # Ensure 1 is available (almost always useful!)
    if 1 not in st.val_to_reg and len(st.remaining) > 0:
        r0 = st.current_values()[0]
        st.emit_value("/", r0, r0, set())

    # Pin 1 and starting values initially
    st.pinned = set(st.current_values())

    # Optional small seed basis to spread P_1 across ALL orders of magnitude quickly!
    if seed_basis != "none" and len(st.remaining) >= 3 and R >= 16:
        sv = list(puzzle.starting_values)
        # 1. Small useful constants 2, 3, 4, 5, 6, 8, 10, 12 if reachable cheaply and useful
        if 2 not in st.val_to_reg and 2 <= vl:
            st.emit_value("+", 1, 1, set(st.current_values()))
        if seed_basis == "powers":
            # Build a compact set of powers of max/min sv or 2
            base_vals = sorted(set(v for v in sv if 2 <= v <= vl))[:2]
            if 2 in st.val_to_reg and 2 not in base_vals:
                base_vals.insert(0, 2)
            for b in base_vals:
                cur = b
                for _ in range(4):
                    if len(st.val_to_reg) >= R - 18:
                        break
                    nxt = cur * cur
                    if nxt <= vl and nxt not in st.val_to_reg:
                        st.emit_value("*", cur, cur, set())
                        cur = nxt
                    else:
                        nxt2 = cur * b
                        if nxt2 <= vl and nxt2 not in st.val_to_reg:
                            st.emit_value("*", cur, b, set())
                            cur = nxt2
                        else:
                            break
        elif seed_basis == "smart":
            # Squaring ladder on largest sv gives 10^3 -> 10^6 -> 10^12 in just 2 ops!
            # Plus small constants 2, 3, 5, 10 if tiny
            if 3 not in st.val_to_reg and 3 <= vl and 2 in st.val_to_reg:
                st.emit_value("+", 1, 2, set())
            if 4 not in st.val_to_reg and 4 <= vl and 2 in st.val_to_reg:
                st.emit_value("+", 2, 2, set())
            # Build squares of up to 3 starting values (if <= sqrt(vl))
            for s in sorted(sv, reverse=True)[:3]:
                if len(st.val_to_reg) >= R - 20:
                    break
                if s >= 2 and s * s <= vl and s * s not in st.val_to_reg:
                    st.emit_value("*", s, s, set())
                    sq = s * s
                    if sq * s <= vl and sq * s not in st.val_to_reg and len(st.val_to_reg) < R - 20:
                        st.emit_value("*", sq, s, set())
        st.pinned = {1} | ({2} if 2 in st.val_to_reg else set())

    # Iteratively pick the next cheapest target to construct!
    while st.remaining:
        p0_list = st.current_values()
        p0 = set(p0_list)
        p1 = _build_p1(p0_list, p0, vl)

        # First grab ANY target reachable in 0, 1, 2, or 3 ops immediately (free/cheap wins!)
        found_cheap: tuple[int, int, Any] | None = None
        for t in sorted(st.remaining):
            res = _find_short_expr(t, p0_list, p0, p1, vl, max_depth=3)
            if res is not None:
                c, expr = res
                if found_cheap is None or c < found_cheap[0]:
                    found_cheap = (c, t, expr)
                    if c <= 1:
                        break

        if found_cheap is not None:
            _, t, expr = found_cheap
            st.ensure_expr(expr, set())
            continue

        # Otherwise choose next target according to strategy
        rem_list = sorted(st.remaining)
        if target_order == "asc":
            next_t = rem_list[0]
        elif target_order == "desc":
            next_t = rem_list[-1]
        elif target_order == "random":
            next_t = rng.choice(rem_list)
        else:  # "smart": pick target closest to existing pool/p1 (ratio or diff) or smallest
            # Prefer smallest remaining target first (helps build reusable mid-range values!),
            # OR one that is very close to an already-existing value in p0
            best_score = float("inf")
            next_t = rem_list[0]
            for t in rem_list:
                # Check distance to existing pool
                sc = math.log2(t + 1)
                for v in p0_list:
                    d = abs(t - v)
                    if d < t * 0.01 and d > 0:
                        sc = min(sc, math.log2(d + 1) - 10.0)
                    if v > 1 and t % v == 0:
                        sc = min(sc, math.log2(t // v + 1) - 8.0)
                if sc < best_score:
                    best_score = sc
                    next_t = t

        _materialize_recursive(st, next_t, set())

    return st.prog
