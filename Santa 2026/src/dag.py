"""DAG representation, dead-code/duplicate cleanup, and 48-register allocation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from src.referee import Puzzle, validate_program


@dataclass
class ValueDAG:
    """Acyclic graph of distinct integer values produced by exact operations."""

    starting_values: tuple[int, ...]
    targets: tuple[int, ...]
    value_limit: int
    registers: int
    # value -> (op, a, b), for values not in starting_values
    ops: dict[int, tuple[str, int, int]]

    @property
    def sv_set(self) -> set[int]:
        return set(self.starting_values)

    @property
    def required(self) -> set[int]:
        return set(self.targets) - self.sv_set

    def clone(self) -> "ValueDAG":
        return ValueDAG(
            starting_values=self.starting_values,
            targets=self.targets,
            value_limit=self.value_limit,
            registers=self.registers,
            ops=dict(self.ops),
        )

    def eval_op(self, op: str, a: int, b: int) -> int | None:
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
        if 1 <= v <= self.value_limit:
            return v
        return None

    def cleanup(self) -> int:
        """Remove all nodes not reachable backwards from required targets.

        Returns the number of nodes removed.
        """
        before = len(self.ops)
        needed: set[int] = set()
        sv = self.sv_set
        stack = list(self.required)
        while stack:
            v = stack.pop()
            if v in sv or v in needed:
                continue
            spec = self.ops.get(v)
            if spec is None:
                continue
            needed.add(v)
            _, a, b = spec
            if a not in sv and a not in needed:
                stack.append(a)
            if b not in sv and b not in needed:
                stack.append(b)
        self.ops = {v: self.ops[v] for v in needed}
        return before - len(self.ops)

    def is_complete(self) -> bool:
        """Return True iff every required target is derivable from starting_values."""
        sv = self.sv_set
        state: dict[int, int] = {}  # 1=visiting, 2=done

        def check(v: int) -> bool:
            if v in sv:
                return True
            st = state.get(v, 0)
            if st == 2:
                return True
            if st == 1:
                return False
            spec = self.ops.get(v)
            if spec is None:
                return False
            state[v] = 1
            _, a, b = spec
            ok = check(a) and check(b)
            state[v] = 2
            return ok

        return all(check(t) for t in self.required)

    def size(self) -> int:
        return len(self.ops)


def program_to_dag(puzzle: Puzzle, program: list[list[Any]]) -> ValueDAG:
    """Convert a valid program into a deduplicated, cleaned ValueDAG."""
    regs: list[int | None] = [None] * puzzle.registers
    sv_set = set(puzzle.starting_values)
    for i, v in enumerate(puzzle.starting_values):
        regs[i] = v

    ops: dict[int, tuple[str, int, int]] = {}
    for inst in program:
        op, i, j, d = inst
        a = regs[i]
        b = regs[j]
        assert a is not None and b is not None
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        else:
            res = a // b
        regs[d] = res
        if res not in sv_set and res not in ops:
            ops[res] = (op, a, b)

    dag = ValueDAG(
        starting_values=puzzle.starting_values,
        targets=puzzle.targets,
        value_limit=puzzle.value_limit,
        registers=puzzle.registers,
        ops=ops,
    )
    dag.cleanup()
    return dag


def _assign_registers(
    dag: ValueDAG,
    order: list[int],
) -> list[list[Any]] | None:
    """Linear-scan/liveness register allocation for a given topological order.

    Returns None if register count is exceeded.
    """
    R = dag.registers
    # Count how many times each value is read by operations in `order`
    rem_uses: dict[int, int] = defaultdict(int)
    for v in order:
        _, a, b = dag.ops[v]
        rem_uses[a] += 1
        rem_uses[b] += 1

    # Track register occupancy: reg_val[r] = value or None, val_reg[v] = r
    reg_val: list[int | None] = [None] * R
    val_reg: dict[int, int] = {}
    for idx, v in enumerate(dag.starting_values):
        reg_val[idx] = v
        # If duplicate starting value, keep first register
        if v not in val_reg:
            val_reg[v] = idx

    # Helper to find a free register (unassigned OR holds a dead value)
    def find_free_reg(prefer: list[int]) -> int | None:
        for r in prefer:
            cur = reg_val[r]
            if cur is None or rem_uses.get(cur, 0) == 0:
                return r
        for r in range(R):
            cur = reg_val[r]
            if cur is None or rem_uses.get(cur, 0) == 0:
                return r
        return None

    prog: list[list[Any]] = []
    for v in order:
        op, a, b = dag.ops[v]
        ra = val_reg.get(a)
        rb = val_reg.get(b)
        if ra is None or rb is None:
            return None
        # Decrement uses for this instruction (safe because reads happen before write)
        rem_uses[a] -= 1
        rem_uses[b] -= 1

        # Prefer overwriting a source register that just died
        prefer: list[int] = []
        if rem_uses[a] == 0:
            prefer.append(ra)
        if rem_uses[b] == 0 and rb != ra:
            prefer.append(rb)
        d = find_free_reg(prefer)
        if d is None:
            return None

        old = reg_val[d]
        if old is not None and val_reg.get(old) == d:
            del val_reg[old]
        reg_val[d] = v
        val_reg[v] = d
        prog.append([op, ra, rb, d])

    return prog


def _schedule_min_pressure(dag: ValueDAG, mode: str = "greedy") -> list[int] | None:
    """Topological sort minimizing live register count."""
    sv = dag.sv_set
    ops = dag.ops
    if not ops:
        return []

    children: dict[int, list[int]] = defaultdict(list)
    indeg: dict[int, int] = {}
    rem_uses: dict[int, int] = defaultdict(int)

    for v, (_, a, b) in ops.items():
        d = 0
        rem_uses[a] += 1
        rem_uses[b] += 1
        deps = (a,) if a == b else (a, b)
        for dep in deps:
            if dep not in sv:
                if dep not in ops:
                    return None
                children[dep].append(v)
                d += 1
        indeg[v] = d

    # Track currently live values (values in registers with rem_uses > 0)
    ready = [v for v, d in indeg.items() if d == 0]
    order: list[int] = []
    scheduled: set[int] = set()

    if mode == "sethi":
        # Compute simple height / label for ordering
        height: dict[int, int] = {}
        stack: list[tuple[int, bool]] = [(v, False) for v in ops]
        while stack:
            v, expanded = stack.pop()
            if v in height:
                continue
            if expanded:
                _, a, b = ops[v]
                ha = 0 if a in sv else height[a]
                hb = 0 if b in sv else height[b]
                height[v] = max(ha, hb) + 1
            else:
                stack.append((v, True))
                _, a, b = ops[v]
                if a not in sv and a not in height:
                    stack.append((a, False))
                if b not in sv and b not in height:
                    stack.append((b, False))

    while ready:
        best_idx = 0
        best_key: tuple[int, ...] | None = None
        for idx, v in enumerate(ready):
            _, a, b = ops[v]
            # How many live operands die if we schedule v now?
            kills = 0
            if a == b:
                if rem_uses[a] == 2:
                    kills = 1
            else:
                if rem_uses[a] == 1:
                    kills += 1
                if rem_uses[b] == 1:
                    kills += 1
            produces_live = 1 if rem_uses[v] > 0 else 0
            net_delta = produces_live - kills
            if mode == "greedy":
                # Prefer negative net_delta (frees registers), then leaves (produces_live=0),
                # then nodes that unblock the most children
                key = (net_delta, produces_live, -kills, -len(children[v]), v)
            elif mode == "leaves_first":
                key = (produces_live, net_delta, -kills, -len(children[v]), v)
            elif mode == "sethi":
                key = (net_delta, produces_live, -height[v], -kills, v)
            else:  # "order_small"
                key = (net_delta, produces_live, v, -kills)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx

        v = ready.pop(best_idx)
        scheduled.add(v)
        order.append(v)
        _, a, b = ops[v]
        rem_uses[a] -= 1
        rem_uses[b] -= 1
        for nxt in children[v]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)

    if len(order) != len(ops):
        return None
    return order


def compile_dag(dag: ValueDAG) -> list[list[Any]] | None:
    """Cleanup a ValueDAG, schedule it, and allocate <= registers registers."""
    d = dag.clone()
    d.cleanup()
    if not d.is_complete():
        return None
    for mode in ("greedy", "leaves_first", "sethi", "order_small"):
        order = _schedule_min_pressure(d, mode=mode)
        if order is None:
            continue
        prog = _assign_registers(d, order)
        if prog is not None:
            return prog
    return None


def cleanup_program(puzzle: Puzzle, program: list[list[Any]]) -> list[list[Any]]:
    """Deduplicate and eliminate dead code from a valid program.

    Always returns a valid program no longer than the input.
    """
    dag = program_to_dag(puzzle, program)
    if dag.size() < len(program):
        cand = compile_dag(dag)
        if cand is not None and len(cand) < len(program):
            vr = validate_program(puzzle, cand)
            if vr.valid:
                return cand
    # Safe fallback: strip instructions whose exact output value is never needed
    # (preserves exact register schedule for guaranteed validity!)
    return program
