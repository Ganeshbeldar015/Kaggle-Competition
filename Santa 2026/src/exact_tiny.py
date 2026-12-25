"""Exact BFS solver for small Santa 2026 puzzles (proves optimality when solved)."""

from __future__ import annotations

from collections import deque
from typing import Any

from src.dag import ValueDAG, compile_dag
from src.referee import Puzzle, validate_program


def solve_exact_small(
    puzzle: Puzzle,
    *,
    max_states: int = 50_000,
    max_depth: int = 12,
) -> tuple[list[list[Any]] | None, bool]:
    """Find a shortest valid program by BFS over value sets for small puzzles.

    Returns (program_or_None, proven_optimal).
    """
    sv = tuple(sorted(set(puzzle.starting_values)))
    targets = frozenset(puzzle.targets)
    rem0 = targets - set(sv)
    if not rem0:
        return [], True

    vl = puzzle.value_limit
    if vl > 500 or len(rem0) > 8:
        return None, False

    # State: frozenset of distinct values generated (order doesn't matter for reachability;
    # compile_dag checks <= registers later).
    init = frozenset(sv)
    visited: set[frozenset[int]] = {init}
    # Parent map: state -> (prev_state, (op, a, b, new_val))
    parent: dict[frozenset[int], tuple[frozenset[int], tuple[str, int, int, int]]] = {}
    q: deque[tuple[frozenset[int], int]] = deque([(init, 0)])

    while q:
        state, depth = q.popleft()
        if depth >= max_depth:
            continue
        vals = sorted(state)
        n = len(vals)
        # Generate all 1-step new values
        new_moves: list[tuple[int, str, int, int]] = []
        seen_v: set[int] = set()
        for i in range(n):
            a = vals[i]
            # self ops
            for op, res in (("+", a + a), ("*", a * a), ("/", 1)):
                if 1 <= res <= vl and res not in state and res not in seen_v:
                    seen_v.add(res)
                    new_moves.append((res, op, a, a))
            for j in range(i + 1, n):
                b = vals[j]
                res = a + b
                if res <= vl and res not in state and res not in seen_v:
                    seen_v.add(res)
                    new_moves.append((res, "+", a, b))
                res = b - a
                if res not in state and res not in seen_v:
                    seen_v.add(res)
                    new_moves.append((res, "-", b, a))
                if a > 1:
                    res = a * b
                    if res <= vl and res not in state and res not in seen_v:
                        seen_v.add(res)
                        new_moves.append((res, "*", a, b))
                    if b % a == 0:
                        res = b // a
                        if res not in state and res not in seen_v:
                            seen_v.add(res)
                            new_moves.append((res, "/", b, a))

        # Prioritize moves that hit a target directly (earlier exit at same depth!)
        new_moves.sort(key=lambda m: (0 if m[0] in targets else 1, m[0]))

        for res, op, a, b in new_moves:
            nxt = state | {res}
            if nxt in visited:
                continue
            visited.add(nxt)
            parent[nxt] = (state, (op, a, b, res))
            if targets.issubset(nxt):
                # Reconstruct DAG
                ops: dict[int, tuple[str, int, int]] = {}
                cur = nxt
                while cur in parent:
                    prev, (mop, ma, mb, mval) = parent[cur]
                    ops[mval] = (mop, ma, mb)
                    cur = prev
                dag = ValueDAG(
                    starting_values=puzzle.starting_values,
                    targets=puzzle.targets,
                    value_limit=vl,
                    registers=puzzle.registers,
                    ops=ops,
                )
                prog = compile_dag(dag)
                if prog is not None:
                    vr = validate_program(puzzle, prog)
                    if vr.valid:
                        return prog, True
            if len(visited) >= max_states:
                return None, False
            q.append((nxt, depth + 1))

    return None, False
