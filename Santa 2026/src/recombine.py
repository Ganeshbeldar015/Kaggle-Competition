"""DAG pool recombination: merge recipes from multiple solutions and extract a smaller covering DAG."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from src.dag import ValueDAG, compile_dag, program_to_dag
from src.referee import Puzzle, validate_program


def recombine_programs(
    puzzle: Puzzle,
    programs: list[list[list[Any]]],
    *,
    trials: int = 20,
    add_cross_edges: bool = True,
    seed: int = 0,
) -> list[list[Any]] | None:
    """Merge value pools & recipes from multiple valid programs and extract shortest valid DAG."""
    if not programs:
        return None
    rng = random.Random(seed)
    sv_set = set(puzzle.starting_values)
    vl = puzzle.value_limit
    required = set(puzzle.targets) - sv_set

    best_prog = min(programs, key=len)
    best_len = len(best_prog)

    # Collect all recipes: val -> list of (op, a, b)
    recipe_sets: dict[int, set[tuple[str, int, int]]] = defaultdict(set)
    all_vals: set[int] = set(sv_set)
    for prog in programs:
        dag = program_to_dag(puzzle, prog)
        all_vals.update(dag.ops.keys())
        for v, spec in dag.ops.items():
            recipe_sets[v].add(spec)

    # Optionally discover 1-op cross-edges between values from different solutions!
    if add_cross_edges and len(all_vals) <= 800:
        # Specifically look for cheap ways to produce every node in `all_vals - sv_set`
        # using pairs in `all_vals` (skip huge quadratic if >800)
        targets_to_shortcut = all_vals - sv_set
        vals_list = sorted(all_vals)
        for v in targets_to_shortcut:
            # Check +, -, *, / against vals_list
            for a in vals_list:
                if a == v:
                    continue
                if a < v:
                    b = v - a
                    if b in all_vals and b != v:
                        recipe_sets[v].add(("+", a, b) if a <= b else ("+", b, a))
                b = a + v
                if b <= vl and b in all_vals and b != v:
                    recipe_sets[v].add(("-", b, a))
                if a > 1 and v % a == 0:
                    q = v // a
                    if q in all_vals and q != v:
                        recipe_sets[v].add(("*", a, q) if a <= q else ("*", q, a))
                if a > 1:
                    prod = v * a
                    if prod <= vl and prod in all_vals and prod != v:
                        recipe_sets[v].add(("/", prod, a))

    # Build adjacency from recipes for fast topological DP cost estimation
    # Use iterative Bellman-Ford-like DAG extraction:
    # We must never introduce a cycle! So track `rank` from original DAGs OR pick recipes strictly acyclic.
    recipes: dict[int, list[tuple[str, int, int]]] = {v: list(s) for v, s in recipe_sets.items()}

    def compute_costs(free_vals: set[int]) -> tuple[dict[int, float], dict[int, tuple[str, int, int]]]:
        """Compute minimum-cost acyclic derivation tree (ignoring overlap within tree) using fixed-point."""
        cost: dict[int, float] = {v: 0.0 for v in free_vals}
        choice: dict[int, tuple[str, int, int]] = {}
        # Relax until convergence (bounded iterations prevents runaway)
        for _ in range(30):
            changed = False
            for v, rlist in recipes.items():
                if v in free_vals:
                    continue
                best_c = cost.get(v, float("inf"))
                best_r = choice.get(v)
                for spec in rlist:
                    _, a, b = spec
                    ca = cost.get(a)
                    cb = cost.get(b)
                    if ca is None or cb is None:
                        continue
                    c = 1.0 + (ca if a == b else ca + cb)
                    # Small random jitter breaks ties across trials
                    if c < best_c - 1e-9:
                        best_c = c
                        best_r = spec
                        changed = True
                if best_r is not None:
                    cost[v] = best_c
                    choice[v] = best_r
            if not changed:
                break
        return cost, choice

    def extract_subgraph(
        root: int,
        free_vals: set[int],
        choice: dict[int, tuple[str, int, int]],
    ) -> dict[int, tuple[str, int, int]] | None:
        out: dict[int, tuple[str, int, int]] = {}
        state: dict[int, int] = {}  # 1=visiting, 2=done

        def dfs(x: int) -> bool:
            if x in free_vals:
                return True
            st = state.get(x, 0)
            if st == 2:
                return True
            if st == 1:
                return False  # cycle
            spec = choice.get(x)
            if spec is None:
                return False
            state[x] = 1
            _, a, b = spec
            if not dfs(a) or not dfs(b):
                return False
            state[x] = 2
            out[x] = spec
            return True

        if dfs(root):
            return out
        return None

    req_list = sorted(required)
    for trial in range(trials):
        chosen_ops: dict[int, tuple[str, int, int]] = {}
        free_vals: set[int] = set(sv_set)
        order = list(req_list)
        if trial == 0:
            pass  # sorted ascending
        elif trial == 1:
            order.reverse()
        else:
            rng.shuffle(order)

        failed = False
        # Greedily add each remaining target using minimum-cost derivation from currently chosen nodes
        rem = list(order)
        while rem:
            cost, choice = compute_costs(free_vals)
            # Every trial alternates between fixed order and cheapest-next greedy
            if trial % 2 == 0:
                t = rem.pop(0)
            else:
                best_i = min(range(len(rem)), key=lambda i: cost.get(rem[i], float("inf")))
                t = rem.pop(best_i)
            if t in free_vals:
                continue
            sub = extract_subgraph(t, free_vals, choice)
            if sub is None:
                failed = True
                break
            chosen_ops.update(sub)
            free_vals.update(sub.keys())
            if len(chosen_ops) >= best_len:
                failed = True
                break

        if failed or len(chosen_ops) >= best_len:
            continue

        dag = ValueDAG(
            starting_values=puzzle.starting_values,
            targets=puzzle.targets,
            value_limit=vl,
            registers=puzzle.registers,
            ops=chosen_ops,
        )
        dag.cleanup()
        if dag.size() >= best_len or not dag.is_complete():
            continue
        prog = compile_dag(dag)
        if prog is None or len(prog) >= best_len:
            continue
        vr = validate_program(puzzle, prog)
        if vr.valid and vr.length < best_len:
            best_prog = prog
            best_len = vr.length

    return best_prog
