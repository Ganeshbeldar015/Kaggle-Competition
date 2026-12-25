"""Parallel multi-strategy solver runner with atomic checkpoints and CSV export."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

from src.dag import cleanup_program
from src.recombine import recombine_programs
from src.referee import Puzzle, load_puzzles, validate_program
from src.solver_v3 import solve_v3
from src.store import SolutionStore


def _solve_one(args: tuple[Puzzle, list[dict[str, Any]], bool, int]) -> tuple[str, int, list[list[Any]] | None, str, str | None]:
    puzzle, configs, do_recombine, seed = args
    progs: list[list[list[Any]]] = []
    best_prog: list[list[Any]] | None = None
    best_method = "none"
    best_len = 10**9

    for cfg in configs:
        name = cfg["name"]
        try:
            pr = solve_v3(
                puzzle,
                seed_basis=cfg.get("seed_basis", "logspread"),
                target_order=cfg.get("target_order", "smart"),
                evict_mode=cfg.get("evict_mode", "future"),
                top_k_mul=cfg.get("top_k_mul", 10),
                rng_seed=cfg.get("rng_seed", seed),
            )
            pr = cleanup_program(puzzle, pr)
            vr = validate_program(puzzle, pr)
            if not vr.valid:
                continue
            progs.append(pr)
            if vr.length < best_len:
                best_len = vr.length
                best_prog = pr
                best_method = name
        except Exception as exc:
            return puzzle.puzzle_id, 0, None, name, f"{type(exc).__name__}: {exc}"

    if do_recombine and len(progs) >= 2 and best_prog is not None:
        try:
            rec = recombine_programs(puzzle, progs, trials=12, add_cross_edges=True, seed=seed)
            if rec is not None and len(rec) < best_len:
                vr = validate_program(puzzle, rec)
                if vr.valid and vr.length < best_len:
                    best_len = vr.length
                    best_prog = rec
                    best_method = f"recombine({best_method})"
        except Exception:
            pass

    return puzzle.puzzle_id, best_len if best_prog is not None else 0, best_prog, best_method, None


def default_configs(mode: str) -> list[dict[str, Any]]:
    if mode == "fast":
        return [
            {"name": "v3_logspread_smart", "seed_basis": "logspread", "target_order": "smart", "evict_mode": "future", "top_k_mul": 10},
        ]
    if mode == "multi":
        return [
            {"name": "v3_logspread_smart", "seed_basis": "logspread", "target_order": "smart", "evict_mode": "future", "top_k_mul": 12},
            {"name": "v3_dense_smart", "seed_basis": "dense_small", "target_order": "smart", "evict_mode": "future", "top_k_mul": 12},
            {"name": "v3_none_smart", "seed_basis": "none", "target_order": "smart", "evict_mode": "future", "top_k_mul": 12},
            {"name": "v3_powers_asc", "seed_basis": "powers_only", "target_order": "asc", "evict_mode": "future", "top_k_mul": 12},
        ]
    if mode == "rand":
        return [
            {"name": f"v3_rand_{i}", "seed_basis": sb, "target_order": "random", "evict_mode": "future", "top_k_mul": 10, "rng_seed": 100 + i}
            for i, sb in enumerate(("logspread", "dense_small", "none", "smart"))
        ]
    raise ValueError(f"Unknown mode {mode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--store", default="solutions/scored")
    ap.add_argument("--mode", default="fast", choices=["fast", "multi", "rand"])
    ap.add_argument("--recombine", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--export", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    puzzles = load_puzzles(args.puzzles)
    pmap = {p.puzzle_id: p for p in puzzles}
    store = SolutionStore(args.store)
    _, before_total, _ = store.summary(puzzles)

    configs = default_configs(args.mode)
    t0 = time.perf_counter()
    improved = 0
    errors = 0
    done = 0

    tasks = [(p, configs, args.recombine, args.seed) for p in puzzles]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_solve_one, task) for task in tasks]
        for fut in as_completed(futs):
            pid, new_len, prog, method, err = fut.result()
            done += 1
            if err is not None:
                errors += 1
                print(f"[ERR] {pid} ({method}): {err}", flush=True)
            elif prog is not None:
                did, old_len, best_len = store.try_save(
                    pmap[pid], prog, method=method, source="ours", seed=args.seed
                )
                if did:
                    improved += 1
            if done % 100 == 0 or done == len(puzzles):
                dt = time.perf_counter() - t0
                print(f"  progress {done}/{len(puzzles)} improved={improved} errors={errors} elapsed={dt:.1f}s", flush=True)

    _, after_total, _ = store.summary(puzzles)
    dt = time.perf_counter() - t0
    gain = before_total - after_total
    print(
        f"[DONE] mode={args.mode} workers={args.workers} before={before_total} after={after_total} "
        f"gain={gain} improved={improved}/{len(puzzles)} errors={errors} time={dt:.1f}s"
    )

    if args.export:
        ok, score, errs = store.export_csv(args.puzzles, args.export)
        if not ok:
            print(f"[EXPORT INVALID] {len(errs)} errors: {errs[:5]}")
            return 1
        print(f"[EXPORT VALID] {args.export}: total_score={score}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
