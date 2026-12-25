"""Unit tests for DAG cleanup, scheduling, and register allocation."""

from __future__ import annotations

import unittest

from src.baseline import solve_binary_shared
from src.dag import ValueDAG, cleanup_program, compile_dag, program_to_dag
from src.referee import Puzzle, load_puzzles, validate_program


class TestDAG(unittest.TestCase):
    def test_dead_and_duplicate_elimination(self) -> None:
        p = Puzzle("t1", (3, 5), (8,), 1000, 48)
        prog = [
            ["+", 0, 1, 2],  # 8 (first)
            ["*", 0, 1, 3],  # 15 (dead)
            ["+", 3, 2, 4],  # 23 (dead)
            ["+", 1, 0, 5],  # 8 (dup)
        ]
        cleaned = cleanup_program(p, prog)
        vr = validate_program(p, cleaned)
        self.assertTrue(vr.valid, vr.error)
        self.assertEqual(len(cleaned), 1)

    def test_reuse_same_register_when_dead(self) -> None:
        # Only 2 registers! Force a chain that requires overwriting dead sources.
        p = Puzzle("t2", (2, 3), (12,), 100, 2)
        dag = ValueDAG(
            starting_values=(2, 3),
            targets=(12,),
            value_limit=100,
            registers=2,
            ops={
                6: ("*", 2, 3),
                12: ("+", 6, 6),
            },
        )
        prog = compile_dag(dag)
        self.assertIsNotNone(prog)
        vr = validate_program(p, prog)
        self.assertTrue(vr.valid, vr.error)
        self.assertEqual(len(prog), 2)

    def test_cleanup_on_practice_baseline(self) -> None:
        puzzles = load_puzzles("data/practice_puzzles.csv")[:30]
        total_before = 0
        total_after = 0
        for p in puzzles:
            prog = solve_binary_shared(p)
            total_before += len(prog)
            cleaned = cleanup_program(p, prog)
            vr = validate_program(p, cleaned)
            self.assertTrue(vr.valid, f"{p.puzzle_id}: {vr.error}")
            total_after += len(cleaned)
        self.assertLessEqual(total_after, total_before)


if __name__ == "__main__":
    unittest.main()
