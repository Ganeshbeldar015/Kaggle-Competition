"""Unit tests for the strict Santa 2026 referee."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.referee import (
    MAX_CELL_BYTES,
    MAX_INSTRUCTIONS,
    Puzzle,
    serialize_program,
    validate_program,
    validate_submission_csv,
)


def make_puzzle(
    starting_values: tuple[int, ...] = (3, 5),
    targets: tuple[int, ...] = (8,),
    value_limit: int = 1000,
    registers: int = 48,
) -> Puzzle:
    return Puzzle("test_0001", starting_values, targets, value_limit, registers)


class TestReferee(unittest.TestCase):
    def test_valid_basic_all_ops(self) -> None:
        p = make_puzzle((3, 5), (8, 2, 15, 1), value_limit=100)
        prog = [
            ["+", 0, 1, 2],  # 8
            ["-", 1, 0, 3],  # 2
            ["*", 0, 1, 4],  # 15
            ["/", 0, 0, 5],  # 1
        ]
        res = validate_program(p, prog)
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.length, 4)

    def test_starting_value_already_covers_target(self) -> None:
        p = make_puzzle((7, 11), (7, 11), value_limit=100)
        res = validate_program(p, [])
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.length, 0)

    def test_target_covered_then_overwritten(self) -> None:
        p = make_puzzle((3, 5), (3, 8, 9), value_limit=100)
        prog = [
            ["+", 0, 1, 0],  # overwrites reg 0 (3) with 8
            ["+", 0, 0, 0],  # 16
            ["/", 0, 0, 1],  # overwrites reg 1 (5) with 1
            ["+", 0, 1, 0],  # 17 (just testing overwrite)
        ]
        # Missing 9
        self.assertFalse(validate_program(p, prog).valid)
        p2 = make_puzzle((3, 5), (3, 8, 1), value_limit=100)
        self.assertTrue(validate_program(p2, prog).valid)

    def test_register_47_allowed_48_rejected(self) -> None:
        p = make_puzzle((4,), (8,), value_limit=100, registers=48)
        self.assertTrue(validate_program(p, [["+", 0, 0, 47]]).valid)
        self.assertFalse(validate_program(p, [["+", 0, 0, 48]]).valid)
        self.assertFalse(validate_program(p, [["+", 0, 0, -1]]).valid)

    def test_self_ops_i_j_d_equal(self) -> None:
        p = make_puzzle((7,), (49,), value_limit=100)
        self.assertTrue(validate_program(p, [["*", 0, 0, 0]]).valid)

    def test_undefined_register_rejected(self) -> None:
        p = make_puzzle((5,), (10,), value_limit=100)
        self.assertFalse(validate_program(p, [["+", 0, 1, 2]]).valid)
        self.assertFalse(validate_program(p, [["+", 1, 0, 2]]).valid)
        self.assertFalse(validate_program(p, [["/", 47, 47, 1]]).valid)

    def test_division_exactness(self) -> None:
        p = make_puzzle((7, 3), (2,), value_limit=100)
        self.assertFalse(validate_program(p, [["/", 0, 1, 2]]).valid)
        p2 = make_puzzle((12, 3), (4,), value_limit=100)
        self.assertTrue(validate_program(p2, [["/", 0, 1, 2]]).valid)

    def test_zero_and_negative_rejected(self) -> None:
        p = make_puzzle((5,), (5,), value_limit=100)
        self.assertFalse(validate_program(p, [["-", 0, 0, 1]]).valid)
        p2 = make_puzzle((3, 5), (3,), value_limit=100)
        self.assertFalse(validate_program(p2, [["-", 0, 1, 2]]).valid)

    def test_value_limit_exact_boundary_and_overflow_64bit(self) -> None:
        lim = 10**18
        p = make_puzzle((10**9, 10**9), (lim,), value_limit=lim)
        self.assertTrue(validate_program(p, [["*", 0, 1, 2]]).valid)

        p_over = make_puzzle((10**9, 10**9 + 1), (10**9,), value_limit=lim)
        self.assertFalse(validate_program(p_over, [["*", 0, 1, 2]]).valid)

        # Product near 10^36 exceeds signed/unsigned int64, must be rejected cleanly
        big = 10**18
        p_big = make_puzzle((big, big), (big,), value_limit=lim)
        self.assertFalse(validate_program(p_big, [["*", 0, 1, 2]]).valid)
        # Intermediate spike above limit rejected even if later divided down
        prog_spike = [
            ["*", 0, 1, 2],
            ["/", 2, 0, 3],
        ]
        self.assertFalse(validate_program(p_big, prog_spike).valid)

    def test_max_instructions_boundary(self) -> None:
        p = make_puzzle((2,), (2,), value_limit=100)
        prog_4096 = [["/", 0, 0, 1]] * MAX_INSTRUCTIONS
        self.assertTrue(validate_program(p, prog_4096).valid)
        prog_4097 = [["/", 0, 0, 1]] * (MAX_INSTRUCTIONS + 1)
        self.assertFalse(validate_program(p, prog_4097).valid)

    def test_bool_and_float_indices_rejected(self) -> None:
        p = make_puzzle((2, 3), (5,), value_limit=100)
        self.assertFalse(validate_program(p, [["+", False, True, 2]]).valid)
        self.assertFalse(validate_program(p, [["+", 0.0, 1, 2]]).valid)

    def test_invalid_op_rejected(self) -> None:
        p = make_puzzle((6, 3), (2,), value_limit=100)
        self.assertFalse(validate_program(p, [["//", 0, 1, 2]]).valid)
        self.assertFalse(validate_program(p, [["%", 0, 1, 2]]).valid)

    def test_cell_byte_limit(self) -> None:
        # 4096 instructions with 2-digit regs fits well under 128 KiB, test oversized directly
        p = make_puzzle((2,), (2,), value_limit=100)
        self.assertLess(len(serialize_program([["+", 46, 46, 47]] * MAX_INSTRUCTIONS).encode()), MAX_CELL_BYTES)
        self.assertTrue(validate_program(p, [["/", 0, 0, 1]] * MAX_INSTRUCTIONS).valid)

    def test_validate_submission_csv_roundtrip_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            puz_path = Path(td) / "puzzles.csv"
            sub_path = Path(td) / "sub.csv"
            with open(puz_path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
                w.writerow(["p1", "[2, 3]", "[5, 6]", "100", "48"])
                w.writerow(["p2", "[4]", "[1]", "100", "48"])

            # Valid CSV
            with open(sub_path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", serialize_program([["+", 0, 1, 2], ["*", 0, 1, 3]])])
                w.writerow(["p2", serialize_program([["/", 0, 0, 1]])])
            ok, score, errs, lens = validate_submission_csv(sub_path, puz_path)
            self.assertTrue(ok, errs)
            self.assertEqual(score, 3)
            self.assertEqual(lens, {"p1": 2, "p2": 1})

            # Duplicate ID rejected
            with open(sub_path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", serialize_program([["+", 0, 1, 2], ["*", 0, 1, 3]])])
                w.writerow(["p1", serialize_program([["+", 0, 1, 2], ["*", 0, 1, 3]])])
                w.writerow(["p2", serialize_program([["/", 0, 0, 1]])])
            ok, _, errs, _ = validate_submission_csv(sub_path, puz_path)
            self.assertFalse(ok)
            self.assertTrue(any("duplicate" in e for e in errs))

            # Bad header rejected
            with open(sub_path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "solution"])
                w.writerow(["p1", "[]"])
            ok, _, errs, _ = validate_submission_csv(sub_path, puz_path)
            self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
