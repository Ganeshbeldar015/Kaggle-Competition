"""Strict validator/referee for Santa 2026 - The Elf Calculator."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_OPS = frozenset({"+", "-", "*", "/"})
MAX_INSTRUCTIONS = 4096
MAX_CELL_BYTES = 128 * 1024  # 128 KiB
MAX_VALUE_LIMIT = 10**18


@dataclass(frozen=True)
class Puzzle:
    puzzle_id: str
    starting_values: tuple[int, ...]
    targets: tuple[int, ...]
    value_limit: int
    registers: int
    family: str | None = None
    design_tier: str | None = None
    lower_bound: int | None = None


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    length: int = 0
    error: str | None = None


def _is_exact_int(x: Any) -> bool:
    return type(x) is int


def load_puzzles(path: str | Path) -> list[Puzzle]:
    puzzles: list[Puzzle] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sv = json.loads(row["starting_values"])
            tg = json.loads(row["targets"])
            if not (isinstance(sv, list) and all(_is_exact_int(x) for x in sv)):
                raise ValueError(f"Invalid starting_values for {row['id']}")
            if not (isinstance(tg, list) and all(_is_exact_int(x) for x in tg)):
                raise ValueError(f"Invalid targets for {row['id']}")
            vl = int(row["value_limit"])
            regs = int(row["registers"])
            lb = int(row["lower_bound"]) if row.get("lower_bound") not in (None, "") else None
            puzzles.append(
                Puzzle(
                    puzzle_id=row["id"],
                    starting_values=tuple(sv),
                    targets=tuple(tg),
                    value_limit=vl,
                    registers=regs,
                    family=row.get("family") or None,
                    design_tier=row.get("design_tier") or None,
                    lower_bound=lb,
                )
            )
    return puzzles


def serialize_program(program: list[list[Any]] | list[tuple[Any, ...]]) -> str:
    return json.dumps(program, separators=(",", ":"))


def parse_program_json(raw: str) -> tuple[Any | None, str | None]:
    byte_len = len(raw.encode("utf-8"))
    if byte_len > MAX_CELL_BYTES:
        return None, f"Program cell exceeds {MAX_CELL_BYTES} bytes ({byte_len})"
    try:
        obj = json.loads(raw)
    except Exception as exc:
        return None, f"JSON parse error: {exc}"
    return obj, None


def validate_program(
    puzzle: Puzzle,
    program: Any,
    *,
    check_serialized_size: bool = True,
) -> ValidationResult:
    if not isinstance(program, list):
        return ValidationResult(False, error="Program must be a list of instructions")

    n = len(program)
    if n > MAX_INSTRUCTIONS:
        return ValidationResult(False, n, f"Program length {n} exceeds max {MAX_INSTRUCTIONS}")

    if puzzle.registers <= 0:
        return ValidationResult(False, n, f"Invalid register count {puzzle.registers}")
    if len(puzzle.starting_values) > puzzle.registers:
        return ValidationResult(False, n, "More starting values than registers")

    value_limit = puzzle.value_limit
    num_regs = puzzle.registers

    regs: list[int | None] = [None] * num_regs
    remaining: set[int] = set(puzzle.targets)
    for idx, val in enumerate(puzzle.starting_values):
        if not _is_exact_int(val) or val < 1 or val > value_limit:
            return ValidationResult(False, n, f"Invalid starting value {val!r} at index {idx}")
        regs[idx] = val
        remaining.discard(val)

    for step, inst in enumerate(program):
        if not isinstance(inst, (list, tuple)) or len(inst) != 4:
            return ValidationResult(False, n, f"Step {step}: instruction must be [op, i, j, d]")
        op, i, j, d = inst
        if not isinstance(op, str) or op not in VALID_OPS:
            return ValidationResult(False, n, f"Step {step}: invalid op {op!r}")
        if not (_is_exact_int(i) and _is_exact_int(j) and _is_exact_int(d)):
            return ValidationResult(False, n, f"Step {step}: register indices must be exact ints")
        if not (0 <= i < num_regs and 0 <= j < num_regs and 0 <= d < num_regs):
            return ValidationResult(
                False, n, f"Step {step}: register index out of range 0..{num_regs - 1}"
            )
        a = regs[i]
        b = regs[j]
        if a is None or b is None:
            return ValidationResult(False, n, f"Step {step}: undefined source register (i={i}, j={j})")

        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        else:  # "/"
            if b == 0:
                return ValidationResult(False, n, f"Step {step}: division by zero")
            q, r = divmod(a, b)
            if r != 0:
                return ValidationResult(False, n, f"Step {step}: non-exact division {a} / {b}")
            res = q

        if res < 1 or res > value_limit:
            return ValidationResult(
                False,
                n,
                f"Step {step}: result {res} out of bounds [1, {value_limit}]",
            )

        regs[d] = res
        if res in remaining:
            remaining.remove(res)

    if remaining:
        sample = sorted(remaining)[:5]
        return ValidationResult(
            False,
            n,
            f"Missing {len(remaining)} target(s), e.g. {sample}",
        )

    if check_serialized_size:
        raw = serialize_program(program)
        byte_len = len(raw.encode("utf-8"))
        if byte_len > MAX_CELL_BYTES:
            return ValidationResult(
                False, n, f"Serialized program exceeds {MAX_CELL_BYTES} bytes ({byte_len})"
            )

    return ValidationResult(True, n, None)


def validate_submission_csv(
    submission_path: str | Path,
    puzzles_path: str | Path = "data/puzzles.csv",
) -> tuple[bool, int, list[str], dict[str, int]]:
    """Replay every program directly from the CSV file and compute the exact score."""
    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))
    puzzles = load_puzzles(puzzles_path)
    puzzle_map = {p.puzzle_id: p for p in puzzles}
    expected_ids = set(puzzle_map.keys())

    errors: list[str] = []
    seen_ids: set[str] = set()
    lengths: dict[str, int] = {}
    total_score = 0

    with open(submission_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return False, 0, ["Submission CSV is empty"], {}
        if header != ["id", "program"]:
            return False, 0, [f"Invalid header {header!r}, expected ['id', 'program']"], {}

        for row_num, row in enumerate(reader, start=2):
            if len(row) != 2:
                errors.append(f"Row {row_num}: expected 2 columns, got {len(row)}")
                continue
            pid, raw_prog = row
            if pid in seen_ids:
                errors.append(f"Row {row_num}: duplicate id {pid!r}")
                continue
            if pid not in puzzle_map:
                errors.append(f"Row {row_num}: unknown id {pid!r}")
                continue
            seen_ids.add(pid)

            prog, parse_err = parse_program_json(raw_prog)
            if parse_err is not None:
                errors.append(f"{pid}: {parse_err}")
                continue

            res = validate_program(puzzle_map[pid], prog, check_serialized_size=False)
            if not res.valid:
                errors.append(f"{pid}: {res.error}")
            else:
                lengths[pid] = res.length
                total_score += res.length

    missing = sorted(expected_ids - seen_ids)
    if missing:
        errors.append(f"Missing {len(missing)} puzzle id(s), e.g. {missing[:5]}")

    return len(errors) == 0, total_score, errors, lengths


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python -m src.referee <submission.csv> [puzzles.csv]")
        return 2
    sub_path = sys.argv[1]
    puz_path = sys.argv[2] if len(sys.argv) >= 3 else "data/puzzles.csv"
    ok, score, errors, lengths = validate_submission_csv(sub_path, puz_path)
    if ok:
        max_len = max(lengths.values()) if lengths else 0
        print(f"VALID: {len(lengths)} puzzles, total_score={score}, max_len={max_len}")
        return 0
    print(f"INVALID: {len(errors)} error(s) found (partial_score={score})")
    for err in errors[:20]:
        print("  -", err)
    if len(errors) > 20:
        print(f"  ... and {len(errors) - 20} more")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
