"""Atomic, verified best-solution store and submission exporter."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any

from src.referee import (
    Puzzle,
    load_puzzles,
    serialize_program,
    validate_program,
    validate_submission_csv,
)


class SolutionStore:
    def __init__(self, root: str | Path = "solutions/scored") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, puzzle_id: str) -> Path:
        return self.root / f"{puzzle_id}.json"

    def get(self, puzzle_id: str) -> dict[str, Any] | None:
        p = self._path(puzzle_id)
        if not p.exists():
            return None
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_length(self, puzzle_id: str) -> int | None:
        rec = self.get(puzzle_id)
        return int(rec["length"]) if rec is not None else None

    def try_save(
        self,
        puzzle: Puzzle,
        program: list[list[Any]],
        *,
        method: str,
        source: str = "ours",
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> tuple[bool, int | None, int]:
        """Validate and atomically save if strictly shorter than current best.

        Returns (improved, old_length, new_length).
        """
        vr = validate_program(puzzle, program)
        if not vr.valid:
            raise ValueError(f"Refusing to save invalid program for {puzzle.puzzle_id}: {vr.error}")

        new_len = vr.length
        old = self.get(puzzle.puzzle_id)
        old_len = int(old["length"]) if old is not None else None
        if old_len is not None and new_len >= old_len:
            return False, old_len, old_len

        payload: dict[str, Any] = {
            "id": puzzle.puzzle_id,
            "length": new_len,
            "method": method,
            "source": source,
            "seed": seed,
            "ts": round(time.time(), 3),
            "program": program,
        }
        if extra:
            payload["extra"] = extra

        dest = self._path(puzzle.puzzle_id)
        tmp = self.root / f".{puzzle.puzzle_id}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        return True, old_len, new_len

    def summary(self, puzzles: list[Puzzle]) -> tuple[int, int, dict[str, int]]:
        total = 0
        count = 0
        lengths: dict[str, int] = {}
        for p in puzzles:
            rec = self.get(p.puzzle_id)
            if rec is not None:
                l = int(rec["length"])
                total += l
                count += 1
                lengths[p.puzzle_id] = l
        return count, total, lengths

    def export_csv(
        self,
        puzzles_path: str | Path,
        out_path: str | Path,
    ) -> tuple[bool, int, list[str]]:
        puzzles = load_puzzles(puzzles_path)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + f".{os.getpid()}.tmp")

        with open(tmp, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["id", "program"])
            for p in puzzles:
                rec = self.get(p.puzzle_id)
                if rec is None:
                    raise RuntimeError(f"Missing solution for {p.puzzle_id}")
                writer.writerow([p.puzzle_id, serialize_program(rec["program"])])
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)

        ok, score, errors, _ = validate_submission_csv(out, puzzles_path)
        return ok, score, errors
