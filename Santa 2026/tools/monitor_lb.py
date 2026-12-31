"""Snapshot Santa 2026 leaderboard to docs/LEADERBOARD_LOG.md and optionally submit strictly better verified CSVs."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.referee import validate_submission_csv

KAGGLE_EXE = Path(r"C:\Users\HP\AppData\Local\Python\pythoncore-3.14-64\Scripts\kaggle.exe")
COMP = "santa-2026"
LB_LOG = ROOT / "docs" / "LEADERBOARD_LOG.md"


def run_cmd(args: list[str]) -> str:
    res = subprocess.run([str(KAGGLE_EXE), *args], capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout


def parse_top_scores() -> tuple[list[int], int | None]:
    out = run_cmd(["competitions", "leaderboard", COMP, "--show"])
    scores: list[int] = []
    for line in out.splitlines():
        m = re.search(r"\b(1\d{5})\s*$", line.strip())
        if m:
            scores.append(int(m.group(1)))
    my_best = None
    sub_out = run_cmd(["competitions", "submissions", COMP])
    for line in sub_out.splitlines():
        m = re.search(r"COMPLETE\s+(1\d{5})\b", line)
        if m:
            sc = int(m.group(1))
            if my_best is None or sc < my_best:
                my_best = sc
    return scores, my_best


def append_log(scores: list[int], my_best: int | None, note: str, frontier: str = "-") -> None:
    top1 = str(scores[0]) if len(scores) >= 1 else "-"
    top10 = str(scores[9]) if len(scores) >= 10 else "-"
    top20 = str(scores[19]) if len(scores) >= 20 else "-"
    gap = str(my_best - scores[0]) if (my_best is not None and scores) else "-"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = f"| {ts} | {top1} | {top10} | {top20} | {frontier} | {my_best or '-'} | {gap} | {note} |\n"
    if LB_LOG.exists():
        with open(LB_LOG, "a", encoding="utf-8") as f:
            f.write(row)
    print(f"[LB] {row.strip()}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--submit-if-better", default="")
    ap.add_argument("--message", default="")
    ap.add_argument("--frontier", default="-")
    ap.add_argument("--note", default="snapshot")
    args = ap.parse_args()

    scores, my_best = parse_top_scores()
    if args.snapshot or not args.submit_if_better:
        append_log(scores, my_best, args.note, args.frontier)

    if args.submit_if_better:
        csv_path = Path(args.submit_if_better)
        if not csv_path.is_absolute():
            csv_path = ROOT / csv_path
        ok, local_score, errors, _ = validate_submission_csv(csv_path, ROOT / "data" / "puzzles.csv")
        if not ok:
            print(f"[ABORT] {csv_path} failed referee: {len(errors)} errors")
            return 1
        if my_best is not None and local_score >= my_best:
            print(f"[SKIP] {csv_path.name} score={local_score} does not beat live best={my_best}")
            return 0
        msg = args.message or f"{csv_path.stem}: {local_score} exact-verified (delta {local_score - (my_best or local_score)})"
        print(f"[SUBMIT] {csv_path.name} score={local_score} (prev best={my_best}) msg={msg!r}")
        out = run_cmd(["competitions", "submit", "-c", COMP, "-f", str(csv_path), "-m", msg])
        print(out.strip())
        append_log(scores, local_score, f"submitted {csv_path.name} ({msg})", args.frontier)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
