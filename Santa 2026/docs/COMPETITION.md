# Santa 2026 - The Elf Calculator

- **URL:** https://www.kaggle.com/competitions/santa-2026
- **Category:** Featured ($50,000 USD)
- **Start Date:** 2026-11-18
- **Entry / Team Merger Deadline:** 2027-01-21
- **Final Submission Deadline:** 2027-01-28 23:59 UTC
- **Evaluation Type:** Public leaderboard only (no separate held-out private test set). Final prize rankings are based on each team's best valid public leaderboard score before the deadline, subject to eligibility and compliance with Competition Rules.

## Virtual Register Machine Rules
Verified against `src/referee.py` and the official competition description:

- **Dataset (`data/puzzles.csv`):** 1,000 scored puzzles. Columns: `id`, `starting_values`, `targets`, `value_limit`, `registers`.
  - All 1,000 puzzles have `registers = 48` (indexed `0..47`).
  - `starting_values`: 1 to 8 positive integers placed into registers `0..len(starting_values)-1`. Remaining registers are initially undefined.
  - `targets`: 1 to 32 positive integers (median 30, total 26,902 across all 1,000 puzzles).
  - `value_limit`: puzzle-specific upper bound on every register value, up to `10^18`.
- **Instruction Format:** JSON list of 4-tuples `["op", i, j, d]` (compact serialized JSON `separators=(",", ":")`).
  - `op` in `{"+", "-", "*", "/"}`.
  - `i, j, d` exact integers in `0..47`.
  - Both source registers `i` and `j` must already be defined before reading; both are read before writing `d` (so `d == i` or `d == j` is valid).
  - `-`: legal only when `a > b` (result strictly positive).
  - `/`: legal only when `b != 0` and `a % b == 0` (exact integer division).
  - Every result must satisfy `1 <= result <= value_limit`.
- **Target Coverage:** A target is covered when its value appears in any register at any point during execution (including initial `starting_values`). Targets only need to appear once and stay covered if overwritten later.
- **Objective:** Minimize the sum of instruction counts across all 1,000 puzzles. Every instruction counts toward the score, including any executed after the final target is produced.
- **Submission Caps (`src/referee.py`):**
  - Header: `id,program`
  - Exactly 1,000 rows matching `data/puzzles.csv` IDs.
  - `MAX_INSTRUCTIONS = 4096` per puzzle.
  - `MAX_CELL_BYTES = 128 * 1024` (128 KiB) per serialized program cell.
