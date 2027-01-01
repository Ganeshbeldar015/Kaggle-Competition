"""Pull top public Santa 2026 kernel outputs, verify every program strictly, and merge."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.referee import (
    load_puzzles,
    parse_program_json,
    serialize_program,
    validate_program,
    validate_submission_csv,
)

KAGGLE_EXE = Path(r"C:\Users\HP\AppData\Local\Python\pythoncore-3.14-64\Scripts\kaggle.exe")

DEFAULT_KERNELS = [
    "ozertuu/santa-2026-public-frontier-lb-123-518",
    "goodpjw2008/santa-2026-gap-guided-gpu-rebuild-lb-123-518",
    "katsudonchan/road-to-557th-123-518-santa-bronze-public-lab",
    "gamerdsinghvi/santa-2026-triwalk-annealing-ii-lb-123-518",
    "akibshaikh07/santa-2026-lb-123521-merge-value-fusion",
    "aryanawasthiteykik/santa-2026-got-a-spare-step-lb-123-518",
    "omralinovtllama/santa-2026-how-programs-get-shorter-lb-123-518",
    "bytetraveller/santa-2026-123518-verified-frontier",
    "avazaku/elf-calc-center-vs-peak-48-to-45-registers",
    "dennis6886/santa-2026-elf-calculator-public-merge",
    "siemmebrahtu/lb-123-518-verified-public-merge-what-changed",
    "sefacicek46/santa-2026-beam-dict-open-frontier-lb-123-518",
    "farshidamira/opprime-six-public-programs-in-1-place",
    "leoprovorov/cut-regrow-value-set-search-santa-2026",
    "prvsiyan/santa-and-the-sleepless-elves",
    "alexchilton/rudolph-the-red-nosed-register-allocator",
    "ghazarosbarseghyan91/santa-2026-best-public-approach-with-deep-analysis",
    "ghazarosbarseghyan91/santa-2026-error-chunk-merge",
]


def _run_kaggle_output(kernel_ref: str, out_dir: Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(KAGGLE_EXE), "kernels", "output", kernel_ref, "-p", str(out_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        print(f"[SKIP] {kernel_ref}: rc={res.returncode} {res.stderr.strip()[:200]}")
        return False
    return True


def _prog_hash(raw_compact: str) -> str:
    return hashlib.sha1(raw_compact.encode("utf-8")).hexdigest()[:12]


def _load_candidates_from_csv(csv_path: Path, puzzle_map: dict, bank: dict[str, dict[str, tuple[int, str, str]]], source: str) -> tuple[int, int, int]:
    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))
    ok_rows = 0
    bad_rows = 0
    total_len = 0
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header or len(header) < 2 or header[0] != "id" or header[1] != "program":
                return 0, 0, 0
            for row in reader:
                if len(row) < 2:
                    continue
                pid, raw_prog = row[0], row[1]
                p = puzzle_map.get(pid)
                if p is None:
                    continue
                prog, err = parse_program_json(raw_prog)
                if err is not None:
                    bad_rows += 1
                    continue
                vr = validate_program(p, prog, check_serialized_size=True)
                if not vr.valid:
                    bad_rows += 1
                    continue
                compact = serialize_program(prog)
                h = _prog_hash(compact)
                ok_rows += 1
                total_len += vr.length
                cur_best = min((v[0] for v in bank[pid].values()), default=10**9)
                if vr.length <= cur_best + 2:
                    if h not in bank[pid]:
                        bank[pid][h] = (vr.length, compact, source)
    except Exception as exc:
        print(f"[ERR] {csv_path}: {exc}")
    return ok_rows, bad_rows, total_len


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="submissions/submission_merge_v36.csv")
    ap.add_argument("--out", default="submissions/submission_merge_v37.csv")
    ap.add_argument("--pool-dir", default="")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--extra-csv", action="append", default=[])
    ap.add_argument("--bank-out", default="submissions/portfolio_meta.json")
    ap.add_argument("--keep-k", type=int, default=4)
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%m%d_%H%M")
    pool_dir = Path(args.pool_dir) if args.pool_dir else (ROOT / "public_pool" / f"fresh_{stamp}")
    puzzles = load_puzzles(ROOT / "data" / "puzzles.csv")
    puzzle_map = {p.puzzle_id: p for p in puzzles}

    # bank[pid][hash] = (length, compact_json, source)
    bank: dict[str, dict[str, tuple[int, str, str]]] = defaultdict(dict)

    base_path = ROOT / args.base
    ok, bad, tot = _load_candidates_from_csv(base_path, puzzle_map, bank, f"base:{base_path.name}")
    print(f"[BASE] {base_path.name}: valid={ok} invalid={bad} total={tot}")

    csv_sources: list[tuple[Path, str]] = []
    for extra in args.extra_csv:
        ep = Path(extra) if Path(extra).is_absolute() else (ROOT / extra)
        if ep.exists():
            csv_sources.append((ep, f"extra:{ep.name}"))

    if not args.skip_download:
        for ref in DEFAULT_KERNELS:
            slug = ref.replace("/", "__")
            kdir = pool_dir / slug
            print(f"[DL] {ref} -> {kdir.name}")
            if not _run_kaggle_output(ref, kdir):
                continue
            for csv_file in sorted(kdir.glob("*.csv")):
                if "sample" in csv_file.name.lower():
                    continue
                csv_sources.append((csv_file, ref))
    elif pool_dir.exists():
        for csv_file in sorted(pool_dir.rglob("*.csv")):
            if "sample" in csv_file.name.lower():
                continue
            csv_sources.append((csv_file, str(csv_file.parent.name)))

    source_gains: list[tuple[str, int, int, int]] = []
    base_len = {pid: min(v[0] for v in bank[pid].values()) for pid in puzzle_map}

    for csv_file, label in csv_sources:
        ok, bad, tot = _load_candidates_from_csv(csv_file, puzzle_map, bank, label)
        if ok == 0:
            continue
        cur_sum = sum(min(v[0] for v in bank[pid].values()) for pid in puzzle_map)
        print(f"[CSV] {label}/{csv_file.name}: valid={ok} invalid={bad} file_total={tot} bank_best={cur_sum}")
        source_gains.append((label, ok, bad, tot))

    # Build merged best CSV and trim Pareto bank to top keep_k distinct shortest per puzzle
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wins: list[tuple[str, int, int, str]] = []
    final_total = 0
    diversity_counts = []
    meta_summary: dict[str, list[dict]] = {}

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for p in puzzles:
            pid = p.puzzle_id
            items = sorted(bank[pid].items(), key=lambda kv: (kv[1][0], kv[0]))
            best_len, best_compact, best_src = items[0][1]
            final_total += best_len
            if best_len < base_len[pid]:
                wins.append((pid, base_len[pid], best_len, best_src))
            kept = items[: args.keep_k]
            diversity_counts.append(len(kept))
            meta_summary[pid] = [
                {"hash": h, "len": ln, "src": src} for h, (ln, _, src) in kept
            ]
            w.writerow([pid, best_compact])

    ok, verified_score, errors, _ = validate_submission_csv(out_path, ROOT / "data" / "puzzles.csv")
    if not ok:
        print(f"[FAIL] Merged CSV invalid: {len(errors)} errors: {errors[:5]}")
        return 1

    print(f"\n=== MERGE COMPLETE ===")
    print(f"Base: {sum(base_len.values())} -> Merged: {verified_score} (delta: {verified_score - sum(base_len.values())})")
    print(f"Improved puzzles: {len(wins)} | Avg distinct candidates kept/puzzle: {sum(diversity_counts)/len(diversity_counts):.2f}")
    if wins:
        by_src: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for pid, old, new, src in wins:
            by_src[src].append((pid, old - new))
        for src, lst in sorted(by_src.items(), key=lambda kv: -sum(x[1] for x in kv[1])):
            print(f"  {src}: {len(lst)} wins, -{sum(x[1] for x in lst)} total")

    bank_meta_path = ROOT / args.bank_out
    bank_meta_path.write_text(
        json.dumps(
            {
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "base": str(args.base),
                "out": str(args.out),
                "base_score": sum(base_len.values()),
                "merged_score": verified_score,
                "improved_count": len(wins),
                "sources": source_gains,
                "wins": [{"id": pid, "old": o, "new": n, "src": s} for pid, o, n, s in wins],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
