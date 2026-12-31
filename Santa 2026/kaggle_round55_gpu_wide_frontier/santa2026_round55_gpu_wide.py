#!/usr/bin/env python3
"""
Santa 2026 Round 55 (Tesla T4 GPU + 4 CPU islands, wide high-slack pilot):
  1. Merges all attached Dec 31 public lineage datasets + prior own wins strictly via judge.
  2. Targets the 18 longest 55-60b puzzles (~4,500 instructions total) instead of repeating
     the 8 exhausted puzzles from Round 53.
  3. Runs GPU `pulir` for 180s per puzzle (~54m search wall) and verifies final output strictly.
"""
import csv
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()

# Fresh targets: top 18 longest 60b puzzles by length (high slack, ~8.0 ops/target)
TARGET_IDS = [
    "scored_0183", "scored_0218", "scored_0051", "scored_0069",
    "scored_0405", "scored_0744", "scored_0269", "scored_0321",
    "scored_0450", "scored_0729", "scored_0774", "scored_0258",
    "scored_0255", "scored_0168", "scored_0982", "scored_0129",
    "scored_0610", "scored_0370",
]


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def find_engine_dir() -> Path:
    hits = sorted(glob.glob("/kaggle/input/**/pulir.cpp", recursive=True))
    if not hits:
        raise FileNotFoundError("pulir.cpp not found")
    return Path(hits[0]).parent


def main():
    print("=== Santa 2026 Round 55: Wide GPU pulir on 18 longest 60b puzzles ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    eng_dir = find_engine_dir()
    sys.path.insert(0, str(eng_dir))
    import judge
    import walk

    P = judge.load_puzzles(puzzles_csv)
    best = {}
    skip_toks = (
        "puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
        "bank.csv", "credits.csv", "provenance.csv", "sources.csv", "lengths",
        "history", "race", "regcheck", "search_stats", "families", "open_targets",
        "puzzle_stats", "improvements", "l9_", "replay_cases", "rewrite_steps",
        "target_anatomy", "register_pressure", "disputed_sources",
        "public_algorithms_benchmark", "gap_map", "changes", "verification",
        "observations.csv",
    )
    csv_count = 0
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        bn = os.path.basename(path).lower()
        if any(s in bn for s in skip_toks):
            continue
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as f:
                rdr = csv.reader(f)
                hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr:
                    continue
                csv_count += 1
                ii, ip = hdr.index("id"), hdr.index("program")
                for row in rdr:
                    if len(row) <= max(ii, ip):
                        continue
                    pid = row[ii].strip()
                    if pid not in P:
                        continue
                    try:
                        pr = json.loads(row[ip])
                        L = judge.check(P[pid], pr)
                    except Exception:
                        continue
                    if pid not in best or L < best[pid][0]:
                        best[pid] = (L, pr)
        except Exception:
            pass

    assert len(best) == len(P), f"Missing puzzles: {len(best)}/{len(P)}"
    tot_in = sum(v[0] for v in best.values())
    base_csv = WORK / "base.csv"
    out_csv = WORK / "submission.csv"
    with open(base_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(P):
            w.writerow([pid, walk.canon(best[pid][1])])
    shutil.copy2(base_csv, out_csv)
    target_sum = sum(best[pid][0] for pid in TARGET_IDS)
    print(f"[STAGE 0] Scanned {csv_count} CSVs -> Verified BASE={tot_in} | 18-target subset sum={target_sum}", flush=True)

    eng_build = WORK / "engine"
    pulir_bin = str(walk.build(str(eng_build)))
    walks_dir = WORK / "walks"
    filter_bits = 34
    st = walk.selftest(
        pulir_bin, puzzles_csv, str(base_csv), str(walks_dir),
        states=8, queries=4, min_compared=0.9, filter_bits=filter_bits,
    )
    if not st.get("passed"):
        filter_bits = 32
        st = walk.selftest(
            pulir_bin, puzzles_csv, str(base_csv), str(walks_dir),
            states=8, queries=4, min_compared=0.9, filter_bits=filter_bits,
        )
    if not st.get("passed"):
        raise RuntimeError(f"GPU selftest failed: {st}")
    print(f"[SELFTEST PASSED] filter_bits={filter_bits} gpu={st.get('gpu')}", flush=True)

    islands = max(1, min(4, os.cpu_count() or 4))
    wave_stats = {}
    cur_csv = base_csv

    # Split into 2 waves of 9 puzzles x 180s so partial wins flush early
    waves = [
        ("wave1_top9_60b", TARGET_IDS[:9], 180.0, 55001),
        ("wave2_next9_60b", TARGET_IDS[9:], 180.0, 55002),
    ]
    for wname, ids, secs, seed in waves:
        print(f"\n=== [{wname}] n={len(ids)} secs={secs}s islands={islands} filter_bits={filter_bits} ===", flush=True)
        tot = walk.run_walks(
            pulir_bin, puzzles_csv, str(cur_csv), str(walks_dir),
            ids=ids, seconds=secs, islands=islands, oracle="gpu",
            seed=seed, max_hits=4096, filter_bits=filter_bits,
            budget=secs * len(ids) + 600,
        )
        wave_stats[wname] = tot
        found_path = walks_dir / "found.jsonl"
        if found_path.exists():
            mres = walk.merge(puzzles_csv, str(base_csv), [str(found_path)], str(out_csv))
            cur_csv = out_csv
            print(f"[{wname} MERGE] {mres}", flush=True)

    rep = judge.verify_submission(P, str(out_csv))
    assert rep["ok"], f"Final judge failed: {rep}"
    final_tot = rep["total"]

    wins = []
    with open(out_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            L = len(json.loads(row["program"]))
            if L < best[pid][0]:
                wins.append({"id": pid, "old": best[pid][0], "new": L, "gain": best[pid][0] - L})

    found_count = 0
    fp = walks_dir / "found.jsonl"
    if fp.exists():
        found_count = sum(1 for ln in fp.open(encoding="utf-8") if ln.strip())

    shutil.rmtree(eng_build, ignore_errors=True)
    shutil.rmtree(walks_dir / "raw", ignore_errors=True)
    shutil.rmtree(walks_dir / "kernel_cache", ignore_errors=True)

    summary = {
        "in_total": tot_in,
        "final_total": final_tot,
        "gain": tot_in - final_tot,
        "target_ids": TARGET_IDS,
        "found_basins": found_count,
        "wins": wins,
        "filter_bits": filter_bits,
        "wave_stats": wave_stats,
        "elapsed_sec": round(time.time() - T0, 1),
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ROUND 55 FINAL === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} found_basins={found_count} wins={wins} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
