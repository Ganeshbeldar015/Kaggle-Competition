#!/usr/bin/env python3
"""
Santa 2026 Round 27 (Tesla T4 GPU + 4 CPU islands):
  Follow-up to Round 26's proven win (wave2_fresh_regime_a produced 80 new programs + 1 real -1 win:
  scored_0747 135->134, while 200+ wall-48 gaps produced 0 shorter).
  Focuses 100% of T4 GPU budget on 26 Regime-A non-wall golden-zone targets starting from >= 123,727:
    - Wave 1 (12 hot / recently shifted Regime-A targets, 240s/puz = 48 min)
    - Wave 2 (14 top non-wall shared open_targets, 210s/puz = 49 min)
  Cleans up engine/, walks/raw/, walks/kernel_cache/ at exit for fast downloads.
"""
import csv, glob, json, os, shutil, sys, time
from pathlib import Path

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()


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
    print("=== Santa 2026 Round 27: Regime-A Non-Wall GPU pulir (from 123,727+) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    eng_dir = find_engine_dir()
    sys.path.insert(0, str(eng_dir))
    import judge
    import walk

    P = judge.load_puzzles(puzzles_csv)

    best = {}
    skip_toks = ("puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
                 "bank.csv", "credits.csv", "provenance.csv", "sources.csv", "lengths",
                 "history", "race", "regcheck", "search_stats", "families", "open_targets",
                 "puzzle_stats", "improvements", "l9_", "replay_cases", "rewrite_steps", "target_anatomy",
                 "register_pressure", "disputed_sources")
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        bn = os.path.basename(path).lower()
        if any(s in bn for s in skip_toks):
            continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f)
                hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr:
                    continue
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

    assert len(best) == len(P)
    tot_in = sum(v[0] for v in best.values())
    base_csv = WORK / "base.csv"
    out_csv = WORK / "submission.csv"
    with open(base_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(P):
            w.writerow([pid, walk.canon(best[pid][1])])
    shutil.copy2(base_csv, out_csv)
    print(f"[STAGE 0] Verified BASE={tot_in} (0078={best['scored_0078'][0]}, 0756={best['scored_0756'][0]}, 0747={best['scored_0747'][0]}, 0161={best['scored_0161'][0]})", flush=True)

    eng_build = WORK / "engine"
    pulir_bin = str(walk.build(str(eng_build)))
    walks_dir = WORK / "walks"
    filter_bits = 34
    st = walk.selftest(pulir_bin, puzzles_csv, str(base_csv), str(walks_dir),
                       states=8, queries=4, min_compared=0.9, filter_bits=filter_bits)
    if not st.get("passed"):
        filter_bits = 32
        st = walk.selftest(pulir_bin, puzzles_csv, str(base_csv), str(walks_dir),
                           states=8, queries=4, min_compared=0.9, filter_bits=filter_bits)
    if not st.get("passed"):
        raise RuntimeError(f"GPU selftest failed: {st}")
    print(f"[SELFTEST PASSED] filter_bits={filter_bits} gpu={st.get('gpu')}", flush=True)

    islands = max(1, min(4, os.cpu_count() or 4))
    w1_ids = [
        "scored_0078", "scored_0756", "scored_0161", "scored_0747", "scored_0148", "scored_0049",
        "scored_0265", "scored_0625", "scored_0093", "scored_0224", "scored_0379", "scored_0787",
    ]
    w2_ids = [
        "scored_0373", "scored_0328", "scored_0254", "scored_0899", "scored_0251", "scored_0374", "scored_0223",
        "scored_0160", "scored_0864", "scored_0287", "scored_0440", "scored_0991", "scored_0662", "scored_0172",
    ]
    cur_csv = base_csv
    wave_stats = {}
    for wname, ids, secs, seed in [
        ("wave1_hot_regime_a", w1_ids, 240.0, 27001),
        ("wave2_nonwall_shared", w2_ids, 210.0, 27002),
    ]:
        print(f"\n=== [{wname}] n={len(ids)} secs={secs}s islands={islands} filter_bits={filter_bits} ===", flush=True)
        tot = walk.run_walks(
            pulir_bin, puzzles_csv, str(cur_csv), str(walks_dir),
            ids=ids, seconds=secs, islands=islands, oracle="gpu",
            seed=seed, max_hits=4096, filter_bits=filter_bits,
            budget=secs * len(ids) + 900,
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

    # Track exact per-puzzle wins
    wins = []
    with open(out_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            L = len(json.loads(row["program"]))
            if L < best[pid][0]:
                wins.append({"id": pid, "old": best[pid][0], "new": L, "gain": best[pid][0] - L})

    shutil.rmtree(eng_build, ignore_errors=True)
    shutil.rmtree(walks_dir / "raw", ignore_errors=True)
    shutil.rmtree(walks_dir / "kernel_cache", ignore_errors=True)

    summary = {
        "in_total": tot_in,
        "final_total": final_tot,
        "gain": tot_in - final_tot,
        "wins": wins,
        "filter_bits": filter_bits,
        "wave_stats": wave_stats,
        "elapsed_sec": round(time.time() - T0, 1),
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== FINAL VERIFIED === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} wins={wins} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
