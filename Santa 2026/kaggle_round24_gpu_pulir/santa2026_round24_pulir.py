#!/usr/bin/env python3
"""
Santa 2026 Round 24 (Tesla T4 GPU + 4 CPU islands):
  Runs xaxipirulazo's Apache-2.0 `pulir` engine (GPU NVRTC Bloom 6-op D2 rebuild oracle
  + CPU triwalk value-set annealing islands + exact CPU self-test + independent judge.py)
  starting strictly from the verified 123,787 public merge!

Target waves:
  Wave 1 (brand-new untouched neighborhoods, 420s/puz): scored_0979, scored_0508, scored_0648
  Wave 2 (recent public drops, 240s/puz): scored_0265, scored_0625, scored_0093, scored_0224,
                                          scored_0258, scored_0787, scored_0379
  Wave 3 (top 20 longest pk=48/hard/mid2 puzzles, 180s/puz): high-cost frontier targets
Cleans up engine/, walks/raw/, walks/kernel_cache/ at the end for instant download.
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
        raise FileNotFoundError("pulir.cpp not found under /kaggle/input")
    return Path(hits[0]).parent


def main():
    print("=== Santa 2026 Round 24: xaxipirulazo pulir GPU NVRTC Bloom + CPU triwalk islands ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    eng_dir = find_engine_dir()
    print(f"[INFO] puzzles={puzzles_csv} engine_dir={eng_dir} cpus={os.cpu_count()}", flush=True)

    sys.path.insert(0, str(eng_dir))
    import judge
    import walk

    P = judge.load_puzzles(puzzles_csv)

    # Build strict verified best baseline across ALL attached CSVs (expected <= 123,787)
    best = {}
    sources = {}
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        if any(s in path for s in ["puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size", "bank.csv", "credits.csv", "provenance.csv", "sources.csv"]):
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
                        sources[pid] = os.path.basename(path)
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
    print(f"[STAGE 0] Verified BASE={tot_in} across {len(best)} puzzles (check: 0979={best['scored_0979'][0]}, 0508={best['scored_0508'][0]}, 0648={best['scored_0648'][0]})", flush=True)

    # Build pulir (g++ + dlopen NVRTC, no nvcc needed!)
    eng_build = WORK / "engine"
    pulir_bin = str(walk.build(str(eng_build)))
    print(f"[BUILD OK] {pulir_bin}", flush=True)

    # Self-test GPU oracle vs exact CPU oracle; prefer filter_bits=34 (2 GiB), fallback to 32 (512 MiB)
    walks_dir = WORK / "walks"
    filter_bits = 34
    st = walk.selftest(pulir_bin, puzzles_csv, str(base_csv), str(walks_dir),
                       states=8, queries=4, min_compared=0.9, filter_bits=filter_bits)
    if not st.get("passed"):
        print(f"[WARN] selftest filter_bits={filter_bits} failed; retrying filter_bits=32", flush=True)
        filter_bits = 32
        st = walk.selftest(pulir_bin, puzzles_csv, str(base_csv), str(walks_dir),
                           states=8, queries=4, min_compared=0.9, filter_bits=filter_bits)
    if not st.get("passed"):
        raise RuntimeError(f"GPU selftest failed completely: {st}")
    print(f"[SELFTEST PASSED] filter_bits={filter_bits} gpu={st.get('gpu')} nvrtc={st.get('nvrtc')} verdict={st.get('verdict')}", flush=True)

    islands = max(1, min(4, os.cpu_count() or 4))
    w1_ids = ["scored_0979", "scored_0508", "scored_0648"]
    w2_ids = ["scored_0265", "scored_0625", "scored_0093", "scored_0224", "scored_0258", "scored_0787", "scored_0379"]
    done_ids = set(w1_ids + w2_ids)
    w3_ids = [pid for pid in sorted(P, key=lambda p: -best[p][0]) if pid not in done_ids][:20]

    # Run Wave 1, Wave 2, Wave 3 progressively updating submission.csv after each wave!
    wave_specs = [
        ("wave1_brandnew", w1_ids, 420.0, 24001),
        ("wave2_recent", w2_ids, 240.0, 24002),
        ("wave3_top20", w3_ids, 180.0, 24003),
    ]
    cur_csv = base_csv
    wave_stats = {}
    for wname, ids, secs, seed in wave_specs:
        print(f"\n=== [{wname}] n={len(ids)} secs={secs}s islands={islands} filter_bits={filter_bits} ids={ids[:6]}... ===", flush=True)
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

    # Final independent verification via judge.py
    rep = judge.verify_submission(P, str(out_csv))
    assert rep["ok"], f"Final judge failed: {rep}"
    final_tot = rep["total"]

    # Clean up bulky scratch directories so download takes seconds
    shutil.rmtree(eng_build, ignore_errors=True)
    shutil.rmtree(walks_dir / "raw", ignore_errors=True)
    shutil.rmtree(walks_dir / "kernel_cache", ignore_errors=True)

    summary = {
        "in_total": tot_in,
        "final_total": final_tot,
        "gain": tot_in - final_tot,
        "filter_bits": filter_bits,
        "islands": islands,
        "selftest_gpu": st.get("gpu"),
        "selftest_verdict": st.get("verdict"),
        "wave_stats": wave_stats,
        "elapsed_sec": round(time.time() - T0, 1),
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== FINAL VERIFIED === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
