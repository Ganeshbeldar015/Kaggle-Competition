#!/usr/bin/env python3
"""
Santa 2026 Round 14 (CPU 4-vCPU): min_peak_sched (pk48: 237->42) -> triwalk_v10 on FREED puzzles!
Focuses ALL 20 move classes of triwalk_v10 (LLL hub, ~103M exact-D2, 6-op D1*D2+-D1, CF 2-target,
Move 19 soft-reg<=52, Move 20 pair-collapse, memetic --pool-csvs) on:
  - the 200 puzzles from rank 36..236 (len ~130..241) that Round 13's triwalk_v10 NEVER TOUCHED!
  - ESPECIALLY prioritizing puzzles that min_peak_sched JUST freed from pk48 -> <=46!
Strict arbitrary-precision Python replay before saving /kaggle/working/submission.csv.
"""
import csv, glob, json, os, shutil, subprocess, time
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits: raise FileNotFoundError(name)
    return hits[0]


def load_puzzles(path: str) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            st = [int(x) for x in json.loads(row["starting_values"])]
            tg = [int(x) for x in json.loads(row["targets"])]
            out[pid] = {
                "id": pid, "starts": st, "targets": tg,
                "target_set": frozenset(tg), "limit": int(row["value_limit"]), "regs": int(row["registers"]),
            }
    return out


def verify_program(puz: dict, prog) -> int:
    if not isinstance(prog, list) or len(prog) > 4096: raise ValueError("bad len")
    limit, nregs = puz["limit"], puz["regs"]
    regs = [None] * nregs; seen = set()
    for i, v in enumerate(puz["starts"]): regs[i] = v; seen.add(v)
    for ins in prog:
        if not isinstance(ins, list) or len(ins) != 4: raise ValueError("bad ins")
        op, i, j, d = ins
        if op not in VALID_OPS or type(i) is not int or type(j) is not int or type(d) is not int: raise ValueError("bad types")
        if not (0 <= i < nregs and 0 <= j < nregs and 0 <= d < nregs): raise ValueError("bad reg")
        a, b = regs[i], regs[j]
        if a is None or b is None: raise ValueError("undef")
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        else:
            if b == 0 or a % b != 0: raise ValueError("div")
            v = a // b
        if v < 1 or v > limit: raise ValueError("range")
        regs[d] = v; seen.add(v)
    if not puz["target_set"].issubset(seen): raise ValueError("missing targets")
    return len(prog)


def peak_regs(nr: int, prog) -> int:
    live = [0] * nr; pk = 0
    for op, i, j, d in reversed(prog):
        occ = sum(live) + (0 if live[d] else 1)
        if occ > pk: pk = occ
        live[d] = 0; live[i] = 1; live[j] = 1
    return pk


def save_csv(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072: raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def main():
    print("=== Santa 2026 Round 14: min_peak_sched + triwalk_v10 WIDE SWEEP (freed pk48->42) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    best = {}; pool_csvs = []
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        if any(s in path for s in ["puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size"]): continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f); hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr: continue
                ii, ip = hdr.index("id"), hdr.index("program")
                ok = 0
                for row in rdr:
                    if len(row) <= max(ii, ip): continue
                    pid = row[ii].strip()
                    if pid not in puzzles: continue
                    try: pr = json.loads(row[ip]); L = verify_program(puzzles[pid], pr)
                    except Exception: continue
                    ok += 1
                    if pid not in best or L < len(best[pid]): best[pid] = pr
                if ok >= 900 and hdr[:2] == ["id", "program"] and ok <= 1000:
                    pool_csvs.append(path)
        except Exception:
            pass

    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    cur_csv = WORK / "current.csv"
    out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, cur_csv)
    save_csv(puzzles, best, out_csv)

    pk48_before = [p for p in puzzles if peak_regs(puzzles[p]["regs"], best[p]) >= 48]
    print(f"[STAGE 0] IN={tot_in} pk48_before={len(pk48_before)} pool_csvs={len(pool_csvs)}", flush=True)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists(): shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    # Stage 1: min_peak_sched (decompress ALL pk48 puzzles!)
    freed = set()
    mps_dir = cat / "cpp" / "min_peak_sched"
    rb = subprocess.run(["make", "-j", "4", "min_peak_sched", "CXXFLAGS=-O3 -std=c++20 -pthread"],
                        cwd=str(mps_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        mps_out = WORK / "mps_out.csv"
        r = subprocess.run([
            str(mps_dir / "min_peak_sched"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
            "--ids", ",".join(pk48_before), "--out-csv", str(mps_out), "--out-json", str(WORK / "mps_out.json"),
            "--seconds-tier1", "1.5", "--seconds-tier2", "2.5", "--threads", "4", "--seed", "70701",
        ], capture_output=True, text=True, timeout=700)
        if mps_out.exists():
            with open(mps_out, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    pid = row["id"]
                    try: pr = json.loads(row["program"]); L = verify_program(puzzles[pid], pr)
                    except Exception: continue
                    if L <= len(best[pid]):
                        p_new = peak_regs(puzzles[pid]["regs"], pr)
                        p_old = peak_regs(puzzles[pid]["regs"], best[pid])
                        if L < len(best[pid]) or p_new < p_old:
                            best[pid] = pr
                            if p_old >= 48 and p_new < 48: freed.add(pid)
        save_csv(puzzles, best, cur_csv)
        pk48_after = sum(1 for p in puzzles if peak_regs(puzzles[p]["regs"], best[p]) >= 48)
        print(f"[STAGE 1 DONE] pk48: {len(pk48_before)} -> {pk48_after} freed={len(freed)}", flush=True)

    # Pick UNTOUCHED puzzles (skip top 30 longest already hit in R13!) — prioritize freed + len 126..241!
    ordered = sorted(puzzles, key=lambda p: -len(best[p]))
    already = set(ordered[:30])
    target_pool = [p for p in ordered if p not in already and 115 <= len(best[p]) <= 245]
    # Put freed puzzles FIRST, sorted by length descending
    target_pool.sort(key=lambda p: (0 if p in freed else 1, -len(best[p])))
    tw_ids = target_pool[:160]
    print(f"[STAGE 2] triwalk_v10 on {len(tw_ids)} UNTOUCHED puzzles ({sum(1 for p in tw_ids if p in freed)} newly freed from pk48!), 60s each...", flush=True)

    wins = []
    tw_dir = cat / "cpp" / "triwalk_v10"
    rb = subprocess.run(["make", "-j", "4", "triwalk_v10", "CXXFLAGS=-O3 -std=c++20 -fopenmp -pthread"],
                        cwd=str(tw_dir), capture_output=True, text=True)
    if rb.returncode != 0: raise RuntimeError(rb.stderr[-800:])

    tw_out = WORK / "tw10_out.csv"
    cmd = [
        str(tw_dir / "triwalk_v10"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
        "--pool-csvs", ",".join(pool_csvs[:8]),
        "--ids", ",".join(tw_ids), "--out-csv", str(tw_out),
        "--seconds-per-puzzle", "60", "--threads", "4", "--seed", "80801",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    print(f"[triwalk_v10 rc={r.returncode}]", flush=True)
    print(r.stdout[-3500:], flush=True)
    if r.stderr.strip(): print("STDERR:", r.stderr[-1000:], flush=True)

    if tw_out.exists():
        with open(tw_out, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pid = row["id"]
                if pid not in puzzles: continue
                try: pr = json.loads(row["program"]); L = verify_program(puzzles[pid], pr)
                except Exception: continue
                if L < len(best[pid]):
                    wins.append((pid, len(best[pid]), L))
                    print(f"  *** WIN {pid}: {len(best[pid])} -> {L} (-{len(best[pid])-L}) ***", flush=True)
                    best[pid] = pr

    save_csv(puzzles, best, out_csv)
    seen = set(); final_tot = 0
    with open(out_csv, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f); assert rdr.fieldnames == ["id", "program"]
        for row in rdr:
            pid = row["id"]; assert pid not in seen; seen.add(pid)
            final_tot += verify_program(puzzles[pid], json.loads(row["program"]))
    assert len(seen) == len(puzzles)
    (WORK / "summary.json").write_text(json.dumps({
        "in_total": tot_in, "final_total": final_tot, "gain": tot_in - final_tot,
        "wins": wins, "elapsed_sec": round(time.time() - T0, 1),
    }, indent=2), encoding="utf-8")
    print(f"=== FINAL VERIFIED === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} wins={len(wins)} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
