#!/usr/bin/env python3
"""
Santa 2026 Round 18 (CPU 4-vCPU): triwalk_v10 on UNTOUCHED len 70..135 Low-Peak Puzzles!
Why: The 4 most recent public frontier drops were scored_0625 (85), scored_0787 (88),
scored_0093 (95), and scored_0379 (102) — ALL inside len 70..135, which Rounds 13 & 14 skipped!
Runs ALL 20 move classes of triwalk_v10 (35s each on 220 puzzles ≈ 32 min on 4 vCPUs).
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
    print("=== Santa 2026 Round 18: triwalk_v10 on UNTOUCHED len 70..135 Low-Peak Puzzles ===", flush=True)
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
    cur_csv = WORK / "current.csv"; out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)

    fresh = ["scored_0625", "scored_0787", "scored_0093", "scored_0379", "scored_0608", "scored_0242"]
    midlow = [p for p in puzzles if 70 <= len(best[p]) <= 135 and p not in fresh]
    # Rank by lowest bits/op (most slack per instruction!)
    def bpo(pid):
        return sum(max(1, v.bit_length()) for v in puzzles[pid]["targets"]) / max(1, len(best[pid]))
    midlow.sort(key=bpo)
    tw_ids = list(dict.fromkeys(fresh + midlow[:214]))
    print(f"[STAGE 0] IN={tot_in} target_count={len(tw_ids)} pool_csvs={len(pool_csvs)}", flush=True)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists(): shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    tw_dir = cat / "cpp" / "triwalk_v10"
    rb = subprocess.run(["make", "-j", "4", "triwalk_v10", "CXXFLAGS=-O3 -std=c++20 -fopenmp -pthread"],
                        cwd=str(tw_dir), capture_output=True, text=True)
    if rb.returncode != 0: raise RuntimeError(rb.stderr[-800:])

    tw_out = WORK / "tw10_midlow.csv"
    cmd = [
        str(tw_dir / "triwalk_v10"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
        "--pool-csvs", ",".join(pool_csvs[:8]),
        "--ids", ",".join(tw_ids), "--out-csv", str(tw_out),
        "--seconds-per-puzzle", "35", "--threads", "4", "--seed", "18001",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    print(f"[triwalk_v10 rc={r.returncode}]", flush=True)
    print(r.stdout[-3000:], flush=True)
    if r.stderr.strip(): print("STDERR:", r.stderr[-1000:], flush=True)

    wins = []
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
