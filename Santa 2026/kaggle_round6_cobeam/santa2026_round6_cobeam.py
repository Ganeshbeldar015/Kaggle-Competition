#!/usr/bin/env python3
"""
Santa 2026 Round 6: 100% From-Scratch CO-BEAM Benchmark across ALL 1,000 Puzzles
Zero public CSV inputs! Uses only Apache-2.0 co_beam.cpp (sefacicek46/santa-2026-hyperwalk-programs-127988)
and official competition puzzles.csv.
Also runs a quick 20-puzzle timing diagnostic first, then runs all 1,000 puzzles in parallel on 4 vCPUs,
strictly verifies every program in arbitrary-precision Python, and writes /kaggle/working/submission.csv.
"""
import csv
import glob
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WORK = Path("/kaggle/working")
OUT_CSV = WORK / "submission.csv"
BIN = WORK / "co_beam"
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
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
    if not isinstance(prog, list) or len(prog) > 4096:
        raise ValueError("bad len")
    limit, nregs = puz["limit"], puz["regs"]
    regs = [None] * nregs
    seen = set()
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
        seen.add(v)
    for ins in prog:
        if not isinstance(ins, list) or len(ins) != 4:
            raise ValueError("bad ins")
        op, i, j, d = ins
        if op not in VALID_OPS or type(i) is not int or type(j) is not int or type(d) is not int:
            raise ValueError("bad types")
        if not (0 <= i < nregs and 0 <= j < nregs and 0 <= d < nregs):
            raise ValueError("bad reg")
        a, b = regs[i], regs[j]
        if a is None or b is None:
            raise ValueError("undef")
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        else:
            if b == 0 or a % b != 0:
                raise ValueError("div")
            v = a // b
        if v < 1 or v > limit:
            raise ValueError("range")
        regs[d] = v
        seen.add(v)
    if not puz["target_set"].issubset(seen):
        raise ValueError("missing targets")
    return len(prog)


def parse_r(stdout: str, pid: str):
    lines = stdout.splitlines()
    for i, ln in enumerate(lines):
        p = ln.split()
        if len(p) >= 4 and p[0] == "R" and p[1] == pid:
            m = int(p[3])
            if m > 4096 or i + m >= len(lines):
                return None
            prog = []
            for j in range(1, m + 1):
                t = lines[i + j].split()
                if len(t) != 4:
                    return None
                prog.append([t[0], int(t[1]), int(t[2]), int(t[3])])
            return prog
    return None


def main():
    print("=== Santa 2026 Round 6: From-Scratch CO-BEAM (1,000 puzzles) ===", flush=True)
    puzzles = load_puzzles(find_file("puzzles.csv"))
    src = find_file("co_beam.cpp")
    for std in ["c++17", "c++20"]:
        r = subprocess.run(["g++", "-O3", f"-std={std}", src, "-o", str(BIN)], capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[compile] OK ({std}) {Path(src).name}", flush=True)
            break
    else:
        raise RuntimeError(r.stderr[-800:])

    pids = sorted(puzzles)
    results = {}
    failed = []

    def run_one(pid: str):
        p = puzzles[pid]
        inp = f"{pid} {p['limit']} {len(p['starts'])} {len(p['targets'])}\n"
        inp += " ".join(map(str, p["starts"])) + "\n" + " ".join(map(str, p["targets"])) + "\n"
        try:
            r = subprocess.run([str(BIN), "16"], input=inp, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return pid, None, "timeout"
        pr = parse_r(r.stdout, pid)
        if pr is None:
            return pid, None, f"parse_fail rc={r.returncode} err={r.stderr[-120:].strip()}"
        try:
            verify_program(p, pr)
        except Exception as e:
            return pid, None, f"invalid:{e}"
        return pid, pr, ""

    done = 0
    tot = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, pid) for pid in pids]
        for f in as_completed(futs):
            pid, pr, err = f.result()
            done += 1
            if pr is not None:
                results[pid] = pr
                tot += len(pr)
            else:
                failed.append((pid, err))
                print(f"  [FAIL] {pid}: {err}", flush=True)
            if done % 100 == 0:
                print(f"  progress {done}/1000 ok={len(results)} failed={len(failed)} sum_ok={tot} el={time.time()-T0:.0f}s", flush=True)

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in pids:
            if pid in results:
                w.writerow([pid, json.dumps(results[pid], separators=(",", ":"))])

    (WORK / "summary.json").write_text(json.dumps({
        "ok": len(results), "failed": len(failed), "total_ok_len": tot,
        "avg_ok_len": round(tot / max(1, len(results)), 2),
        "elapsed_sec": round(time.time() - T0, 1),
        "failed_sample": failed[:20],
    }, indent=2), encoding="utf-8")
    print(f"=== DONE === ok={len(results)}/1000 failed={len(failed)} total_ok={tot} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
