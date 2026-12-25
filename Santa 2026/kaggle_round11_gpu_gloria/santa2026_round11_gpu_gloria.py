#!/usr/bin/env python3
"""
Santa 2026 Round 11 (Kaggle T4 GPU + CUDA): Gloria-Deng basin_hopper + math_candidates.cu
Apache-2.0 open-source (Rule B.6(a)), attributed to Gloria-Deng/santa-2026-elf-calculator.
Runs CUDA parallel search of:
  - target = hub * q +/- r
  - target = (h1*q1) +/- (h2*q2), hub*(q1+/-q2), (h1+/-h2)*q
  - implicit quotient bilinear T = q*m +/- r with new 1-op bridge q
  - simultaneous two new bridges u = a op b, v = c op d, T = u op v
  - two-step new bridge residue + factor rewrite a*b +/- a*c -> a*(b +/- c)
Directly against the 123,792 frontier, strictly replayed by Python arbitrary-precision referee.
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
    print("=== Santa 2026 Round 11: GPU CUDA Gloria-Deng Basin Hopper ===", flush=True)
    gpu_info = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True)
    print(gpu_info.stdout or gpu_info.stderr, flush=True)
    print("nvcc:", subprocess.run(["which", "nvcc"], capture_output=True, text=True).stdout.strip(), flush=True)

    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    # Merge all mounted verified CSVs
    best = {}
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
                if ok: print(f"  [csv] {Path(path).parent.name}/{Path(path).name}: {ok}", flush=True)
        except Exception:
            pass

    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    init_csv = WORK / "init.csv"
    cand_csv = WORK / "cand.csv"
    out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, init_csv)
    save_csv(puzzles, best, out_csv)
    print(f"[STAGE 0] IN={tot_in}", flush=True)

    # Copy Gloria source tree & compile with CUDA (fallback CPU if nvcc missing)
    src_dir = Path(find_file("basin_hopper.cpp")).parent
    bld_src = WORK / "gloria_src"
    if bld_src.exists(): shutil.rmtree(bld_src)
    shutil.copytree(src_dir, bld_src)
    bld = WORK / "gloria_build"
    bld.mkdir(exist_ok=True)

    cmake_args = ["cmake", "-S", str(bld_src), "-B", str(bld), "-DCMAKE_BUILD_TYPE=Release", "-DSANTA_ENABLE_CUDA=ON"]
    r1 = subprocess.run(cmake_args, capture_output=True, text=True)
    print("[cmake configure rc=%d]" % r1.returncode, r1.stdout[-600:], r1.stderr[-600:], flush=True)
    r2 = subprocess.run(["cmake", "--build", str(bld), "--config", "Release", "-j", "4"], capture_output=True, text=True)
    print("[cmake build rc=%d]" % r2.returncode, r2.stdout[-600:], r2.stderr[-600:], flush=True)
    exe = bld / "santa_basin_hopper"
    if not exe.exists():
        raise RuntimeError("santa_basin_hopper failed to build!")

    # Run two sweeps: 20 min general sweep + 15 min higher-proposal sweep on remaining budget
    cmd = [
        str(exe),
        "--puzzles", puzzles_csv,
        "--best", str(init_csv),
        "--out", str(cand_csv),
        "--seconds", "2400",
        "--iterations", "0",
        "--proposals", "64",
        "--schedule-trials", "48",
        "--candidate-cap", "4096",
    ]
    print("Running:", " ".join(cmd), flush=True)
    rr = subprocess.run(cmd, capture_output=True, text=True, timeout=2700)
    print(f"[basin_hopper rc={rr.returncode}]", flush=True)
    print("STDOUT tail:", rr.stdout[-2500:], flush=True)
    if rr.stderr.strip():
        print("STDERR tail:", rr.stderr[-1500:], flush=True)

    # Strictly merge any improved programs from cand_csv
    wins = []
    if cand_csv.exists():
        with open(cand_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pid = row["id"]
                if pid not in puzzles: continue
                try:
                    pr = json.loads(row["program"])
                    L = verify_program(puzzles[pid], pr)
                except Exception as e:
                    print(f"  [INVALID] {pid}: {e}", flush=True)
                    continue
                if L < len(best[pid]):
                    wins.append((pid, len(best[pid]), L))
                    print(f"  *** WIN {pid}: {len(best[pid])} -> {L} (-{len(best[pid])-L}) ***", flush=True)
                    best[pid] = pr
    save_csv(puzzles, best, out_csv)

    # Final strict replay from disk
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
