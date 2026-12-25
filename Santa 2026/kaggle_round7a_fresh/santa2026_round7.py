#!/usr/bin/env python3
"""
Santa 2026 Round 7A: Long-Horizon 4-Config Parallel Hyperwalk + Auto-Cascade
Targets: 6 freshest-changed puzzles + top 6 lowest-bits/op non-wall (peak<=46) puzzles.
Each puzzle gets 4 CONCURRENT diverse hyperwalk chains x 240s = 16 CPU-minutes per puzzle!
Any improvement immediately triggers a fresh cascade round on the new best program.
Full stderr diagnostics printed for every run (zero blind spots).
Strict arbitrary-precision Python replay before saving /kaggle/working/submission.csv.
"""
import csv, glob, hashlib, json, os, subprocess, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
OUT_CSV = WORK / "submission.csv"
BIN = WORK / "hyperwalk"
T0 = time.time()
MAX_SECONDS = 90 * 60
VALID_OPS = {"+", "-", "*", "/"}

TARGET_IDS = [
    "scored_0379", "scored_0224", "scored_0671", "scored_0411", "scored_0608", "scored_0242",
    "scored_0702", "scored_0454", "scored_0417", "scored_0647", "scored_0952", "scored_0239",
]
SECS_PER_CHAIN = 240
CFGS = [
    ("GEO_WIDE",  ["--pu0", "0.060", "--pu1", "0.00010", "--cycles", "5", "--rb", "0.80", "--deep", "0.50", "--sched-tries", "32", "--sched-iters", "200000"]),
    ("GEO_COOL",  ["--pu0", "0.030", "--pu1", "0.00005", "--cycles", "3", "--rb", "0.85", "--deep", "0.50", "--sched-tries", "32", "--sched-iters", "200000"]),
    ("CAP4_HOT",  ["--cap", "4", "--T", "0.30", "--rb", "0.80", "--deep", "0.45", "--sched-tries", "32", "--sched-iters", "200000"]),
    ("CAP2_DEEP", ["--cap", "2", "--T", "0.22", "--rb", "0.88", "--deep", "0.55", "--sched-tries", "32", "--sched-iters", "200000"]),
]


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
        regs[i] = v; seen.add(v)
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
        regs[d] = v; seen.add(v)
    if not puz["target_set"].issubset(seen):
        raise ValueError("missing targets")
    return len(prog)


def vhash(puz: dict, prog) -> str:
    regs = [None] * puz["regs"]
    for i, v in enumerate(puz["starts"]): regs[i] = v
    tset, sset = puz["target_set"], set(puz["starts"])
    vals = set()
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = v
        if v not in tset and v not in sset: vals.add(v)
    return hashlib.blake2b(",".join(map(str, sorted(vals))).encode(), digest_size=10).hexdigest()


def enc(puz: dict, prog) -> str:
    lines = [
        f"P {puz['id']} {len(puz['starts'])} " + " ".join(map(str, puz["starts"])),
        f"{len(puz['targets'])} " + " ".join(map(str, puz["targets"])),
        f"{puz['limit']} {puz['regs']} {len(prog)}",
    ]
    lines += [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    return "\n".join(lines) + "\n"


def parse_r(stdout: str, pid: str):
    best = None
    lines = stdout.splitlines()
    i, n = 0, len(lines)
    while i < n:
        p = lines[i].split()
        if len(p) >= 4 and p[0] == "R" and p[1] == pid:
            try: m = int(p[3])
            except ValueError: i += 1; continue
            if i + m < n:
                pr, ok = [], True
                for j in range(1, m + 1):
                    t = lines[i + j].split()
                    if len(t) != 4: ok = False; break
                    try: pr.append([t[0], int(t[1]), int(t[2]), int(t[3])])
                    except ValueError: ok = False; break
                if ok and (best is None or len(pr) < len(best)):
                    best = pr
                i += m + 1; continue
        i += 1
    return best


def save_csv(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072: raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def main():
    print(f"=== Santa 2026 Round 7A (Long-Horizon 4x{SECS_PER_CHAIN}s Hyperwalk, {len(TARGET_IDS)} puzzles) ===", flush=True)
    puzzles = load_puzzles(find_file("puzzles.csv"))
    best = {}
    variants = {pid: [] for pid in TARGET_IDS}
    vh = {pid: set() for pid in TARGET_IDS}
    tset = set(TARGET_IDS)

    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        if any(s in path for s in ["puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size"]):
            continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f)
                hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr: continue
                ii, ip = hdr.index("id"), hdr.index("program")
                for row in rdr:
                    if len(row) <= max(ii, ip): continue
                    pid = row[ii].strip()
                    if pid not in puzzles: continue
                    try:
                        pr = json.loads(row[ip])
                        L = verify_program(puzzles[pid], pr)
                    except Exception:
                        continue
                    if pid not in best or L < len(best[pid]):
                        best[pid] = pr
                    if pid in tset and L <= len(best[pid]) + 4 and len(variants[pid]) < 12:
                        h = vhash(puzzles[pid], pr)
                        if h not in vh[pid]:
                            vh[pid].add(h); variants[pid].append(pr)
        except Exception:
            pass

    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    print(f"IN={tot_in}", flush=True)
    save_csv(puzzles, best, OUT_CSV)

    src = find_file("hyperwalk.cpp")
    r = subprocess.run(["g++", "-O3", "-std=c++17", src, "-o", str(BIN)], capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(r.stderr[-800:])
    print(f"Compiled hyperwalk OK", flush=True)

    lock = threading.Lock()
    wins = {}
    queue = list(TARGET_IDS)
    round_num = 0

    while queue and (time.time() - T0) < MAX_SECONDS - 180:
        pid = queue.pop(0)
        round_num += 1
        base_prog = list(best[pid])
        base_L = len(base_prog)
        print(f"--- [{round_num}] {pid} len={base_L} vars={len(variants[pid])} elapsed={time.time()-T0:.0f}s ---", flush=True)

        vf = tempfile.NamedTemporaryFile("w", delete=False, suffix=".pfmt")
        for vp in variants[pid][:12]:
            vf.write(enc(puzzles[pid], vp))
        vf.close()
        inp = enc(puzzles[pid], base_prog)

        def run_chain(idx_cfg):
            idx, (tag, flags) = idx_cfg
            sd = 2026122500 + round_num * 100 + idx * 13
            try:
                rr = subprocess.run(
                    [str(BIN), "--time", str(SECS_PER_CHAIN), "--seed", str(sd), "--variants", vf.name, "--verbose"] + flags,
                    input=inp, capture_output=True, text=True, timeout=SECS_PER_CHAIN + 120
                )
            except subprocess.TimeoutExpired:
                return tag, None, "TIMEOUT"
            pr = parse_r(rr.stdout, pid)
            return tag, pr, rr.stderr.strip().splitlines()[-1] if rr.stderr.strip() else ""

        improved_this = False
        try:
            with ThreadPoolExecutor(max_workers=4) as ex:
                for tag, pr, diag in ex.map(run_chain, enumerate(CFGS)):
                    print(f"  [{tag}] {diag}", flush=True)
                    if pr is not None:
                        try:
                            L = verify_program(puzzles[pid], pr)
                        except Exception as e:
                            print(f"  [{tag}] INVALID: {e}", flush=True)
                            continue
                        with lock:
                            if L < len(best[pid]):
                                d = len(best[pid]) - L
                                best[pid] = pr
                                wins[pid] = (tag, base_L, L)
                                print(f"  *** WIN {pid} via {tag}: {base_L} -> {L} (-{d}) ***", flush=True)
                                improved_this = True
        finally:
            try: os.unlink(vf.name)
            except OSError: pass

        if improved_this:
            save_csv(puzzles, best, OUT_CSV)
            queue.insert(0, pid)  # immediate cascade!

    save_csv(puzzles, best, OUT_CSV)
    seen = set(); final_tot = 0
    with open(OUT_CSV, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        assert rdr.fieldnames == ["id", "program"]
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
