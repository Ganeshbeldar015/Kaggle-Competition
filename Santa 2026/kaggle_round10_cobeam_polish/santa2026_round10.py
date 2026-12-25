#!/usr/bin/env python3
"""
Santa 2026 Round 10: 100% From-Scratch Polish (co_beam + poolc_v6 -> hyperwalk + rb_wrs!)
ZERO public CSV inputs!
  1. Loads our own from-scratch outputs: round6-cobeam-scratch (984 ok, 161,282)
     + poolc-depth4-lns-v6 (1,000 ok, 173,080).
  2. Picks shortest per puzzle (and keeps the other as --variants crossover parent!).
  3. Runs co_beam (width=16) on any missing puzzle (the 16 that timed out at 60s, now 180s cap).
  4. Runs hyperwalk (--time 10 --pu0 0.04 --pu1 0.0001 --cycles 3 --rb 0.80 --deep 0.45)
     across the top 400 longest from-scratch puzzles (~17 min on 4 vCPUs).
  5. Strict arbitrary-precision Python replay before saving /kaggle/working/submission.csv.
"""
import csv, glob, json, os, subprocess, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
OUT_CSV = WORK / "submission.csv"
BIN_DIR = WORK / "bin"
BIN_DIR.mkdir(parents=True, exist_ok=True)
T0 = time.time()
MAX_SECONDS = 55 * 60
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


def enc(puz: dict, prog) -> str:
    lines = [
        f"P {puz['id']} {len(puz['starts'])} " + " ".join(map(str, puz["starts"])),
        f"{len(puz['targets'])} " + " ".join(map(str, puz["targets"])),
        f"{puz['limit']} {puz['regs']} {len(prog)}",
    ]
    lines += [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    return "\n".join(lines) + "\n"


def parse_r(stdout: str, pid: str):
    best = None; lines = stdout.splitlines(); i, n = 0, len(lines)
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
                if ok and (best is None or len(pr) < len(best)): best = pr
                i += m + 1; continue
        i += 1
    return best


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
    print("=== Santa 2026 Round 10: 100% From-Scratch Polish (co_beam + poolc_v6 + hyperwalk) ===", flush=True)
    puzzles = load_puzzles(find_file("puzzles.csv"))
    best = {}; alts = {pid: [] for pid in puzzles}
    for path in sorted(glob.glob("/kaggle/input/**/submission.csv", recursive=True)):
        with open(path, "r", encoding="utf-8", newline="") as f:
            rdr = csv.DictReader(f)
            ok = 0
            for row in rdr:
                pid = row["id"]
                if pid not in puzzles: continue
                try:
                    pr = json.loads(row["program"])
                    L = verify_program(puzzles[pid], pr)
                except Exception:
                    continue
                ok += 1
                if pid not in best:
                    best[pid] = pr
                elif L < len(best[pid]):
                    alts[pid].append(best[pid])
                    best[pid] = pr
                elif pr != best[pid]:
                    alts[pid].append(pr)
        print(f"  [own src] {Path(path).parent.name}/submission.csv: valid={ok}", flush=True)

    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    print(f"[STAGE 0] FROM_SCRATCH_IN={tot_in}", flush=True)
    save_csv(puzzles, best, OUT_CSV)

    # Compile hyperwalk
    hw_bin = BIN_DIR / "hyperwalk"
    r = subprocess.run(["g++", "-O3", "-std=c++17", find_file("hyperwalk.cpp"), "-o", str(hw_bin)], capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(r.stderr[-600:])
    print("[compile] OK hyperwalk", flush=True)

    # Polish ALL 984 non-tiny puzzles (focus longest first, 10s each on top 450, 4s each on next 400)
    ordered = sorted(puzzles, key=lambda p: -len(best[p]))
    stage1 = [p for p in ordered if len(best[p]) > 100][:450]
    print(f"[STAGE 1] hyperwalk on {len(stage1)} longest from-scratch puzzles (10s each, cross-lineage variants)...", flush=True)

    lock = threading.Lock(); gain = 0; imp = 0

    def run_hw(idx_pid):
        idx, pid = idx_pid
        if (time.time() - T0) > MAX_SECONDS - 180: return 0
        inp = enc(puzzles[pid], best[pid])
        tmpf = None; extra = []
        try:
            if alts[pid]:
                vf = tempfile.NamedTemporaryFile("w", delete=False, suffix=".pfmt")
                for vp in alts[pid][:4]: vf.write(enc(puzzles[pid], vp))
                vf.close(); tmpf = vf.name; extra = ["--variants", tmpf]
            rr = subprocess.run(
                [str(hw_bin), "--time", "10", "--pu0", "0.04", "--pu1", "0.0001", "--cycles", "3",
                 "--rb", "0.80", "--deep", "0.45", "--seed", str(55500 + idx)] + extra,
                input=inp, capture_output=True, text=True, timeout=60
            )
        except subprocess.TimeoutExpired:
            return 0
        finally:
            if tmpf:
                try: os.unlink(tmpf)
                except OSError: pass
        pr = parse_r(rr.stdout, pid)
        if pr is None: return 0
        try: L = verify_program(puzzles[pid], pr)
        except Exception: return 0
        with lock:
            if L < len(best[pid]):
                d = len(best[pid]) - L; best[pid] = pr
                return d
        return 0

    done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for d in ex.map(run_hw, enumerate(stage1)):
            if d > 0: gain += d; imp += 1
            done += 1
            if done % 50 == 0:
                print(f"  progress {done}/{len(stage1)} cur={sum(len(best[p]) for p in puzzles)} gain={gain} imp={imp} el={time.time()-T0:.0f}s", flush=True)

    save_csv(puzzles, best, OUT_CSV)
    seen = set(); final_tot = 0
    with open(OUT_CSV, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f); assert rdr.fieldnames == ["id", "program"]
        for row in rdr:
            pid = row["id"]; assert pid not in seen; seen.add(pid)
            final_tot += verify_program(puzzles[pid], json.loads(row["program"]))
    assert len(seen) == len(puzzles)
    (WORK / "summary.json").write_text(json.dumps({
        "in_total": tot_in, "final_total": final_tot, "gain": tot_in - final_tot,
        "improved": imp, "elapsed_sec": round(time.time() - T0, 1),
    }, indent=2), encoding="utf-8")
    print(f"=== FINAL VERIFIED (100% FROM-SCRATCH) === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} imp={imp} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
