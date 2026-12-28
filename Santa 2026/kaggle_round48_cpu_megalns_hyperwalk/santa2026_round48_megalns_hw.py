#!/usr/bin/env python3
"""
Santa 2026 Round 48 (CPU 4 cores, ~76m wall):
  Two-phase macro-basin solver using sefacicek46's `mega_lns.cpp` + `hyperwalk.cpp`:
    - Phase A (~12m): `mega_lns` rips K=2..8 target clusters & full high-fanout hubs,
                      emitting macro-jump value sets (delta <= +3) across 20 highest-EV targets.
    - Phase B (~32m): `hyperwalk` seeded from those macro-jump sets with unbounded cooling
                      (--pu0 0.02 --pu1 0.0005 --rb 0.55 --pair 0.25 --chk 400).
    - Phase C (~32m): `hyperwalk --spare 8` superset-collapse mode directly from verified 123,593
                      on the 6 ultra-fresh v32 low-Jaccard shifts + 5 v30/R43 + 9 worst 10-30b bloated puzzles.
  Logs any `U` (unscheduled -1 DAG!) lines to `unscheduled_minus1.jsonl`.
  Verifies every `R` program with exact Python replay before saving `submission.csv`.
"""
import concurrent.futures, csv, glob, json, os, shutil, subprocess, threading, time
from pathlib import Path

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

TARGETS = [
    "scored_0530", "scored_0150", "scored_0293", "scored_0382", "scored_0229", "scored_0275",
    "scored_0386", "scored_0849", "scored_0571", "scored_0335", "scored_0670",
    "scored_0037", "scored_0117", "scored_0764", "scored_0964", "scored_0518",
    "scored_0345", "scored_0876", "scored_0692", "scored_0915",
]


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def load_puzzles(path: str) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            st = [int(x) for x in json.loads(row["starting_values"])]
            tg = [int(x) for x in json.loads(row["targets"])]
            out[row["id"]] = {
                "id": row["id"], "starts": st, "targets": tg,
                "target_set": frozenset(tg), "limit": int(row["value_limit"]), "regs": int(row["registers"]),
            }
    return out


def check_prog(puz: dict, prog) -> int:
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


def save_csv_atomic(P: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(P):
            cell = json.dumps(best[pid][1], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072:
                raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def pfmt_block(puz: dict, prog) -> str:
    st = puz["starts"]
    tg = puz["targets"]
    lines = [
        f"P {puz['id']} {len(st)} " + " ".join(map(str, st)),
        f"{len(tg)} " + " ".join(map(str, tg)),
        f"{puz['limit']} {puz['regs']} {len(prog)}",
    ]
    for op, a, b, d in prog:
        lines.append(f"{op} {a} {b} {d}")
    return "\n".join(lines) + "\n"


def compile_cpp(name: str, out_name: str) -> Path:
    src = find_file(name)
    exe = WORK / out_name
    for arch in ("-march=native", ""):
        cmd = ["g++", "-O3", "-std=c++20", "-w"]
        if arch:
            cmd.append(arch)
        cmd += [src, "-o", str(exe)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[BUILD] {name} -> {out_name} OK ({arch or 'default'})", flush=True)
            return exe
        print(f"[BUILD] {name} retry ({arch}): {r.stderr[-300:]}", flush=True)
    raise RuntimeError(f"Failed to compile {name}")


def parse_hw_stdout(text: str, P: dict, best: dict, lock: threading.Lock, unsched: list, wins: list):
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("R "):
            parts = ln.split()
            if len(parts) >= 4:
                pid = parts[1]
                n_ins = int(parts[3])
                prog = []
                ok = True
                for k in range(1, n_ins + 1):
                    if i + k >= len(lines):
                        ok = False
                        break
                    toks = lines[i + k].strip().split()
                    if len(toks) != 4:
                        ok = False
                        break
                    prog.append([toks[0], int(toks[1]), int(toks[2]), int(toks[3])])
                i += n_ins + 1
                if ok and pid in P:
                    try:
                        L = check_prog(P[pid], prog)
                        with lock:
                            if L < best[pid][0]:
                                wins.append({"id": pid, "old": best[pid][0], "new": L, "gain": best[pid][0] - L})
                                best[pid] = (L, prog)
                    except Exception as e:
                        print(f"[REJECT] {pid}: {e}", flush=True)
                continue
        elif ln.startswith("U "):
            parts = ln.split()
            if len(parts) >= 4:
                with lock:
                    unsched.append({"id": parts[1], "orig": int(parts[2]), "dag_len": int(parts[3]), "vals": [int(x) for x in parts[4:]]})
        i += 1


def main():
    print("=== Santa 2026 Round 48: CPU mega_lns + hyperwalk (--spare 8 + unbounded) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    P = load_puzzles(puzzles_csv)
    skip_toks = (
        "puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
        "bank.csv", "credits.csv", "provenance.csv", "sources.csv", "lengths",
        "history", "race", "regcheck", "search_stats", "families", "open_targets",
        "puzzle_stats", "improvements", "l9_", "replay_cases", "rewrite_steps",
        "target_anatomy", "register_pressure", "disputed_sources",
        "public_algorithms_benchmark", "gap_map", "changes", "verification",
        "observations.csv",
    )
    best = {}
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
                ii, ip = hdr.index("id"), hdr.index("program")
                for row in rdr:
                    if len(row) <= max(ii, ip):
                        continue
                    pid = row[ii].strip()
                    if pid not in P:
                        continue
                    try:
                        pr = json.loads(row[ip])
                        L = check_prog(P[pid], pr)
                    except Exception:
                        continue
                    if pid not in best or L < best[pid][0]:
                        best[pid] = (L, pr)
        except Exception:
            pass
    assert len(best) == len(P)
    tot_in = sum(v[0] for v in best.values())
    out_csv = WORK / "submission.csv"
    save_csv_atomic(P, best, out_csv)
    print(f"[STAGE 0] Verified BASE={tot_in}", flush=True)

    ml_exe = compile_cpp("mega_lns.cpp", "mega_lns_bin")
    hw_exe = compile_cpp("hyperwalk.cpp", "hyperwalk_bin")
    workers = max(1, min(4, os.cpu_count() or 4))

    lock = threading.Lock()
    wins = []
    unsched = []
    seed_lines = {}

    # Phase A: mega_lns macro-rip across 20 targets (4 parallel, ~12m)
    print("\n=== [PHASE A: mega_lns macro-rips] ===", flush=True)
    def run_ml(idx_pid):
        idx, pid = idx_pid
        inp = pfmt_block(P[pid], best[pid][1])
        cmd = [str(ml_exe), "64", "20", "3", "6", str(48000 + idx)]
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=240)
            vlines = [ln for ln in r.stdout.splitlines() if ln.startswith("V ")]
            if r.stderr.strip():
                print(f"  [ML] {r.stderr.strip()[:220]}", flush=True)
            return pid, vlines
        except subprocess.TimeoutExpired:
            print(f"  [ML] {pid} timeout", flush=True)
            return pid, []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for pid, vlines in ex.map(run_ml, list(enumerate(TARGETS))):
            seed_lines[pid] = vlines
    tot_seeds = sum(len(v) for v in seed_lines.values())
    print(f"[PHASE A DONE] total macro-jump seeds={tot_seeds} elapsed={time.time()-T0:.1f}s", flush=True)

    # Phase B: hyperwalk seeded from mega_lns V-sets (360s/puz -> 5 waves = ~30m)
    print("\n=== [PHASE B: hyperwalk seeded from mega_lns] ===", flush=True)
    def run_hw_seeded(idx_pid):
        idx, pid = idx_pid
        vl = seed_lines.get(pid, [])
        if not vl:
            return
        sf = WORK / f"seed_{pid}.txt"
        sf.write_text("\n".join(vl) + "\n", encoding="utf-8")
        inp = pfmt_block(P[pid], best[pid][1])
        cmd = [
            str(hw_exe),
            "--time", "360",
            "--seed", str(48100 + idx),
            "--pu0", "0.025", "--pu1", "0.0005",
            "--rb", "0.55", "--pair", "0.25",
            "--chk", "400", "--sched-tries", "24", "--sched-iters", "150000",
            "--seed-sets", str(sf), "--verbose",
        ]
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=450)
            if r.stderr.strip():
                print(f"  [HW-B] {r.stderr.strip()[:260]}", flush=True)
            parse_hw_stdout(r.stdout, P, best, lock, unsched, wins)
        except subprocess.TimeoutExpired:
            print(f"  [HW-B] {pid} timeout", flush=True)
        finally:
            sf.unlink(missing_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run_hw_seeded, list(enumerate(TARGETS))))
    if wins:
        save_csv_atomic(P, best, out_csv)
    print(f"[PHASE B DONE] wins={len(wins)} unsched={len(unsched)} elapsed={time.time()-T0:.1f}s", flush=True)

    # Phase C: hyperwalk --spare 8 superset collapse directly from best (360s/puz -> ~30m)
    print("\n=== [PHASE C: hyperwalk --spare 8 superset collapse] ===", flush=True)
    def run_hw_spare(idx_pid):
        idx, pid = idx_pid
        inp = pfmt_block(P[pid], best[pid][1])
        cmd = [
            str(hw_exe),
            "--time", "360",
            "--seed", str(48200 + idx),
            "--spare", "8",
            "--cycles", "3",
            "--rb", "0.50", "--pair", "0.25",
            "--sched-tries", "24", "--sched-iters", "150000",
            "--verbose",
        ]
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=450)
            if r.stderr.strip():
                print(f"  [HW-C] {r.stderr.strip()[:260]}", flush=True)
            parse_hw_stdout(r.stdout, P, best, lock, unsched, wins)
        except subprocess.TimeoutExpired:
            print(f"  [HW-C] {pid} timeout", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run_hw_spare, list(enumerate(TARGETS))))
    save_csv_atomic(P, best, out_csv)

    if unsched:
        with open(WORK / "unscheduled_minus1.jsonl", "w", encoding="utf-8") as f:
            for u in unsched:
                f.write(json.dumps(u) + "\n")

    final_tot = sum(check_prog(P[pid], best[pid][1]) for pid in sorted(P))
    summary = {
        "in_total": tot_in,
        "final_total": final_tot,
        "gain": tot_in - final_tot,
        "macro_seeds": tot_seeds,
        "unscheduled_minus1": len(unsched),
        "wins": wins,
        "elapsed_sec": round(time.time() - T0, 1),
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== ROUND 48 FINAL === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} "
        f"unsched={len(unsched)} wins={wins} elapsed={time.time()-T0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
