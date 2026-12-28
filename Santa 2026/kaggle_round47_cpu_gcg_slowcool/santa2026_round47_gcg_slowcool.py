#!/usr/bin/env python3
"""
Santa 2026 Round 47 (CPU 4 cores, ~76m wall):
  Runs fleongg's SIMD grand-canonical slow-cooling engine (`gcg.cpp`) with `reheat.cfg` + `anneal.cfg`
  (explicit L1 gating on 15-28b single-user helpers while hot!) on 20 highest-EV puzzles:
    - 6 ultra-fresh v32 low-Jaccard shifts (0530, 0150, 0293, 0382, 0229, 0275)
    - 5 fresh v30/R43 shifts (0386, 0849, 0571, 0335, 0670)
    - 9 worst 10-30b bloated wide-span puzzles (0037, 0117, 0764, 0964, 0518, 0345, 0876, 0692, 0915)
  Starts strictly from verified 123,593; verifies every emitted R-block with exact Python replay.
"""
import csv, glob, json, os, shutil, subprocess, time
from pathlib import Path

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

TARGETS = [
    # 6 ultra-fresh v32 low-Jaccard shifts
    "scored_0530", "scored_0150", "scored_0293", "scored_0382", "scored_0229", "scored_0275",
    # 5 fresh v30/R43 shifts
    "scored_0386", "scored_0849", "scored_0571", "scored_0335", "scored_0670",
    # 9 highest 10-30b bloat wide-span puzzles (smax<100, tb_min>=24, tb_max>=47)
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


def build_gcg() -> Path:
    src = Path(find_file("gcg.cpp")).parent
    dst = WORK / "gcg_src"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    exe = WORK / "gcg_bin"
    for arch in ("-march=x86-64-v3", "-march=native", ""):
        cmd = ["g++", "-O3", "-std=c++20", "-pthread", "-w"]
        if arch:
            cmd.append(arch)
        cmd += [str(dst / "gcg.cpp"), "-o", str(exe)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[BUILD] gcg compiled OK with {arch or 'default'}", flush=True)
            return exe
        print(f"[BUILD] retry ({arch}): {r.stderr[-400:]}", flush=True)
    raise RuntimeError("gcg.cpp failed to compile")


def parse_r_blocks(out_path: Path, P: dict, best: dict):
    wins = []
    if not out_path.exists():
        return wins
    lines = out_path.read_text(encoding="utf-8", errors="ignore").splitlines()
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
                        if L < best[pid][0]:
                            wins.append({"id": pid, "old": best[pid][0], "new": L, "gain": best[pid][0] - L})
                            best[pid] = (L, prog)
                    except Exception as e:
                        print(f"[REJECT] {pid}: {e}", flush=True)
                continue
        i += 1
    return wins


def main():
    print("=== Santa 2026 Round 47: CPU fleongg gcg.cpp Slow-Cooling ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    P = load_puzzles(puzzles_csv)
    skip_toks = (
        "puzzles.csv", "sample_submission.csv", "starts.csv", "forensic", "anneal_by_size",
        "bank.csv", "credits.csv", "provenance.csv", "sources.csv", "lengths",
        "history", "race", "regcheck", "search_stats", "families", "open_targets",
        "puzzle_stats", "improvements", "l9_", "replay_cases", "rewrite_steps",
        "target_anatomy", "register_pressure", "disputed_sources",
        "public_algorithms_benchmark", "gap_map", "changes", "verification",
        "observations.csv", "production_runs.csv", "cooling_traces.csv", "decisions.csv",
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
    base_csv = WORK / "base.csv"
    out_csv = WORK / "submission.csv"
    save_csv_atomic(P, best, base_csv)
    save_csv_atomic(P, best, out_csv)
    print(f"[STAGE 0] Verified BASE={tot_in}", flush=True)

    exe = build_gcg()
    anneal_cfg = Path(find_file("anneal.cfg"))
    reheat_cfg = Path(find_file("reheat.cfg"))
    threads = max(1, min(4, os.cpu_count() or 4))

    # Write jobs file (20 targets * 2 cfgs = 40 jobs; 4 threads -> 10 waves * 450s = 75m!)
    # Use 420s per job -> 40 * 420 / 4 = 4200s = 70m wall!
    secs_per_job = 420
    jobs_txt = WORK / "jobs.txt"
    with open(jobs_txt, "w", encoding="utf-8") as f:
        for idx, pid in enumerate(TARGETS):
            prog = best[pid][1]
            seed = 47000 + idx * 17
            f.write(f"J {pid} {secs_per_job} {seed} {len(prog)}\n")
            for op, a, b, d in prog:
                f.write(f"{op} {a} {b} {d}\n")

    cfg_both = WORK / "both.cfg"
    cfg_both.write_text(
        anneal_cfg.read_text(encoding="utf-8").strip() + "\n" + reheat_cfg.read_text(encoding="utf-8").strip() + "\n",
        encoding="utf-8",
    )
    out_txt = WORK / "gcg_out.txt"
    cmd = [
        str(exe),
        "--puzzles", puzzles_csv,
        "--best", str(base_csv),
        "--jobs", str(jobs_txt),
        "--threads", str(threads),
        "--secs", str(secs_per_job),
        "--cyc", str(secs_per_job),
        "--rb", "0.5",
        "--repair", "45",
        "--cfg", str(cfg_both),
        "--out", str(out_txt),
    ]
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for ln in proc.stdout:
        print(ln, end="", flush=True)
    rc = proc.wait()
    print(f"[DONE] gcg rc={rc}", flush=True)

    wins = parse_r_blocks(out_txt, P, best)
    if wins:
        save_csv_atomic(P, best, out_csv)
    final_tot = sum(check_prog(P[pid], best[pid][1]) for pid in sorted(P))
    shutil.rmtree(WORK / "gcg_src", ignore_errors=True)

    summary = {
        "in_total": tot_in,
        "final_total": final_tot,
        "gain": tot_in - final_tot,
        "rc": rc,
        "threads": threads,
        "secs_per_job": secs_per_job,
        "wins": wins,
        "elapsed_sec": round(time.time() - T0, 1),
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ROUND 47 FINAL === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} wins={wins} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
