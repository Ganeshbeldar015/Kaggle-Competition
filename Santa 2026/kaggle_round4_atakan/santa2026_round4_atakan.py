#!/usr/bin/env python3
"""
Santa 2026 Round 4 Cloud Pipeline: Atakan Aldemir's Specialized Optimizers + Plateau Cycling
  Stage 0: Merge & strictly verify all mounted public CSVs + build equal-length plateau archive.
  Stage 1: Focus on len > 125 puzzles (91% of historical gains) ranked by OLS residual.
  Stage 2: Compile Apache-2.0 Atakan optimizers (from goodpjw2008/santa-2026-dag-lns-programs):
           - elf_multiplier_frontier.cpp (styles 9, 10, 11, 13; nodes=4200 & 6000)
           - elf_interface_closure.cpp   (modes 2, 3, 5, 7)
           - elf_block_rebuild.cpp       (modes 3, 4)
           - elf_whole_graph.cpp         (global DAG enrichment & pressure rescheduling)
  Stage 3: Run multi-pass sweep (best + distinct equal-length plateau variants!) across 4 vCPUs.
  Stage 4: Final strict arbitrary-precision replay of /kaggle/working/submission.csv.

All credits to Atakan Aldemir (Apache-2.0) and mounted public dataset authors under Rule B.6(a).
"""
import csv
import glob
import hashlib
import json
import math
import os
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)

WORK = Path("/kaggle/working")
OUT_CSV = WORK / "submission.csv"
BIN_DIR = WORK / "bin"
BIN_DIR.mkdir(parents=True, exist_ok=True)
T0 = time.time()
MAX_SECONDS = 65 * 60
WORKERS = 4
VALID_OPS = {"+", "-", "*", "/"}


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"Could not find {name}")
    return hits[0]


def load_puzzles(path: str) -> dict:
    puzzles = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            starts = [int(x) for x in json.loads(row["starting_values"])]
            targets = [int(x) for x in json.loads(row["targets"])]
            puzzles[pid] = {
                "id": pid,
                "starts": starts,
                "targets": targets,
                "sorted_targets": sorted(set(targets)),
                "target_set": frozenset(targets),
                "limit": int(row["value_limit"]),
                "regs": int(row["registers"]),
            }
    return puzzles


def verify_program(puz: dict, prog) -> int:
    if not isinstance(prog, list) or len(prog) > 4096:
        raise ValueError("bad list/len")
    limit = puz["limit"]
    nregs = puz["regs"]
    regs = [None] * nregs
    seen = set()
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
        seen.add(v)
    for ins in prog:
        if not isinstance(ins, list) or len(ins) != 4:
            raise ValueError("bad shape")
        op, i, j, d = ins
        if op not in VALID_OPS:
            raise ValueError(f"bad op {op}")
        if (type(i) is not int or type(j) is not int or type(d) is not int
                or not (0 <= i < nregs and 0 <= j < nregs and 0 <= d < nregs)):
            raise ValueError("bad reg")
        a, b = regs[i], regs[j]
        if a is None or b is None:
            raise ValueError("undef reg")
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            if b == 0 or a % b != 0:
                raise ValueError("non-exact div")
            v = a // b
        if v < 1 or v > limit:
            raise ValueError("range")
        regs[d] = v
        seen.add(v)
    if not puz["target_set"].issubset(seen):
        raise ValueError("missing targets")
    return len(prog)


def prog_sig(prog) -> str:
    return hashlib.blake2b(json.dumps(prog, separators=(",", ":")).encode(), digest_size=10).hexdigest()


def save_submission(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072:
                raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def residual_order(puzzles: dict, best: dict):
    pids = sorted(puzzles)
    X, y = [], []
    for pid in pids:
        p = puzzles[pid]
        t, s = p["targets"], p["starts"]
        X.append([
            1.0, float(len(t)),
            sum(math.log2(max(2, v)) for v in t),
            math.log2(max(2, max(t))),
            math.log2(max(2, max(s))),
            math.log2(max(1.0, p["limit"] / max(1, max(t)))),
            float(len(s)),
        ])
        y.append(float(len(best[pid])))
    d = len(X[0])
    XtX = [[0.0] * d for _ in range(d)]
    Xty = [0.0] * d
    for xi, yi in zip(X, y):
        for a in range(d):
            Xty[a] += xi[a] * yi
            for b in range(d):
                XtX[a][b] += xi[a] * xi[b]
    for a in range(1, d):
        XtX[a][a] += 1e-3
    aug = [XtX[a] + [Xty[a]] for a in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        dv = aug[col][col] or 1e-12
        for j in range(col, d + 1):
            aug[col][j] /= dv
        for r in range(d):
            if r != col:
                f = aug[r][col]
                for j in range(col, d + 1):
                    aug[r][j] -= f * aug[col][j]
    beta = [aug[a][d] for a in range(d)]
    scored = [(pid, yi - sum(b * x for b, x in zip(beta, xi)), int(yi)) for pid, xi, yi in zip(pids, X, y)]
    scored.sort(key=lambda r: -r[1])
    return scored


def compile_cpp(src_path: str, out_path: Path, extra_flags=None) -> bool:
    inc = str(Path(src_path).parent)
    cmd = ["g++", "-O3", "-std=c++17", f"-I{inc}"] + (extra_flags or []) + [src_path, "-o", str(out_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0 and out_path.exists():
        print(f"[compile] OK: {out_path.name}", flush=True)
        return True
    print(f"[compile] FAIL {Path(src_path).name}: {r.stderr[-600:]}", flush=True)
    return False


def enc_atakan(puz: dict, prog) -> str:
    t = puz["sorted_targets"]
    return "\n".join([
        f"{puz['id']} {puz['limit']} {len(puz['starts'])} {len(t)} {len(prog)}",
        " ".join(map(str, puz["starts"])),
        " ".join(map(str, t)),
    ] + [f"{op} {a} {b} {d}" for op, a, b, d in prog]) + "\n"


def parse_atakan(stdout: str, puzzles: dict):
    out = []
    lines = stdout.splitlines()
    pos = 0
    while pos < len(lines):
        head = lines[pos].split()
        pos += 1
        if len(head) < 2:
            continue
        pid = head[0]
        if pid not in puzzles:
            continue
        try:
            m = int(head[1])
        except ValueError:
            continue
        if pos + m > len(lines):
            break
        prog = []
        ok = True
        for ln in lines[pos:pos + m]:
            tok = ln.split()
            if len(tok) != 4:
                ok = False
                break
            try:
                prog.append([tok[0], int(tok[1]), int(tok[2]), int(tok[3])])
            except ValueError:
                ok = False
                break
        pos += m
        if ok:
            out.append((pid, prog))
    return out


def main():
    print("=== Santa 2026 Round 4: Atakan Specialized Optimizers ===", flush=True)
    puzzles = load_puzzles(find_file("puzzles.csv"))

    # Stage 0: Merge & build equal-length plateau archive
    best = {}
    archive = {pid: [] for pid in puzzles}
    arch_sigs = {pid: set() for pid in puzzles}
    MAX_ARCH = 8

    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        if any(s in path for s in ["puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size"]):
            continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f)
                hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr:
                    continue
                i_id, i_pr = hdr.index("id"), hdr.index("program")
                ok = 0
                for row in rdr:
                    if len(row) <= max(i_id, i_pr):
                        continue
                    pid = row[i_id].strip()
                    if pid not in puzzles:
                        continue
                    try:
                        prog = json.loads(row[i_pr])
                        L = verify_program(puzzles[pid], prog)
                    except Exception:
                        continue
                    ok += 1
                    if pid not in best or L < len(best[pid]):
                        best[pid] = prog
                        archive[pid] = [prog]
                        arch_sigs[pid] = {prog_sig(prog)}
                    elif L == len(best[pid]) and len(archive[pid]) < MAX_ARCH:
                        sg = prog_sig(prog)
                        if sg not in arch_sigs[pid]:
                            arch_sigs[pid].add(sg)
                            archive[pid].append(prog)
                if ok:
                    print(f"  [csv] {Path(path).parent.name}/{Path(path).name}: valid={ok}", flush=True)
        except Exception as e:
            print(f"  [csv] skip {path}: {e}", flush=True)

    assert len(best) == len(puzzles), f"missing {len(puzzles) - len(best)}"
    tot_in = sum(len(best[p]) for p in puzzles)
    n_multi = sum(1 for p in puzzles if len(archive[p]) > 1)
    print(f"[STAGE 0] IN={tot_in} multi_plateau_puzzles={n_multi}", flush=True)
    save_submission(puzzles, best, OUT_CSV)

    # Stage 1: Priority order
    ranked = residual_order(puzzles, best)
    focus_gt125 = [pid for pid, res, L in ranked if L > 125]
    top240 = focus_gt125[:240]
    print(f"[STAGE 1] len>125={len(focus_gt125)} top240={len(top240)}", flush=True)

    # Stage 2: Compile Atakan binaries
    bins = {}
    for name, fname, flags in [
        ("frontier", "elf_multiplier_frontier.cpp", []),
        ("frontier_coal", "elf_multiplier_frontier.cpp", ["-DFRONTIER_COALITION"]),
        ("closure", "elf_interface_closure.cpp", []),
        ("block", "elf_block_rebuild.cpp", []),
    ]:
        try:
            src = find_file(fname)
            outp = BIN_DIR / name
            if compile_cpp(src, outp, flags):
                bins[name] = outp
        except Exception as e:
            print(f"[compile] SKIP {name}: {e}", flush=True)

    lock = threading.Lock()
    wins = {}
    rng = random.Random(20261225)

    def record(tag: str, pid: str, prog: list):
        try:
            L = verify_program(puzzles[pid], prog)
        except Exception:
            return 0
        with lock:
            old = len(best[pid])
            if L < old:
                best[pid] = prog
                archive[pid] = [prog]
                arch_sigs[pid] = {prog_sig(prog)}
                wins[pid] = (tag, old, L)
                print(f"  [{tag}] WIN {pid}: {old} -> {L} (-{old - L})", flush=True)
                return old - L
            elif L == old and len(archive[pid]) < MAX_ARCH + 4:
                sg = prog_sig(prog)
                if sg not in arch_sigs[pid]:
                    arch_sigs[pid].add(sg)
                    archive[pid].append(prog)
        return 0

    # Stage 3: Ordered pass schedule (all targeting high-residual / len>125)
    passes = []
    if "frontier" in bins:
        passes += [
            ("fr_s9",  "frontier", focus_gt125, "{w} {b} {i} {d} 9 {salt} {ms}",  dict(w=10, b=5200, i=10, d=11, ms=2500), False),
            ("fr_s10", "frontier", focus_gt125, "{w} {b} {i} {d} 10 {salt} {ms}", dict(w=10, b=5200, i=10, d=11, ms=2500), True),
            ("fr_s11", "frontier", top240,      "{w} {b} {i} {d} 11 {salt} {ms}", dict(w=12, b=6400, i=10, d=12, ms=3500), False),
            ("fr_s13", "frontier", top240,      "{w} {b} {i} {d} 13 {salt} {ms}", dict(w=12, b=6400, i=10, d=12, ms=3500), True),
        ]
    if "frontier_coal" in bins:
        passes += [
            ("fr_coal", "frontier_coal", top240, "{w} {b} {i} {d} 12 {salt} {ms}", dict(w=10, b=5200, i=9, d=11, ms=3500), False),
        ]
    if "closure" in bins:
        passes += [
            ("cl_m2", "closure", top240, "10 14 2 {salt} 3000", {}, False),
            ("cl_m5", "closure", top240, "12 16 5 {salt} 3500", {}, True),
            ("cl_m7", "closure", top240, "12 16 7 {salt} 3500", {}, False),
        ]
    if "block" in bins:
        passes += [
            ("blk_m3", "block", top240, "14 84 10 3 {salt} 3500", {}, False),
            ("blk_m4", "block", top240, "14 84 10 4 {salt} 3500", {}, True),
        ]

    stage_gains = {}
    for tag, bname, pids, arg_tmpl, kw, use_arch in passes:
        if (time.time() - T0) > MAX_SECONDS - 240:
            print(f"[STOP] time budget reached before {tag}", flush=True)
            break
        t_p = time.time()
        exe = str(bins[bname])
        batches = [pids[i:i + 4] for i in range(0, len(pids), 4)]
        base_salt = rng.randrange(1, 2**30)
        print(f"[{tag}] {bname} '{arg_tmpl}' on {len(pids)} puzzles (arch={use_arch})...", flush=True)

        def run_batch(idx_b):
            idx, batch = idx_b
            if (time.time() - T0) > MAX_SECONDS - 180:
                return 0
            inp_parts = []
            for pid in batch:
                with lock:
                    if use_arch and len(archive[pid]) > 1:
                        pr = archive[pid][idx % len(archive[pid])]
                    else:
                        pr = best[pid]
                inp_parts.append(enc_atakan(puzzles[pid], pr))
            argv = [exe] + arg_tmpl.format(salt=base_salt + idx, **kw).split()
            try:
                r = subprocess.run(argv, input="".join(inp_parts), capture_output=True, text=True, timeout=60)
            except subprocess.TimeoutExpired:
                return 0
            g = 0
            for pid, prog in parse_atakan(r.stdout, puzzles):
                g += record(tag, pid, prog)
            return g

        g_pass = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for g in ex.map(run_batch, enumerate(batches)):
                g_pass += g
        stage_gains[tag] = g_pass
        save_submission(puzzles, best, OUT_CSV)
        cur = sum(len(best[p]) for p in puzzles)
        print(f"[{tag} DONE] gain={g_pass} cur={cur} elapsed={time.time()-T0:.0f}s ({time.time()-t_p:.0f}s)", flush=True)

    # Stage 4: Final strict replay from disk
    save_submission(puzzles, best, OUT_CSV)
    seen = set()
    final_tot = 0
    with open(OUT_CSV, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        assert rdr.fieldnames == ["id", "program"]
        for row in rdr:
            pid = row["id"]
            assert pid not in seen
            seen.add(pid)
            final_tot += verify_program(puzzles[pid], json.loads(row["program"]))
    assert len(seen) == len(puzzles)
    summary = {
        "in_total": tot_in,
        "final_total": final_tot,
        "gain_total": tot_in - final_tot,
        "stage_gains": stage_gains,
        "puzzles_improved": len(wins),
        "elapsed_sec": round(time.time() - T0, 1),
        "wins": wins,
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== FINAL VERIFIED ===", flush=True)
    print(f"IN={tot_in} FINAL={final_tot} GAIN_TOTAL={tot_in - final_tot} improved={len(wins)} elapsed={time.time()-T0:.1f}s", flush=True)
    print(f"STAGE_GAINS={stage_gains}", flush=True)


if __name__ == "__main__":
    main()
