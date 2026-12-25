#!/usr/bin/env python3
"""
Santa 2026 Round 5 Deep Sniper (top 90 highest-residual len>125 puzzles):
  1. Merge & strictly verify all mounted public CSVs (incl. diverse lineages).
  2. Run co_beam.cpp (width=20) from scratch on top 90 puzzles to inject FRESH orthogonal Basin-B lineages!
  3. Run DEEP rb_wrs (--time 25 --maxk 12 --beam 36) on top 90 puzzles.
  4. Run DEEP hyperwalk (--time 30 --pu0 0.06 --pu1 0.0001 --cycles 5 --rb 0.85 --deep 0.50
     --variants <all public + co_beam + rb_wrs V>) on top 90 puzzles!
  5. Second hyperwalk pass (--time 25 --cap 3 --T 0.28 --rb 0.80 --deep 0.50) with NEW seeds.
  6. Prints full stderr stats for first 3 puzzles per engine (zero blind spots!).
  7. Strictly replays final /kaggle/working/submission.csv in arbitrary-precision Python.
"""
import csv
import glob
import hashlib
import json
import math
import os
import subprocess
import tempfile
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
MAX_SECONDS = 50 * 60
WORKERS = 4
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


def vhash(puz: dict, prog) -> str:
    regs = [None] * puz["regs"]
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
    tset, sset = puz["target_set"], set(puz["starts"])
    vals = set()
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = v
        if v not in tset and v not in sset:
            vals.add(v)
    return hashlib.blake2b(",".join(map(str, sorted(vals))).encode(), digest_size=10).hexdigest()


def encode_pfmt(puz: dict, prog) -> str:
    lines = [
        f"P {puz['id']} {len(puz['starts'])} " + " ".join(map(str, puz["starts"])),
        f"{len(puz['targets'])} " + " ".join(map(str, puz["targets"])),
        f"{puz['limit']} {puz['regs']} {len(prog)}",
    ]
    lines += [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    return "\n".join(lines) + "\n"


def parse_r_and_v(stdout: str, pid: str):
    r_best, v_list = None, []
    lines = stdout.splitlines()
    i, n = 0, len(lines)
    while i < n:
        p = lines[i].split()
        if len(p) >= 4 and p[0] in ("R", "V") and p[1] == pid:
            try:
                m = int(p[3])
            except ValueError:
                i += 1
                continue
            if i + m < n:
                prog, ok = [], True
                for j in range(1, m + 1):
                    t = lines[i + j].split()
                    if len(t) != 4:
                        ok = False
                        break
                    try:
                        prog.append([t[0], int(t[1]), int(t[2]), int(t[3])])
                    except ValueError:
                        ok = False
                        break
                if ok:
                    if p[0] == "R":
                        if r_best is None or len(prog) < len(r_best):
                            r_best = prog
                    else:
                        v_list.append(prog)
                i += m + 1
                continue
        i += 1
    return r_best, v_list


def save_csv(puzzles: dict, best: dict, path: Path):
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
        X.append([1.0, float(len(t)), sum(math.log2(max(2, v)) for v in t),
                  math.log2(max(2, max(t))), math.log2(max(2, max(s))),
                  math.log2(max(1.0, p["limit"] / max(1, max(t)))), float(len(s))])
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
    for c in range(d):
        piv = max(range(c, d), key=lambda r: abs(aug[r][c]))
        aug[c], aug[piv] = aug[piv], aug[c]
        dv = aug[c][c] or 1e-12
        for j in range(c, d + 1):
            aug[c][j] /= dv
        for r in range(d):
            if r != c:
                f = aug[r][c]
                for j in range(c, d + 1):
                    aug[r][j] -= f * aug[c][j]
    beta = [aug[a][d] for a in range(d)]
    out = [(pid, yi - sum(b * x for b, x in zip(beta, xi)), int(yi)) for pid, xi, yi in zip(pids, X, y)]
    out.sort(key=lambda r: -r[1])
    return out


def compile_cpp(src: str, out: Path, std: str = "c++17") -> bool:
    for s in [std, "c++20"]:
        r = subprocess.run(["g++", "-O3", f"-std={s}", src, "-o", str(out)], capture_output=True, text=True)
        if r.returncode == 0 and out.exists():
            print(f"[compile] OK ({s}): {Path(src).name}", flush=True)
            return True
        print(f"[compile] FAIL ({s}) {Path(src).name}: {r.stderr[-400:]}", flush=True)
    return False


def main():
    print("=== Santa 2026 Round 5 Deep Sniper (Top 90 Residual) ===", flush=True)
    puzzles = load_puzzles(find_file("puzzles.csv"))
    best = {}
    variants = {pid: [] for pid in puzzles}
    vhashes = {pid: set() for pid in puzzles}

    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        if any(s in path for s in ["puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size"]):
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
                    if pid not in puzzles:
                        continue
                    try:
                        pr = json.loads(row[ip])
                        L = verify_program(puzzles[pid], pr)
                    except Exception:
                        continue
                    if pid not in best or L < len(best[pid]):
                        best[pid] = pr
                    if L <= len(best[pid]) + 4 and len(variants[pid]) < 10:
                        h = vhash(puzzles[pid], pr)
                        if h not in vhashes[pid]:
                            vhashes[pid].add(h)
                            variants[pid].append(pr)
        except Exception:
            pass

    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    ranked = residual_order(puzzles, best)
    # Pick top 90 highest-residual puzzles among len > 125
    top90 = [pid for pid, res, L in ranked if L > 125][:90]
    print(f"[STAGE 0] IN={tot_in} top90_range=({len(best[top90[0]])}..{len(best[top90[-1]])}) "
          f"top5={[(pid, round(res,1), L) for pid, res, L in ranked if L > 125][:5]}", flush=True)
    save_csv(puzzles, best, OUT_CSV)

    cb_bin = BIN_DIR / "co_beam"
    rb_bin = BIN_DIR / "rb_wrs"
    hw_bin = BIN_DIR / "hyperwalk"
    ok_cb = compile_cpp(find_file("co_beam.cpp"), cb_bin)
    ok_rb = compile_cpp(find_file("rb_wrs.cpp"), rb_bin)
    ok_hw = compile_cpp(find_file("hyperwalk.cpp"), hw_bin)

    lock = threading.Lock()
    wins = {}

    def record(tag: str, pid: str, prog: list):
        try:
            L = verify_program(puzzles[pid], prog)
        except Exception:
            return 0
        with lock:
            old = len(best[pid])
            if L < old:
                best[pid] = prog
                wins[pid] = (tag, old, L)
                print(f"  [{tag}] WIN {pid}: {old} -> {L} (-{old-L})", flush=True)
                return old - L
            elif L <= old + 6 and len(variants[pid]) < 14:
                h = vhash(puzzles[pid], prog)
                if h not in vhashes[pid]:
                    vhashes[pid].add(h)
                    variants[pid].append(prog)
        return 0

    # Stage 1: Fresh orthogonal Basin-B seeds from co_beam.cpp
    if ok_cb:
        t_s = time.time()
        print(f"[STAGE 1] co_beam (width=20) on {len(top90)} puzzles for orthogonal Basin-B seeds...", flush=True)

        def run_cb(pid):
            p = puzzles[pid]
            inp = f"{pid} {p['limit']} {len(p['starts'])} {len(p['targets'])}\n"
            inp += " ".join(map(str, p["starts"])) + "\n" + " ".join(map(str, p["targets"])) + "\n"
            try:
                r = subprocess.run([str(cb_bin), "20"], input=inp, capture_output=True, text=True, timeout=45)
            except subprocess.TimeoutExpired:
                return 0
            r_win, _ = parse_r_and_v(r.stdout, pid)
            if r_win is not None:
                return record("co_beam", pid, r_win)
            return 0

        g_cb = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for g in ex.map(run_cb, top90):
                g_cb += g
        print(f"[STAGE 1 DONE] co_beam gain={g_cb} ({time.time()-t_s:.0f}s)", flush=True)

    # Stage 2: DEEP rb_wrs (25s/puz, maxk=12, beam=36)
    g_rb = 0
    if ok_rb:
        t_s = time.time()
        print(f"[STAGE 2] deep rb_wrs (25s, maxk=12, beam=36) on {len(top90)} puzzles...", flush=True)

        def run_rb(idx_pid):
            idx, pid = idx_pid
            inp = encode_pfmt(puzzles[pid], best[pid])
            try:
                r = subprocess.run(
                    [str(rb_bin), "--time", "25", "--maxk", "12", "--beam", "36", "--verbose", "--seed", str(77700 + idx)],
                    input=inp, capture_output=True, text=True, timeout=90
                )
            except subprocess.TimeoutExpired:
                return 0
            if idx < 3:
                print(f"  [rb_wrs diag {pid}] rc={r.returncode} stderr={r.stderr[-300:].strip()}", flush=True)
            rw, vs = parse_r_and_v(r.stdout, pid)
            d = record("rb_wrs_deep", pid, rw) if rw is not None else 0
            for vp in vs:
                record("rb_wrs_v", pid, vp)
            return d

        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for g in ex.map(run_rb, enumerate(top90)):
                g_rb += g
        save_csv(puzzles, best, OUT_CSV)
        print(f"[STAGE 2 DONE] rb_wrs_deep gain={g_rb} cur={sum(len(best[p]) for p in puzzles)} ({time.time()-t_s:.0f}s)", flush=True)

    # Stage 3: DEEP hyperwalk (2 orthogonal passes with all variants!)
    g_hw = 0
    if ok_hw:
        for tag, flags in [
            ("hw_geo_deep", ["--time", "28", "--pu0", "0.06", "--pu1", "0.0001", "--cycles", "5", "--rb", "0.85", "--deep", "0.50", "--sched-tries", "24", "--sched-iters", "160000"]),
            ("hw_cap_deep", ["--time", "24", "--cap", "3", "--T", "0.28", "--rb", "0.80", "--deep", "0.50", "--sched-tries", "24", "--sched-iters", "160000"]),
        ]:
            if (time.time() - T0) > MAX_SECONDS - 180:
                break
            t_s = time.time()
            print(f"[STAGE 3 {tag}] {len(top90)} puzzles...", flush=True)

            def run_hw(idx_pid):
                idx, pid = idx_pid
                inp = encode_pfmt(puzzles[pid], best[pid])
                tmpf = None
                extra = []
                try:
                    vlist = variants.get(pid, [])
                    if vlist:
                        vf = tempfile.NamedTemporaryFile("w", delete=False, suffix=".pfmt")
                        for vp in vlist[:10]:
                            vf.write(encode_pfmt(puzzles[pid], vp))
                        vf.close()
                        tmpf = vf.name
                        extra = ["--variants", tmpf]
                    r = subprocess.run(
                        [str(hw_bin)] + flags + ["--seed", str(99100 + idx * 31), "--verbose"] + extra,
                        input=inp, capture_output=True, text=True, timeout=110
                    )
                except subprocess.TimeoutExpired:
                    return 0
                finally:
                    if tmpf:
                        try:
                            os.unlink(tmpf)
                        except OSError:
                            pass
                if idx < 3:
                    print(f"  [{tag} diag {pid}] rc={r.returncode} stderr={r.stderr[-300:].strip()}", flush=True)
                rw, _ = parse_r_and_v(r.stdout, pid)
                return record(tag, pid, rw) if rw is not None else 0

            gp = 0
            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                for g in ex.map(run_hw, enumerate(top90)):
                    gp += g
            g_hw += gp
            save_csv(puzzles, best, OUT_CSV)
            print(f"[{tag} DONE] gain={gp} cur={sum(len(best[p]) for p in puzzles)} ({time.time()-t_s:.0f}s)", flush=True)

    # Final strict replay from disk
    save_csv(puzzles, best, OUT_CSV)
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
    (WORK / "summary.json").write_text(json.dumps({
        "in_total": tot_in, "final_total": final_tot, "gain_total": tot_in - final_tot,
        "gain_rb_wrs": g_rb, "gain_hyperwalk": g_hw, "improved": len(wins),
        "elapsed_sec": round(time.time() - T0, 1), "wins": wins,
    }, indent=2), encoding="utf-8")
    print(f"=== FINAL VERIFIED === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} "
          f"(rb={g_rb}, hw={g_hw}) imp={len(wins)} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
