#!/usr/bin/env python3
"""
Santa 2026 Round 3 Cloud Pipeline:
  Stage 0: Merge & strictly verify all mounted public verified submissions + collect diverse lineages.
  Stage 1: Prioritize len > 125 puzzles (91% of historical gains) ranked by residual (longer than expected).
  Stage 2: Compile Apache-2.0 engines from sefacicek46/santa-2026-hyperwalk-programs-127988:
           - rb_wrs.cpp    (dense half-width bilinear A*B+-R window re-synthesis, K=1..10)
           - mega_lns.cpp  (multi-target/hub rip K=2..8 + Virtual-D2 + Snowball CO-BEAM -> V seed sets)
           - hyperwalk.cpp (2-sink hub-knockout + bridge intersection + Pollard-Rho + remat-rescue + crossover)
  Stage 3: Run rb_wrs across len > 125 puzzles (collect R strict wins + V plateau variants).
  Stage 4: Run mega_lns on top residual puzzles (collect V seed value sets).
  Stage 5: Run hyperwalk (2 passes: geometric anneal + fixed-cap deep) seeded with cross-lineage variants
           and mega_lns seed sets.
  Stage 6: Optional Atakan elf_block_rebuild pass on top 120 puzzles if time permits.
  Stage 7: Strict Python arbitrary-precision replay of final /kaggle/working/submission.csv.

Credits (Apache-2.0 / public datasets under Competition Rule B.6(a)):
  - sefacicek46 (hyperwalk.cpp, rb_wrs.cpp, mega_lns.cpp, co_beam.cpp)
  - Atakan Aldemir / goodpjw2008 (elf_block_rebuild.cpp, elf_target_blocks.cpp)
  - ozertuu, prvsiyan, ghazarosbarseghyan91, georgymamarin, alexchilton, xaxipirulazo
"""
import csv
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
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
MAX_SECONDS = 75 * 60  # hard safety wall-clock cap (75 min)
WORKERS = 4

# -------------------- STRICT ARBITRARY-PRECISION REFEREE --------------------
VALID_OPS = {"+", "-", "*", "/"}


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"Could not find {name} under /kaggle/input")
    return hits[0]


def load_puzzles(path: str) -> dict:
    puzzles = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            starts = json.loads(row["starting_values"])
            targets = json.loads(row["targets"])
            limit = int(row["value_limit"])
            regs = int(row["registers"])
            puzzles[pid] = {
                "id": pid,
                "starts": [int(x) for x in starts],
                "targets": [int(x) for x in targets],
                "target_set": frozenset(int(x) for x in targets),
                "limit": limit,
                "regs": regs,
            }
    return puzzles


def verify_program(puz: dict, prog) -> int:
    if not isinstance(prog, list) or len(prog) > 4096:
        raise ValueError("invalid program list or >4096 ops")
    limit = puz["limit"]
    nregs = puz["regs"]
    regs = [None] * nregs
    seen = set()
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
        seen.add(v)
    for ins in prog:
        if not isinstance(ins, list) or len(ins) != 4:
            raise ValueError("bad instruction shape")
        op, i, j, d = ins
        if op not in VALID_OPS:
            raise ValueError(f"bad op {op}")
        if (
            type(i) is not int or type(j) is not int or type(d) is not int
            or i < 0 or i >= nregs or j < 0 or j >= nregs or d < 0 or d >= nregs
        ):
            raise ValueError("bad register index")
        a, b = regs[i], regs[j]
        if a is None or b is None:
            raise ValueError("undefined register read")
        if op == "+":
            val = a + b
        elif op == "-":
            val = a - b
        elif op == "*":
            val = a * b
        else:
            if b == 0 or a % b != 0:
                raise ValueError("non-exact division")
            val = a // b
        if val < 1 or val > limit:
            raise ValueError(f"out of range {val}")
        regs[d] = val
        seen.add(val)
    if not puz["target_set"].issubset(seen):
        raise ValueError("missing targets")
    return len(prog)


def value_set_hash(puz: dict, prog) -> str:
    regs = [None] * puz["regs"]
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
    vals = set()
    tset = puz["target_set"]
    sset = set(puz["starts"])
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
    for op, i, j, d in prog:
        lines.append(f"{op} {i} {j} {d}")
    return "\n".join(lines) + "\n"


def parse_r_and_v(stdout: str, pid: str):
    r_best = None
    v_list = []
    lines = stdout.splitlines()
    idx = 0
    n = len(lines)
    while idx < n:
        parts = lines[idx].split()
        if len(parts) >= 4 and parts[0] in ("R", "V") and parts[1] == pid:
            try:
                m = int(parts[3])
            except ValueError:
                idx += 1
                continue
            if idx + m < n:
                prog = []
                ok = True
                for j in range(1, m + 1):
                    t = lines[idx + j].split()
                    if len(t) != 4:
                        ok = False
                        break
                    try:
                        prog.append([t[0], int(t[1]), int(t[2]), int(t[3])])
                    except ValueError:
                        ok = False
                        break
                if ok:
                    if parts[0] == "R":
                        if r_best is None or len(prog) < len(r_best):
                            r_best = prog
                    else:
                        v_list.append(prog)
                idx += m + 1
                continue
        idx += 1
    return r_best, v_list


def save_submission(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(puzzles.keys()):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072:
                raise ValueError(f"{pid} exceeds 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def residual_order(puzzles: dict, best: dict):
    """Rank puzzles by (actual_len - OLS_expected_len) over puzzle structural features."""
    pids = sorted(puzzles.keys())
    X = []
    y = []
    for pid in pids:
        p = puzzles[pid]
        t = p["targets"]
        s = p["starts"]
        log_t_sum = sum(math.log2(max(2, v)) for v in t)
        log_t_max = math.log2(max(2, max(t)))
        log_s_max = math.log2(max(2, max(s)))
        log_hr = math.log2(max(1.0, p["limit"] / max(1, max(t))))
        X.append([1.0, float(len(t)), log_t_sum, log_t_max, log_s_max, log_hr, float(len(s))])
        y.append(float(len(best[pid])))
    d = len(X[0])
    # Normal equations (X^T X + 1e-3 I) beta = X^T y
    XtX = [[0.0] * d for _ in range(d)]
    Xty = [0.0] * d
    for xi, yi in zip(X, y):
        for a in range(d):
            Xty[a] += xi[a] * yi
            for b in range(d):
                XtX[a][b] += xi[a] * xi[b]
    for a in range(1, d):
        XtX[a][a] += 1e-3
    # Gauss-Jordan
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
    scored = []
    for pid, xi, yi in zip(pids, X, y):
        pred = sum(b * x for b, x in zip(beta, xi))
        scored.append((pid, yi - pred, int(yi), pred))
    scored.sort(key=lambda r: -r[1])
    return scored


def compile_cpp(src_path: str, out_path: Path, std: str = "c++20") -> bool:
    for s in [std, "c++17"]:
        cmd = ["g++", "-O3", f"-std={s}", src_path, "-o", str(out_path)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and out_path.exists():
            print(f"[compile] OK ({s}): {Path(src_path).name} -> {out_path.name}", flush=True)
            return True
        print(f"[compile] FAIL ({s}) {Path(src_path).name}: {r.stderr[-600:]}", flush=True)
    return False


def main():
    print(f"=== Santa 2026 Round 3 Hyperwalk + RB-WRS + MEGA-LNS ===", flush=True)
    print(subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0], flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)
    print(f"Loaded {len(puzzles)} puzzles from {puzzles_csv}", flush=True)

    # ---------------- STAGE 0: MERGE & LINEAGE HARVEST ----------------
    best = {}
    best_src = {}
    variants = {pid: [] for pid in puzzles}
    variant_hashes = {pid: set() for pid in puzzles}
    MAX_VAR = 6

    cand_csvs = sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True))
    loaded_csvs = 0
    total_valid_progs = 0
    for path in cand_csvs:
        if path.endswith("puzzles.csv") or path.endswith("practice_puzzles.csv") or path.endswith("sample_submission.csv") or "forensic" in path or "anneal_by_size" in path:
            continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f)
                hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr:
                    continue
                i_id, i_pr = hdr.index("id"), hdr.index("program")
                short_name = Path(path).parent.name + "/" + Path(path).name
                ok_cnt = 0
                win_cnt = 0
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
                    ok_cnt += 1
                    total_valid_progs += 1
                    if pid not in best or L < len(best[pid]):
                        best[pid] = prog
                        best_src[pid] = short_name
                        win_cnt += 1
                    if pid in best and L <= len(best[pid]) + 3 and len(variants[pid]) < MAX_VAR:
                        h = value_set_hash(puzzles[pid], prog)
                        if h not in variant_hashes[pid]:
                            variant_hashes[pid].add(h)
                            variants[pid].append(prog)
                if ok_cnt > 0:
                    loaded_csvs += 1
                    print(f"  [csv] {short_name}: valid={ok_cnt}, new_best={win_cnt}", flush=True)
        except Exception as e:
            print(f"  [csv] skip {path}: {e}", flush=True)

    missing = [pid for pid in puzzles if pid not in best]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} puzzles after Stage 0 merge!")

    tot_in = sum(len(best[pid]) for pid in puzzles)
    print(f"[STAGE 0] loaded_csvs={loaded_csvs} valid_progs={total_valid_progs} IN={tot_in}", flush=True)
    save_submission(puzzles, best, OUT_CSV)

    # Prune variants to within +3 of final Stage 0 best
    for pid in puzzles:
        lb = len(best[pid])
        variants[pid] = [pr for pr in variants[pid] if len(pr) <= lb + 3]

    # ---------------- STAGE 1: PRIORITY ORDER ----------------
    ranked = residual_order(puzzles, best)
    focus_gt125 = [pid for pid, res, L, pred in ranked if L > 125]
    top_deep = focus_gt125[:320]
    print(f"[STAGE 1] len>125={len(focus_gt125)} top_deep={len(top_deep)} "
          f"top5={[(pid, round(res,1), L) for pid, res, L, _ in ranked[:5]]}", flush=True)

    # ---------------- STAGE 2: COMPILE ENGINES ----------------
    rb_bin = BIN_DIR / "rb_wrs"
    ml_bin = BIN_DIR / "mega_lns"
    hw_bin = BIN_DIR / "hyperwalk"
    ok_rb = compile_cpp(find_file("rb_wrs.cpp"), rb_bin, "c++17")
    ok_ml = compile_cpp(find_file("mega_lns.cpp"), ml_bin, "c++20")
    ok_hw = compile_cpp(find_file("hyperwalk.cpp"), hw_bin, "c++17")

    lock = threading.Lock()
    win_log = {}

    def record_win(stage: str, pid: str, prog: list):
        try:
            L = verify_program(puzzles[pid], prog)
        except Exception as e:
            print(f"  [{stage}] INVALID {pid}: {e}", flush=True)
            return 0
        with lock:
            old_L = len(best[pid])
            if L < old_L:
                delta = old_L - L
                best[pid] = prog
                best_src[pid] = stage
                win_log[pid] = (stage, old_L, L)
                print(f"  [{stage}] WIN {pid}: {old_L} -> {L} (-{delta})", flush=True)
                return delta
            elif L <= old_L + 1 and len(variants[pid]) < MAX_VAR + 4:
                h = value_set_hash(puzzles[pid], prog)
                if h not in variant_hashes[pid]:
                    variant_hashes[pid].add(h)
                    variants[pid].append(prog)
        return 0

    # ---------------- STAGE 3: RB-WRS (dense half-width bilinear A*B+-R) ----------------
    gain_rb = 0
    if ok_rb and (time.time() - T0) < MAX_SECONDS - 900:
        t_s = time.time()
        print(f"[STAGE 3] rb_wrs on {len(focus_gt125)} puzzles (len>125), 8s each, 4 workers...", flush=True)

        def run_rb(pid: str):
            if (time.time() - T0) > MAX_SECONDS - 1500:
                return 0
            inp = encode_pfmt(puzzles[pid], best[pid])
            try:
                r = subprocess.run(
                    [str(rb_bin), "--time", "8", "--maxk", "10", "--beam", "28", "--seed", str(20261225 + int(pid[-4:]))],
                    input=inp, capture_output=True, text=True, timeout=45
                )
            except subprocess.TimeoutExpired:
                return 0
            rb_win, v_progs = parse_r_and_v(r.stdout, pid)
            d = 0
            if rb_win is not None:
                d += record_win("rb_wrs", pid, rb_win)
            for vp in v_progs:
                record_win("rb_wrs_v", pid, vp)
            return d

        done = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(run_rb, pid) for pid in focus_gt125]
            for f in as_completed(futs):
                gain_rb += f.result()
                done += 1
                if done % 50 == 0:
                    cur = sum(len(best[p]) for p in puzzles)
                    print(f"  [rb_wrs] {done}/{len(focus_gt125)} cur={cur} gain={gain_rb} ({time.time()-t_s:.0f}s)", flush=True)
        save_submission(puzzles, best, OUT_CSV)
        print(f"[STAGE 3 DONE] rb_wrs gain={gain_rb} cur={sum(len(best[p]) for p in puzzles)} ({time.time()-t_s:.0f}s)", flush=True)

    # ---------------- STAGE 4: MEGA-LNS (hub rip + Virtual-D2 -> seed sets) ----------------
    seed_sets_by_pid = {}
    if ok_ml and (time.time() - T0) < MAX_SECONDS - 1200:
        t_s = time.time()
        ml_targets = top_deep[:260]
        print(f"[STAGE 4] mega_lns on {len(ml_targets)} top residual puzzles, 4 workers...", flush=True)

        def run_ml(pid: str):
            if (time.time() - T0) > MAX_SECONDS - 1200:
                return pid, []
            inp = encode_pfmt(puzzles[pid], best[pid])
            try:
                r = subprocess.run(
                    [str(ml_bin), "22", "16", "2", "5", str(20261226 + int(pid[-4:]))],
                    input=inp, capture_output=True, text=True, timeout=45
                )
            except subprocess.TimeoutExpired:
                return pid, []
            vlines = [ln for ln in r.stdout.splitlines() if ln.startswith(f"V {pid} ")]
            return pid, vlines

        v_total = 0
        done = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(run_ml, pid) for pid in ml_targets]
            for f in as_completed(futs):
                pid, vlines = f.result()
                if vlines:
                    seed_sets_by_pid[pid] = vlines
                    v_total += len(vlines)
                done += 1
                if done % 65 == 0:
                    print(f"  [mega_lns] {done}/{len(ml_targets)} vlines={v_total} ({time.time()-t_s:.0f}s)", flush=True)
        print(f"[STAGE 4 DONE] mega_lns pids_with_seeds={len(seed_sets_by_pid)} vlines={v_total} ({time.time()-t_s:.0f}s)", flush=True)

    # ---------------- STAGE 5: HYPERWALK (crossover + 2-sink hub-knockout + Pollard-Rho) ----------------
    gain_hw = 0
    if ok_hw and (time.time() - T0) < MAX_SECONDS - 600:
        t_s = time.time()
        hw_targets = top_deep[:320]
        print(f"[STAGE 5] hyperwalk on {len(hw_targets)} top residual puzzles (2 passes: GEO + CAP2), 4 workers...", flush=True)

        hw_cfgs = [
            ("hw_geo", ["--time", "12", "--pu0", "0.045", "--pu1", "0.0001", "--cycles", "4", "--rb", "0.80", "--deep", "0.45"]),
            ("hw_cap", ["--time", "12", "--cap", "2", "--T", "0.22", "--rb", "0.85", "--deep", "0.45"]),
        ]

        def run_hw(args):
            tag, flags, pid, sd = args
            if (time.time() - T0) > MAX_SECONDS - 240:
                return 0
            inp = encode_pfmt(puzzles[pid], best[pid])
            extra = []
            tmp_files = []
            try:
                vprogs = variants.get(pid, [])
                if vprogs:
                    vf = tempfile.NamedTemporaryFile("w", delete=False, suffix=".pfmt")
                    for vp in vprogs[:6]:
                        vf.write(encode_pfmt(puzzles[pid], vp))
                    vf.close()
                    tmp_files.append(vf.name)
                    extra += ["--variants", vf.name]
                vlines = seed_sets_by_pid.get(pid, [])
                if vlines:
                    sf = tempfile.NamedTemporaryFile("w", delete=False, suffix=".vset")
                    sf.write("\n".join(vlines) + "\n")
                    sf.close()
                    tmp_files.append(sf.name)
                    extra += ["--seed-sets", sf.name]
                r = subprocess.run(
                    [str(hw_bin)] + flags + ["--seed", str(sd)] + extra,
                    input=inp, capture_output=True, text=True, timeout=75
                )
            except subprocess.TimeoutExpired:
                return 0
            finally:
                for fn in tmp_files:
                    try:
                        os.unlink(fn)
                    except OSError:
                        pass
            r_win, _ = parse_r_and_v(r.stdout, pid)
            if r_win is not None:
                return record_win(tag, pid, r_win)
            return 0

        for tag, flags in hw_cfgs:
            if (time.time() - T0) > MAX_SECONDS - 300:
                break
            done = 0
            g_pass = 0
            jobs = [(tag, flags, pid, 20261230 + idx * 17) for idx, pid in enumerate(hw_targets)]
            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                futs = [ex.submit(run_hw, j) for j in jobs]
                for f in as_completed(futs):
                    g = f.result()
                    g_pass += g
                    gain_hw += g
                    done += 1
                    if done % 50 == 0:
                        cur = sum(len(best[p]) for p in puzzles)
                        print(f"  [{tag}] {done}/{len(hw_targets)} cur={cur} g_pass={g_pass} elapsed={time.time()-T0:.0f}s", flush=True)
            save_submission(puzzles, best, OUT_CSV)
            print(f"[STAGE 5 {tag} DONE] gain={g_pass} cur={sum(len(best[p]) for p in puzzles)} elapsed={time.time()-T0:.0f}s", flush=True)

    # ---------------- STAGE 6: ATAKAN elf_block_rebuild (if time left) ----------------
    gain_blk = 0
    if (time.time() - T0) < MAX_SECONDS - 600:
        try:
            blk_src = find_file("elf_block_rebuild.cpp")
            blk_bin = BIN_DIR / "elf_block_rebuild"
            if compile_cpp(blk_src, blk_bin, "c++17"):
                t_s = time.time()
                blk_targets = top_deep[:140]
                print(f"[STAGE 6] elf_block_rebuild on {len(blk_targets)} puzzles (2500ms each)...", flush=True)

                def run_blk(pid: str):
                    if (time.time() - T0) > MAX_SECONDS - 180:
                        return 0
                    p = puzzles[pid]
                    t = sorted(set(p["targets"]))
                    prog = best[pid]
                    inp = "\n".join([
                        f"{pid} {p['limit']} {len(p['starts'])} {len(t)} {len(prog)}",
                        " ".join(map(str, p["starts"])),
                        " ".join(map(str, t)),
                    ] + [f"{op} {a} {b} {d}" for op, a, b, d in prog]) + "\n"
                    try:
                        r = subprocess.run(
                            [str(blk_bin), "12", "72", "8", "3", str(98765 + int(pid[-4:])), "2500"],
                            input=inp, capture_output=True, text=True, timeout=30
                        )
                    except subprocess.TimeoutExpired:
                        return 0
                    lines = r.stdout.splitlines()
                    if len(lines) < 2:
                        return 0
                    head = lines[0].split()
                    if len(head) < 2 or head[0] != pid:
                        return 0
                    m = int(head[1])
                    if len(lines) < m + 1:
                        return 0
                    out_p = [[x[0], int(x[1]), int(x[2]), int(x[3])] for x in (ln.split() for ln in lines[1:m + 1])]
                    return record_win("elf_block_rebuild", pid, out_p)

                with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                    for g in ex.map(run_blk, blk_targets):
                        gain_blk += g
                save_submission(puzzles, best, OUT_CSV)
                print(f"[STAGE 6 DONE] elf_block_rebuild gain={gain_blk} ({time.time()-t_s:.0f}s)", flush=True)
        except Exception as e:
            print(f"[STAGE 6 SKIP] {e}", flush=True)

    # ---------------- STAGE 7: FINAL STRICT REPLAY FROM DISK ----------------
    save_submission(puzzles, best, OUT_CSV)
    seen_ids = set()
    final_total = 0
    with open(OUT_CSV, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        assert rdr.fieldnames == ["id", "program"], f"bad header {rdr.fieldnames}"
        for row in rdr:
            pid = row["id"]
            assert pid not in seen_ids, f"duplicate {pid}"
            seen_ids.add(pid)
            final_total += verify_program(puzzles[pid], json.loads(row["program"]))
    assert len(seen_ids) == len(puzzles), f"expected {len(puzzles)}, got {len(seen_ids)}"

    summary = {
        "in_total": tot_in,
        "final_total": final_total,
        "gain_total": tot_in - final_total,
        "gain_rb_wrs": gain_rb,
        "gain_hyperwalk": gain_hw,
        "gain_block_rebuild": gain_blk,
        "puzzles_improved": len(win_log),
        "elapsed_sec": round(time.time() - T0, 1),
        "wins": win_log,
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== FINAL VERIFIED ===", flush=True)
    print(f"IN={tot_in} FINAL={final_total} GAIN_TOTAL={tot_in - final_total} "
          f"(rb_wrs={gain_rb}, hyperwalk={gain_hw}, block_rebuild={gain_blk}) "
          f"improved={len(win_log)} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
