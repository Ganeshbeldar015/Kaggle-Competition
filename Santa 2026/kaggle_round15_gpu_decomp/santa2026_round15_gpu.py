#!/usr/bin/env python3
"""
Santa 2026 Round 15 (Kaggle T4 GPU, sm_75):
  FIXED min_peak_sched (--out-json added!) -> frees ~195/237 pk48 puzzles ->
  runs BOTH GPU engines on DECOMPRESSED puzzles with ZERO wasted wall-48 rejections:
    1. bilinear_mitm_v5 --warm-only --lean (12 GiB Bloom D2/D3!) on 30 hardest freed puzzles (90s each)
    2. beam_mitm_gpu (12 GiB Bloom zero-truncation D2!) on 20 hardest freed puzzles (90s each)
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


def peak_regs(nr: int, prog) -> int:
    live = [0] * nr; pk = 0
    for op, i, j, d in reversed(prog):
        occ = sum(live) + (0 if live[d] else 1)
        if occ > pk: pk = occ
        live[d] = 0; live[i] = 1; live[j] = 1
    return pk


def save_csv(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072: raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def merge_cand(tag, cand_csv, puzzles, best, wins, tie_lower_peak=False):
    if not cand_csv.exists(): return 0
    gain = 0; dc = 0
    with open(cand_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in puzzles: continue
            try: pr = json.loads(row["program"]); L = verify_program(puzzles[pid], pr)
            except Exception: continue
            old = len(best[pid])
            if L < old:
                gain += old - L; wins.append((tag, pid, old, L))
                print(f"  *** WIN [{tag}] {pid}: {old} -> {L} (-{old-L}) ***", flush=True)
                best[pid] = pr
            elif tie_lower_peak and L == old and peak_regs(puzzles[pid]["regs"], pr) < peak_regs(puzzles[pid]["regs"], best[pid]):
                best[pid] = pr; dc += 1
    if tie_lower_peak: print(f"  [{tag}] decompressed peak on {dc} puzzles", flush=True)
    return gain


def main():
    print("=== Santa 2026 Round 15: T4 GPU DECOMPRESSED (min_peak_sched + bilinear_mitm_v5 + beam_mitm_gpu) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    best = {}
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        if any(s in path for s in ["puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size"]): continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f); hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr: continue
                ii, ip = hdr.index("id"), hdr.index("program")
                for row in rdr:
                    if len(row) <= max(ii, ip): continue
                    pid = row[ii].strip()
                    if pid not in puzzles: continue
                    try: pr = json.loads(row[ip]); L = verify_program(puzzles[pid], pr)
                    except Exception: continue
                    if pid not in best or L < len(best[pid]): best[pid] = pr
        except Exception:
            pass

    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    cur_csv = WORK / "current.csv"; out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)

    pk48_before = [p for p in puzzles if peak_regs(puzzles[p]["regs"], best[p]) >= 48]
    print(f"[STAGE 0] IN={tot_in} pk48_before={len(pk48_before)}", flush=True)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists(): shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    wins = []; stage_gains = {}

    # Stage 1: FIXED min_peak_sched (--out-json included!)
    mps_dir = cat / "cpp" / "min_peak_sched"
    rb = subprocess.run(["make", "-j", "4", "min_peak_sched", "CXXFLAGS=-O3 -std=c++20 -pthread"],
                        cwd=str(mps_dir), capture_output=True, text=True)
    freed = set()
    if rb.returncode == 0:
        mps_out = WORK / "mps_out.csv"
        r = subprocess.run([
            str(mps_dir / "min_peak_sched"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
            "--ids", ",".join(pk48_before), "--out-csv", str(mps_out), "--out-json", str(WORK / "mps_out.json"),
            "--seconds-tier1", "2.0", "--seconds-tier2", "3.0", "--threads", "4", "--seed", "90901",
        ], capture_output=True, text=True, timeout=800)
        old_pk = {p: peak_regs(puzzles[p]["regs"], best[p]) for p in pk48_before}
        stage_gains["min_peak_sched"] = merge_cand("min_peak_sched", mps_out, puzzles, best, wins, tie_lower_peak=True)
        for p in pk48_before:
            if peak_regs(puzzles[p]["regs"], best[p]) < 48: freed.add(p)
        save_csv(puzzles, best, cur_csv)
        print(f"[STAGE 1 DONE] pk48: {len(pk48_before)} -> {sum(1 for p in puzzles if peak_regs(puzzles[p]['regs'], best[p]) >= 48)} freed={len(freed)}", flush=True)

    # Target the HARDEST FREED puzzles (where wall-48 previously killed candidates!)
    target_ids = sorted(freed if freed else puzzles.keys(), key=lambda p: -len(best[p]))[:28]
    print(f"[TARGETS] {len(target_ids)} decompressed puzzles: {target_ids[:8]}...", flush=True)

    # Stage 2: bilinear_mitm_v5 (12 GiB Bloom D2/D3, 90s/puz, DECOMPRESSED!)
    vd = cat / "cuda" / "bilinear_mitm_v5"
    rb = subprocess.run(["make", "-j", "4", "bilinear_mitm_v5", "CUDA_ARCH=sm_75"],
                        cwd=str(vd), capture_output=True, text=True)
    if rb.returncode == 0:
        v5_out = WORK / "bmv5_out.csv"
        cmd = [str(vd / "bilinear_mitm_v5"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
               "--ids", ",".join(target_ids), "--warm-only", "--lean",
               "--seconds-per-puzzle", "90", "--bloom-mb", "12288", "--gpu", "0",
               "--out-csv", str(v5_out), "--seed", "91901"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3200)
        print(f"[bilinear_mitm_v5 rc={r.returncode}] {r.stdout[-1000:]} {r.stderr[-400:]}", flush=True)
        stage_gains["bilinear_mitm_v5"] = merge_cand("bilinear_mitm_v5", v5_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)

    # Stage 3: beam_mitm_gpu (12 GiB Bloom, 90s/puz, DECOMPRESSED!)
    bd = cat / "cuda" / "beam_mitm_gpu"
    rb = subprocess.run(["make", "-j", "4", "beam_mitm_gpu", "CUDA_ARCH=sm_75"],
                        cwd=str(bd), capture_output=True, text=True)
    if rb.returncode == 0:
        bm_out = WORK / "beam_out.csv"
        cmd = [str(bd / "beam_mitm_gpu"), "--puzzles", puzzles_csv, "--init-csv", str(cur_csv),
               "--ids", ",".join(target_ids[:20]), "--mode", "warm", "--time-sec", "90",
               "--bloom-mb", "12288", "--gpu", "0", "--out-csv", str(bm_out), "--seed", "92901"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=2400)
        print(f"[beam_mitm_gpu rc={r.returncode}] {r.stdout[-1000:]} {r.stderr[-400:]}", flush=True)
        stage_gains["beam_mitm_gpu"] = merge_cand("beam_mitm_gpu", bm_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)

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
        "stage_gains": stage_gains, "wins": wins, "elapsed_sec": round(time.time() - T0, 1),
    }, indent=2), encoding="utf-8")
    print(f"=== FINAL VERIFIED === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} STAGE_GAINS={stage_gains} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
