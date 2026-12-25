#!/usr/bin/env python3
"""
Santa 2026 Round 12 (Kaggle T4 GPU, sm_75): cataluna84 MIT CUDA Multi-Engine Stack
  Stage 0: Merge & strictly verify all mounted public CSVs (starts at 123,792!).
  Stage 1: Compile min_peak_sched (C++20) -> decompress peak==48 puzzles FIRST so GPU engines
           have real register slack instead of bouncing off the 48-reg wall!
  Stage 2: Compile & run CUDA sm_75 engines on top hardest/longest-residual puzzles:
           - hcub_slp_gpu   (GPU Hcub Straight-Line Program + reg relief)
           - beam_mitm_gpu  (10 GiB blocked Bloom zero-truncation D2 + 6-op backward peel + pair_ripout)
           - bilinear_mitm_v5 --warm-only --lean (D2/D3 blocked Bloom GPU bilinear MITM)
  Stage 3: Strict arbitrary-precision Python replay of final /kaggle/working/submission.csv.
Credits: Mayank Bhaskar / cataluna84 (MIT License, Rule B.6(a)) + public dataset authors.
"""
import csv, glob, json, os, shutil, subprocess, time
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
MAX_SECONDS = 95 * 60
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


def merge_cand(tag: str, cand_csv: Path, puzzles: dict, best: dict, wins: list, allow_tie_lower_peak=False) -> int:
    if not cand_csv.exists(): return 0
    gain = 0; decomp = 0
    with open(cand_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in puzzles: continue
            try:
                pr = json.loads(row["program"])
                L = verify_program(puzzles[pid], pr)
            except Exception:
                continue
            old = len(best[pid])
            if L < old:
                gain += old - L
                wins.append((tag, pid, old, L))
                print(f"  *** WIN [{tag}] {pid}: {old} -> {L} (-{old-L}) ***", flush=True)
                best[pid] = pr
            elif allow_tie_lower_peak and L == old:
                if peak_regs(puzzles[pid]["regs"], pr) < peak_regs(puzzles[pid]["regs"], best[pid]):
                    best[pid] = pr; decomp += 1
    if allow_tie_lower_peak:
        print(f"  [{tag}] decompressed peak on {decomp} puzzles", flush=True)
    return gain


def run_build(cwd: Path, extra_args=None) -> bool:
    cmd = ["make", "-j", "4"] + (extra_args or [])
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[build FAIL] {cwd.name}: {r.stderr[-800:]}", flush=True)
        return False
    print(f"[build OK] {cwd.name}", flush=True)
    return True


def main():
    print("=== Santa 2026 Round 12: T4 GPU CUDA (cataluna84 MIT) ===", flush=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    # Stage 0: Merge verified public frontier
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
    cur_csv = WORK / "current.csv"
    out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, cur_csv)
    save_csv(puzzles, best, out_csv)

    pk48_before = [p for p in puzzles if peak_regs(puzzles[p]["regs"], best[p]) >= 48]
    print(f"[STAGE 0] IN={tot_in} pk48_before={len(pk48_before)}", flush=True)

    # Copy cataluna source tree into writable /kaggle/working/cat
    src_root = Path(find_file("min_peak_sched.cpp") if glob.glob("/kaggle/input/**/min_peak_sched.cpp", recursive=True)
                    else find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists(): shutil.rmtree(cat)
    shutil.copytree(src_root, cat)
    print(f"Copied cataluna tree from {src_root} -> {cat}", flush=True)

    wins = []
    stage_gains = {}

    # Stage 1: min_peak_sched (decompress peak==48 puzzles BEFORE GPU engines!)
    mps_dir = cat / "cpp" / "min_peak_sched"
    if run_build(mps_dir, ["min_peak_sched", "CXXFLAGS=-O3 -std=c++20 -pthread"]):
        mps_out = WORK / "mps_out.csv"
        ids_pk48 = ",".join(pk48_before[:120])
        cmd = [str(mps_dir / "min_peak_sched"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
               "--ids", ids_pk48, "--out-csv", str(mps_out), "--seconds-tier1", "2.0", "--seconds-tier2", "3.0",
               "--threads", "4", "--seed", "10201"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print(f"[min_peak_sched rc={r.returncode}] {r.stdout[-400:]} {r.stderr[-300:]}", flush=True)
        g = merge_cand("min_peak_sched", mps_out, puzzles, best, wins, allow_tie_lower_peak=True)
        stage_gains["min_peak_sched"] = g
        save_csv(puzzles, best, cur_csv)
        pk48_after = sum(1 for p in puzzles if peak_regs(puzzles[p]["regs"], best[p]) >= 48)
        print(f"[STAGE 1 DONE] pk48: {len(pk48_before)} -> {pk48_after} gain={g}", flush=True)

    # Focus IDs: hardest 30 longest + freshest changed puzzles
    ordered = sorted(puzzles, key=lambda p: -len(best[p]))
    fresh = ["scored_0093", "scored_0224", "scored_0787", "scored_0258", "scored_0379", "scored_0608"]
    top_ids = list(dict.fromkeys(fresh + ordered[:24]))

    # Stage 2A: hcub_slp_gpu (GPU Hcub SLP!)
    if (time.time() - T0) < MAX_SECONDS - 1800:
        hd = cat / "cuda" / "hcub_slp_gpu"
        if run_build(hd, ["hcub_slp_gpu", "CUDA_ARCH=sm_75"]):
            hc_out = WORK / "hcub_out.csv"
            cmd = [str(hd / "hcub_slp_gpu"), "--puzzles", puzzles_csv, "--init-csv", str(cur_csv),
                   "--ids", ",".join(top_ids[:20]), "--gpu", "0", "--time-sec", "60",
                   "--out-csv", str(hc_out), "--seed", "20261225"]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1600)
            print(f"[hcub_slp_gpu rc={r.returncode}] {r.stdout[-600:]} {r.stderr[-400:]}", flush=True)
            g = merge_cand("hcub_slp_gpu", hc_out, puzzles, best, wins)
            stage_gains["hcub_slp_gpu"] = g
            save_csv(puzzles, best, cur_csv)
            save_csv(puzzles, best, out_csv)

    # Stage 2B: beam_mitm_gpu (10 GiB D2 Bloom + 6-op backward peel + pair_ripout!)
    if (time.time() - T0) < MAX_SECONDS - 1500:
        bd = cat / "cuda" / "beam_mitm_gpu"
        if run_build(bd, ["beam_mitm_gpu", "CUDA_ARCH=sm_75"]):
            bm_out = WORK / "beam_out.csv"
            cmd = [str(bd / "beam_mitm_gpu"), "--puzzles", puzzles_csv, "--init-csv", str(cur_csv),
                   "--ids", ",".join(top_ids[:16]), "--mode", "warm", "--time-sec", "75",
                   "--bloom-mb", "10240", "--gpu", "0", "--out-csv", str(bm_out), "--seed", "20261226"]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1600)
            print(f"[beam_mitm_gpu rc={r.returncode}] {r.stdout[-600:]} {r.stderr[-400:]}", flush=True)
            g = merge_cand("beam_mitm_gpu", bm_out, puzzles, best, wins)
            stage_gains["beam_mitm_gpu"] = g
            save_csv(puzzles, best, cur_csv)
            save_csv(puzzles, best, out_csv)

    # Stage 2C: bilinear_mitm_v5 (D2/D3 blocked Bloom GPU bilinear MITM!)
    if (time.time() - T0) < MAX_SECONDS - 900:
        vd = cat / "cuda" / "bilinear_mitm_v5"
        if run_build(vd, ["bilinear_mitm_v5", "CUDA_ARCH=sm_75"]):
            v5_out = WORK / "bmv5_out.csv"
            cmd = [str(vd / "bilinear_mitm_v5"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
                   "--ids", ",".join(top_ids[:16]), "--warm-only", "--lean",
                   "--seconds-per-puzzle", "70", "--bloom-mb", "10240", "--gpu", "0",
                   "--out-csv", str(v5_out), "--seed", "20261227"]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1600)
            print(f"[bilinear_mitm_v5 rc={r.returncode}] {r.stdout[-600:]} {r.stderr[-400:]}", flush=True)
            g = merge_cand("bilinear_mitm_v5", v5_out, puzzles, best, wins)
            stage_gains["bilinear_mitm_v5"] = g
            save_csv(puzzles, best, cur_csv)
            save_csv(puzzles, best, out_csv)

    # Final strict replay from disk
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
