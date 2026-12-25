#!/usr/bin/env python3
"""
Santa 2026 Round 16 (2x Tesla T4 GPU): Disjoint Cold-Basin Discovery + Memetic Crossover
  1. stamppool_gpu (UNTESTED CUDA engine, MIT cataluna84) on 36 puzzles (40s each, max-regs=47).
  2. bilinear_mitm_v5 --cold-only --lean (12 GiB Bloom) on 12 hardest len>200 puzzles (90s each)
     to generate genuinely disjoint low-overlap cold basins!
  3. Feed ALL discovered cold basins into triwalk_v10 (--pool-csvs) memetic crossover against 123,790!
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


def save_csv(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072: raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def merge_cand(tag, cand_csv, puzzles, best, wins):
    if not cand_csv.exists(): return 0
    gain = 0; cnt = 0
    with open(cand_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in puzzles: continue
            try: pr = json.loads(row["program"]); L = verify_program(puzzles[pid], pr)
            except Exception: continue
            cnt += 1
            if L < len(best[pid]):
                gain += len(best[pid]) - L
                wins.append((tag, pid, len(best[pid]), L))
                print(f"  *** WIN [{tag}] {pid}: {len(best[pid])} -> {L} (-{len(best[pid])-L}) ***", flush=True)
                best[pid] = pr
    print(f"  [{tag}] verified={cnt} gain={gain}", flush=True)
    return gain


def main():
    print("=== Santa 2026 Round 16: GPU Cold-Basin Discovery + Memetic Crossover ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    best = {}; pool_csvs = []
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
                if ok >= 900 and hdr[:2] == ["id", "program"] and ok <= 1000:
                    pool_csvs.append(path)
        except Exception:
            pass

    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    cur_csv = WORK / "current.csv"; out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)
    print(f"[STAGE 0] IN={tot_in}", flush=True)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists(): shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    wins = []; stage_gains = {}; cold_pools = []
    ordered = sorted(puzzles, key=lambda p: -len(best[p]))
    sp_ids = ordered[10:46]   # 36 hard len 200..255 puzzles
    cold_ids = ordered[:16]   # 16 hardest puzzles

    # Stage 1: stamppool_gpu (brand-new CUDA engine!)
    sd = cat / "cuda" / "stamppool_gpu"
    rb = subprocess.run(["make", "-j", "4", "stamppool_gpu", "CUDA_ARCH=sm_75"], cwd=str(sd), capture_output=True, text=True)
    if rb.returncode == 0:
        sp_out = WORK / "stamppool_out.csv"
        r = subprocess.run([
            str(sd / "stamppool_gpu"), "--puzzles", puzzles_csv, "--ids", ",".join(sp_ids),
            "--gpu", "0", "--time-sec", "35", "--max-regs", "47", "--seed", "16001",
            "--out-csv", str(sp_out), "--stats-json", str(WORK / "stamppool_stats.json"),
        ], capture_output=True, text=True, timeout=1800)
        print(f"[stamppool_gpu rc={r.returncode}] {r.stdout[-1200:]} {r.stderr[-400:]}", flush=True)
        stage_gains["stamppool_gpu"] = merge_cand("stamppool_gpu", sp_out, puzzles, best, wins)
        if sp_out.exists(): cold_pools.append(str(sp_out))
        save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)
    else:
        print(f"[stamppool_gpu build FAIL] {rb.stderr[-600:]}", flush=True)

    # Stage 2: bilinear_mitm_v5 --cold-only --lean (disjoint cold basins!)
    vd = cat / "cuda" / "bilinear_mitm_v5"
    rb = subprocess.run(["make", "-j", "4", "bilinear_mitm_v5", "CUDA_ARCH=sm_75"], cwd=str(vd), capture_output=True, text=True)
    if rb.returncode == 0:
        vc_out = WORK / "bmv5_cold.csv"
        r = subprocess.run([
            str(vd / "bilinear_mitm_v5"), "--puzzles", puzzles_csv, "--ids", ",".join(cold_ids),
            "--cold-only", "--lean", "--seconds-per-puzzle", "90", "--bloom-mb", "12288",
            "--gpu", "0", "--out-csv", str(vc_out), "--seed", "16002",
        ], capture_output=True, text=True, timeout=2000)
        print(f"[bmv5_cold rc={r.returncode}] {r.stdout[-1200:]} {r.stderr[-400:]}", flush=True)
        stage_gains["bmv5_cold"] = merge_cand("bmv5_cold", vc_out, puzzles, best, wins)
        if vc_out.exists(): cold_pools.append(str(vc_out))
        save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)
    else:
        print(f"[bmv5_cold build FAIL] {rb.stderr[-600:]}", flush=True)

    # Stage 3: Feed DISJOINT cold pools into triwalk_v10 memetic crossover!
    tw_dir = cat / "cpp" / "triwalk_v10"
    rb = subprocess.run(["make", "-j", "4", "triwalk_v10", "CXXFLAGS=-O3 -std=c++20 -fopenmp -pthread"],
                        cwd=str(tw_dir), capture_output=True, text=True)
    if rb.returncode == 0 and cold_pools:
        tw_out = WORK / "tw10_coldcross.csv"
        cross_ids = list(dict.fromkeys(cold_ids + sp_ids[:12]))[:24]
        all_pools = cold_pools + pool_csvs[:4]
        r = subprocess.run([
            str(tw_dir / "triwalk_v10"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
            "--pool-csvs", ",".join(all_pools),
            "--ids", ",".join(cross_ids), "--out-csv", str(tw_out),
            "--seconds-per-puzzle", "75", "--threads", "4", "--seed", "16003",
        ], capture_output=True, text=True, timeout=2400)
        print(f"[tw10_coldcross rc={r.returncode}] {r.stdout[-1500:]} {r.stderr[-400:]}", flush=True)
        stage_gains["tw10_coldcross"] = merge_cand("tw10_coldcross", tw_out, puzzles, best, wins)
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
