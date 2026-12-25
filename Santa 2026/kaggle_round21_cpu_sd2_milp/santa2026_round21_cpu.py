#!/usr/bin/env python3
"""
Santa 2026 Round 21 (CPU 4-vCPU): Exact MILP Steiner Hub Hypergraph Cold Basins (struct_decomp_v2)
  1. sd2_extract: global rational/affine/monomial hypergraph extraction on 120 puzzles
     (prioritizing low/mid1/mid2 structured + hard puzzles with gcd/ratio structure)
  2. milp_select.py (scipy HiGHS exact MILP with lazy cycle cuts): 5 diverse COLD basins/puzzle
  3. sd2_compile: compile + bounded-depth exact tail compression (keep-k=5)
  4. triwalk_v10 memetic crossover feeding ALL 5 diverse MILP cold basins against 123,790!
Strict arbitrary-precision Python replay; cleans up /kaggle/working/cat at the end.
"""
import csv, glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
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


def merge_cand(tag, cand_csv, puzzles, best, wins):
    if not cand_csv.exists():
        return 0
    gain = 0
    cnt = 0
    with open(cand_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in puzzles:
                continue
            try:
                pr = json.loads(row["program"])
                L = verify_program(puzzles[pid], pr)
            except Exception:
                continue
            cnt += 1
            if L < len(best[pid]):
                gain += len(best[pid]) - L
                wins.append((tag, pid, len(best[pid]), L))
                print(f"  *** WIN [{tag}] {pid}: {len(best[pid])} -> {L} (-{len(best[pid])-L}) ***", flush=True)
                best[pid] = pr
    print(f"  [{tag}] verified={cnt} gain={gain}", flush=True)
    return gain


def main():
    print("=== Santa 2026 Round 21: struct_decomp_v2 (MILP Cold Basins) + triwalk_v10 Memetic ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    best = {}
    pool_csvs = []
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
                ok = 0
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
                    ok += 1
                    if pid not in best or L < len(best[pid]):
                        best[pid] = pr
                if ok >= 900 and hdr[:2] == ["id", "program"] and ok <= 1000:
                    pool_csvs.append(path)
        except Exception:
            pass

    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    cur_csv = WORK / "current.csv"
    out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, cur_csv)
    save_csv(puzzles, best, out_csv)

    # Target non-tiny structured + medium puzzles where global rational/affine/monomial hubs shine!
    mid1_ids = sorted([p for p in puzzles if puzzles[p]["limit"] > 20 and 3.0 <= len(best[p]) / len(puzzles[p]["targets"]) < 5.0],
                      key=lambda p: -len(best[p]))
    mid2_ids = sorted([p for p in puzzles if 5.0 <= len(best[p]) / len(puzzles[p]["targets"]) < 7.0],
                      key=lambda p: -len(best[p]))
    low_ids = sorted([p for p in puzzles if puzzles[p]["limit"] > 20 and len(best[p]) / len(puzzles[p]["targets"]) < 3.0],
                     key=lambda p: -len(best[p]))
    target_ids = mid1_ids[:50] + mid2_ids[:45] + low_ids[:25]
    print(f"[STAGE 0] IN={tot_in} target_ids={len(target_ids)} (mid1=50 mid2=45 low=25)", flush=True)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists():
        shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    wins = []
    stage_gains = {}
    sd2_dir = cat / "cpp" / "struct_decomp_v2"
    rb = subprocess.run(["make", "-j", "4", "sd2_extract", "sd2_compile",
                         "CXXFLAGS=-O3 -std=c++20 -fopenmp -pthread"],
                        cwd=str(sd2_dir), capture_output=True, text=True)
    cold_basin_csvs = []
    if rb.returncode == 0:
        hg_json = WORK / "hg.json"
        basins_txt = WORK / "basins.txt"
        milp_sum = WORK / "milp_summary.json"
        sd2_out = WORK / "sd2_out.csv"

        r1 = subprocess.run([
            str(sd2_dir / "sd2_extract"), "--puzzles", puzzles_csv,
            "--ids", ",".join(target_ids), "--out-json", str(hg_json),
            "--threads", "4", "--seed", "21001",
        ], capture_output=True, text=True, timeout=900)
        print(f"[sd2_extract rc={r1.returncode}] {r1.stdout[-1200:]} {r1.stderr[-400:]}", flush=True)

        if r1.returncode == 0 and hg_json.exists():
            r2 = subprocess.run([
                sys.executable, str(sd2_dir / "milp_select.py"),
                "--in-json", str(hg_json), "--out-basins", str(basins_txt),
                "--out-summary", str(milp_sum), "--num-basins", "5",
                "--time-limit", "3.0", "--threads", "4",
            ], capture_output=True, text=True, timeout=1800)
            print(f"[milp_select rc={r2.returncode}] {r2.stdout[-1200:]} {r2.stderr[-400:]}", flush=True)

        if basins_txt.exists():
            r3 = subprocess.run([
                str(sd2_dir / "sd2_compile"), "--puzzles", puzzles_csv,
                "--ids", ",".join(target_ids), "--basins", str(basins_txt),
                "--out-csv", str(sd2_out), "--out-basin-prefix", str(WORK / "sd2_basin"),
                "--out-json", str(WORK / "sd2_compile.json"), "--threads", "4", "--keep-k", "5",
            ], capture_output=True, text=True, timeout=900)
            print(f"[sd2_compile rc={r3.returncode}] {r3.stdout[-1200:]} {r3.stderr[-400:]}", flush=True)
            stage_gains["sd2_cold"] = merge_cand("sd2_cold", sd2_out, puzzles, best, wins)
            cold_basin_csvs = sorted(str(p) for p in WORK.glob("sd2_basin*.csv"))
            if sd2_out.exists():
                cold_basin_csvs.insert(0, str(sd2_out))
            save_csv(puzzles, best, cur_csv)
            save_csv(puzzles, best, out_csv)
    else:
        print(f"[sd2 BUILD FAIL] {rb.stderr[-800:]}", flush=True)
        stage_gains["sd2_cold"] = -1

    # Feed ALL diverse MILP cold basins into triwalk_v10 memetic crossover!
    tw_dir = cat / "cpp" / "triwalk_v10"
    rb = subprocess.run(["make", "-j", "4", "triwalk_v10", "CXXFLAGS=-O3 -std=c++20 -fopenmp -pthread"],
                        cwd=str(tw_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        mem_pools = cold_basin_csvs[:6] + pool_csvs[:4]
        tw_ids = mid1_ids[:25] + mid2_ids[:25]
        tw_out = WORK / "tw10_sd2.csv"
        try:
            r = subprocess.run([
                str(tw_dir / "triwalk_v10"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
                "--pool-csvs", ",".join(mem_pools), "--ids", ",".join(tw_ids),
                "--out-csv", str(tw_out), "--seconds-per-puzzle", "45", "--threads", "4", "--seed", "21002",
            ], capture_output=True, text=True, timeout=1200)
            print(f"[triwalk_v10 rc={r.returncode}] {r.stdout[-1500:]} {r.stderr[-400:]}", flush=True)
        except subprocess.TimeoutExpired:
            print("[triwalk_v10 TIMEOUT]", flush=True)
        stage_gains["triwalk_v10_sd2"] = merge_cand("triwalk_v10_sd2", tw_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv)
        save_csv(puzzles, best, out_csv)

    shutil.rmtree(cat, ignore_errors=True)
    (WORK / "hg.json").unlink(missing_ok=True)

    seen = set()
    final_tot = 0
    with open(out_csv, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        assert rdr.fieldnames == ["id", "program"]
        for row in rdr:
            pid = row["id"]
            assert pid not in seen
            seen.add(pid)
            final_tot += verify_program(puzzles[pid], json.loads(row["program"]))
    assert len(seen) == len(puzzles)
    (WORK / "summary.json").write_text(json.dumps({
        "in_total": tot_in, "final_total": final_tot, "gain": tot_in - final_tot,
        "stage_gains": stage_gains, "wins": wins, "elapsed_sec": round(time.time() - T0, 1),
    }, indent=2), encoding="utf-8")
    print(f"=== FINAL VERIFIED === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} STAGE_GAINS={stage_gains} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
