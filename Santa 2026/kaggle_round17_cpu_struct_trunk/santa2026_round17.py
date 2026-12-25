#!/usr/bin/env python3
"""
Santa 2026 Round 17 (CPU 4-vCPU): Untested cataluna84 Structural & Algebraic Engines
  1. struct_inv --mode warm_inject (ALL 1,000 puzzles, exact generator-inversion hub injection)
  2. struct_inv --mode cold        (top 400 non-tiny puzzles -> disjoint structural basins)
  3. trunk_sa_v3 --arm cold_trunk_sa_v3 + warm_trunk_sa_v3 (120 len 40..135 puzzles, 8s each)
  4. cf_pairhub --mode warm        (100 len 130..256 puzzles, 15s each — continued-fraction pair-hubs!)
  5. Feed cold basins into triwalk_v10 memetic crossover!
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
    print("=== Santa 2026 Round 17: struct_inv + trunk_sa_v3 + cf_pairhub ===", flush=True)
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
    print(f"[STAGE 0] IN={tot_in}", flush=True)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists(): shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    wins = []; stage_gains = {}; cold_pools = []

    # 1. struct_inv (warm_inject ALL 1,000 + cold!)
    sid = cat / "cpp" / "struct_inv"
    rb = subprocess.run(["make", "-j", "4", "struct_inv", "CXXFLAGS=-O3 -std=c++20 -pthread -fopenmp"],
                        cwd=str(sid), capture_output=True, text=True)
    if rb.returncode == 0:
        sw_out = WORK / "struct_warm.csv"
        r = subprocess.run([
            str(sid / "struct_inv"), "--puzzles", puzzles_csv, "--mode", "warm_inject",
            "--init", str(cur_csv), "--out-csv", str(sw_out), "--out-json", str(WORK / "struct_warm.json"),
            "--threads", "4", "--inject-slack", "2", "--seed", "17001",
        ], capture_output=True, text=True, timeout=900)
        print(f"[struct_inv warm rc={r.returncode}] {r.stdout[-600:]} {r.stderr[-300:]}", flush=True)
        stage_gains["struct_warm"] = merge_cand("struct_warm", sw_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)

        sc_out = WORK / "struct_cold.csv"
        r = subprocess.run([
            str(sid / "struct_inv"), "--puzzles", puzzles_csv, "--mode", "cold",
            "--out-csv", str(sc_out), "--out-json", str(WORK / "struct_cold.json"),
            "--threads", "4", "--seed", "17002",
        ], capture_output=True, text=True, timeout=900)
        print(f"[struct_inv cold rc={r.returncode}] {r.stdout[-600:]} {r.stderr[-300:]}", flush=True)
        stage_gains["struct_cold"] = merge_cand("struct_cold", sc_out, puzzles, best, wins)
        if sc_out.exists(): cold_pools.append(str(sc_out))
        save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)
    else:
        print(f"[struct_inv build FAIL] {rb.stderr[-600:]}", flush=True)

    # 2. trunk_sa_v3 (cold + warm on len 20..130 puzzles!)
    midlow = sorted([p for p in puzzles if 20 <= len(best[p]) <= 130], key=lambda p: -len(best[p]))[:100]
    td = cat / "cpp" / "trunk_sa_v3"
    rb = subprocess.run(["make", "-j", "4", "trunk_sa_v3", "CXXFLAGS=-O3 -std=c++20 -pthread -fopenmp"],
                        cwd=str(td), capture_output=True, text=True)
    if rb.returncode == 0:
        for arm in ["cold_trunk_sa_v3", "warm_trunk_sa_v3"]:
            t_out = WORK / f"{arm}.csv"
            cmd = [str(td / "trunk_sa_v3"), "--puzzles", puzzles_csv, "--ids", ",".join(midlow),
                   "--arm", arm, "--seconds-per-puzzle", "12", "--threads", "4",
                   "--seed", "17003", "--out-csv", str(t_out)]
            if arm == "warm_trunk_sa_v3": cmd += ["--init", str(cur_csv)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            print(f"[{arm} rc={r.returncode}] {r.stdout[-600:]} {r.stderr[-300:]}", flush=True)
            stage_gains[arm] = merge_cand(arm, t_out, puzzles, best, wins)
            if arm == "cold_trunk_sa_v3" and t_out.exists(): cold_pools.append(str(t_out))
            save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)
    else:
        print(f"[trunk_sa_v3 build FAIL] {rb.stderr[-600:]}", flush=True)

    # 3. cf_pairhub (continued-fraction pair-hub on top 100 len>=130 puzzles!)
    top100 = sorted([p for p in puzzles if len(best[p]) >= 130], key=lambda p: -len(best[p]))[:100]
    cd = cat / "cpp" / "cf_pairhub"
    rb = subprocess.run(["make", "-j", "4", "cf_pairhub", "CXXFLAGS=-O3 -std=c++20 -pthread -fopenmp"],
                        cwd=str(cd), capture_output=True, text=True)
    if rb.returncode == 0:
        cf_out = WORK / "cf_pairhub_out.csv"
        r = subprocess.run([
            str(cd / "cf_pairhub"), "--puzzles", puzzles_csv, "--mode", "warm", "--init-csv", str(cur_csv),
            "--ids", ",".join(top100), "--seconds-per-puzzle", "15", "--threads", "4",
            "--seed", "17005", "--out-csv", str(cf_out),
        ], capture_output=True, text=True, timeout=1200)
        print(f"[cf_pairhub rc={r.returncode}] {r.stdout[-600:]} {r.stderr[-300:]}", flush=True)
        stage_gains["cf_pairhub"] = merge_cand("cf_pairhub", cf_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv); save_csv(puzzles, best, out_csv)
    else:
        print(f"[cf_pairhub build FAIL] {rb.stderr[-600:]}", flush=True)

    # Final strict replay from disk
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
