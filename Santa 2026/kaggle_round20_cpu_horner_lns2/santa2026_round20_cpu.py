#!/usr/bin/env python3
"""
Santa 2026 Round 20 (CPU 4-vCPU): Untested Cold Horner + Warm Horner + Struct-LNS v2 + Memetic Crossover
  1. horner_mitm --mode cold (60 hard+mid2 puzzles, 12s each -> disjoint Horner basins!)
  2. horner_mitm --mode warm (120 hard+mid2 puzzles, 20s each -> target-rip + 2-target joint Horner!)
  3. struct_lns_v2 (120 hard+mid2+low puzzles, 25s each -> hub/monomial splicer + JVASC + window rewriter!)
  4. triwalk_v10 memetic crossover (--pool-csvs includes horner_cold!) on top 40 hard+mid2 puzzles (45s each).
Strict arbitrary-precision Python replay; cleans up /kaggle/working/cat at the end.
"""
import csv, glob, json, os, shutil, subprocess, time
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
    print("=== Santa 2026 Round 20: horner_mitm (cold+warm) + struct_lns_v2 + triwalk_v10 memetic ===", flush=True)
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

    hard_ids = sorted([p for p in puzzles if len(best[p]) / len(puzzles[p]["targets"]) >= 7.0],
                      key=lambda p: -len(best[p]))
    mid2_ids = sorted([p for p in puzzles if 5.0 <= len(best[p]) / len(puzzles[p]["targets"]) < 7.0],
                      key=lambda p: -len(best[p]))
    low_ids = sorted([p for p in puzzles if 2.5 <= len(best[p]) / len(puzzles[p]["targets"]) < 5.0],
                     key=lambda p: -len(best[p]))

    cold_ids = hard_ids[:25] + mid2_ids[:35]
    warm_ids = hard_ids[:45] + mid2_ids[:75]
    lns_ids = hard_ids[:40] + mid2_ids[:50] + low_ids[:30]
    tw_ids = hard_ids[:20] + mid2_ids[:20]
    print(f"[STAGE 0] IN={tot_in} pool_csvs={len(pool_csvs)} cold={len(cold_ids)} warm={len(warm_ids)} lns={len(lns_ids)}", flush=True)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists():
        shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    wins = []
    stage_gains = {}

    # Stage 1 & 2: horner_mitm (cold + warm)
    hm_dir = cat / "cpp" / "horner_mitm"
    rb = subprocess.run(["make", "-j", "4", "horner_mitm", "CXXFLAGS=-O3 -std=c++20 -fopenmp -pthread"],
                        cwd=str(hm_dir), capture_output=True, text=True)
    hm_cold = WORK / "horner_cold.csv"
    if rb.returncode == 0:
        try:
            r = subprocess.run([
                str(hm_dir / "horner_mitm"), "--puzzles", puzzles_csv, "--mode", "cold",
                "--ids", ",".join(cold_ids), "--out-csv", str(hm_cold),
                "--seconds-per-puzzle", "12", "--threads", "4", "--seed", "20001", "--quiet",
            ], capture_output=True, text=True, timeout=600)
            print(f"[horner_cold rc={r.returncode}] {r.stdout[-1200:]} {r.stderr[-400:]}", flush=True)
        except subprocess.TimeoutExpired:
            print("[horner_cold TIMEOUT]", flush=True)
        g = merge_cand("horner_cold", hm_cold, puzzles, best, wins)
        hm_warm = WORK / "horner_warm.csv"
        try:
            r = subprocess.run([
                str(hm_dir / "horner_mitm"), "--puzzles", puzzles_csv, "--mode", "warm",
                "--init-csv", str(cur_csv), "--ids", ",".join(warm_ids), "--out-csv", str(hm_warm),
                "--out-json", str(WORK / "horner_warm.json"),
                "--seconds-per-puzzle", "20", "--threads", "4", "--seed", "20002", "--quiet",
            ], capture_output=True, text=True, timeout=1200)
            print(f"[horner_warm rc={r.returncode}] {r.stdout[-1200:]} {r.stderr[-400:]}", flush=True)
        except subprocess.TimeoutExpired:
            print("[horner_warm TIMEOUT]", flush=True)
        g += merge_cand("horner_warm", hm_warm, puzzles, best, wins)
        stage_gains["horner_mitm"] = g
        save_csv(puzzles, best, cur_csv)
        save_csv(puzzles, best, out_csv)
    else:
        print(f"[horner_mitm BUILD FAIL] {rb.stderr[-800:]}", flush=True)
        stage_gains["horner_mitm"] = -1

    # Stage 3: struct_lns_v2
    sl_dir = cat / "cpp" / "struct_lns_v2"
    rb = subprocess.run(["make", "-j", "4", "struct_lns_v2", "CXXFLAGS=-O3 -std=c++20 -fopenmp -pthread"],
                        cwd=str(sl_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        sl_out = WORK / "struct_lns_v2.csv"
        try:
            r = subprocess.run([
                str(sl_dir / "struct_lns_v2"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
                "--ids", ",".join(lns_ids), "--out-csv", str(sl_out),
                "--out-stats", str(WORK / "struct_lns_v2.json"),
                "--seconds-per-puzzle", "25", "--threads", "4", "--seed", "20003", "--quiet",
            ], capture_output=True, text=True, timeout=1500)
            print(f"[struct_lns_v2 rc={r.returncode}] {r.stdout[-1500:]} {r.stderr[-400:]}", flush=True)
        except subprocess.TimeoutExpired:
            print("[struct_lns_v2 TIMEOUT]", flush=True)
        stage_gains["struct_lns_v2"] = merge_cand("struct_lns_v2", sl_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv)
        save_csv(puzzles, best, out_csv)
    else:
        print(f"[struct_lns_v2 BUILD FAIL] {rb.stderr[-800:]}", flush=True)
        stage_gains["struct_lns_v2"] = -1

    # Stage 4: triwalk_v10 memetic crossover with freshly generated horner_cold basins!
    tw_dir = cat / "cpp" / "triwalk_v10"
    rb = subprocess.run(["make", "-j", "4", "triwalk_v10", "CXXFLAGS=-O3 -std=c++20 -fopenmp -pthread"],
                        cwd=str(tw_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        mem_pools = ([str(hm_cold)] if hm_cold.exists() else []) + pool_csvs[:6]
        tw_out = WORK / "tw10_mem.csv"
        try:
            r = subprocess.run([
                str(tw_dir / "triwalk_v10"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
                "--pool-csvs", ",".join(mem_pools), "--ids", ",".join(tw_ids),
                "--out-csv", str(tw_out), "--seconds-per-puzzle", "45", "--threads", "4", "--seed", "20004",
            ], capture_output=True, text=True, timeout=1200)
            print(f"[triwalk_v10 rc={r.returncode}] {r.stdout[-1500:]} {r.stderr[-400:]}", flush=True)
        except subprocess.TimeoutExpired:
            print("[triwalk_v10 TIMEOUT]", flush=True)
        stage_gains["triwalk_v10_mem"] = merge_cand("triwalk_v10_mem", tw_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv)
        save_csv(puzzles, best, out_csv)
    else:
        print(f"[triwalk_v10 BUILD FAIL] {rb.stderr[-800:]}", flush=True)
        stage_gains["triwalk_v10_mem"] = -1

    shutil.rmtree(cat, ignore_errors=True)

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
