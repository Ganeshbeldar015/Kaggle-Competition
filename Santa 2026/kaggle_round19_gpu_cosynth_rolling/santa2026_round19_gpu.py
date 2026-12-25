#!/usr/bin/env python3
"""
Santa 2026 Round 19 (Tesla T4 GPU, sm_75): UNTESTED Cold-Lineage & Joint-Synthesis Engines
  1. cosynth_gpu (10 GiB Bloom D3*D3 + shifted hubs + cold evolutionary bank + multi-target LNS k=1..4)
  2. rolling_synth_v4 (10 GiB Bloom 7-op D3+/-D3 + 8-op D4+/-D3, 55% cold / 45% warm-prefix)
  3. hcub_slp_gpu (multi-target joint Hcub/Boyar-Peralta SLP on GPU)
Strict arbitrary-precision Python replay before saving /kaggle/working/submission.csv.
Cleans up /kaggle/working/cat at the end so outputs download in seconds.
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
    print("=== Santa 2026 Round 19: cosynth_gpu + rolling_synth_v4 + hcub_slp_gpu ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    best = {}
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
        except Exception:
            pass

    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    cur_csv = WORK / "current.csv"
    out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, cur_csv)
    save_csv(puzzles, best, out_csv)

    def write_ids(name: str, ids: list) -> str:
        p = WORK / name
        p.write_text("\n".join(ids) + "\n", encoding="utf-8")
        return str(p)

    # Target mix: hardest 60-bit (ops/T >= 7) + highest-cost mid2 (ops/T 5.5..7.0)
    hard_ids = sorted([p for p in puzzles if len(best[p]) / len(puzzles[p]["targets"]) >= 7.0],
                      key=lambda p: -len(best[p]))
    mid2_ids = sorted([p for p in puzzles if 5.5 <= len(best[p]) / len(puzzles[p]["targets"]) < 7.0],
                      key=lambda p: -len(best[p]))
    cosynth_ids = hard_ids[:16] + mid2_ids[:14]
    rolling_ids = hard_ids[:10] + mid2_ids[:10]
    hcub_ids = hard_ids[:12] + mid2_ids[:12]
    cosynth_ids_f = write_ids("ids_cosynth.txt", cosynth_ids)
    rolling_ids_f = write_ids("ids_rolling.txt", rolling_ids)
    hcub_ids_f = write_ids("ids_hcub.txt", hcub_ids)
    print(f"[STAGE 0] IN={tot_in} hard={len(hard_ids)} mid2={len(mid2_ids)} targets={len(cosynth_ids)}/{len(rolling_ids)}/{len(hcub_ids)}", flush=True)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists():
        shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    wins = []
    stage_gains = {}

    # Stage 1: cosynth_gpu (cold evolutionary bank + D3*D3 Bloom + multi-target LNS k=1..4)
    cs_dir = cat / "cuda" / "cosynth_gpu"
    rb = subprocess.run(["make", "-j", "4", "cosynth_gpu", "CUDA_ARCH=sm_75"],
                        cwd=str(cs_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        cs_out = WORK / "cosynth_out.csv"
        cs_cold = WORK / "cosynth_cold.csv"
        cs_lns = WORK / "cosynth_lns.csv"
        cmd = [
            str(cs_dir / "cosynth_gpu"), "--puzzles", puzzles_csv, "--init-csv", str(cur_csv),
            "--ids", cosynth_ids_f, "--out-csv", str(cs_out),
            "--out-cold-csv", str(cs_cold), "--out-lns-csv", str(cs_lns),
            "--stats-json", str(WORK / "cosynth_stats.json"),
            "--gpu", "0", "--bloom-mb", "10240", "--seconds-per-puzzle", "70", "--seed", "19001",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=2700)
            print(f"[cosynth_gpu rc={r.returncode}]", flush=True)
            print(r.stdout[-2500:], flush=True)
            if r.stderr.strip():
                print("STDERR:", r.stderr[-800:], flush=True)
        except subprocess.TimeoutExpired:
            print("[cosynth_gpu TIMEOUT]", flush=True)
        g = merge_cand("cosynth_gpu", cs_out, puzzles, best, wins)
        g += merge_cand("cosynth_cold", cs_cold, puzzles, best, wins)
        g += merge_cand("cosynth_lns", cs_lns, puzzles, best, wins)
        stage_gains["cosynth_gpu"] = g
        save_csv(puzzles, best, cur_csv)
        save_csv(puzzles, best, out_csv)
    else:
        print(f"[cosynth_gpu BUILD FAIL] {rb.stderr[-1000:]}", flush=True)
        stage_gains["cosynth_gpu"] = -1

    # Stage 2: rolling_synth_v4 (7-op D3+/-D3 + 8-op D4+/-D3, 55% cold / 45% warm-prefix)
    rs_dir = cat / "cuda" / "rolling_synth_v4"
    rb = subprocess.run(["make", "-j", "4", "rolling_synth_v4", "CUDA_ARCH=sm_75"],
                        cwd=str(rs_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        rs_out = WORK / "rolling_out.csv"
        rs_cold = WORK / "rolling_cold.csv"
        cmd = [
            str(rs_dir / "rolling_synth_v4"), "--puzzles", puzzles_csv, "--init-csv", str(cur_csv),
            "--ids", rolling_ids_f, "--warm-fraction", "0.45",
            "--out-csv", str(rs_out), "--out-cold-csv", str(rs_cold),
            "--bench-json", str(WORK / "rolling_stats.json"),
            "--gpu", "0", "--bloom-mb", "10240", "--seconds-per-puzzle", "90", "--seed", "19002",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=2400)
            print(f"[rolling_synth_v4 rc={r.returncode}]", flush=True)
            print(r.stdout[-2500:], flush=True)
            if r.stderr.strip():
                print("STDERR:", r.stderr[-800:], flush=True)
        except subprocess.TimeoutExpired:
            print("[rolling_synth_v4 TIMEOUT]", flush=True)
        g = merge_cand("rolling_v4", rs_out, puzzles, best, wins)
        g += merge_cand("rolling_v4_cold", rs_cold, puzzles, best, wins)
        stage_gains["rolling_synth_v4"] = g
        save_csv(puzzles, best, cur_csv)
        save_csv(puzzles, best, out_csv)
    else:
        print(f"[rolling_synth_v4 BUILD FAIL] {rb.stderr[-1000:]}", flush=True)
        stage_gains["rolling_synth_v4"] = -1

    # Stage 3: hcub_slp_gpu (multi-target joint Hcub/Boyar-Peralta SLP on GPU)
    hc_dir = cat / "cuda" / "hcub_slp_gpu"
    rb = subprocess.run(["make", "-j", "4", "hcub_slp_gpu", "CUDA_ARCH=sm_75"],
                        cwd=str(hc_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        hc_out = WORK / "hcub_out.csv"
        cmd = [
            str(hc_dir / "hcub_slp_gpu"), "--puzzles", puzzles_csv, "--init-csv", str(cur_csv),
            "--ids", hcub_ids_f, "--gpu", "0", "--time-sec", "35",
            "--out-csv", str(hc_out), "--stats-json", str(WORK / "hcub_stats.json"), "--seed", "19003",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1400)
            print(f"[hcub_slp_gpu rc={r.returncode}]", flush=True)
            print(r.stdout[-2500:], flush=True)
            if r.stderr.strip():
                print("STDERR:", r.stderr[-800:], flush=True)
        except subprocess.TimeoutExpired:
            print("[hcub_slp_gpu TIMEOUT]", flush=True)
        stage_gains["hcub_slp_gpu"] = merge_cand("hcub_slp_gpu", hc_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv)
        save_csv(puzzles, best, out_csv)
    else:
        print(f"[hcub_slp_gpu BUILD FAIL] {rb.stderr[-1000:]}", flush=True)
        stage_gains["hcub_slp_gpu"] = -1

    # Clean up source tree so kaggle kernels output pulls in seconds!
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
