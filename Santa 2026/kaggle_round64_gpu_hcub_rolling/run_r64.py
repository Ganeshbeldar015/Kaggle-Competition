#!/usr/bin/env python3
"""Round 64 (Tesla T4 GPU, sm_75): hcub_slp_gpu + rolling_synth_v4 on v40 (123,515) frontier targets.

Targets (16 puzzles, 3,411 ops in v40):
  - 7 recent movers (v38/v40): 0441, 0621, 0853, 0508, 0587, 0622, 0836
  - 9 top high-slack 60-bit:   0183, 0069, 0051, 0744, 0774, 0729, 0450, 0405, 0321
Stages:
  1. hcub_slp_gpu (45s/puz, all 16) — multi-target joint Hcub/Boyar-Peralta SLP + reg relief
  2. rolling_synth_v4 (60s/puz, 10 GiB Bloom, 50% warm-prefix, 10 puzzles) — 7-op D3+/-D3 + 8-op D4+/-D3
Strict arbitrary-precision Python verification before emitting wins_r64.csv & summary.json.
"""
import base64
import csv
import glob
import gzip
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

INIT_B64 = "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"

ALL_IDS = [
    "scored_0441", "scored_0621", "scored_0853",
    "scored_0508", "scored_0587", "scored_0622", "scored_0836",
    "scored_0183", "scored_0069", "scored_0051", "scored_0744", "scored_0774",
    "scored_0729", "scored_0450", "scored_0405", "scored_0321",
]
ROLL_IDS = [
    "scored_0441", "scored_0621", "scored_0853",
    "scored_0183", "scored_0069", "scored_0051", "scored_0744", "scored_0774",
    "scored_0729", "scored_0450",
]


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def load_puzzles(path: str, want: set) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in want:
                continue
            st = [int(x) for x in json.loads(row["starting_values"])]
            tg = [int(x) for x in json.loads(row["targets"])]
            out[pid] = {
                "id": pid,
                "starts": st,
                "targets": tg,
                "target_set": frozenset(tg),
                "limit": int(row["value_limit"]),
                "regs": int(row["registers"]),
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
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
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


def save_subset_csv(ids: list, best: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072:
                raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])


def merge_cand(tag: str, cand_csv: Path, puzzles: dict, best: dict, wins: list) -> int:
    if not cand_csv.exists():
        print(f"  [{tag}] missing {cand_csv.name}", flush=True)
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
            except Exception as exc:
                print(f"  [{tag}] invalid {pid}: {exc}", flush=True)
                continue
            cnt += 1
            if L < len(best[pid]):
                d = len(best[pid]) - L
                gain += d
                wins.append({"stage": tag, "id": pid, "old": len(best[pid]), "new": L, "saved": d})
                print(f"  *** WIN [{tag}] {pid}: {len(best[pid])} -> {L} (-{d}) ***", flush=True)
                best[pid] = pr
    print(f"  [{tag}] verified={cnt} gain={gain}", flush=True)
    return gain


def main() -> int:
    print("=== Round 64: hcub_slp_gpu + rolling_synth_v4 on v40 (123,515) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv, set(ALL_IDS))
    assert len(puzzles) == len(ALL_IDS)

    raw_map = json.loads(gzip.decompress(base64.b64decode(INIT_B64)).decode("utf-8"))
    best = {}
    for pid in ALL_IDS:
        pr = json.loads(raw_map[pid])
        verify_program(puzzles[pid], pr)
        best[pid] = pr
    init_sum = sum(len(best[p]) for p in ALL_IDS)
    print(f"[INIT] loaded={len(best)} init_sum={init_sum}", flush=True)

    cur_csv = WORK / "current.csv"
    save_subset_csv(ALL_IDS, best, cur_csv)
    ids_all_f = WORK / "ids_all.txt"
    ids_all_f.write_text("\n".join(ALL_IDS) + "\n", encoding="utf-8")
    ids_roll_f = WORK / "ids_roll.txt"
    ids_roll_f.write_text("\n".join(ROLL_IDS) + "\n", encoding="utf-8")

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists():
        shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    wins = []
    stage_gains = {}

    # Stage 1: hcub_slp_gpu
    hc_dir = cat / "cuda" / "hcub_slp_gpu"
    rb = subprocess.run(["make", "-j", "4", "hcub_slp_gpu", "CUDA_ARCH=sm_75"],
                        cwd=str(hc_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        hc_out = WORK / "hcub_out.csv"
        cmd = [
            str(hc_dir / "hcub_slp_gpu"),
            "--puzzles", puzzles_csv,
            "--init-csv", str(cur_csv),
            "--ids", str(ids_all_f),
            "--gpu", "0",
            "--time-sec", "45",
            "--out-csv", str(hc_out),
            "--stats-json", str(WORK / "hcub_stats.json"),
            "--seed", "64001",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
            print(f"[hcub_slp_gpu rc={r.returncode}]", flush=True)
            print(r.stdout[-3000:], flush=True)
            if r.stderr.strip():
                print("STDERR:", r.stderr[-800:], flush=True)
        except subprocess.TimeoutExpired:
            print("[hcub_slp_gpu TIMEOUT]", flush=True)
        stage_gains["hcub_slp_gpu"] = merge_cand("hcub_slp_gpu", hc_out, puzzles, best, wins)
        save_subset_csv(ALL_IDS, best, cur_csv)
    else:
        print(f"[hcub_slp_gpu BUILD FAIL] {rb.stderr[-1200:]}", flush=True)
        stage_gains["hcub_slp_gpu"] = -1

    # Stage 2: rolling_synth_v4
    rs_dir = cat / "cuda" / "rolling_synth_v4"
    rb = subprocess.run(["make", "-j", "4", "rolling_synth_v4", "CUDA_ARCH=sm_75"],
                        cwd=str(rs_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        rs_out = WORK / "rolling_out.csv"
        rs_cold = WORK / "rolling_cold.csv"
        cmd = [
            str(rs_dir / "rolling_synth_v4"),
            "--puzzles", puzzles_csv,
            "--init-csv", str(cur_csv),
            "--ids", str(ids_roll_f),
            "--warm-fraction", "0.50",
            "--out-csv", str(rs_out),
            "--out-cold-csv", str(rs_cold),
            "--bench-json", str(WORK / "rolling_stats.json"),
            "--gpu", "0",
            "--bloom-mb", "10240",
            "--seconds-per-puzzle", "60",
            "--seed", "64002",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
            print(f"[rolling_synth_v4 rc={r.returncode}]", flush=True)
            print(r.stdout[-3000:], flush=True)
            if r.stderr.strip():
                print("STDERR:", r.stderr[-800:], flush=True)
        except subprocess.TimeoutExpired:
            print("[rolling_synth_v4 TIMEOUT]", flush=True)
        g = merge_cand("rolling_v4", rs_out, puzzles, best, wins)
        g += merge_cand("rolling_v4_cold", rs_cold, puzzles, best, wins)
        stage_gains["rolling_synth_v4"] = g
    else:
        print(f"[rolling_synth_v4 BUILD FAIL] {rb.stderr[-1200:]}", flush=True)
        stage_gains["rolling_synth_v4"] = -1

    final_sum = sum(len(best[p]) for p in ALL_IDS)
    total_saved = init_sum - final_sum
    save_subset_csv(ALL_IDS, best, WORK / "wins_r64.csv")
    summary = {
        "engine": "round64_hcub_rolling_v4",
        "elapsed_sec": round(time.time() - T0, 1),
        "puzzles": len(ALL_IDS),
        "init_sum": init_sum,
        "final_sum": final_sum,
        "total_saved": total_saved,
        "stage_gains": stage_gains,
        "wins": wins,
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[R64 DONE]", json.dumps(summary), flush=True)

    # Clean up copied source tree so output download is tiny and fast
    if cat.exists():
        shutil.rmtree(cat, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
