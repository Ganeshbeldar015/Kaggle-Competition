#!/usr/bin/env python3
"""Round 67 (Tesla T4 GPU, sm_75): Fresh cold synthesis (cosynth_gpu + stamppool_gpu) on v44 (123,267).

Targets (12 puzzles, 2,499 ops in v44):
  - 6 top v44 movers (-248 leap): 0012, 0037, 0098, 0054, 0062, 0090
  - 6 hardest 60-bit puzzles:     0183, 0069, 0051, 0744, 0774, 0729
Stages:
  1. cosynth_gpu (cold + LNS, 10 GiB D3 Bloom, 90s/puz) — T6/T7A/T7B/T8 templates + exact div + shifted hubs
  2. stamppool_gpu (cold, 60s/puz, max-regs 48) — multi-restart stamp-basis + GPU pool harvesting
Strict arbitrary-precision Python verification before emitting wins_r67.csv & summary.json.
"""
import base64
import csv
import glob
import gzip
import json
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
    "scored_0012", "scored_0037", "scored_0098", "scored_0054", "scored_0062", "scored_0090",
    "scored_0183", "scored_0069", "scored_0051", "scored_0744", "scored_0774", "scored_0729",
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
    print("=== Round 67 GPU: cosynth_gpu (cold+LNS) + stamppool_gpu (cold) on v44 (123,267) ===", flush=True)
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
    ids_comma = ",".join(ALL_IDS)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists():
        shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    wins = []
    stage_gains = {}

    # Stage 1: cosynth_gpu (cold + LNS, 10 GiB D3 Bloom, 90s/puz)
    cs_dir = cat / "cuda" / "cosynth_gpu"
    rb = subprocess.run(["make", "-j", "4", "cosynth_gpu", "CUDA_ARCH=sm_75"],
                        cwd=str(cs_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        cs_out = WORK / "cosynth_out.csv"
        cs_cold = WORK / "cosynth_cold.csv"
        cs_lns = WORK / "cosynth_lns.csv"
        cmd = [
            str(cs_dir / "cosynth_gpu"),
            "--puzzles", puzzles_csv,
            "--ids", ids_comma,
            "--init-csv", str(cur_csv),
            "--out-csv", str(cs_out),
            "--out-cold-csv", str(cs_cold),
            "--out-lns-csv", str(cs_lns),
            "--stats-json", str(WORK / "cosynth_stats.json"),
            "--gpu", "0",
            "--bloom-mb", "10240",
            "--seconds-per-puzzle", "90",
            "--seed", "67001",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1600)
            print(f"[cosynth_gpu rc={r.returncode}]", flush=True)
            print(r.stdout[-3500:], flush=True)
            if r.stderr.strip():
                print("STDERR:", r.stderr[-800:], flush=True)
        except subprocess.TimeoutExpired:
            print("[cosynth_gpu TIMEOUT]", flush=True)
        g = merge_cand("cosynth_best", cs_out, puzzles, best, wins)
        g += merge_cand("cosynth_cold", cs_cold, puzzles, best, wins)
        g += merge_cand("cosynth_lns", cs_lns, puzzles, best, wins)
        stage_gains["cosynth_gpu"] = g
        save_subset_csv(ALL_IDS, best, cur_csv)
    else:
        print(f"[cosynth_gpu BUILD FAIL] {rb.stderr[-1200:]}", flush=True)
        stage_gains["cosynth_gpu"] = -1

    # Stage 2: stamppool_gpu (cold, 60s/puz, max-regs 48)
    sp_dir = cat / "cuda" / "stamppool_gpu"
    rb = subprocess.run(["make", "-j", "4", "stamppool_gpu", "CUDA_ARCH=sm_75"],
                        cwd=str(sp_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        sp_out = WORK / "stamppool_out.csv"
        cmd = [
            str(sp_dir / "stamppool_gpu"),
            "--puzzles", puzzles_csv,
            "--ids", ids_comma,
            "--gpu", "0",
            "--time-sec", "60",
            "--max-regs", "48",
            "--seed", "67002",
            "--out-csv", str(sp_out),
            "--stats-json", str(WORK / "stamppool_stats.json"),
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
            print(f"[stamppool_gpu rc={r.returncode}]", flush=True)
            print(r.stdout[-3500:], flush=True)
            if r.stderr.strip():
                print("STDERR:", r.stderr[-800:], flush=True)
        except subprocess.TimeoutExpired:
            print("[stamppool_gpu TIMEOUT]", flush=True)
        stage_gains["stamppool_gpu"] = merge_cand("stamppool_gpu", sp_out, puzzles, best, wins)
    else:
        print(f"[stamppool_gpu BUILD FAIL] {rb.stderr[-1200:]}", flush=True)
        stage_gains["stamppool_gpu"] = -1

    final_sum = sum(len(best[p]) for p in ALL_IDS)
    total_saved = init_sum - final_sum
    save_subset_csv(ALL_IDS, best, WORK / "wins_r67.csv")
    summary = {
        "engine": "round67_gpu_cosynth_stamp",
        "elapsed_sec": round(time.time() - T0, 1),
        "puzzles": len(ALL_IDS),
        "init_sum": init_sum,
        "final_sum": final_sum,
        "total_saved": total_saved,
        "stage_gains": stage_gains,
        "wins": wins,
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[R67 GPU DONE]", json.dumps(summary), flush=True)

    if cat.exists():
        shutil.rmtree(cat, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
