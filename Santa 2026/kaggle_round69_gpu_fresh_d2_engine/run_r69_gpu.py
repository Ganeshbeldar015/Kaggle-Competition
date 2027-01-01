#!/usr/bin/env python3
"""Round 69 (Tesla T4 GPU, sm_75, soniyapangatte): cuda/d2_engine on top 30 fresh v47 basins.

Targets: 14 newest v47 movers + top 16 largest-drop v44 movers.
Uses attached soniyapangatte/santa2026-cataluna-mit dataset.
Full D2/D3-lite + 7_REM_MITM + 7_QUOT_SPLIT + 7_D2_QNUDGE + JOINT_HUB + shifted Pollard-Rho
+ order-preserving splice scheduler, 6144 MiB Bloom, 40s/puzzle.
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

TARGET_IDS = ["scored_0004", "scored_0042", "scored_0088", "scored_0117", "scored_0317", "scored_0336", "scored_0481", "scored_0585", "scored_0662", "scored_0681", "scored_0797", "scored_0820", "scored_0850", "scored_0944", "scored_0531", "scored_0573", "scored_0764", "scored_0876", "scored_0345", "scored_0692", "scored_0964", "scored_0012", "scored_0037", "scored_0098", "scored_0375", "scored_0673", "scored_0795", "scored_0854", "scored_0054", "scored_0062"]
INIT_B64 = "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"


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
        if v <= 0 or v > limit:
            raise ValueError("range")
        regs[d] = v
        seen.add(v)
    if not puz["target_set"].issubset(seen):
        raise ValueError("missing targets")
    return len(prog)


def write_csv(path: Path, progs: dict, ids):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            w.writerow([pid, json.dumps(progs[pid], separators=(",", ":"))])


def main():
    puz_csv = find_file("puzzles.csv")
    puz_map = load_puzzles(puz_csv, set(TARGET_IDS))
    cur = json.loads(gzip.decompress(base64.b64decode(INIT_B64)).decode())
    init_sum = sum(verify_program(puz_map[k], cur[k]) for k in TARGET_IDS)
    print(f"[INIT] targets={len(TARGET_IDS)} init_sum={init_sum}", flush=True)

    init_csv = WORK / "init_r69.csv"
    write_csv(init_csv, cur, TARGET_IDS)
    ids_json = WORK / "ids_r69.json"
    ids_json.write_text(json.dumps(TARGET_IDS), encoding="utf-8")

    mk_hits = sorted(glob.glob("/kaggle/input/**/cuda/d2_engine/Makefile", recursive=True))
    if not mk_hits:
        raise FileNotFoundError("cuda/d2_engine/Makefile not found under /kaggle/input")
    src_root = Path(mk_hits[0]).parents[2]
    pkg_dst = WORK / "cataluna_pkg"
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst)
    shutil.copytree(src_root, pkg_dst)
    d2_dir = pkg_dst / "cuda" / "d2_engine"

    t_b = time.time()
    r_build = subprocess.run(["make", "-C", str(d2_dir), "-j4", "d2_engine"], capture_output=True, text=True)
    if r_build.returncode != 0:
        print("[BUILD ERR stdout]", r_build.stdout[-2000:], flush=True)
        print("[BUILD ERR stderr]", r_build.stderr[-3000:], flush=True)
        raise SystemExit(1)
    print(f"[BUILD] d2_engine ok ({time.time()-t_b:.1f}s)", flush=True)

    gpu_info = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print("[GPU]", gpu_info.stdout.strip(), flush=True)
    n_gpus = max(1, len([ln for ln in gpu_info.stdout.splitlines() if ln.strip()]))

    out_dir = WORK / "d2_out"
    out_csv = WORK / "d2_out.csv"
    bench_json = WORK / "d2_bench.json"
    cmd = [
        str(d2_dir / "d2_engine"),
        "--puzzles", puz_csv,
        "--init", str(init_csv),
        "--ids", str(ids_json),
        "--out-dir", str(out_dir),
        "--out-csv", str(out_csv),
        "--bench-json", str(bench_json),
        "--gpus", str(n_gpus),
        "--bloom-mb", "6144",
        "--seconds-per-puzzle", "40.0",
        "--seed", "69",
        "--verbose",
    ]
    print("[RUN]", " ".join(cmd), flush=True)
    t_r = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"[STAGE d2_engine] rc={r.returncode} elapsed={time.time()-t_r:.1f}s", flush=True)
    print(r.stdout[-3000:], flush=True)
    if r.returncode != 0:
        print(r.stderr[-2000:], flush=True)

    wins = []
    saved = 0
    if out_csv.exists():
        with open(out_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pid = row["id"]
                if pid not in puz_map:
                    continue
                try:
                    prog = json.loads(row["program"])
                    L = verify_program(puz_map[pid], prog)
                except Exception as exc:
                    print(f"[BAD] {pid}: {exc}", flush=True)
                    continue
                old = len(cur[pid])
                if L < old:
                    cur[pid] = prog
                    saved += old - L
                    wins.append({"id": pid, "old": old, "new": L, "saved": old - L})
                    print(f"[WIN] {pid}: {old} -> {L} (-{old - L})", flush=True)

    final_sum = sum(verify_program(puz_map[k], cur[k]) for k in TARGET_IDS)
    write_csv(WORK / "wins_r69.csv", cur, TARGET_IDS)
    summary = {
        "engine": "round69_gpu_fresh_d2_engine",
        "gpus": n_gpus,
        "elapsed_sec": round(time.time() - T0, 1),
        "puzzles": len(TARGET_IDS),
        "init_sum": init_sum,
        "final_sum": final_sum,
        "total_saved": init_sum - final_sum,
        "wins": wins,
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[SUMMARY]", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
