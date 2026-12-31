#!/usr/bin/env python3
"""Round 58: Unused CUDA engine gpu_synth_v2 fresh from-scratch pilot on 12 stratified puzzles (T4 GPU)."""
import csv
import glob
import json
import shutil
import subprocess
import time
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

BENCH_V37 = {
    "scored_0098": 171,
    "scored_0108": 171,
    "scored_0601": 106,
    "scored_0732": 106,
    "scored_1000": 218,
    "scored_0865": 217,
    "scored_0517": 128,
    "scored_0653": 128,
    "scored_0183": 264,
    "scored_0218": 260,
    "scored_0160": 166,
    "scored_0864": 166,
}
TARGET_IDS = list(BENCH_V37.keys())


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def find_cataluna_root() -> Path:
    hits = sorted(glob.glob("/kaggle/input/**/cuda/gpu_synth_v2/Makefile", recursive=True))
    if not hits:
        raise FileNotFoundError("Could not locate cuda/gpu_synth_v2/Makefile in /kaggle/input")
    return Path(hits[0]).parent.parent.parent


def load_puzzles(path: str) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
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


def detect_sm() -> str:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print(f"[GPU] {r.stdout.strip()}", flush=True)
    if "7.5" in r.stdout:
        return "sm_75"
    if "6.0" in r.stdout:
        return "sm_60"
    if "8.0" in r.stdout:
        return "sm_80"
    if "8.9" in r.stdout:
        return "sm_89"
    return "sm_75"


def main():
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)
    cat_root = find_cataluna_root()
    sm = detect_sm()

    # Preserve relative include layout: cpp/include, cpp/scheduler, cuda/gpu_synth_v2
    build_root = WORK / "cat_build"
    if build_root.exists():
        shutil.rmtree(build_root)
    for rel in ["cpp/include", "cpp/scheduler", "cuda/gpu_synth_v2"]:
        shutil.copytree(cat_root / rel, build_root / rel)

    eng_dir = build_root / "cuda" / "gpu_synth_v2"
    print(f"[BUILD] gpu_synth_v2 CUDA_ARCH={sm}", flush=True)
    rb = subprocess.run(["make", "-j", "4", "gpu_synth_v2", f"CUDA_ARCH={sm}"], cwd=str(eng_dir), capture_output=True, text=True)
    if rb.returncode != 0:
        print(f"[BUILD FAIL] rc={rb.returncode}\n{rb.stdout[-1000:]}\n{rb.stderr[-1500:]}", flush=True)
        return
    print("[BUILD OK] gpu_synth_v2", flush=True)

    out_csv = WORK / "gpu_synth_v2_out.csv"
    bench_json = WORK / "gpu_synth_v2_bench.json"
    elites_dir = WORK / "elites"
    elites_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(eng_dir / "gpu_synth_v2"),
        "--puzzles", puzzles_csv,
        "--ids", ",".join(TARGET_IDS),
        "--seconds-per-puzzle", "60",
        "--bloom-mb", "6144",
        "--top-k", "3",
        "--seed", "58001",
        "--out-csv", str(out_csv),
        "--emit-elites-dir", str(elites_dir),
        "--bench-json", str(bench_json),
        "--verbose",
    ]
    t1 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    dt = round(time.time() - t1, 1)
    print(f"[RUN rc={r.returncode} dt={dt}s]\n{r.stdout[-3500:]}", flush=True)
    if r.stderr.strip():
        print(f"[STDERR]\n{r.stderr[-1000:]}", flush=True)

    per_puzzle = {}
    wins = []
    if out_csv.exists():
        with open(out_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pid = row["id"]
                if pid not in BENCH_V37:
                    continue
                try:
                    prog = json.loads(row["program"])
                    ln = verify_program(puzzles[pid], prog)
                    delta = ln - BENCH_V37[pid]
                    per_puzzle[pid] = {"len": ln, "v37": BENCH_V37[pid], "delta": delta}
                    if delta < 0:
                        wins.append({"id": pid, "old_len": BENCH_V37[pid], "new_len": ln, "gain": -delta, "program": prog})
                except Exception as e:
                    per_puzzle[pid] = {"error": str(e)}

    if wins:
        with open(WORK / "wins.jsonl", "w", encoding="utf-8") as wf:
            for w in wins:
                wf.write(json.dumps(w) + "\n")

    summary = {
        "engine": "gpu_synth_v2",
        "cuda_arch": sm,
        "elapsed_sec": round(time.time() - T0, 1),
        "bench_v37_sum": sum(BENCH_V37.values()),
        "solved": sum(1 for v in per_puzzle.values() if "len" in v),
        "sum_len": sum(v["len"] for v in per_puzzle.values() if "len" in v) if len(per_puzzle) == len(TARGET_IDS) and all("len" in v for v in per_puzzle.values()) else None,
        "per_puzzle": per_puzzle,
        "wins": [{k: v for k, v in w.items() if k != "program"} for w in wins],
    }
    with open(WORK / "summary.json", "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)
    print(f"[R58 DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
