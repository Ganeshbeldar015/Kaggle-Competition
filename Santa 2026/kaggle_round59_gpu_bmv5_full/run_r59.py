#!/usr/bin/env python3
"""Round 59: FULL-mode bilinear_mitm_v5 (NO --lean: windowed-d3 + K8 + K9 + K10 ON)
Two arms on 12 stratified puzzles (T4 GPU):
  Arm A: warm-start from submission_merge_v37.csv (123,523 frontier)
  Arm B: warm-start from fresh out_round58 gpu_synth_v2 cold basins (elite_0.csv)
"""
import base64
import csv
import glob
import json
import shutil
import subprocess
import time
import zlib
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

BENCH_V37 = {
    "scored_0098": 171, "scored_0108": 171, "scored_0601": 106, "scored_0732": 106,
    "scored_1000": 218, "scored_0865": 217, "scored_0517": 128, "scored_0653": 128,
    "scored_0183": 264, "scored_0218": 260, "scored_0160": 166, "scored_0864": 166,
}
TARGET_IDS = list(BENCH_V37.keys())

V37_B64 = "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"
R58_B64 = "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"


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def find_cataluna_root() -> Path:
    hits = sorted(glob.glob("/kaggle/input/**/cuda/bilinear_mitm_v5/Makefile", recursive=True))
    if not hits:
        raise FileNotFoundError("Could not locate cuda/bilinear_mitm_v5/Makefile")
    return Path(hits[0]).parent.parent.parent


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


def detect_sm() -> str:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print(f"[GPU] {r.stdout.strip()}", flush=True)
    if "6.0" in r.stdout: return "sm_60"
    if "8.0" in r.stdout: return "sm_80"
    if "8.9" in r.stdout: return "sm_89"
    return "sm_75"


def parse_csv(csv_path: Path, puzzles: dict, tag: str) -> dict:
    out = {}
    if not csv_path.exists():
        return out
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in BENCH_V37:
                continue
            try:
                prog = json.loads(row["program"])
                ln = verify_program(puzzles[pid], prog)
                out[pid] = {"len": ln, "delta": ln - BENCH_V37[pid], "program": prog, "arm": tag}
            except Exception as e:
                print(f"[INVALID] {tag} {pid}: {e}", flush=True)
    return out


def main():
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)
    cat_root = find_cataluna_root()
    sm = detect_sm()

    warm_v37 = WORK / "warm_v37.csv"
    warm_r58 = WORK / "warm_r58.csv"
    warm_v37.write_bytes(zlib.decompress(base64.b64decode(V37_B64)))
    warm_r58.write_bytes(zlib.decompress(base64.b64decode(R58_B64)))

    build_root = WORK / "cat_build"
    if build_root.exists():
        shutil.rmtree(build_root)
    for rel in ["cpp/include", "cpp/scheduler", "cuda/bilinear_mitm_v5"]:
        shutil.copytree(cat_root / rel, build_root / rel)

    eng_dir = build_root / "cuda" / "bilinear_mitm_v5"
    print(f"[BUILD] bilinear_mitm_v5 CUDA_ARCH={sm}", flush=True)
    rb = subprocess.run(["make", "-j", "4", "bilinear_mitm_v5", f"CUDA_ARCH={sm}"], cwd=str(eng_dir), capture_output=True, text=True)
    if rb.returncode != 0:
        print(f"[BUILD FAIL] rc={rb.returncode}\n{rb.stderr[-1500:]}", flush=True)
        return
    print("[BUILD OK] bilinear_mitm_v5", flush=True)

    summary = {
        "engine": "bilinear_mitm_v5_full",
        "cuda_arch": sm,
        "bench_v37_sum": sum(BENCH_V37.values()),
        "arms": {},
        "wins": [],
        "elapsed_sec": 0.0,
    }
    best_by_id = {}

    for arm_name, warm_path, secs, seed in [
        ("armA_v37_full", warm_v37, 45, 59001),
        ("armB_r58_cold_full", warm_r58, 45, 59002),
    ]:
        out_csv = WORK / f"{arm_name}.csv"
        bench_json = WORK / f"{arm_name}_bench.json"
        cmd = [
            str(eng_dir / "bilinear_mitm_v5"),
            "--puzzles", puzzles_csv,
            "--warm-start", str(warm_path),
            "--warm-only",
            "--ids", ",".join(TARGET_IDS),
            "--seconds-per-puzzle", str(secs),
            "--bloom-mb", "10240",
            "--seed", str(seed),
            "--out-csv", str(out_csv),
            "--bench-json", str(bench_json),
            "--verbose",
        ]
        t1 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        dt = round(time.time() - t1, 1)
        print(f"[{arm_name} rc={r.returncode} dt={dt}s]\n{r.stdout[-3000:]}", flush=True)
        if r.stderr.strip():
            print(f"[{arm_name} stderr]\n{r.stderr[-1000:]}", flush=True)
        res = parse_csv(out_csv, puzzles, arm_name)
        summary["arms"][arm_name] = {
            "rc": r.returncode,
            "elapsed_sec": dt,
            "solved": len(res),
            "sum_len": sum(v["len"] for v in res.values()) if len(res) == len(TARGET_IDS) else None,
            "per_puzzle": {k: {"len": v["len"], "delta": v["delta"]} for k, v in res.items()},
        }
        for pid, rec in res.items():
            if pid not in best_by_id or rec["len"] < best_by_id[pid]["len"]:
                best_by_id[pid] = rec

    with open(WORK / "wins.jsonl", "w", encoding="utf-8") as wf:
        for pid in TARGET_IDS:
            rec = best_by_id.get(pid)
            if rec and rec["len"] < BENCH_V37[pid]:
                row = {"id": pid, "old_len": BENCH_V37[pid], "new_len": rec["len"], "gain": BENCH_V37[pid] - rec["len"], "arm": rec["arm"], "program": rec["program"]}
                wf.write(json.dumps(row) + "\n")
                summary["wins"].append({k: v for k, v in row.items() if k != "program"})

    summary["elapsed_sec"] = round(time.time() - T0, 1)
    with open(WORK / "summary.json", "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)
    print(f"[R59 DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
