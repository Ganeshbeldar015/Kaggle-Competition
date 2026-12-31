#!/usr/bin/env python3
"""Round 57: Fresh from-scratch global synthesis pilot (joint_beam_synth + d3_rolling_synth) on 12 stratified puzzles."""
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


def find_engine_dir(engine_name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/cpp/{engine_name}/Makefile", recursive=True))
    if not hits:
        hits = sorted(glob.glob(f"/kaggle/input/**/{engine_name}/Makefile", recursive=True))
    if not hits:
        raise FileNotFoundError(f"Could not locate {engine_name}/Makefile in /kaggle/input")
    return Path(hits[0]).parent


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


def build_engine(name: str) -> Path:
    src = find_engine_dir(name)
    dst = WORK / "build" / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    print(f"[BUILD] {name} from {src}", flush=True)
    cmd = ["make", "-j", "4", name, "CXXFLAGS=-O3 -std=c++20 -march=native -pthread -fopenmp"]
    r = subprocess.run(cmd, cwd=str(dst), capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[BUILD FAIL] {name} rc={r.returncode}\n{r.stderr[-1200:]}", flush=True)
        return Path()
    print(f"[BUILD OK] {name}", flush=True)
    return dst / name


def parse_csv_results(csv_path: Path, puzzles: dict, tag: str) -> dict:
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
                out[pid] = {"len": ln, "delta_vs_v37": ln - BENCH_V37[pid], "program": prog, "engine": tag}
            except Exception as e:
                print(f"[INVALID] {tag} {pid}: {e}", flush=True)
    return out


def main():
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)
    ids_csv = ",".join(TARGET_IDS)
    summary = {
        "target_ids": TARGET_IDS,
        "bench_v37": BENCH_V37,
        "bench_v37_sum": sum(BENCH_V37.values()),
        "engines": {},
        "wins": [],
        "elapsed_sec": 0.0,
    }
    best_by_id = {}

    # 1. joint_beam_synth (fresh from-scratch multi-target beam synthesis)
    jbs_bin = build_engine("joint_beam_synth")
    if jbs_bin.exists():
        jbs_csv = WORK / "jbs_out.csv"
        jbs_json = WORK / "jbs_out.json"
        t1 = time.time()
        cmd = [
            str(jbs_bin),
            "--puzzles", puzzles_csv,
            "--ids", ids_csv,
            "--mode", "both",
            "--beam-width", "32",
            "--active-cap", "44",
            "--max-steps", "520",
            "--seconds-per-puzzle", "40",
            "--threads", "4",
            "--seed", "57001",
            "--out-csv", str(jbs_csv),
            "--out-json", str(jbs_json),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=700)
        dt = round(time.time() - t1, 1)
        print(f"[JBS rc={r.returncode} dt={dt}s]\n{r.stdout}", flush=True)
        if r.stderr.strip():
            print(f"[JBS stderr]\n{r.stderr[-800:]}", flush=True)
        res = parse_csv_results(jbs_csv, puzzles, "joint_beam_synth")
        summary["engines"]["joint_beam_synth"] = {
            "rc": r.returncode,
            "elapsed_sec": dt,
            "solved": len(res),
            "sum_len": sum(v["len"] for v in res.values()) if len(res) == len(TARGET_IDS) else None,
            "per_puzzle": {k: {"len": v["len"], "delta_vs_v37": v["delta_vs_v37"]} for k, v in res.items()},
        }
        for pid, rec in res.items():
            if pid not in best_by_id or rec["len"] < best_by_id[pid]["len"]:
                best_by_id[pid] = rec

    # 2. d3_rolling_synth (fresh from-scratch D3 rolling MITM synthesis)
    d3_bin = build_engine("d3_rolling_synth")
    if d3_bin.exists():
        d3_csv = WORK / "d3rs_out.csv"
        d3_json = WORK / "d3rs_out.json"
        t2 = time.time()
        cmd = [
            str(d3_bin),
            "--puzzles", puzzles_csv,
            "--ids", ids_csv,
            "--seconds-per-puzzle", "40",
            "--threads", "4",
            "--seed", "57002",
            "--out-csv", str(d3_csv),
            "--out-json", str(d3_json),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=700)
        dt = round(time.time() - t2, 1)
        print(f"[D3RS rc={r.returncode} dt={dt}s]\n{r.stdout}", flush=True)
        if r.stderr.strip():
            print(f"[D3RS stderr]\n{r.stderr[-800:]}", flush=True)
        res = parse_csv_results(d3_csv, puzzles, "d3_rolling_synth")
        summary["engines"]["d3_rolling_synth"] = {
            "rc": r.returncode,
            "elapsed_sec": dt,
            "solved": len(res),
            "sum_len": sum(v["len"] for v in res.values()) if len(res) == len(TARGET_IDS) else None,
            "per_puzzle": {k: {"len": v["len"], "delta_vs_v37": v["delta_vs_v37"]} for k, v in res.items()},
        }
        for pid, rec in res.items():
            if pid not in best_by_id or rec["len"] < best_by_id[pid]["len"]:
                best_by_id[pid] = rec

    wins_path = WORK / "wins.jsonl"
    with open(wins_path, "w", encoding="utf-8") as wf:
        for pid in TARGET_IDS:
            rec = best_by_id.get(pid)
            if rec and rec["len"] < BENCH_V37[pid]:
                row = {"id": pid, "old_len": BENCH_V37[pid], "new_len": rec["len"], "gain": BENCH_V37[pid] - rec["len"], "engine": rec["engine"], "program": rec["program"]}
                wf.write(json.dumps(row) + "\n")
                summary["wins"].append({k: v for k, v in row.items() if k != "program"})

    summary["elapsed_sec"] = round(time.time() - T0, 1)
    with open(WORK / "summary.json", "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)
    print(f"[R57 DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
