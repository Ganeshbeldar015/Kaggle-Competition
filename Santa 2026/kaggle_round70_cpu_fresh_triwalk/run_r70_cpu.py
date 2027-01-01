#!/usr/bin/env python3
"""Round 70 (CPU, 4 vCPUs, soniyapangatte): clean-room cpp/triwalk on top 40 fresh v47 basins.

Targets: 14 newest v47 movers + top 26 largest-drop v44 movers.
Uses attached soniyapangatte/santa2026-cataluna-mit dataset.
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

TARGET_IDS = ["scored_0004", "scored_0042", "scored_0088", "scored_0117", "scored_0317", "scored_0336", "scored_0481", "scored_0585", "scored_0662", "scored_0681", "scored_0797", "scored_0820", "scored_0850", "scored_0944", "scored_0531", "scored_0573", "scored_0764", "scored_0876", "scored_0345", "scored_0692", "scored_0964", "scored_0012", "scored_0037", "scored_0098", "scored_0375", "scored_0673", "scored_0795", "scored_0854", "scored_0054", "scored_0062", "scored_0140", "scored_0179", "scored_0411", "scored_0518", "scored_0689", "scored_0903", "scored_0915", "scored_0935", "scored_0108", "scored_0194"]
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
    print(f"[INIT] targets={len(TARGET_IDS)} init_sum={init_sum} cores={os.cpu_count()}", flush=True)

    init_csv = WORK / "init_r70.csv"
    write_csv(init_csv, cur, TARGET_IDS)
    ids_json = WORK / "ids_r70.json"
    ids_json.write_text(json.dumps(TARGET_IDS), encoding="utf-8")

    mk_hits = sorted(glob.glob("/kaggle/input/**/cpp/triwalk/Makefile", recursive=True))
    if not mk_hits:
        raise FileNotFoundError("cpp/triwalk/Makefile not found under /kaggle/input")
    src_root = Path(mk_hits[0]).parents[2]
    pkg_dst = WORK / "cataluna_pkg"
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst)
    shutil.copytree(src_root, pkg_dst)
    tw_dir = pkg_dst / "cpp" / "triwalk"

    t_b = time.time()
    r_build = subprocess.run(["make", "-C", str(tw_dir), "-j4"], capture_output=True, text=True)
    if r_build.returncode != 0:
        print("[BUILD ERR stdout]", r_build.stdout[-2000:], flush=True)
        print("[BUILD ERR stderr]", r_build.stderr[-3000:], flush=True)
        raise SystemExit(1)
    print(f"[BUILD] triwalk ok ({time.time()-t_b:.1f}s)", flush=True)

    out_dir = WORK / "triwalk_runs"
    out_dir.mkdir(exist_ok=True)
    out_csv = WORK / "triwalk_out.csv"
    cmd = [
        str(tw_dir / "triwalk"),
        "--puzzles", puz_csv,
        "--init", str(init_csv),
        "--ids", str(ids_json),
        "--seconds-per-puzzle", "35",
        "--threads", str(max(1, os.cpu_count() or 4)),
        "--seed", "70",
        "--soft-reg-cap", "50",
        "--out-dir", str(out_dir),
        "--out-csv", str(out_csv),
    ]
    print("[RUN]", " ".join(cmd), flush=True)
    t_r = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"[STAGE triwalk] rc={r.returncode} elapsed={time.time()-t_r:.1f}s", flush=True)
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
    write_csv(WORK / "wins_r70.csv", cur, TARGET_IDS)
    summary = {
        "engine": "round70_cpu_fresh_triwalk",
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
