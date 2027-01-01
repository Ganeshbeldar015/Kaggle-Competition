"""Generate Round 72 GPU (cuda/d2_engine, top 150 non-fresh) and Round 73 CPU (cpp/triwalk, top 120 non-fresh) on v48."""

from __future__ import annotations

import base64
import csv
import gzip
import json
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
ROOT = Path(__file__).resolve().parent.parent


def load_csv(path: Path) -> dict[str, list]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return {r[0]: json.loads(r[1]) for r in rows[1:] if len(r) >= 2}


def main() -> int:
    v40 = load_csv(ROOT / "submissions/submission_merge_v40.csv")
    v48 = load_csv(ROOT / "submissions/submission_merge_v48.csv")
    puz_nt = {}
    with open(ROOT / "data/puzzles.csv", "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            puz_nt[r["id"]] = len(json.loads(r["targets"]))

    fresh_set = {k for k in v48 if len(v48[k]) < len(v40[k])}
    non_fresh = [
        (len(v48[k]) / max(1, puz_nt[k]), len(v48[k]), k)
        for k in v48
        if k not in fresh_set and len(v48[k]) >= 120
    ]
    non_fresh.sort(reverse=True)
    r72_ids = [k for _, _, k in non_fresh[:150]]
    r73_ids = [k for _, _, k in non_fresh[:120]]
    print(f"fresh_excluded={len(fresh_set)} r72={len(r72_ids)} (sum={sum(len(v48[k]) for k in r72_ids)}) r73={len(r73_ids)} (sum={sum(len(v48[k]) for k in r73_ids)})")
    print(f"top5: {non_fresh[:5]}")

    def make_init_b64(ids: list[str]) -> str:
        m = {k: v48[k] for k in ids}
        return base64.b64encode(gzip.compress(json.dumps(m, separators=(",", ":")).encode("utf-8"))).decode("ascii")

    # Round 72 GPU
    r72_dir = ROOT / "kaggle_round72_gpu_top150_d2"
    r72_dir.mkdir(exist_ok=True)
    (r72_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": "soniyapangatte/santa-2026-round72-gpu-top150-d2",
        "title": "santa-2026-round72-gpu-top150-d2",
        "code_file": "run_r72_gpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": ["soniyapangatte/santa2026-cataluna-mit"],
        "competition_sources": ["santa-2026"],
        "kernel_sources": [],
    }, indent=2) + "\n", encoding="utf-8")

    r72_tpl = r'''#!/usr/bin/env python3
"""Round 72 (2x Tesla T4 GPU, soniyapangatte): cuda/d2_engine on top 150 non-fresh high-ops/T v48 puzzles."""
import base64, csv, glob, gzip, json, shutil, subprocess, time
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}
TARGET_IDS = __IDS__
INIT_B64 = __INIT__

def find_file(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits: raise FileNotFoundError(name)
    return hits[0]

def load_puzzles(path, want):
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in want: continue
            tg = [int(x) for x in json.loads(row["targets"])]
            out[pid] = {"starts": [int(x) for x in json.loads(row["starting_values"])], "target_set": frozenset(tg), "limit": int(row["value_limit"]), "regs": int(row["registers"])}
    return out

def verify_program(puz, prog):
    if not isinstance(prog, list) or len(prog) > 4096: raise ValueError("bad len")
    limit, nregs = puz["limit"], puz["regs"]
    regs = [None] * nregs
    seen = set()
    for i, v in enumerate(puz["starts"]): regs[i] = v; seen.add(v)
    for op, i, j, d in prog:
        if op not in VALID_OPS or not (0 <= i < nregs and 0 <= j < nregs and 0 <= d < nregs): raise ValueError("bad ins")
        a, b = regs[i], regs[j]
        if a is None or b is None: raise ValueError("undef")
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        else:
            if b == 0 or a % b != 0: raise ValueError("div")
            v = a // b
        if v <= 0 or v > limit: raise ValueError("range")
        regs[d] = v; seen.add(v)
    if not puz["target_set"].issubset(seen): raise ValueError("missing")
    return len(prog)

def write_csv(path, progs, ids):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in ids: w.writerow([pid, json.dumps(progs[pid], separators=(",", ":"))])

def main():
    puz_csv = find_file("puzzles.csv")
    puz_map = load_puzzles(puz_csv, set(TARGET_IDS))
    cur = json.loads(gzip.decompress(base64.b64decode(INIT_B64)).decode())
    init_sum = sum(verify_program(puz_map[k], cur[k]) for k in TARGET_IDS)
    print(f"[INIT] targets={len(TARGET_IDS)} init_sum={init_sum}", flush=True)
    init_csv = WORK / "init_r72.csv"; write_csv(init_csv, cur, TARGET_IDS)

    mk = sorted(glob.glob("/kaggle/input/**/cuda/d2_engine/Makefile", recursive=True))[0]
    pkg = Path("/tmp/cataluna_pkg")
    if pkg.exists(): shutil.rmtree(pkg)
    shutil.copytree(Path(mk).parents[2], pkg)
    d2_dir = pkg / "cuda" / "d2_engine"
    subprocess.run(["make", "-C", str(d2_dir), "-j4", "d2_engine"], check=True)
    gi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    n_gpus = max(1, len([ln for ln in gi.stdout.splitlines() if ln.strip()]))
    print(f"[GPU x{n_gpus}] {gi.stdout.strip()}", flush=True)

    out_csv = WORK / "d2_out.csv"
    cmd = [
        str(d2_dir / "d2_engine"), "--puzzles", puz_csv, "--init", str(init_csv),
        "--ids", ",".join(TARGET_IDS), "--out-dir", str(WORK / "d2_out"),
        "--out-csv", str(out_csv), "--bench-json", str(WORK / "d2_bench.json"),
        "--gpus", str(n_gpus), "--bloom-mb", "6144", "--seconds-per-puzzle", "15.0", "--seed", "72",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"[RUN] rc={r.returncode} elapsed={time.time()-T0:.1f}s", flush=True)
    print(r.stdout[-2500:], flush=True)
    if r.returncode != 0: print(r.stderr[-1500:], flush=True)

    wins = []
    if out_csv.exists():
        for row in csv.DictReader(open(out_csv, "r", encoding="utf-8", newline="")):
            pid = row["id"]
            if pid not in puz_map: continue
            try:
                prog = json.loads(row["program"]); L = verify_program(puz_map[pid], prog)
            except Exception: continue
            if L < len(cur[pid]):
                wins.append({"id": pid, "old": len(cur[pid]), "new": L, "saved": len(cur[pid]) - L})
                print(f"[WIN] {pid}: {len(cur[pid])} -> {L} (-{len(cur[pid])-L})", flush=True)
                cur[pid] = prog
    final_sum = sum(verify_program(puz_map[k], cur[k]) for k in TARGET_IDS)
    write_csv(WORK / "wins_r72.csv", cur, TARGET_IDS)
    summary = {"engine": "round72_gpu_top150_d2", "gpus": n_gpus, "elapsed_sec": round(time.time()-T0, 1), "puzzles": len(TARGET_IDS), "init_sum": init_sum, "final_sum": final_sum, "total_saved": init_sum - final_sum, "wins": wins}
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[SUMMARY]", json.dumps(summary), flush=True)

if __name__ == "__main__": main()
'''
    (r72_dir / "run_r72_gpu.py").write_text(
        r72_tpl.replace("__IDS__", json.dumps(r72_ids)).replace("__INIT__", json.dumps(make_init_b64(r72_ids))),
        encoding="utf-8",
    )

    # Round 73 CPU
    r73_dir = ROOT / "kaggle_round73_cpu_top120_triwalk"
    r73_dir.mkdir(exist_ok=True)
    (r73_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": "soniyapangatte/santa-2026-round73-cpu-top120-triwalk",
        "title": "santa-2026-round73-cpu-top120-triwalk",
        "code_file": "run_r73_cpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": ["soniyapangatte/santa2026-cataluna-mit"],
        "competition_sources": ["santa-2026"],
        "kernel_sources": [],
    }, indent=2) + "\n", encoding="utf-8")

    r73_tpl = r'''#!/usr/bin/env python3
"""Round 73 (CPU 4 vCPUs, soniyapangatte): cpp/triwalk (20s/puz, soft-cap 52) on top 120 non-fresh high-ops/T v48 puzzles."""
import base64, csv, glob, gzip, json, os, shutil, subprocess, time
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}
TARGET_IDS = __IDS__
INIT_B64 = __INIT__

def find_file(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits: raise FileNotFoundError(name)
    return hits[0]

def load_puzzles(path, want):
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in want: continue
            tg = [int(x) for x in json.loads(row["targets"])]
            out[pid] = {"starts": [int(x) for x in json.loads(row["starting_values"])], "target_set": frozenset(tg), "limit": int(row["value_limit"]), "regs": int(row["registers"])}
    return out

def verify_program(puz, prog):
    if not isinstance(prog, list) or len(prog) > 4096: raise ValueError("bad len")
    limit, nregs = puz["limit"], puz["regs"]
    regs = [None] * nregs
    seen = set()
    for i, v in enumerate(puz["starts"]): regs[i] = v; seen.add(v)
    for op, i, j, d in prog:
        if op not in VALID_OPS or not (0 <= i < nregs and 0 <= j < nregs and 0 <= d < nregs): raise ValueError("bad ins")
        a, b = regs[i], regs[j]
        if a is None or b is None: raise ValueError("undef")
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        else:
            if b == 0 or a % b != 0: raise ValueError("div")
            v = a // b
        if v <= 0 or v > limit: raise ValueError("range")
        regs[d] = v; seen.add(v)
    if not puz["target_set"].issubset(seen): raise ValueError("missing")
    return len(prog)

def write_csv(path, progs, ids):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in ids: w.writerow([pid, json.dumps(progs[pid], separators=(",", ":"))])

def main():
    puz_csv = find_file("puzzles.csv")
    puz_map = load_puzzles(puz_csv, set(TARGET_IDS))
    cur = json.loads(gzip.decompress(base64.b64decode(INIT_B64)).decode())
    init_sum = sum(verify_program(puz_map[k], cur[k]) for k in TARGET_IDS)
    print(f"[INIT] targets={len(TARGET_IDS)} init_sum={init_sum}", flush=True)
    init_csv = WORK / "init_r73.csv"; write_csv(init_csv, cur, TARGET_IDS)

    mk = sorted(glob.glob("/kaggle/input/**/cpp/triwalk/Makefile", recursive=True))[0]
    pkg = Path("/tmp/cataluna_pkg")
    if pkg.exists(): shutil.rmtree(pkg)
    shutil.copytree(Path(mk).parents[2], pkg)
    tw_dir = pkg / "cpp" / "triwalk"
    subprocess.run(["make", "-C", str(tw_dir), "-j4"], check=True)

    out_csv = WORK / "triwalk_out.csv"
    cmd = [
        str(tw_dir / "triwalk"), "--puzzles", puz_csv, "--init", str(init_csv),
        "--ids", ",".join(TARGET_IDS), "--seconds-per-puzzle", "20",
        "--threads", str(max(1, os.cpu_count() or 4)), "--seed", "73", "--soft-reg-cap", "52",
        "--out-dir", str(WORK / "triwalk_runs"), "--out-csv", str(out_csv),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"[RUN] rc={r.returncode} elapsed={time.time()-T0:.1f}s", flush=True)
    print(r.stdout[-2500:], flush=True)
    if r.returncode != 0: print(r.stderr[-1500:], flush=True)

    wins = []
    if out_csv.exists():
        for row in csv.DictReader(open(out_csv, "r", encoding="utf-8", newline="")):
            pid = row["id"]
            if pid not in puz_map: continue
            try:
                prog = json.loads(row["program"]); L = verify_program(puz_map[pid], prog)
            except Exception: continue
            if L < len(cur[pid]):
                wins.append({"id": pid, "old": len(cur[pid]), "new": L, "saved": len(cur[pid]) - L})
                print(f"[WIN] {pid}: {len(cur[pid])} -> {L} (-{len(cur[pid])-L})", flush=True)
                cur[pid] = prog
    final_sum = sum(verify_program(puz_map[k], cur[k]) for k in TARGET_IDS)
    write_csv(WORK / "wins_r73.csv", cur, TARGET_IDS)
    summary = {"engine": "round73_cpu_top120_triwalk", "elapsed_sec": round(time.time()-T0, 1), "puzzles": len(TARGET_IDS), "init_sum": init_sum, "final_sum": final_sum, "total_saved": init_sum - final_sum, "wins": wins}
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[SUMMARY]", json.dumps(summary), flush=True)

if __name__ == "__main__": main()
'''
    (r73_dir / "run_r73_cpu.py").write_text(
        r73_tpl.replace("__IDS__", json.dumps(r73_ids)).replace("__INIT__", json.dumps(make_init_b64(r73_ids))),
        encoding="utf-8",
    )
    print("Wrote", r72_dir, "and", r73_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
