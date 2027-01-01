"""Generate dataset-backed Round 70 CPU kernel (cpp/triwalk on top 40 fresh v47 basins, soniyapangatte)."""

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
    v44 = load_csv(ROOT / "submissions/submission_merge_v44.csv")
    v47 = load_csv(ROOT / "submissions/submission_merge_v47.csv")

    new47 = [k for k in sorted(v47) if len(v47[k]) < len(v44[k])]
    new44 = sorted(
        [k for k in v44 if len(v44[k]) < len(v40[k]) and k not in new47],
        key=lambda k: -(len(v40[k]) - len(v44[k])),
    )
    target_ids = new47 + new44
    init_map = {k: v47[k] for k in target_ids}
    init_b64 = base64.b64encode(
        gzip.compress(json.dumps(init_map, separators=(",", ":")).encode("utf-8"))
    ).decode("ascii")

    out_dir = ROOT / "kaggle_round70_cpu_fresh_triwalk"
    out_dir.mkdir(exist_ok=True)

    meta = {
        "id": "soniyapangatte/santa-2026-round70-cpu-fresh-triwalk",
        "title": "santa-2026-round70-cpu-fresh-triwalk",
        "code_file": "run_r70_cpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": ["soniyapangatte/santa2026-cataluna-mit"],
        "competition_sources": ["santa-2026"],
        "kernel_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    template = r'''#!/usr/bin/env python3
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

TARGET_IDS = __TARGET_IDS__
INIT_B64 = __INIT_B64__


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
    pkg_dst = Path("/tmp/cataluna_pkg")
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
    ids_arg = ",".join(TARGET_IDS)
    cmd = [
        str(tw_dir / "triwalk"),
        "--puzzles", puz_csv,
        "--init", str(init_csv),
        "--ids", ids_arg,
        "--seconds-per-puzzle", "15",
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
'''
    script = template.replace("__TARGET_IDS__", json.dumps(target_ids)).replace("__INIT_B64__", json.dumps(init_b64))
    out_py = out_dir / "run_r70_cpu.py"
    out_py.write_text(script, encoding="utf-8")
    print(f"targets={len(target_ids)} sum={sum(len(v47[k]) for k in target_ids)} wrote {out_py} ({len(script)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
