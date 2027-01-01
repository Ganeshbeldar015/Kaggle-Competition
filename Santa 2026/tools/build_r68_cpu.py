"""Generate kaggle_round68_cpu_fresh_lns_triwalk (fresh 102 basins: lns_v3 + cpp/triwalk)."""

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
    all_ids = new47 + new44
    stage2_ids = new47 + new44[:16]
    print(f"all_ids={len(all_ids)} (new47={len(new47)}, new44={len(new44)}), stage2_ids={len(stage2_ids)}")
    print("v47_sum_all:", sum(len(v47[k]) for k in all_ids))

    init_map = {k: v47[k] for k in all_ids}
    init_b64 = base64.b64encode(
        gzip.compress(json.dumps(init_map, separators=(",", ":")).encode("utf-8"))
    ).decode("ascii")

    nb_path = (
        ROOT
        / "public_research/jan01_src/leoprovorov__cut-regrow-value-set-search-santa-2026"
        / "cut-regrow-value-set-search-santa-2026.ipynb"
    )
    nb = json.load(open(nb_path, encoding="utf-8"))
    cell14 = "".join(nb["cells"][14]["source"])
    start_marker = "LNS_CPP = r'''"
    i0 = cell14.index(start_marker) + len(start_marker)
    i1 = cell14.index("'''", i0)
    lns_cpp = cell14[i0:i1]
    print("lns_cpp chars:", len(lns_cpp), "lines:", len(lns_cpp.splitlines()))
    lns_b64 = base64.b64encode(gzip.compress(lns_cpp.encode("utf-8"))).decode("ascii")

    out_dir = ROOT / "kaggle_round68_cpu_fresh_lns_triwalk"
    out_dir.mkdir(exist_ok=True)

    meta = {
        "id": "soniyapangatte/santa-2026-round68-cpu-fresh-lns-triwalk",
        "title": "santa-2026-round68-cpu-fresh-lns-triwalk",
        "code_file": "run_r68_cpu.py",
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
"""Round 68 (CPU, 4 vCPUs): Fresh-basin neighborhood search (lns_v3 + cpp/triwalk) on v47 (123,245).

Targets: 102 freshest puzzles that just dropped in v44 (-248) and v47 (-22):
  - 14 newest v47 movers (run twice in lns_v3 with distinct seeds)
  - 88 fresh v44-only movers
Stage 1: Victor Barbarich lns.cpp v3 (Apache 2.0) - Cut & Regrow + 3-value repair, 4 workers.
Stage 2: clean-room cpp/triwalk (4-thread OpenMP, soft-reg cap 50) on top 30 freshest puzzles.
"""
import base64
import csv
import glob
import gzip
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

ALL_IDS = __ALL_IDS__
NEW47_IDS = __NEW47_IDS__
STAGE2_IDS = __STAGE2_IDS__
INIT_B64 = __INIT_B64__
LNS_B64 = __LNS_B64__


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


def value_list(puz: dict, prog):
    regs = list(puz["starts"]) + [None] * (puz["regs"] - len(puz["starts"]))
    seen = set(puz["starts"])
    vals = []
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            v = a // b
        regs[d] = v
        if v not in seen:
            seen.add(v)
            vals.append(v)
    return vals


def to_line(pid: str, puz: dict, prog) -> str:
    vals = value_list(puz, prog)
    return " ".join(
        map(str, [pid, len(puz["starts"]), *puz["starts"], len(puz["targets"]), *puz["targets"], puz["limit"], len(vals), *vals])
    )


def to_program(puz: dict, toks):
    ns = len(puz["starts"])
    n = len(toks) // 4
    steps = [(int(toks[4 * i]), toks[4 * i + 1], int(toks[4 * i + 2]), int(toks[4 * i + 3])) for i in range(n)]
    last = {}
    for i, (v, op, x, y) in enumerate(steps):
        last[x] = last[y] = i
    reg = {i: i for i in range(ns)}
    free = list(range(puz["regs"] - 1, ns - 1, -1))
    for i in range(ns):
        if i not in last:
            free.append(reg.pop(i))
    prog = []
    for i, (v, op, x, y) in enumerate(steps):
        if x not in reg or y not in reg:
            return None
        rx, ry = reg[x], reg[y]
        for z in {x, y}:
            if last[z] == i:
                free.append(reg.pop(z))
        if not free:
            return None
        d = free.pop()
        prog.append([op, rx, ry, d])
        if last.get(ns + i, -1) > i:
            reg[ns + i] = d
        else:
            free.append(d)
    return prog


def write_csv(path: Path, progs: dict, ids):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            w.writerow([pid, json.dumps(progs[pid], separators=(",", ":"))])


def run_lns_pass(exe: Path, puz_map: dict, cur: dict, ids, per_sec: float, seed_base: int, tag: str, wins: list):
    cores = max(1, os.cpu_count() or 4)
    shards = [ids[j::cores] for j in range(cores)]
    lock = threading.Lock()
    saved = [0]

    def take(line: str):
        t = line.split()
        if len(t) < 2 or t[0] not in puz_map:
            return
        pid = t[0]
        try:
            prog = to_program(puz_map[pid], t[2:])
            if prog is None:
                return
            L = verify_program(puz_map[pid], prog)
        except Exception:
            return
        with lock:
            old = len(cur[pid])
            if L < old:
                cur[pid] = prog
                saved[0] += old - L
                wins.append({"stage": tag, "id": pid, "old": old, "new": L, "saved": old - L})
                print(f"[WIN {tag}] {pid}: {old} -> {L} (-{old - L})", flush=True)

    def worker(j: int):
        d = WORK / f"{tag}_w{j}"
        d.mkdir(exist_ok=True)
        inp = "\n".join(to_line(k, puz_map[k], cur[k]) for k in shards[j]) + "\n"
        r = subprocess.run([str(exe), str(per_sec), str(seed_base + j)], input=inp, capture_output=True, text=True, cwd=d)
        for ln in r.stdout.splitlines():
            take(ln)
        ft = d / "found.txt"
        if ft.exists():
            for ln in ft.read_text(encoding="utf-8").splitlines():
                take(ln)

    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(j,)) for j in range(cores) if shards[j]]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    print(f"[STAGE {tag}] done in {time.time()-t0:.1f}s, saved={saved[0]}, sum={sum(len(cur[k]) for k in ALL_IDS)}", flush=True)
    return saved[0]


def main():
    puz_csv = find_file("puzzles.csv")
    puz_map = load_puzzles(puz_csv, set(ALL_IDS))
    cur = json.loads(gzip.decompress(base64.b64decode(INIT_B64)).decode())
    init_sum = sum(verify_program(puz_map[k], cur[k]) for k in ALL_IDS)
    print(f"[INIT] puzzles={len(ALL_IDS)} init_sum={init_sum} cores={os.cpu_count()}", flush=True)
    write_csv(WORK / "current.csv", cur, ALL_IDS)

    wins = []
    stage_gains = {}

    # Stage 1: lns_v3 Cut & Regrow
    lns_src = WORK / "lns.cpp"
    lns_exe = WORK / "lns"
    lns_src.write_text(gzip.decompress(base64.b64decode(LNS_B64)).decode("utf-8"), encoding="utf-8")
    subprocess.run(["g++", "-O3", "-march=native", "-o", str(lns_exe), str(lns_src)], check=True)
    print(f"[BUILD] lns_v3 ok ({time.time()-T0:.1f}s)", flush=True)

    g1a = run_lns_pass(lns_exe, puz_map, cur, ALL_IDS, 25.0, 202701, "lns_v3_all102", wins)
    g1b = run_lns_pass(lns_exe, puz_map, cur, NEW47_IDS, 30.0, 202799, "lns_v3_new14_s2", wins)
    stage_gains["lns_v3"] = g1a + g1b
    write_csv(WORK / "lns_out.csv", cur, ALL_IDS)
    write_csv(WORK / "current.csv", cur, ALL_IDS)

    # Stage 2: clean-room cpp/triwalk
    g2 = 0
    try:
        tw_make_hits = sorted(glob.glob("/kaggle/input/**/cpp/triwalk/Makefile", recursive=True))
        if tw_make_hits:
            src_root = Path(tw_make_hits[0]).parents[2]
            pkg_dst = WORK / "cataluna_pkg"
            if pkg_dst.exists():
                shutil.rmtree(pkg_dst)
            shutil.copytree(src_root, pkg_dst)
            tw_dir = pkg_dst / "cpp" / "triwalk"
            t_b = time.time()
            subprocess.run(["make", "-C", str(tw_dir), "-j4"], check=True)
            print(f"[BUILD] triwalk ok ({time.time()-t_b:.1f}s)", flush=True)
            tw_exe = tw_dir / "triwalk"
            ids_json = WORK / "stage2_ids.json"
            ids_json.write_text(json.dumps(STAGE2_IDS), encoding="utf-8")
            tw_out_csv = WORK / "triwalk_out.csv"
            tw_out_dir = WORK / "triwalk_runs"
            tw_out_dir.mkdir(exist_ok=True)
            cmd = [
                str(tw_exe),
                "--puzzles", puz_csv,
                "--init", str(WORK / "current.csv"),
                "--ids", str(ids_json),
                "--seconds-per-puzzle", "30",
                "--threads", str(max(1, os.cpu_count() or 4)),
                "--seed", "68",
                "--soft-reg-cap", "50",
                "--out-dir", str(tw_out_dir),
                "--out-csv", str(tw_out_csv),
            ]
            t2 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            print(f"[STAGE triwalk] rc={r.returncode} elapsed={time.time()-t2:.1f}s", flush=True)
            print(r.stdout[-1500:], flush=True)
            if r.returncode != 0:
                print(r.stderr[-1500:], flush=True)
            if tw_out_csv.exists():
                with open(tw_out_csv, "r", encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        pid = row["id"]
                        if pid not in puz_map:
                            continue
                        try:
                            prog = json.loads(row["program"])
                            L = verify_program(puz_map[pid], prog)
                        except Exception:
                            continue
                        old = len(cur[pid])
                        if L < old:
                            cur[pid] = prog
                            g2 += old - L
                            wins.append({"stage": "triwalk", "id": pid, "old": old, "new": L, "saved": old - L})
                            print(f"[WIN triwalk] {pid}: {old} -> {L} (-{old - L})", flush=True)
        else:
            print("[SKIP] cpp/triwalk Makefile not found", flush=True)
    except Exception as exc:
        print(f"[ERR triwalk] {exc}", flush=True)
    stage_gains["triwalk"] = g2

    final_sum = sum(verify_program(puz_map[k], cur[k]) for k in ALL_IDS)
    write_csv(WORK / "current.csv", cur, ALL_IDS)
    write_csv(WORK / "wins_r68.csv", cur, ALL_IDS)
    summary = {
        "engine": "round68_cpu_fresh_lns_triwalk",
        "elapsed_sec": round(time.time() - T0, 1),
        "puzzles": len(ALL_IDS),
        "init_sum": init_sum,
        "final_sum": final_sum,
        "total_saved": init_sum - final_sum,
        "stage_gains": stage_gains,
        "wins": wins,
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[SUMMARY]", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
'''
    script = (
        template.replace("__ALL_IDS__", json.dumps(all_ids))
        .replace("__NEW47_IDS__", json.dumps(new47))
        .replace("__STAGE2_IDS__", json.dumps(stage2_ids))
        .replace("__INIT_B64__", json.dumps(init_b64))
        .replace("__LNS_B64__", json.dumps(lns_b64))
    )
    out_py = out_dir / "run_r68_cpu.py"
    out_py.write_text(script, encoding="utf-8")
    print(f"Wrote {out_py} ({len(script)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
