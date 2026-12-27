#!/usr/bin/env python3
"""
Santa 2026 Round 34 (CPU 4 cores, ~2h50m wall):
  Deep multi-cycle `goodpjw/triwalk.cpp` annealing matching goodpjw's actual production regime
  (`--pu0 0.02 --pu1 0.0005 --cycles 3 --rb 0.85 --deep 0.4`, fixing Round 33's default 5s reset!).
  Targets (starting from live 123,686 incl. our Round 28 scored_0440=164):
    - Wave 1 (17 v16->v21 Regime-A shifts, 900s, 3 SA cycles pu 0.02->0.0005)
    - Wave 2 (20 proven Regime-A open gaps from elf_targets.csv, 900s, 2 SA cycles pu 0.025->0.0003)
    - Wave 3 (12 top non-wall shared + hottest shifts, 600s, --reset 25 cap=3 T=0.2)
  Writes atomic submission.csv on every exact-verified win and saves equal-length V variants
  to triwalk_variants.jsonl for follow-on cut splicing with Round 32 GPU pulir basins.
"""
import concurrent.futures, csv, glob, json, os, shutil, subprocess, threading, time
from pathlib import Path

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

W1_SHIFTS = [
    "scored_0579", "scored_0261", "scored_0037", "scored_0634",
    "scored_0389", "scored_0621", "scored_0588", "scored_0726",
    "scored_0345", "scored_0497", "scored_0703", "scored_0122",
    "scored_0670", "scored_0920", "scored_0605", "scored_0836",
    "scored_0440",
]
W2_GAPS = [
    "scored_0993", "scored_0442", "scored_0292", "scored_0797",
    "scored_0174", "scored_0016", "scored_0936", "scored_0576",
    "scored_0110", "scored_0090", "scored_0482", "scored_0915",
    "scored_0965", "scored_0876", "scored_0826", "scored_0204",
    "scored_0448", "scored_0906", "scored_0398", "scored_0766",
]
W3_HOT = [
    "scored_0579", "scored_0621", "scored_0588", "scored_0726",
    "scored_0345", "scored_0497", "scored_0440", "scored_0265",
    "scored_0991", "scored_0148", "scored_0407", "scored_0666",
]


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def load_puzzles(path: str) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            st = [int(x) for x in json.loads(row["starting_values"])]
            tg = [int(x) for x in json.loads(row["targets"])]
            out[row["id"]] = {
                "id": row["id"], "starts": st, "targets": tg,
                "target_set": frozenset(tg), "limit": int(row["value_limit"]), "regs": int(row["registers"]),
            }
    return out


def verify(puz: dict, prog) -> int:
    if not isinstance(prog, list) or len(prog) > 4096: raise ValueError("bad len")
    limit, nregs = puz["limit"], puz["regs"]
    starts = puz["starts"]; regs = [None] * nregs; seen = set(starts)
    for i, v in enumerate(starts): regs[i] = v
    for ins in prog:
        if not isinstance(ins, list) or len(ins) != 4: raise ValueError("bad ins")
        op, i, j, d = ins
        if op not in VALID_OPS or type(i) is not int or type(j) is not int or type(d) is not int: raise ValueError("bad types")
        if not (0 <= i < nregs and 0 <= j < nregs and 0 <= d < nregs): raise ValueError("bad reg")
        a, b = regs[i], regs[j]
        if a is None or b is None: raise ValueError("undef")
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        else:
            if b == 0 or a % b != 0: raise ValueError("div")
            v = a // b
        if v < 1 or v > limit: raise ValueError("range")
        regs[d] = v; seen.add(v)
    if not puz["target_set"].issubset(seen): raise ValueError("missing targets")
    return len(prog)


def save_csv_atomic(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072: raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def encode_p(puz: dict, prog) -> str:
    tg = sorted(puz["target_set"])
    hdr = ["P", puz["id"], str(len(puz["starts"])), *map(str, puz["starts"]),
           str(len(tg)), *map(str, tg), str(puz["limit"]), str(puz["regs"]), str(len(prog))]
    return "\n".join([" ".join(hdr)] + [f"{o} {i} {j} {d}" for o, i, j, d in prog]) + "\n"


def parse_tri_out(text: str):
    out = []
    lines = text.splitlines(); k = 0
    while k < len(lines):
        toks = lines[k].split()
        if toks and toks[0] in ("R", "V") and len(toks) >= 4:
            tag, pid, n = toks[0], toks[1], int(toks[3])
            if k + n < len(lines):
                pr = []; ok = True
                for t in range(n):
                    p2 = lines[k + 1 + t].split()
                    if len(p2) != 4: ok = False; break
                    pr.append([p2[0], int(p2[1]), int(p2[2]), int(p2[3])])
                if ok: out.append((tag, pid, pr))
            k += n + 1
        else:
            k += 1
    return out


def build_triwalk() -> Path:
    src = Path(find_file("triwalk.cpp"))
    exe = WORK / "triwalk"
    for flags in [
        ["-std=c++20", "-O3", "-march=native", "-w"],
        ["-std=c++20", "-O3", "-march=x86-64-v3", "-w"],
    ]:
        rb = subprocess.run(["g++"] + flags + [str(src), "-o", str(exe)], capture_output=True, text=True)
        if rb.returncode == 0:
            print(f"[BUILD triwalk OK] {' '.join(flags)}", flush=True)
            return exe
    raise RuntimeError("triwalk build failed: " + rb.stderr[:1000])


def main():
    print("=== Santa 2026 Round 34: Deep Multi-Cycle triwalk.cpp (49 jobs, ~2h50m wall) ===", flush=True)
    puzzles = load_puzzles(find_file("puzzles.csv"))
    tri_exe = build_triwalk()

    best = {}
    skip_toks = ("puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
                 "bank.csv", "credits", "provenance", "sources", "lengths", "history", "race", "regcheck",
                 "search_stats", "families", "open_targets", "puzzle_stats", "improvements", "l9_",
                 "replay_cases", "rewrite_steps", "target_anatomy", "register_pressure", "disputed_sources",
                 "public_algorithms_benchmark")
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        bn = os.path.basename(path).lower()
        if any(s in bn for s in skip_toks): continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f); hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr: continue
                ii, ip = hdr.index("id"), hdr.index("program")
                for row in rdr:
                    if len(row) <= max(ii, ip): continue
                    pid = row[ii].strip()
                    if pid not in puzzles: continue
                    try:
                        pr = json.loads(row[ip]); L = verify(puzzles[pid], pr)
                    except Exception:
                        continue
                    if pid not in best or L < len(best[pid]): best[pid] = pr
        except Exception:
            pass

    assert len(best) == len(puzzles)
    in_total = sum(len(best[p]) for p in puzzles)
    out_csv = WORK / "submission.csv"
    var_path = WORK / "triwalk_variants.jsonl"
    save_csv_atomic(puzzles, best, out_csv)
    print(f"[INIT] total_in={in_total} (0440={len(best['scored_0440'])}, 0993={len(best['scored_0993'])}, "
          f"0442={len(best['scored_0442'])}, 0579={len(best['scored_0579'])}, 0621={len(best['scored_0621'])})", flush=True)

    lock = threading.Lock(); wins = []; results = []; total_vars = 0

    def run_wave(wname, jobs):
        nonlocal total_vars
        print(f"\n=== [{wname}] n={len(jobs)} ===", flush=True)
        def run_one(job):
            pid, secs, args, seed = job
            with lock:
                cur_prog = best[pid]
            t0 = time.time()
            try:
                r = subprocess.run([str(tri_exe), "--time", f"{secs:.1f}", "--seed", str(seed), "--verbose"] + args,
                                   input=encode_p(puzzles[pid], cur_prog), capture_output=True, text=True,
                                   timeout=int(secs) + 120)
                rc = r.returncode
                out = parse_tri_out(r.stdout) if rc == 0 else []
                stat_ln = [ln for ln in r.stderr.splitlines() if pid in ln][-1:]
                return {"wave": wname, "id": pid, "in_len": len(cur_prog), "secs": secs,
                        "rc": rc, "t": round(time.time() - t0, 1),
                        "stat": stat_ln[0][:180] if stat_ln else "", "out": out}
            except subprocess.TimeoutExpired:
                return {"wave": wname, "id": pid, "in_len": len(cur_prog), "secs": secs,
                        "rc": -9, "t": round(time.time() - t0, 1), "stat": "TIMEOUT", "out": []}

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(run_one, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result(); items = res.pop("out")
                got_win = 0; got_var = 0
                for otag, opid, opr in items:
                    if opid != res["id"]: continue
                    try:
                        L = verify(puzzles[opid], opr)
                    except Exception:
                        continue
                    with lock:
                        with open(var_path, "a", encoding="utf-8") as vf:
                            vf.write(json.dumps({"id": opid, "len": L, "wave": wname, "tag": otag,
                                                 "program": opr}, separators=(",", ":")) + "\n")
                        got_var += 1
                        if L < len(best[opid]):
                            old = len(best[opid])
                            wins.append({"wave": wname, "id": opid, "old": old, "new": L})
                            best[opid] = opr
                            save_csv_atomic(puzzles, best, out_csv)
                            got_win += old - L
                total_vars += got_var
                res["win"] = got_win; res["vars"] = got_var; results.append(res)
                mark = "WIN!!!" if got_win > 0 else "ok"
                print(f"  [{wname} {mark}] {res['id']} in={res['in_len']} win={got_win} vars={got_var} rc={res['rc']} t={res['t']}s | {res['stat']}", flush=True)

    w1 = [(pid, 900.0, ["--pu0", "0.02", "--pu1", "0.0005", "--cycles", "3", "--rb", "0.85", "--deep", "0.4"], 340001 + i * 97)
          for i, pid in enumerate(W1_SHIFTS)]
    w2 = [(pid, 900.0, ["--pu0", "0.025", "--pu1", "0.0003", "--cycles", "2", "--rb", "0.85", "--deep", "0.35"], 341001 + i * 97)
          for i, pid in enumerate(W2_GAPS)]
    w3 = [(pid, 600.0, ["--cap", "3", "--T", "0.2", "--rb", "0.85", "--deep", "0.3", "--reset", "25"], 342001 + i * 97)
          for i, pid in enumerate(W3_HOT)]
    run_wave("W1_v21_shifts_sa3", w1)
    run_wave("W2_proven_gaps_sa2", w2)
    run_wave("W3_hot_reset25", w3)

    Path(tri_exe).unlink(missing_ok=True)
    final_tot = sum(verify(puzzles[r["id"]], json.loads(r["program"]))
                    for r in csv.DictReader(open(out_csv, encoding="utf-8")))
    summary = {
        "in_total": in_total, "final_total": final_tot, "gain": in_total - final_tot,
        "total_variants": total_vars, "wins": wins, "results": results,
        "elapsed_sec": round(time.time() - T0, 1),
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ROUND 34 FINAL === IN={in_total} FINAL={final_tot} GAIN={in_total-final_tot} "
          f"vars={total_vars} wins={wins} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
