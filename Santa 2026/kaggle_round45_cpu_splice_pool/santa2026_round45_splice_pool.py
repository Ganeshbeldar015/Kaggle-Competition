#!/usr/bin/env python3
"""
Santa 2026 Round 45 (CPU 4 cores, ~82m wall):
  Pure jone520/long.cpp directed common-number cut splice (mode=6) starting from exact live
  123,612 (ozertuu_ds 123,613 incl. 0318=161 + Round 28 scored_0440=164), SUPERCHARGED with
  ghazarosbarseghyan91/santa-2026-program-pool/pool.json (24 diverse programs per puzzle!),
  liyouyi v30 + v29 orthogonal pairs, bank.csv, all public lineages, and all verified GPU
  pulir found.jsonl basins (R26..R39).
  Wave 1 (6 fresh shifts, 1200s each): 0318, 0849, 0571, 0335, 0670, 0386.
  Wave 2 (14 gap_map + under-parented v29 shifts, 900s each).
"""
import concurrent.futures, csv, glob, gzip, json, os, shutil, subprocess, threading, time
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

WAVE1 = ["scored_0318", "scored_0849", "scored_0571", "scored_0335", "scored_0670", "scored_0386"]
WAVE2 = [
    "scored_0992", "scored_0400", "scored_0748", "scored_0840", "scored_0581",
    "scored_0236", "scored_0239", "scored_0293", "scored_0766", "scored_0230",
    "scored_0170", "scored_0333", "scored_0952", "scored_0106",
]
TARGETS = WAVE1 + WAVE2
WAVE1_SET = set(WAVE1)
TARGET_SET = set(TARGETS)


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


def verify_and_values(puz: dict, prog):
    if not isinstance(prog, list) or len(prog) > 4096: raise ValueError("bad len")
    limit, nregs = puz["limit"], puz["regs"]
    starts = puz["starts"]; start_set = set(starts)
    regs = [None] * nregs; seen = set(); vals = []
    for i, v in enumerate(starts): regs[i] = v; seen.add(v)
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
        regs[d] = v
        if v not in seen:
            seen.add(v)
            if v not in start_set: vals.append(v)
    if not puz["target_set"].issubset(seen): raise ValueError("missing targets")
    return len(prog), sorted(vals)


def save_csv_atomic(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072: raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def build_jone520_long():
    eng_src = Path(find_file("long.cpp")).parent
    eng_dir = WORK / "eng_jone520"
    if eng_dir.exists(): shutil.rmtree(eng_dir)
    shutil.copytree(eng_src, eng_dir)
    eh = eng_dir / "engine.h"
    eh_txt = eh.read_text(encoding="utf-8")
    if "__builtin_reduce_or(nw)" in eh_txt:
        eh.write_text(eh_txt.replace("__builtin_reduce_or(nw)", "_mm512_test_epi64_mask(nw, nw)"), encoding="utf-8")
    sh = eng_dir / "simd.h"
    sh_txt = sh.read_text(encoding="utf-8")
    old_simd = """    // Return one byte per lane, so ctz/8 gives its first true position.
    static inline u64 byteMask(I8 x) {
        using B8=uint8_t __attribute__((ext_vector_type(8)));
        return __builtin_bit_cast(u64,__builtin_convertvector(x,B8));
    }
    // ---- fast paths. Most results of a new value are new keys (and leave with it), so these branches predict well
    __attribute__((noinline)) void incAll(const u64* H, const u64* V, int n) {
        const int sh = 64 - b; u64* const t = tab; size_t nl = 0;
        for (int k = 0; k < n; k++) {
            const u64 h = H[k], pi = h >> sh, T = h << 11; u64* p = t + pi * 8; Z ln = _mm512_load_si512(p);
            u64 m = byteMask((ln^T)<=CM), e = byteMask(ln==0);
            if (__builtin_expect(m != 0, 0)) { unsigned i = (__builtin_ctzll(m)>>3); u64 x = p[i] + 1; p[i] = x; if ((x & CM) == 2) candAdd(V[k], (u32)(pi * 8 + i)); }
            else if (__builtin_expect(e != 0, 1)) { p[(__builtin_ctzll(e)>>3)] = T | 1; nl++; }
            else incOv(h, V[k]);
        }
        live += nl;
    }
    __attribute__((noinline)) void decAll(const u64* H, int n) {
        const int sh = 64 - b; u64* const t = tab; size_t nl = 0;
        for (int k = 0; k < n; k++) {
            const u64 h = H[k], pi = h >> sh; u64* p = t + pi * 8; Z ln = _mm512_load_si512(p); u64 m = byteMask((ln^(h<<11))<=CM);
            if (__builtin_expect(!m, 0)) { decOv(h); continue; }
            unsigned i = (__builtin_ctzll(m)>>3); u64 e=byteMask(ln==0); u64 x = p[i] - 1, c = x & CM;
            if (__builtin_expect(!c, 1)) { p[i] = 0; nl++; if (__builtin_expect(!e, 0)) refill((u32)(pi * 8 + i)); continue; }
            p[i] = x; if (c == 1) candDel(pos[pi * 8 + i]);
        }
        live -= nl;
    }"""
    new_simd = """    // ---- fast paths. Most results of a new value are new keys (and leave with it), so these branches predict well
    __attribute__((noinline)) void incAll(const u64* H, const u64* V, int n) {
        const int sh = 64 - b; u64* const t = tab; size_t nl = 0;
        for (int k = 0; k < n; k++) {
            const u64 h = H[k], pi = h >> sh, T = h << 11; u64* p = t + pi * 8; Z ln = _mm512_load_si512(p);
            unsigned m = match(ln, T), e = empties(ln);
            if (__builtin_expect(m != 0, 0)) { unsigned i = __builtin_ctz(m); u64 x = p[i] + 1; p[i] = x; if ((x & CM) == 2) candAdd(V[k], (u32)(pi * 8 + i)); }
            else if (__builtin_expect(e != 0, 1)) { p[__builtin_ctz(e)] = T | 1; nl++; }
            else incOv(h, V[k]);
        }
        live += nl;
    }
    __attribute__((noinline)) void decAll(const u64* H, int n) {
        const int sh = 64 - b; u64* const t = tab; size_t nl = 0;
        for (int k = 0; k < n; k++) {
            const u64 h = H[k], pi = h >> sh; u64* p = t + pi * 8; Z ln = _mm512_load_si512(p); unsigned m = match(ln, h << 11);
            if (__builtin_expect(!m, 0)) { decOv(h); continue; }
            unsigned i = __builtin_ctz(m), e = empties(ln); u64 x = p[i] - 1, c = x & CM;
            if (__builtin_expect(!c, 1)) { p[i] = 0; nl++; if (__builtin_expect(!e, 0)) refill((u32)(pi * 8 + i)); continue; }
            p[i] = x; if (c == 1) candDel(pos[pi * 8 + i]);
        }
        live -= nl;
    }"""
    if old_simd in sh_txt:
        sh.write_text(sh_txt.replace(old_simd, new_simd), encoding="utf-8")
    exe = WORK / "long_splice"
    for flags in [
        ["-std=c++20", "-O3", "-march=native", "-pthread", "-w"],
        ["-std=c++20", "-O3", "-march=x86-64-v3", "-pthread", "-w"],
        ["-std=c++20", "-O3", "-march=x86-64-v3", "-DFORCE_AVX2", "-pthread", "-w"],
    ]:
        rb = subprocess.run(["g++"] + flags + ["-I" + str(eng_dir), str(eng_dir / "long.cpp"), "-o", str(exe)],
                            capture_output=True, text=True)
        if rb.returncode == 0:
            print(f"[BUILD long.cpp OK] {' '.join(flags)}", flush=True)
            return exe, eng_dir
    raise RuntimeError("Failed to compile long.cpp: " + rb.stderr[:1000])


def main():
    print("=== Santa 2026 Round 45: jone520/long.cpp + Diverse pool.json (6 fresh x 1200s + 14 gap/v29 x 900s) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)
    run_cwd = WORK / "run_dual"; (run_cwd / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(puzzles_csv, run_cwd / "data" / "puzzles.csv")
    exe_long, eng_dir = build_jone520_long()

    best = {}
    parent_sets = defaultdict(dict)
    skip_toks = ("puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
                 "credits", "provenance", "sources", "lengths", "history", "race", "regcheck",
                 "search_stats", "families", "open_targets", "puzzle_stats", "improvements", "l9_",
                 "replay_cases", "rewrite_steps", "target_anatomy", "register_pressure", "disputed_sources",
                 "public_algorithms_benchmark", "gap_map", "changes", "verification",
                 "arms.csv", "cuts.csv", "hyp_", "learn_oof", "own_cpu", "chunk_history", "lens_history")
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        bn = os.path.basename(path).lower()
        if any(s in bn for s in skip_toks): continue
        is_bank = (bn == "bank.csv")
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f); hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr: continue
                ii, ip = hdr.index("id"), hdr.index("program")
                for row in rdr:
                    if len(row) <= max(ii, ip): continue
                    pid = row[ii].strip()
                    if pid not in puzzles: continue
                    if is_bank and pid not in TARGET_SET: continue
                    try:
                        pr = json.loads(row[ip]); L, sv = verify_and_values(puzzles[pid], pr)
                    except Exception:
                        continue
                    if pid not in best or L < len(best[pid]): best[pid] = pr
                    if pid in TARGET_SET:
                        k = tuple(sv)
                        if k not in parent_sets[pid] or L < parent_sets[pid][k]: parent_sets[pid][k] = L
        except Exception:
            pass

    pool_loaded = 0
    for pf in sorted(glob.glob("/kaggle/input/**/pool.json*", recursive=True)):
        try:
            opener = gzip.open if pf.endswith(".gz") else open
            with opener(pf, "rt", encoding="utf-8") as f:
                pool_obj = json.load(f)
            if isinstance(pool_obj, dict):
                for pid in TARGETS:
                    for pr in pool_obj.get(pid, []):
                        try:
                            if isinstance(pr, str): pr = json.loads(pr)
                            L, sv = verify_and_values(puzzles[pid], pr)
                        except Exception:
                            continue
                        pool_loaded += 1
                        if L < len(best[pid]): best[pid] = pr
                        k = tuple(sv)
                        if k not in parent_sets[pid] or L < parent_sets[pid][k]: parent_sets[pid][k] = L
            del pool_obj
        except Exception as e:
            print(f"[POOL WARN] {pf}: {e}", flush=True)

    extra_basins = 0
    for jf in sorted(glob.glob("/kaggle/input/**/*.jsonl", recursive=True)):
        try:
            with open(jf, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line); pid = obj.get("id"); pr = obj.get("program")
                        if pid not in puzzles or pr is None: continue
                        if isinstance(pr, str): pr = json.loads(pr)
                        L, sv = verify_and_values(puzzles[pid], pr)
                    except Exception:
                        continue
                    extra_basins += 1
                    if L < len(best[pid]): best[pid] = pr
                    if pid in TARGET_SET:
                        k = tuple(sv)
                        if k not in parent_sets[pid] or L < parent_sets[pid][k]: parent_sets[pid][k] = L
        except Exception:
            pass

    assert len(best) == len(puzzles)
    in_total = sum(len(best[p]) for p in puzzles)
    out_csv = WORK / "submission.csv"
    save_csv_atomic(puzzles, best, out_csv)
    avg_p = sum(len(parent_sets[p]) for p in TARGETS) / len(TARGETS)
    print(f"[INIT] total_in={in_total} pool_loaded={pool_loaded} extra_basins={extra_basins} avg_parents={avg_p:.1f} "
          f"(0318={len(best['scored_0318'])}, 0440={len(best['scored_0440'])}, 0849={len(best['scored_0849'])}, "
          f"0571={len(best['scored_0571'])}, 0335={len(best['scored_0335'])}, 0670={len(best['scored_0670'])}, "
          f"0386={len(best['scored_0386'])})", flush=True)

    lock = threading.Lock(); wins = []; results = []

    def run_one(idx, pid):
        bl, bsv = verify_and_values(puzzles[pid], best[pid])
        bk = tuple(bsv)
        max_slack = 28 if pid in WAVE1_SET else 20
        sel = [bsv]; sel_s = [set(bsv)]
        others = [(L, k) for k, L in parent_sets[pid].items()
                  if k != bk and L <= bl + max_slack and len(k) + len(puzzles[pid]["starts"]) <= 505]
        others.sort(key=lambda x: x[0])
        pool = others[:220]
        while pool and len(sel) < 56:
            bi = max(range(len(pool)), key=lambda i: min(min(len(set(pool[i][1]) ^ s) for s in sel_s[-6:]), 120) - 2.0 * (pool[i][0] - bl))
            sel.append(list(pool.pop(bi)[1])); sel_s.append(set(sel[-1]))
        secs = 1200.0 if pid in WAVE1_SET else 900.0
        seed = 450001 + idx * 103
        lines = [f"{pid} {seed} 6 {bl} {max(1, bl-1)} {secs:.1f} 30.0 {len(sel)}"]
        for vs in sel:
            lines.append(f"{len(vs)} " + " ".join(str(x) for x in vs))
        t0 = time.time()
        try:
            r = subprocess.run([str(exe_long)], input="\n".join(lines) + "\n", cwd=str(run_cwd),
                               capture_output=True, text=True, timeout=int(secs) + 120)
            rc = r.returncode; b_len, b_prog = bl, None
            for ln in r.stdout.splitlines():
                if ln.startswith("PLAN "):
                    toks = ln.split(); n = int(toks[3]); body = toks[4:]
                    if len(body) == 4 * n:
                        pr = [[body[4*k], int(body[4*k+1]), int(body[4*k+2]), int(body[4*k+3])] for k in range(n)]
                        try:
                            L, _ = verify_and_values(puzzles[pid], pr)
                            if L < b_len: b_len = L; b_prog = pr
                        except Exception:
                            pass
            return {"id": pid, "base": bl, "new": b_len, "gain": bl - b_len, "n_parents": len(sel),
                    "pool_avail": len(parent_sets[pid]), "rc": rc, "t": round(time.time() - t0, 1), "prog": b_prog}
        except subprocess.TimeoutExpired:
            return {"id": pid, "base": bl, "new": bl, "gain": 0, "n_parents": len(sel),
                    "pool_avail": len(parent_sets[pid]), "rc": -9, "t": round(time.time() - t0, 1), "prog": None}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(run_one, i, pid) for i, pid in enumerate(TARGETS)]):
            res = fut.result(); pr = res.pop("prog"); results.append(res)
            tag = "WIN!!!" if res["gain"] > 0 else "hold"
            print(f"  [{tag}] {res['id']}: {res['base']}->{res['new']} parents={res['n_parents']}/{res['pool_avail']} rc={res['rc']} t={res['t']}s", flush=True)
            if pr is not None:
                with lock:
                    L, _ = verify_and_values(puzzles[res["id"]], pr)
                    if L < len(best[res["id"]]):
                        wins.append({"id": res["id"], "old": len(best[res["id"]]), "new": L})
                        best[res["id"]] = pr
                        save_csv_atomic(puzzles, best, out_csv)

    shutil.rmtree(eng_dir, ignore_errors=True)
    shutil.rmtree(run_cwd, ignore_errors=True)
    Path(exe_long).unlink(missing_ok=True)
    final_tot = sum(verify_and_values(puzzles[r["id"]], json.loads(r["program"]))[0]
                    for r in csv.DictReader(open(out_csv, encoding="utf-8")))
    (WORK / "summary.json").write_text(json.dumps({
        "in_total": in_total, "final_total": final_tot, "gain": in_total - final_tot,
        "pool_loaded": pool_loaded, "extra_basins": extra_basins, "wins": wins, "results": results,
        "elapsed_sec": round(time.time() - T0, 1),
    }, indent=2), encoding="utf-8")
    print(f"=== ROUND 45 FINAL === IN={in_total} FINAL={final_tot} GAIN={in_total-final_tot} "
          f"wins={wins} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
