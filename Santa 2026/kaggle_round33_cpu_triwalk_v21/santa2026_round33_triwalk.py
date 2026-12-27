#!/usr/bin/env python3
"""
Santa 2026 Round 33 (CPU 4 cores, ~2h wall):
  Phase A: goodpjw2008's `triwalk.cpp` (exact acyclic derivation-tree value-set annealer, MV=512,
    proved 722 ops saved in search_stats.csv & 27-38 ops/hr on fresh/converged basins) across the
    17 freshly shifted v16->v21 Regime-A basins (3 configs x 120s each) + 24 top non-wall shared /
    recent basins (120s) + up to 24 orthogonal +0..+4 lineage variants from bank/found.jsonl (90s).
    Harvests ALL equal-length V variants and immediately validates/saves strictly shorter R wins.
  Phase B: jone520's `long.cpp` directed common-number cut splice (mode=6, our Round 28 winner
    that produced scored_0440 165->164!) seeded with ALL public CSVs + bank.csv + Round 26/27 GPU
    pulir found.jsonl + ALL Phase A triwalk V variants on the 17 v16->v21 shifts + 0265/0991/0407
    (20 targets x 750s on 4 cores = ~63m).
"""
import concurrent.futures, csv, glob, json, os, shutil, subprocess, threading, time
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

SHIFTS_V21 = [
    "scored_0579", "scored_0261", "scored_0037", "scored_0634",
    "scored_0389", "scored_0621", "scored_0588", "scored_0726",
    "scored_0345", "scored_0497", "scored_0703", "scored_0122",
    "scored_0670", "scored_0920", "scored_0605", "scored_0836",
    "scored_0440",
]
EXTRA_SHARED = [
    "scored_0265", "scored_0991", "scored_0407", "scored_0148",
    "scored_0666", "scored_0172", "scored_0662", "scored_0062",
    "scored_0078", "scored_0489", "scored_0458", "scored_0843",
    "scored_0747", "scored_0756", "scored_0827", "scored_0373",
    "scored_0328", "scored_0254", "scored_0899", "scored_0251",
    "scored_0374", "scored_0223", "scored_0160", "scored_0864",
]
SPLICE_TARGETS = SHIFTS_V21 + ["scored_0265", "scored_0991", "scored_0407"]
ALL_TARGET_SET = set(SHIFTS_V21) | set(EXTRA_SHARED)

TRI_CFGS = [
    ["--cap", "1", "--T", "0.2", "--rb", "0.85", "--deep", "0.4"],
    ["--cap", "2", "--T", "0.2", "--rb", "0.6", "--deep", "0.1"],
    ["--cap", "3", "--T", "0.2", "--rb", "0.85", "--deep", "0.2"],
    ["--cap", "2", "--T", "0.2", "--rb", "0.85", "--deep", "0.4"],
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
                pr = []
                ok = True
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
    print("=== Santa 2026 Round 33: triwalk.cpp (Phase A) + GPU-pulir/triwalk-seeded long.cpp (Phase B) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)
    tri_exe = build_triwalk()
    exe_long, eng_dir = build_jone520_long()
    run_cwd = WORK / "run_dual"; (run_cwd / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(puzzles_csv, run_cwd / "data" / "puzzles.csv")

    best = {}
    parent_sets = defaultdict(dict)
    alt_progs = defaultdict(list)
    skip_toks = ("puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
                 "credits", "provenance", "sources", "lengths", "history", "race", "regcheck",
                 "search_stats", "families", "open_targets", "puzzle_stats", "improvements", "l9_",
                 "replay_cases", "rewrite_steps", "target_anatomy", "register_pressure", "disputed_sources",
                 "public_algorithms_benchmark")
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
                    if is_bank and pid not in ALL_TARGET_SET: continue
                    try:
                        pr = json.loads(row[ip])
                        L, sv = verify_and_values(puzzles[pid], pr)
                    except Exception:
                        continue
                    if pid not in best or L < len(best[pid]): best[pid] = pr
                    if pid in ALL_TARGET_SET:
                        k = tuple(sv)
                        if k not in parent_sets[pid] or L < parent_sets[pid][k]:
                            parent_sets[pid][k] = L
                            if pid in SHIFTS_V21: alt_progs[pid].append((L, k, pr))
        except Exception:
            pass

    pulir_loaded = 0
    for jf in sorted(glob.glob("/kaggle/input/**/found.jsonl", recursive=True)):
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
                    pulir_loaded += 1
                    if L < len(best[pid]): best[pid] = pr
                    if pid in ALL_TARGET_SET:
                        k = tuple(sv)
                        if k not in parent_sets[pid] or L < parent_sets[pid][k]:
                            parent_sets[pid][k] = L
                            if pid in SHIFTS_V21: alt_progs[pid].append((L, k, pr))
        except Exception:
            pass

    assert len(best) == len(puzzles)
    in_total = sum(len(best[p]) for p in puzzles)
    out_csv = WORK / "submission.csv"
    save_csv_atomic(puzzles, best, out_csv)
    print(f"[INIT] total_in={in_total} pulir_basins={pulir_loaded} "
          f"(0440={len(best['scored_0440'])}, 0579={len(best['scored_0579'])}, 0621={len(best['scored_0621'])}, "
          f"0588={len(best['scored_0588'])}, 0634={len(best['scored_0634'])}, 0726={len(best['scored_0726'])})", flush=True)

    lock = threading.Lock(); wins = []; tri_results = []; splice_results = []
    variants_found = 0

    # --- Phase A: triwalk.cpp multi-config on v21 shifts + extra shared + lineage variants ---
    tri_jobs = []
    for i, pid in enumerate(SHIFTS_V21):
        for c in range(3):
            tri_jobs.append(("v21_best", pid, best[pid], 120.0, TRI_CFGS[(i + c) % len(TRI_CFGS)], 330001 + i * 31 + c))
    for i, pid in enumerate(EXTRA_SHARED):
        tri_jobs.append(("shared_best", pid, best[pid], 120.0, TRI_CFGS[i % len(TRI_CFGS)], 331001 + i * 31))
    # Up to 24 most-orthogonal lineage variants (+0..+4 over current best) on v21 shifts
    var_cands = []
    for pid in SHIFTS_V21:
        bl, bsv = verify_and_values(puzzles[pid], best[pid])
        bset = set(bsv)
        seen_k = {tuple(bsv)}
        for L, k, pr in sorted(alt_progs[pid], key=lambda x: x[0]):
            if k in seen_k or L > bl + 4: continue
            seen_k.add(k)
            jacc = len(set(k) & bset) / max(1, len(set(k) | bset))
            var_cands.append((jacc, L - bl, pid, pr))
            if len([v for v in var_cands if v[2] == pid]) >= 2: break
    var_cands.sort(key=lambda x: (x[0], x[1]))
    for i, (jacc, dlen, pid, pr) in enumerate(var_cands[:24]):
        tri_jobs.append((f"lineage_j{jacc:.2f}_d{dlen}", pid, pr, 90.0, TRI_CFGS[i % len(TRI_CFGS)], 332001 + i * 37))

    print(f"\n=== [PHASE A] triwalk.cpp jobs={len(tri_jobs)} ===", flush=True)

    def run_tri(job):
        tag, pid, prog, secs, cfg, seed = job
        t0 = time.time()
        try:
            r = subprocess.run([str(tri_exe), "--time", f"{secs:.1f}", "--seed", str(seed)] + cfg,
                               input=encode_p(puzzles[pid], prog), capture_output=True, text=True,
                               timeout=int(secs) + 90)
            rc = r.returncode
            out = parse_tri_out(r.stdout) if rc == 0 else []
            return {"tag": tag, "id": pid, "cfg": " ".join(cfg), "in_len": len(prog),
                    "rc": rc, "t": round(time.time() - t0, 1), "out": out}
        except subprocess.TimeoutExpired:
            return {"tag": tag, "id": pid, "cfg": " ".join(cfg), "in_len": len(prog),
                    "rc": -9, "t": round(time.time() - t0, 1), "out": []}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_tri, j) for j in tri_jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result(); items = res.pop("out")
            got_win = 0; got_var = 0
            for otag, opid, opr in items:
                if opid != res["id"]: continue
                try:
                    L, sv = verify_and_values(puzzles[opid], opr)
                except Exception:
                    continue
                with lock:
                    k = tuple(sv)
                    if k not in parent_sets[opid] or L < parent_sets[opid][k]:
                        parent_sets[opid][k] = L
                        got_var += 1
                    if L < len(best[opid]):
                        old = len(best[opid])
                        wins.append({"phase": "triwalk", "tag": res["tag"], "id": opid, "old": old, "new": L})
                        best[opid] = opr
                        save_csv_atomic(puzzles, best, out_csv)
                        got_win += old - L
            variants_found += got_var
            res["win"] = got_win; res["vars"] = got_var
            tri_results.append(res)
            mark = "WIN!!!" if got_win > 0 else "ok"
            print(f"  [TRI {mark}] {res['tag']} {res['id']} in={res['in_len']} win={got_win} vars={got_var} rc={res['rc']} t={res['t']}s", flush=True)

    # --- Phase B: jone520/long.cpp cut splice seeded with public + pulir + triwalk basins ---
    print(f"\n=== [PHASE B] jone520/long.cpp splice n={len(SPLICE_TARGETS)} x 750s (new triwalk vars={variants_found}) ===", flush=True)

    def run_splice(idx, pid):
        bl, bsv = verify_and_values(puzzles[pid], best[pid])
        bk = tuple(bsv)
        sel = [bsv]; sel_s = [set(bsv)]
        others = [(L, k) for k, L in parent_sets[pid].items()
                  if k != bk and L <= bl + 16 and len(k) + len(puzzles[pid]["starts"]) <= 505]
        others.sort(key=lambda x: x[0])
        pool = others[:200]
        while pool and len(sel) < 56:
            bi = max(range(len(pool)), key=lambda i: min(min(len(set(pool[i][1]) ^ s) for s in sel_s[-6:]), 120) - 2.5 * (pool[i][0] - bl))
            sel.append(list(pool.pop(bi)[1])); sel_s.append(set(sel[-1]))
        secs = 750.0; seed = 335001 + idx * 97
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
                    "rc": rc, "t": round(time.time() - t0, 1), "prog": b_prog}
        except subprocess.TimeoutExpired:
            return {"id": pid, "base": bl, "new": bl, "gain": 0, "n_parents": len(sel),
                    "rc": -9, "t": round(time.time() - t0, 1), "prog": None}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_splice, i, pid) for i, pid in enumerate(SPLICE_TARGETS)]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result(); pr = res.pop("prog"); splice_results.append(res)
            mark = "WIN!!!" if res["gain"] > 0 else "hold"
            print(f"  [SPL {mark}] {res['id']}: {res['base']}->{res['new']} parents={res['n_parents']} rc={res['rc']} t={res['t']}s", flush=True)
            if pr is not None:
                with lock:
                    L, _ = verify_and_values(puzzles[res["id"]], pr)
                    if L < len(best[res["id"]]):
                        wins.append({"phase": "long_splice", "id": res["id"], "old": len(best[res["id"]]), "new": L})
                        best[res["id"]] = pr
                        save_csv_atomic(puzzles, best, out_csv)

    shutil.rmtree(eng_dir, ignore_errors=True)
    shutil.rmtree(run_cwd, ignore_errors=True)
    Path(tri_exe).unlink(missing_ok=True)
    Path(exe_long).unlink(missing_ok=True)

    final_tot = sum(verify_and_values(puzzles[r["id"]], json.loads(r["program"]))[0]
                    for r in csv.DictReader(open(out_csv, encoding="utf-8")))
    summary = {
        "in_total": in_total, "final_total": final_tot, "gain": in_total - final_tot,
        "pulir_basins_loaded": pulir_loaded, "triwalk_variants_added": variants_found,
        "wins": wins, "tri_jobs": len(tri_jobs), "tri_results": tri_results,
        "splice_results": splice_results, "elapsed_sec": round(time.time() - T0, 1),
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ROUND 33 FINAL === IN={in_total} FINAL={final_tot} GAIN={in_total-final_tot} "
          f"wins={wins} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
