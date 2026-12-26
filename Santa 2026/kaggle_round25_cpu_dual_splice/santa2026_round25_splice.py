#!/usr/bin/env python3
"""
Santa 2026 Round 25 (CPU 4-vCPU):
  Runs jone520's Apache-2.0 dual-trajectory slow-cooling + directed common-number cut splice
  engine (source/engine/long.cpp) starting strictly from the verified 123,731 frontier!
  - Feeds up to 40 genuinely diverse verified parent value-sets per puzzle harvested from
    xaxipirulazo bank.csv (10k+ programs) + georgymamarin + fleongg + all attached public CSVs.
  - Targets ALL 40 mathematically PROVEN GAP puzzles (55 proven saveable ops vs 8 public
    length tables: pawekonrad, yashashmathur01, liuzewen123, englishpatient, mfurkanyumsak).
  - Top 10 biggest gaps (-2..-4): 600s each (mode=5). Remaining 30 (-1): 360s each (mode=6).
  - 4 parallel worker processes (~70 min wall time). Strict arbitrary-precision replay!
"""
import concurrent.futures, csv, glob, json, os, shutil, subprocess, time
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()
VALID_OPS = {"+", "-", "*", "/"}

# Exact Proven Gap Map vs v8 (123,731) from 8 public length tables (40 puzzles, 55 proven saveable ops!)
BIG_GAPS = [
    ("scored_0993", 187), ("scored_0442", 155), ("scored_0580", 200), ("scored_0992", 236),
    ("scored_0497", 156), ("scored_0400", 205), ("scored_0207", 207), ("scored_0748", 210),
    ("scored_0840", 211), ("scored_0581", 234),
]
SMALL_GAPS = [
    ("scored_0292", 45),  ("scored_0797", 68),  ("scored_0174", 114), ("scored_0016", 119),
    ("scored_0936", 134), ("scored_0576", 149), ("scored_0110", 150), ("scored_0090", 160),
    ("scored_0482", 166), ("scored_0915", 168), ("scored_0965", 175), ("scored_0876", 182),
    ("scored_0826", 183), ("scored_0204", 187), ("scored_0448", 190), ("scored_0906", 192),
    ("scored_0398", 193), ("scored_0766", 194), ("scored_0230", 196), ("scored_0170", 198),
    ("scored_0333", 199), ("scored_0952", 199), ("scored_0106", 201), ("scored_0859", 204),
    ("scored_0905", 214), ("scored_0165", 225), ("scored_0167", 228), ("scored_0848", 231),
    ("scored_0255", 254), ("scored_0269", 255),
]
TARGET_IDS = {pid for pid, _ in BIG_GAPS + SMALL_GAPS}


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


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


def verify_and_values(puz: dict, prog):
    if not isinstance(prog, list) or len(prog) > 4096:
        raise ValueError("bad len")
    limit, nregs = puz["limit"], puz["regs"]
    starts = puz["starts"]
    start_set = set(starts)
    regs = [None] * nregs
    seen = set()
    vals = []
    for i, v in enumerate(starts):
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
        if v not in seen:
            seen.add(v)
            if v not in start_set:
                vals.append(v)
    if not puz["target_set"].issubset(seen):
        raise ValueError("missing targets")
    return len(prog), sorted(vals)


def save_csv(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072:
                raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def run_one(args):
    exe, cwd, pid, goal, secs, mode, seg, seed, parents, base_len, puz = args
    # First parent MUST be the current best (strictly shortest) value-set!
    lines = [f"{pid} {seed} {mode} {base_len} {goal} {secs:.1f} {seg:.1f} {len(parents)}"]
    for vs in parents:
        lines.append(f"{len(vs)} " + " ".join(str(x) for x in vs))
    inp = "\n".join(lines) + "\n"
    t0 = time.time()
    best_prog = None
    best_len = base_len
    done_line = ""
    plans = 0
    try:
        r = subprocess.run([exe], input=inp, cwd=cwd, capture_output=True, text=True,
                           timeout=int(secs) + 180)
        rc = r.returncode
        for ln in r.stdout.splitlines():
            if ln.startswith("PLAN "):
                toks = ln.split()
                n = int(toks[3])
                body = toks[4:]
                if len(body) == 4 * n:
                    prog = [[body[4 * k], int(body[4 * k + 1]), int(body[4 * k + 2]), int(body[4 * k + 3])] for k in range(n)]
                    try:
                        L, _ = verify_and_values(puz, prog)
                        plans += 1
                        if L < best_len:
                            best_len = L
                            best_prog = prog
                    except Exception:
                        pass
            elif ln.startswith("DONE "):
                done_line = ln
        err_tail = r.stderr[-200:].strip() if r.stderr else ""
    except subprocess.TimeoutExpired:
        rc = -9
        err_tail = "TIMEOUT"
    return {
        "id": pid, "base_len": base_len, "goal": goal, "best_len": best_len,
        "gain": base_len - best_len, "plans": plans, "rc": rc,
        "elapsed": round(time.time() - t0, 1), "n_parents": len(parents),
        "done": done_line, "err": err_tail, "prog": best_prog,
    }


def main():
    print("=== Santa 2026 Round 25: jone520 long.cpp Dual-Trajectory Splice on 40 PROVEN GAPS ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    # Copy data/puzzles.csv where long.cpp expects it!
    run_cwd = WORK / "run_dual"
    (run_cwd / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(puzzles_csv, run_cwd / "data" / "puzzles.csv")

    # Build jone520's engine/long.cpp on x86-64 Linux!
    eng_src = Path(find_file("long.cpp")).parent
    eng_dir = WORK / "eng_jone520"
    if eng_dir.exists():
        shutil.rmtree(eng_dir)
    shutil.copytree(eng_src, eng_dir)
    # Fix Clang-only __builtin_reduce_or in engine.h for GCC x86-64 (matches fleongg's _mm512_test_epi64_mask)
    eh = eng_dir / "engine.h"
    eh_txt = eh.read_text(encoding="utf-8")
    if "__builtin_reduce_or(nw)" in eh_txt:
        eh.write_text(eh_txt.replace("__builtin_reduce_or(nw)", "_mm512_test_epi64_mask(nw, nw)"), encoding="utf-8")
        print("[PATCHED] engine.h: __builtin_reduce_or(nw) -> _mm512_test_epi64_mask(nw, nw)", flush=True)
    # Fix Clang-only ext_vector_type/I8 byteMask in simd.h using fleongg's portable match/empties incAll/decAll
    sh = eng_dir / "simd.h"
    sh_txt = sh.read_text(encoding="utf-8")
    old_simd_block = """    // Return one byte per lane, so ctz/8 gives its first true position.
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
    new_simd_block = """    // ---- fast paths. Most results of a new value are new keys (and leave with it), so these branches predict well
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
    if old_simd_block in sh_txt:
        sh.write_text(sh_txt.replace(old_simd_block, new_simd_block), encoding="utf-8")
        print("[PATCHED] simd.h: replaced Clang byteMask/I8 incAll/decAll with portable match/empties", flush=True)
    else:
        print("[WARN] simd.h old_simd_block not matched verbatim; check version", flush=True)
    exe = WORK / "long_splice"
    built = False
    for flags in [
        ["-std=c++20", "-O3", "-march=native", "-pthread", "-w"],
        ["-std=c++20", "-O3", "-march=x86-64-v3", "-pthread", "-w"],
        ["-std=c++20", "-O3", "-march=x86-64-v3", "-DFORCE_AVX2", "-pthread", "-w"],
    ]:
        cmd = ["g++"] + flags + ["-I" + str(eng_dir), str(eng_dir / "long.cpp"), "-o", str(exe)]
        rb = subprocess.run(cmd, capture_output=True, text=True)
        if rb.returncode == 0:
            print(f"[BUILD OK] flags={' '.join(flags)}", flush=True)
            built = True
            break
        print(f"[BUILD TRY FAIL] flags={' '.join(flags)}: {rb.stderr[:1200]}", flush=True)
    if not built:
        raise RuntimeError("Failed to compile jone520/long.cpp with any flag set")

    # Harvest best program for all 1,000 puzzles + up to 40 diverse parent value-sets per target gap puzzle!
    best = {}
    parent_sets = defaultdict(dict)  # pid -> {tuple(sorted_vals): len}
    skip_tokens = ("puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
                   "provenance", "credits", "sources", "lengths")
    n_files = 0
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        bn = os.path.basename(path).lower()
        if any(s in bn for s in skip_tokens):
            continue
        is_bank = (bn == "bank.csv")
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f)
                hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr:
                    continue
                ii, ip = hdr.index("id"), hdr.index("program")
                n_files += 1
                for row in rdr:
                    if len(row) <= max(ii, ip):
                        continue
                    pid = row[ii].strip()
                    if pid not in puzzles:
                        continue
                    if is_bank and pid not in TARGET_IDS:
                        continue
                    try:
                        pr = json.loads(row[ip])
                        L, sv = verify_and_values(puzzles[pid], pr)
                    except Exception:
                        continue
                    if pid not in best or L < len(best[pid]):
                        best[pid] = pr
                    if pid in TARGET_IDS:
                        key = tuple(sv)
                        if key not in parent_sets[pid] or L < parent_sets[pid][key]:
                            parent_sets[pid][key] = L
        except Exception:
            pass

    assert len(best) == len(puzzles), f"Missing puzzles: {len(best)}/{len(puzzles)}"
    tot_in = sum(len(best[p]) for p in puzzles)
    out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, out_csv)

    # Prepare jobs: shortest value-set FIRST, then most diverse shortest lineages (up to 40, excess <= +16!)
    jobs = []
    for idx, (pid, goal) in enumerate(BIG_GAPS + SMALL_GAPS):
        is_big = idx < len(BIG_GAPS)
        base_len, base_sv = verify_and_values(puzzles[pid], best[pid])
        if base_len <= goal:
            print(f"[SKIP] {pid} already <= goal ({base_len} <= {goal})", flush=True)
            continue
        base_key = tuple(base_sv)
        base_set = set(base_sv)
        others = [(L, k) for k, L in parent_sets[pid].items() if k != base_key and L <= base_len + 16]
        # Greedy diversity pick: prefer short parents that differ most from already picked parents!
        selected = [base_sv]
        selected_sets = [base_set]
        pool = sorted(others, key=lambda x: x[0])[:160]
        while pool and len(selected) < 40:
            best_i = 0
            best_sc = -1e18
            for i, (L, k) in enumerate(pool):
                ks = set(k)
                min_dist = min(len(ks ^ s) for s in selected_sets[-8:])
                sc = min(min_dist, 120) - 2.5 * (L - base_len)
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            _, pk = pool.pop(best_i)
            selected.append(list(pk))
            selected_sets.append(set(pk))
        secs = 600.0 if is_big else 360.0
        mode = 5 if is_big else 6
        seg = 40.0 if is_big else 30.0
        jobs.append((str(exe), str(run_cwd), pid, goal, secs, mode, seg, 25001 + idx * 97, selected, base_len, puzzles[pid]))

    print(f"[STAGE 0] IN={tot_in} csv_files={n_files} jobs={len(jobs)} (avg_parents={sum(len(j[8]) for j in jobs)/max(1,len(jobs)):.1f})", flush=True)

    wins = []
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            prog = res.pop("prog")
            results.append(res)
            tag = "WIN!!!" if res["gain"] > 0 else "hold"
            print(f"  [{tag}] {res['id']}: {res['base_len']}->{res['best_len']} (goal={res['goal']}, gain={res['gain']}) "
                  f"parents={res['n_parents']} plans={res['plans']} rc={res['rc']} t={res['elapsed']}s {res['err']}", flush=True)
            if prog is not None and len(prog) < len(best[res["id"]]):
                L, _ = verify_and_values(puzzles[res["id"]], prog)
                if L < len(best[res["id"]]):
                    wins.append((res["id"], len(best[res["id"]]), L))
                    best[res["id"]] = prog
                    save_csv(puzzles, best, out_csv)

    # Clean up temporary build/data folders so downloads finish in seconds
    shutil.rmtree(eng_dir, ignore_errors=True)
    shutil.rmtree(run_cwd, ignore_errors=True)
    exe.unlink(missing_ok=True)

    # Final independent replay verification
    seen = set()
    final_tot = 0
    with open(out_csv, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        assert rdr.fieldnames == ["id", "program"]
        for row in rdr:
            pid = row["id"]
            assert pid not in seen
            seen.add(pid)
            L, _ = verify_and_values(puzzles[pid], json.loads(row["program"]))
            final_tot += L
    assert len(seen) == len(puzzles)

    summary = {
        "in_total": tot_in,
        "final_total": final_tot,
        "gain": tot_in - final_tot,
        "wins": wins,
        "results": sorted(results, key=lambda x: (-x["gain"], x["id"])),
        "elapsed_sec": round(time.time() - T0, 1),
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== FINAL VERIFIED === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} wins={len(wins)} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
