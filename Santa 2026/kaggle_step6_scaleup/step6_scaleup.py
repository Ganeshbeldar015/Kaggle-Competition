#!/usr/bin/env python3
"""
Santa 2026 Step 6 — Checkpointed 11h30m Scale-Up Kernel (CPU 4 cores).
Runs ONLY winning methods validated by Step 5 (jone520/long.cpp dual-trajectory slow cooling
+ directed common-number cut splice + rewrite.py one-use SSA basin diversification).
Compute rules implemented strictly:
  - Priority queue: proven gap puzzles first (-4..-1), then highest within-tier excess puzzles.
  - Every 15 min (900s): atomically saves /kaggle/working/submission.csv + checkpoint_state.json.
  - Resume-on-restart: loads any prior submission.csv + checkpoint_state.json from /kaggle/input,
    replay-validates every single program (replace_if_better: valid AND strictly shorter only),
    and resumes from the saved wave/cursor without repeating completed waves.
  - Stops cleanly at 11h30m (41,400s), cleans temporary build files, independently replay-validates
    all 1,000 programs (<= 4096 ops, <= 131,072 bytes), and writes final submission.csv.
"""
import concurrent.futures, csv, glob, json, os, random, shutil, subprocess, threading, time
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()
HARD_STOP_S = 11 * 3600 + 30 * 60   # 11h 30m (41,400s)
CHECKPOINT_INTERVAL_S = 15 * 60     # 15m (900s)
VALID_OPS = {"+", "-", "*", "/"}

# Proven gaps vs v8 (123,731) from 8 public length tables (highest priority!)
PROVEN_GAPS = {
    "scored_0993": 187, "scored_0442": 155, "scored_0580": 200, "scored_0992": 236,
    "scored_0497": 156, "scored_0400": 205, "scored_0207": 207, "scored_0748": 210,
    "scored_0840": 211, "scored_0581": 234, "scored_0292": 45,  "scored_0797": 68,
    "scored_0174": 114, "scored_0016": 119, "scored_0936": 134, "scored_0576": 149,
    "scored_0110": 150, "scored_0090": 160, "scored_0482": 166, "scored_0915": 168,
    "scored_0965": 175, "scored_0876": 182, "scored_0826": 183, "scored_0204": 187,
    "scored_0448": 190, "scored_0906": 192, "scored_0398": 193, "scored_0766": 194,
    "scored_0230": 196, "scored_0170": 198, "scored_0333": 199, "scored_0952": 199,
    "scored_0106": 201, "scored_0859": 204, "scored_0905": 214, "scored_0165": 225,
    "scored_0167": 228, "scored_0848": 231, "scored_0255": 254, "scored_0269": 255,
}
# Golden-zone proven gaps (len 100..199, 21 puzzles) -> non-wall shared (40) -> other gaps (19) -> wall/next shared (62)
GZ_GAPS = [
    "scored_0993", "scored_0442", "scored_0497", "scored_0174", "scored_0016", "scored_0936", "scored_0576",
    "scored_0110", "scored_0090", "scored_0482", "scored_0915", "scored_0965", "scored_0876", "scored_0826",
    "scored_0204", "scored_0448", "scored_0906", "scored_0398", "scored_0766", "scored_0230", "scored_0170",
]
OTHER_GAPS = [
    "scored_0580", "scored_0992", "scored_0400", "scored_0207", "scored_0748", "scored_0840", "scored_0581",
    "scored_0292", "scored_0797", "scored_0333", "scored_0952", "scored_0106", "scored_0859", "scored_0905",
    "scored_0165", "scored_0167", "scored_0848", "scored_0255", "scored_0269",
]
GZ_SHARED_FREE_TOP40 = [
    "scored_0373", "scored_0328", "scored_0254", "scored_0899", "scored_0251", "scored_0374", "scored_0223", "scored_0265",
    "scored_0160", "scored_0864", "scored_0287", "scored_0440", "scored_0991", "scored_0148", "scored_0662", "scored_0172",
    "scored_0062", "scored_0726", "scored_0407", "scored_0666", "scored_0080", "scored_0694", "scored_0739", "scored_0516",
    "scored_0351", "scored_0546", "scored_0332", "scored_0708", "scored_0747", "scored_0588", "scored_0336", "scored_0048",
    "scored_0162", "scored_0896", "scored_0302", "scored_0274", "scored_0653", "scored_0079", "scored_0214", "scored_0553",
]
GZ_SHARED_WALL_AND_NEXT = [
    "scored_0319", "scored_0640", "scored_0203", "scored_0198", "scored_0592", "scored_0424", "scored_0494", "scored_0815",
    "scored_0235", "scored_0391", "scored_0428", "scored_0268", "scored_0476", "scored_0632", "scored_0335", "scored_0827",
    "scored_0817", "scored_0622", "scored_0969", "scored_0045", "scored_0458", "scored_0394",
    "scored_0102", "scored_0435", "scored_0852", "scored_0361", "scored_0616", "scored_0779", "scored_0909", "scored_0358",
    "scored_0330", "scored_0933", "scored_0070", "scored_0326", "scored_0925", "scored_0385", "scored_0683", "scored_0651",
    "scored_0699", "scored_0246", "scored_0805", "scored_0099", "scored_0420", "scored_0068", "scored_0226", "scored_0488",
    "scored_0646", "scored_0823", "scored_0841", "scored_0205", "scored_0305", "scored_0569", "scored_0432", "scored_0529",
    "scored_0643", "scored_0984", "scored_0081", "scored_0421", "scored_0757", "scored_0770", "scored_0142", "scored_0304",
]
TOP_EXCESS_IDS = GZ_SHARED_FREE_TOP40 + GZ_SHARED_WALL_AND_NEXT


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
    if not isinstance(prog, list) or len(prog) > 4096:
        raise ValueError("bad len")
    limit, nregs = puz["limit"], puz["regs"]
    starts = puz["starts"]; start_set = set(starts)
    regs = [None] * nregs; seen = set(); vals = []
    for i, v in enumerate(starts):
        regs[i] = v; seen.add(v)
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


def ssa_rewrite_vals(puz: dict, prog, seed: int):
    rng = random.Random(seed)
    st, tset, L, nregs = puz["starts"], puz["target_set"], puz["limit"], puz["regs"]
    q = [list(z) for z in prog]
    for _ in range(8):
        regs = list(st) + [None] * (nregs - len(st))
        labels = [-1] * nregs; uses = defaultdict(list); states = []; seq = []; wires = set(st)
        for idx, (op, i, j, d) in enumerate(q):
            states.append([(r, v) for r, v in enumerate(regs) if v is not None])
            a, b = regs[i], regs[j]
            v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
            seq.append(v); wires.add(v)
            for r in {i, j}: uses[labels[r]].append(idx)
            regs[d] = v; labels[d] = idx
        cands = [idx for idx in range(len(q)) if len(uses[idx]) == 1 and seq[idx] not in tset]
        if not cands: break
        rng.shuffle(cands); done = False
        for i in cands[:24]:
            j = uses[i][0]; d = q[i][3]; out = q[j][3]; z = seq[j]
            inv = {}
            for r, v in states[j]:
                if r == d: continue
                for w, op2, f in (
                    (z - v, "+", 0), (z + v, "-", 0), (v - z, "-", 1),
                    (z // v if z % v == 0 else 0, "*", 0),
                    (z * v if z * v <= L else 0, "/", 0),
                    (v // z if z > 0 and v % z == 0 else 0, "/", 1),
                ):
                    if 1 <= w <= L and w not in wires: inv[w] = (r, op2, f)
            if not inv: continue
            s_i = states[i]
            for a_idx in range(len(s_i)):
                r, x = s_i[a_idx]
                for b_idx in range(a_idx, len(s_i)):
                    s, y = s_i[b_idx]
                    opts = []
                    if x + y <= L: opts.append((x + y, "+", r, s))
                    if x != y: opts.append((x - y, "-", r, s) if x > y else (y - x, "-", s, r))
                    if x * y <= L: opts.append((x * y, "*", r, s))
                    if x % y == 0: opts.append((x // y, "/", r, s))
                    if y % x == 0: opts.append((y // x, "/", s, r))
                    for h, op, p1, p2 in opts:
                        if h in inv:
                            p_r, op2, f = inv[h]
                            snap = [list(z) for z in q]
                            q[i] = [op, p1, p2, d]
                            q[j] = [op2, p_r if f else d, d if f else p_r, out]
                            try:
                                verify_and_values(puz, q); done = True; break
                            except Exception:
                                q = snap
                    if done: break
                if done: break
            if done: break
        if not done: break
    try:
        _, sv = verify_and_values(puz, q); return sv
    except Exception:
        return None


def save_csv_atomic(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072:
                raise ValueError(f"{pid} > 131072 bytes")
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
    print("=== Santa 2026 Step 6: 11h30m Checkpointed Scale-Up ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    # Resume state if previous checkpoint_state.json is mounted under /kaggle/input
    state = {"wave": 0, "done_keys": [], "own_wins": [], "base_seed": 600001}
    prev_states = sorted(glob.glob("/kaggle/input/**/checkpoint_state.json", recursive=True))
    if prev_states:
        try:
            loaded = json.loads(Path(prev_states[-1]).read_text(encoding="utf-8"))
            state.update(loaded)
            print(f"[RESUME] Loaded state from {prev_states[-1]}: wave={state['wave']} done={len(state['done_keys'])}", flush=True)
        except Exception as e:
            print(f"[RESUME WARN] {e}", flush=True)

    run_cwd = WORK / "run_dual"; (run_cwd / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(puzzles_csv, run_cwd / "data" / "puzzles.csv")
    exe_long, eng_dir = build_jone520_long()

    # Harvest best valid program across ALL mounted public + prior-run CSVs (strict replace_if_better!)
    best = {}
    parent_sets = defaultdict(dict)
    skip_tokens = ("puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
                   "provenance", "credits", "sources", "lengths", "history", "race", "regcheck", "search_stats", "families")
    priority_list = list(PROVEN_GAPS.keys()) + [p for p in TOP_EXCESS_IDS if p not in PROVEN_GAPS]
    rest = [p for p in sorted(puzzles) if p not in set(priority_list)]
    full_order = priority_list + rest
    priority_set = set(priority_list)

    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        bn = os.path.basename(path).lower()
        if any(s in bn for s in skip_tokens): continue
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
                    if is_bank and pid not in priority_set: continue
                    try:
                        pr = json.loads(row[ip])
                        L, sv = verify_and_values(puzzles[pid], pr)
                    except Exception:
                        continue
                    if pid not in best or L < len(best[pid]):
                        best[pid] = pr
                    if pid in priority_set:
                        k = tuple(sv)
                        if k not in parent_sets[pid] or L < parent_sets[pid][k]:
                            parent_sets[pid][k] = L
        except Exception:
            pass
    assert len(best) == len(puzzles), f"Missing puzzles: {len(best)}/{len(puzzles)}"
    in_total = sum(len(best[p]) for p in puzzles)
    out_csv = WORK / "submission.csv"
    ckpt_json = WORK / "checkpoint_state.json"
    lock = threading.Lock()
    last_ckpt = [time.time()]
    done_set = set(state["done_keys"])
    save_csv_atomic(puzzles, best, out_csv)
    print(f"[INIT] total_in={in_total} priority_count={len(priority_list)}", flush=True)

    def maybe_checkpoint(force=False):
        now = time.time()
        if not force and now - last_ckpt[0] < CHECKPOINT_INTERVAL_S:
            return
        save_csv_atomic(puzzles, best, out_csv)
        state["done_keys"] = sorted(done_set)
        state["current_total"] = sum(len(best[p]) for p in puzzles)
        state["elapsed_sec"] = round(now - T0, 1)
        tmp = ckpt_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, ckpt_json)
        last_ckpt[0] = now
        print(f"[CKPT t={now-T0:.0f}s] total={state['current_total']} gain={in_total-state['current_total']} done={len(done_set)}", flush=True)

    def run_job(wave_idx, pid, secs, mode):
        rem_wall = HARD_STOP_S - (time.time() - T0)
        if rem_wall < 60:
            return None
        secs = min(secs, max(30.0, rem_wall - 45.0))
        with lock:
            cur_prog = best[pid]
        bl, bsv = verify_and_values(puzzles[pid], cur_prog)
        if len(bsv) + len(puzzles[pid]["starts"]) > 505:
            return {"id": pid, "key": f"w{wave_idx}:{pid}", "gain": 0, "rc": -512, "prog": None}
        bk = tuple(bsv)
        sel = [bsv]; sel_s = [set(bsv)]
        others = [(L, k) for k, L in parent_sets[pid].items() if k != bk and L <= bl + 16 and len(k) + len(puzzles[pid]["starts"]) <= 505]
        others.sort(key=lambda x: x[0])
        pool = others[:160]
        while pool and len(sel) < 48:
            bi = max(range(len(pool)), key=lambda i: min(min(len(set(pool[i][1]) ^ s) for s in sel_s[-6:]), 120) - 2.5 * (pool[i][0] - bl))
            sel.append(list(pool.pop(bi)[1])); sel_s.append(set(sel[-1]))
        # Inject up to 8 fresh SSA-rewritten parents (jone520/rewrite.py style)
        for r_i in range(8):
            rv = ssa_rewrite_vals(puzzles[pid], cur_prog, seed=state["base_seed"] + wave_idx * 997 + r_i * 31)
            if rv and tuple(rv) != bk and len(rv) + len(puzzles[pid]["starts"]) <= 505:
                sel.append(rv)
        seed = state["base_seed"] + wave_idx * 10007 + int(pid.split("_")[1]) * 13
        goal = PROVEN_GAPS.get(pid, max(1, bl - 1))
        seg = 40.0 if secs >= 400 else 25.0
        lines = [f"{pid} {seed} {mode} {bl} {goal} {secs:.1f} {seg:.1f} {len(sel)}"]
        for vs in sel:
            lines.append(f"{len(vs)} " + " ".join(str(x) for x in vs))
        try:
            r = subprocess.run([str(exe_long)], input="\n".join(lines) + "\n", cwd=str(run_cwd),
                               capture_output=True, text=True, timeout=int(secs) + 120)
            rc = r.returncode
            b_len, b_prog = bl, None
            for ln in r.stdout.splitlines():
                if ln.startswith("PLAN "):
                    toks = ln.split(); n = int(toks[3]); body = toks[4:]
                    if len(body) == 4 * n:
                        pr = [[body[4 * k], int(body[4 * k + 1]), int(body[4 * k + 2]), int(body[4 * k + 3])] for k in range(n)]
                        try:
                            L, _ = verify_and_values(puzzles[pid], pr)
                            if L < b_len: b_len = L; b_prog = pr
                        except Exception:
                            pass
            return {"id": pid, "key": f"w{wave_idx}:{pid}", "base": bl, "new": b_len, "gain": bl - b_len, "rc": rc, "prog": b_prog}
        except subprocess.TimeoutExpired:
            return {"id": pid, "key": f"w{wave_idx}:{pid}", "base": bl, "new": bl, "gain": 0, "rc": -9, "prog": None}

    # Waves escalate cleanly until HARD_STOP_S (11h30m), focusing heavily on the empirical len 100..199 Regime-A golden zone!
    waves = [
        (0, GZ_GAPS,                 1200.0, 6),     # Wave 0: 21 golden-zone proven gaps x 20m (~1.75h wall)
        (1, GZ_SHARED_FREE_TOP40,     900.0, 6),     # Wave 1: 40 non-wall shared golden-zone x 15m (~2.5h wall)
        (2, OTHER_GAPS,               900.0, 5),     # Wave 2: 19 remaining proven gaps x 15m (~1.2h wall)
        (3, GZ_SHARED_WALL_AND_NEXT,  900.0, 6),     # Wave 3: 62 wall/next golden-zone shared x 15m (~3.9h wall)
        (4, GZ_GAPS + GZ_SHARED_FREE_TOP40, 1200.0, 5),  # Wave 4: deeper mode=5 slow-cooling pass until 11h30m!
    ]
    for w_idx, pids, secs, mode in waves:
        if time.time() - T0 >= HARD_STOP_S - 90:
            break
        todo = [p for p in pids if f"w{w_idx}:{p}" not in done_set and p in puzzles]
        if not todo:
            continue
        state["wave"] = w_idx
        print(f"[WAVE {w_idx}] jobs={len(todo)} secs={secs:.0f} mode={mode}", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(run_job, w_idx, pid, secs, mode) for pid in todo]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                with lock:
                    done_set.add(res["key"])
                    if res["prog"] is not None:
                        L, _ = verify_and_values(puzzles[res["id"]], res["prog"])
                        if L < len(best[res["id"]]):
                            old_l = len(best[res["id"]])
                            best[res["id"]] = res["prog"]
                            state["own_wins"].append({"wave": w_idx, "id": res["id"], "old": old_l, "new": L, "t": round(time.time() - T0, 1)})
                            print(f"  [WIN!!!] {res['id']}: {old_l}->{L} (rc={res['rc']})", flush=True)
                            maybe_checkpoint(force=True)
                    maybe_checkpoint(force=False)
                if time.time() - T0 >= HARD_STOP_S - 60:
                    break

    # Final cleanup & strict independent 1,000/1,000 replay validation
    shutil.rmtree(eng_dir, ignore_errors=True)
    shutil.rmtree(run_cwd, ignore_errors=True)
    Path(exe_long).unlink(missing_ok=True)
    maybe_checkpoint(force=True)

    seen = set(); final_tot = 0
    with open(out_csv, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f); assert rdr.fieldnames == ["id", "program"]
        for row in rdr:
            pid = row["id"]; assert pid not in seen; seen.add(pid)
            raw = row["program"]; assert len(raw.encode("utf-8")) <= 131072
            L, _ = verify_and_values(puzzles[pid], json.loads(raw))
            final_tot += L
    assert len(seen) == 1000, f"Expected 1000, got {len(seen)}"
    (WORK / "step6_summary.json").write_text(json.dumps({
        "in_total": in_total, "final_total": final_tot,
        "own_search_gain": in_total - final_tot,
        "wins": state["own_wins"], "elapsed_sec": round(time.time() - T0, 1),
    }, indent=2), encoding="utf-8")
    print(f"=== STEP 6 FINAL VERIFIED === IN={in_total} FINAL={final_tot} OWN_GAIN={in_total-final_tot} elapsed={time.time()-T0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
