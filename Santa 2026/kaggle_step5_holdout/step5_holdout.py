#!/usr/bin/env python3
"""
Santa 2026 Step 5 — Holdout Validation on 50 Disjoint Puzzles (step5_50) across 3 Random Seeds.
Strictly separated from step4_20 (0 overlap). Never mixes public-merge gains with own-search gains.

Winning methods tuned from Step 4:
  1) beam_only_cold        (3 seeds x 24s): C++20 backward beam search from scratch (0 public parents)
  2) hybrid_beam_to_long   (3 seeds x 24s): 8s beam_back -> 16s jone520/long.cpp (0 public parents; avoids MV=512 abort!)
  3) long_splice_warm_v9   (3 seeds x 30s): jone520/long.cpp warm from v9 + diverse near-frontier parents + rewrite.py SSA basins
  4) milp_cross_near_v9    (1 pass  x 20s): HiGHS MILP over strictly near-frontier programs (L <= v9+16) + ALL cross-program a op b edges + min-peak scheduler
"""
import concurrent.futures, csv, glob, json, os, random, shutil, statistics, subprocess, time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()
SEEDS = [51001, 52001, 53001]
VALID_OPS = {"+", "-", "*", "/"}

STEP5_GROUPS = {
    "scored_0486": "short", "scored_0777": "short", "scored_0559": "short", "scored_0611": "short",
    "scored_0077": "short", "scored_0072": "med",   "scored_0132": "short", "scored_0787": "short",
    "scored_0316": "med",   "scored_0402": "short", "scored_0515": "short", "scored_0116": "short",
    "scored_0311": "short", "scored_0624": "short", "scored_0522": "short", "scored_0876": "long",
    "scored_0345": "long",  "scored_0079": "med",   "scored_0915": "long",  "scored_0803": "med",
    "scored_0861": "med",   "scored_0802": "med",   "scored_0965": "long",  "scored_0141": "med",
    "scored_0375": "long",  "scored_0893": "med",   "scored_0337": "med",   "scored_0907": "med",
    "scored_0827": "long",  "scored_0117": "long",  "scored_0558": "med",   "scored_0501": "med",
    "scored_0386": "long",  "scored_0791": "med",   "scored_0975": "med",   "scored_0748": "long",
    "scored_0067": "long",  "scored_0088": "long",  "scored_0959": "long",  "scored_0447": "long",
    "scored_0057": "long",  "scored_0145": "long",  "scored_0593": "long",  "scored_0865": "long",
    "scored_0249": "long",  "scored_0837": "long",  "scored_0001": "long",  "scored_0799": "long",
    "scored_0774": "long",  "scored_0970": "long",
}
STEP5_IDS = sorted(STEP5_GROUPS.keys())
STEP5_SET = set(STEP5_IDS)

BEAM_CPP_SRC = r'''
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using u64 = uint64_t;
using u128 = __uint128_t;

static inline double now_s() {
    using clk = chrono::steady_clock;
    static auto t0 = clk::now();
    return chrono::duration<double>(clk::now() - t0).count();
}
struct Puz {
    string id;
    vector<u64> starts, targets;
    u64 limit;
    int regs;
    unordered_set<u64> start_set, target_set;
};
struct Ins { char op; int i, j, d; };
struct Def { char op; u64 a, b; };

static bool compile_dag(const Puz& p, const unordered_map<u64, Def>& defs, vector<Ins>& out_prog) {
    unordered_set<u64> need; vector<u64> st;
    for (u64 t : p.targets) if (!p.start_set.count(t) && !need.count(t)) {
        if (!defs.count(t)) return false;
        need.insert(t); st.push_back(t);
    }
    while (!st.empty()) {
        u64 v = st.back(); st.pop_back();
        auto it = defs.find(v); if (it == defs.end()) return false;
        for (u64 x : {it->second.a, it->second.b}) if (!p.start_set.count(x) && !need.count(x)) {
            if (!defs.count(x)) return false;
            need.insert(x); st.push_back(x);
        }
    }
    unordered_map<u64, int> indeg; unordered_map<u64, vector<u64>> adj;
    for (u64 v : need) {
        const Def& df = defs.at(v); int deg = 0;
        if (need.count(df.a)) { adj[df.a].push_back(v); deg++; }
        if (df.b != df.a && need.count(df.b)) { adj[df.b].push_back(v); deg++; }
        indeg[v] = deg;
    }
    vector<u64> ready, order;
    for (u64 v : need) if (indeg[v] == 0) ready.push_back(v);
    while (!ready.empty()) {
        sort(ready.begin(), ready.end());
        u64 v = ready.back(); ready.pop_back(); order.push_back(v);
        for (u64 nxt : adj[v]) if (--indeg[nxt] == 0) ready.push_back(nxt);
    }
    if (order.size() != need.size()) return false;
    unordered_map<u64, int> last_use;
    for (int i = 0; i < (int)order.size(); ++i) {
        const Def& df = defs.at(order[i]);
        last_use[df.a] = max(last_use[df.a], i);
        last_use[df.b] = max(last_use[df.b], i);
    }
    vector<u64> rv(p.regs, 0); unordered_map<u64, int> vr;
    for (size_t i = 0; i < p.starts.size(); ++i) { rv[i] = p.starts[i]; vr[p.starts[i]] = (int)i; }
    out_prog.clear();
    for (int idx = 0; idx < (int)order.size(); ++idx) {
        u64 v = order[idx]; const Def& df = defs.at(v);
        auto ia = vr.find(df.a), ib = vr.find(df.b);
        if (ia == vr.end() || ib == vr.end()) return false;
        int rd = -1;
        for (int r = 0; r < p.regs; ++r) if (rv[r] == 0) { rd = r; break; }
        if (rd < 0) for (int r = 0; r < p.regs; ++r) {
            if (!last_use.count(rv[r]) || last_use[rv[r]] <= idx) { rd = r; break; }
        }
        if (rd < 0) return false;
        if (rv[rd]) vr.erase(rv[rd]);
        rv[rd] = v; vr[v] = rd;
        out_prog.push_back({df.op, ia->second, ib->second, rd});
    }
    return true;
}

static void emit_prog(const vector<Ins>& prog) {
    printf("BEST %zu", prog.size());
    for (auto& ins : prog) printf(" %c %d %d %d", ins.op, ins.i, ins.j, ins.d);
    printf("\n"); fflush(stdout);
}

int main() {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    Puz p; double budget; u64 seed; int ns, nt;
    if (!(cin >> p.id >> p.limit >> p.regs >> budget >> seed >> ns >> nt)) return 1;
    p.starts.resize(ns); for (int i = 0; i < ns; ++i) { cin >> p.starts[i]; p.start_set.insert(p.starts[i]); }
    p.targets.resize(nt); for (int i = 0; i < nt; ++i) { cin >> p.targets[i]; p.target_set.insert(p.targets[i]); }

    double deadline = now_s() + budget;
    mt19937_64 rng(seed);
    int best_len = INT_MAX, beams = 0, nodes = 0;
    struct State { vector<u64> need; unordered_map<u64, Def> defs; double score; };
    auto h_score = [&](const vector<u64>& need, int ops) -> double {
        double h = (double)ops;
        for (u64 v : need) h += 0.65 * log2((double)v + 1.0);
        for (size_t i = 1; i < need.size(); ++i) {
            u64 d = need[i] - need[i - 1];
            if (d > 0 && d < need[i] / 16) h -= 0.4;
        }
        return h;
    };
    const int W = 48; // Tuned up from 32 on Step 4
    while (now_s() < deadline || beams == 0) {
        beams++;
        State init;
        for (u64 t : p.targets) if (!p.start_set.count(t)) init.need.push_back(t);
        sort(init.need.begin(), init.need.end());
        init.need.erase(unique(init.need.begin(), init.need.end()), init.need.end());
        if (init.need.empty()) { emit_prog({}); best_len = 0; break; }
        init.score = h_score(init.need, 0);
        vector<State> beam = {init};
        bool solved = false;
        int max_steps = min(400, best_len < INT_MAX ? best_len - 1 : 400);
        for (int step = 1; step <= max_steps && now_s() < deadline && !beam.empty(); ++step) {
            vector<State> nxt; unordered_set<u64> seen_hash;
            for (const auto& st : beam) {
                if (now_s() >= deadline) break;
                nodes++;
                size_t pick = st.need.size() - 1;
                if (beams > 1 && st.need.size() > 1 && (rng() % 3 == 0)) pick = rng() % st.need.size();
                u64 v = st.need[pick];
                auto propose = [&](char op, u64 a, u64 b) {
                    if (a < 1 || b < 1 || a > p.limit || b > p.limit || a == v || b == v) return;
                    if (st.defs.count(a) || st.defs.count(b)) return;
                    vector<u64> nn; nn.reserve(st.need.size() + 2);
                    for (size_t i = 0; i < st.need.size(); ++i) if (i != pick) nn.push_back(st.need[i]);
                    for (u64 x : {a, b}) if (!p.start_set.count(x) && !st.defs.count(x) && !binary_search(nn.begin(), nn.end(), x)) nn.push_back(x);
                    sort(nn.begin(), nn.end()); nn.erase(unique(nn.begin(), nn.end()), nn.end());
                    u64 hh = 1469598103934665603ULL;
                    for (u64 x : nn) { hh ^= x; hh *= 1099511628211ULL; }
                    if (!seen_hash.insert(hh).second) return;
                    State ns; ns.need = std::move(nn); ns.defs = st.defs; ns.defs[v] = {op, a, b};
                    ns.score = h_score(ns.need, step) + (beams > 1 ? ((double)(rng() % 100) * 0.008) : 0.0);
                    if (ns.need.empty()) {
                        vector<Ins> prog;
                        if (compile_dag(p, ns.defs, prog) && (int)prog.size() < best_len) {
                            best_len = (int)prog.size(); emit_prog(prog); solved = true;
                        }
                    } else nxt.push_back(std::move(ns));
                };
                if (v % 2 == 0) propose('+', v / 2, v / 2);
                else { propose('+', v - 1, 1); if (v + 1 <= p.limit) propose('-', v + 1, 1); }
                u64 sq = (u64)llround(sqrt((long double)v));
                if (sq >= 2 && (u128)sq * sq == v) propose('*', sq, sq);
                for (u64 s : p.starts) {
                    if (v > s) propose('+', v - s, s);
                    if (v <= p.limit - s) propose('-', v + s, s);
                    if (s > 1 && v % s == 0) propose('*', v / s, s);
                    if (s > 1 && (u128)v * s <= p.limit) propose('/', v * s, s);
                }
                for (size_t i = 0; i < st.need.size(); ++i) if (i != pick) {
                    u64 u = st.need[i];
                    if (v > u && v - u < v / 2) propose('+', u, v - u);
                    if (u > 1 && v % u == 0) propose('*', u, v / u);
                    if (u > v && u - v < u / 2) propose('-', u, u - v);
                }
                for (u64 d : {3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL, 9ULL, 10ULL, 16ULL, 32ULL, 64ULL})
                    if (v > d && v % d == 0) propose('*', v / d, d);
                if (st.need.size() > 1) for (size_t j = 0; j < st.need.size() && j < 8; ++j) if (j != pick) {
                    u64 g = std::gcd(v, st.need[j]);
                    if (g > 10 && g < v) propose('*', v / g, g);
                }
                if (v == 1) propose('/', p.starts[0], p.starts[0]);
            }
            if (solved) break;
            if ((int)nxt.size() > W) {
                nth_element(nxt.begin(), nxt.begin() + W, nxt.end(),
                            [](const State& a, const State& b){ return a.score < b.score; });
                nxt.resize(W);
            }
            beam = std::move(nxt);
        }
        if (now_s() >= deadline) break;
    }
    printf("STAT beams=%d nodes=%d best=%d\n", beams, nodes, best_len);
    return 0;
}
'''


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
        if not isinstance(ins, list) or len(ins) != 4:
            raise ValueError("bad ins")
        op, i, j, d = ins
        if op not in VALID_OPS or type(i) is not int or type(j) is not int or type(d) is not int:
            raise ValueError("bad types")
        if not (0 <= i < nregs and 0 <= j < nregs and 0 <= d < nregs):
            raise ValueError("bad reg")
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
    """Lightweight length-preserving one-use SSA intermediate rewrite (inspired by jone520/rewrite.py)."""
    rng = random.Random(seed)
    st, tset, L, nregs = puz["starts"], puz["target_set"], puz["limit"], puz["regs"]
    q = [list(z) for z in prog]
    for _ in range(6):
        regs = list(st) + [None] * (nregs - len(st))
        labels = [-1] * nregs
        uses = defaultdict(list)
        states = []
        seq = []
        wires = set(st)
        for idx, (op, i, j, d) in enumerate(q):
            states.append([(r, v) for r, v in enumerate(regs) if v is not None])
            a, b = regs[i], regs[j]
            v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
            seq.append(v); wires.add(v)
            for r in {i, j}: uses[labels[r]].append(idx)
            regs[d] = v; labels[d] = idx
        cands = [idx for idx in range(len(q)) if len(uses[idx]) == 1 and seq[idx] not in tset]
        if not cands: break
        rng.shuffle(cands)
        done = False
        for i in cands[:20]:
            j = uses[i][0]; d = q[i][3]; out = q[j][3]; z = seq[j]
            inv = {}
            st_j = dict(states[j])
            for r, v in states[j]:
                if r == d: continue
                for w, op2, f in (
                    (z - v, "+", 0), (z + v, "-", 0), (v - z, "-", 1),
                    (z // v if z % v == 0 else 0, "*", 0),
                    (z * v if z * v <= L else 0, "/", 0),
                    (v // z if z > 0 and v % z == 0 else 0, "/", 1),
                ):
                    if 1 <= w <= L and w not in wires:
                        inv[w] = (r, op2, f)
            if not inv: continue
            s_i = states[i]
            for a_idx in range(len(s_i)):
                r, x = s_i[a_idx]
                for b_idx in range(a_idx, len(s_i)):
                    s, y = s_i[b_idx]
                    opts = []
                    if x + y <= L: opts.append((x + y, "+", r, s))
                    if x != y:
                        opts.append((x - y, "-", r, s) if x > y else (y - x, "-", s, r))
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
                                verify_and_values(puz, q)
                                done = True; break
                            except Exception:
                                q = snap
                    if done: break
                if done: break
            if done: break
        if not done: break
    try:
        _, sv = verify_and_values(puz, q)
        return sv
    except Exception:
        return None


def parse_prog(stdout: str, puz: dict):
    best_p = None; best_l = None
    for ln in stdout.splitlines():
        if ln.startswith("BEST ") or ln.startswith("PLAN "):
            toks = ln.split()
            n, body = (int(toks[1]), toks[2:]) if ln.startswith("BEST ") else (int(toks[3]), toks[4:])
            if len(body) == 4 * n:
                prog = [[body[4 * k], int(body[4 * k + 1]), int(body[4 * k + 2]), int(body[4 * k + 3])] for k in range(n)]
                try:
                    L, _ = verify_and_values(puz, prog)
                    if best_l is None or L < best_l: best_l = L; best_p = prog
                except Exception:
                    pass
    return best_l, best_p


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


def run_beam(exe: Path, puz: dict, budget: float, seed: int):
    inp = (f"{puz['id']} {puz['limit']} {puz['regs']} {budget:.1f} {seed} {len(puz['starts'])} {len(puz['targets'])}\n"
           + " ".join(str(x) for x in puz["starts"]) + "\n"
           + " ".join(str(x) for x in puz["targets"]) + "\n")
    try:
        r = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, timeout=int(budget) + 25)
        L, prog = parse_prog(r.stdout, puz)
        return {"id": puz["id"], "best_len": L, "prog": prog, "rc": r.returncode}
    except subprocess.TimeoutExpired:
        return {"id": puz["id"], "best_len": None, "prog": None, "rc": -9}


def run_long(exe: Path, cwd: Path, puz: dict, budget: float, seed: int, parents, base_len: int, mode: int = 6):
    # Guard against MV=512 abort in jone520/simd.h
    if any(len(vs) + len(puz["starts"]) > 505 for vs in parents):
        return {"id": puz["id"], "best_len": None, "prog": None, "rc": -512}
    lines = [f"{puz['id']} {seed} {mode} {base_len} 1 {budget:.1f} {max(5.0, budget / 4.0):.1f} {len(parents)}"]
    for vs in parents:
        lines.append(f"{len(vs)} " + " ".join(str(x) for x in vs))
    try:
        r = subprocess.run([str(exe)], input="\n".join(lines) + "\n", cwd=str(cwd), capture_output=True, text=True, timeout=int(budget) + 45)
        L, prog = parse_prog(r.stdout, puz)
        return {"id": puz["id"], "best_len": L, "prog": prog, "rc": r.returncode}
    except subprocess.TimeoutExpired:
        return {"id": puz["id"], "best_len": None, "prog": None, "rc": -9}


def min_peak_schedule(puz: dict, defs: dict):
    st, tset, nr = puz["starts"], puz["target_set"], puz["regs"]
    start_set = set(st)
    need = set(); stk = [t for t in tset if t not in start_set]
    while stk:
        v = stk.pop()
        if v in need or v in start_set: continue
        if v not in defs: return None
        need.add(v); stk.extend([defs[v][1], defs[v][2]])
    deps = {v: {x for x in (defs[v][1], defs[v][2]) if x in need} for v in need}
    users = defaultdict(set)
    for v in need:
        for x in (defs[v][1], defs[v][2]): users[x].add(v)
    rem = {x: len(users[x]) for x in users}
    ready = {v for v in need if not deps[v]}
    live = set(start_set); order = []
    while ready:
        pick = max(ready, key=lambda v: (sum(1 for x in {defs[v][1], defs[v][2]} if x in live and rem.get(x, 0) == 1) - 1, -len(users.get(v, ()))))
        ready.remove(pick); order.append(pick); live.add(pick)
        for x in {defs[pick][1], defs[pick][2]}:
            if x in rem:
                rem[x] -= 1
                if rem[x] == 0 and x in live: live.discard(x)
        for nxt in users.get(pick, ()):
            if nxt in deps:
                deps[nxt].discard(pick)
                if not deps[nxt]: ready.add(nxt)
    if len(order) != len(need): return None
    last_use = {}
    for idx, v in enumerate(order):
        _, a, b = defs[v]; last_use[a] = idx; last_use[b] = idx
    rv = [None] * nr; vr = {}
    for i, s in enumerate(st): rv[i] = s; vr[s] = i
    prog = []
    for idx, v in enumerate(order):
        op, a, b = defs[v]
        ra, rb = vr[a], vr[b]
        rd = next((r for r in range(nr) if rv[r] is None), None)
        if rd is None: rd = next((r for r in range(nr) if last_use.get(rv[r], -1) <= idx), None)
        if rd is None: return None
        if rv[rd] is not None: del vr[rv[rd]]
        rv[rd] = v; vr[v] = rd; prog.append([op, ra, rb, rd])
    return prog


def run_milp_cross(puz: dict, progs, base_len: int, budget: float = 20.0):
    t0 = time.time()
    st, tset, lim, nr = puz["starts"], puz["target_set"], puz["limit"], puz["regs"]
    start_set = set(st)
    vset = set(start_set)
    edges_set = set()
    for pr in progs:
        regs = [None] * nr
        for i, s in enumerate(st): regs[i] = s
        for op, i, j, d in pr:
            a, b = regs[i], regs[j]
            v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
            regs[d] = v; vset.add(v)
            if v not in start_set:
                aa, bb = (b, a) if (op in ("+", "*") and a > b) else (a, b)
                edges_set.add((v, op, aa, bb))
    nodes = sorted(vset - start_set)
    nidx = {v: k for k, v in enumerate(nodes)}
    # Add ALL missing cross-program edges (v = a op b) when near-frontier union stays compact (<= 850)!
    nE_obs = len(edges_set)
    if len(vset) <= 850:
        vl = sorted(vset)
        for i, a in enumerate(vl):
            for j in range(i, len(vl)):
                b = vl[j]
                s = a + b
                if s <= lim and s in nidx and s != a and s != b: edges_set.add((s, "+", a, b))
                if b > a and (b - a) in nidx and (b - a) != a and (b - a) != b: edges_set.add((b - a, "-", b, a))
                p_ = a * b
                if p_ <= lim and p_ in nidx and p_ != a and p_ != b: edges_set.add((p_, "*", a, b))
                if b > a and a > 0 and b % a == 0:
                    q = b // a
                    if q in nidx and q != a and q != b: edges_set.add((q, "/", b, a))
    edges = sorted(edges_set)
    nV, nE = len(nodes), len(edges)
    if nV == 0 or nE == 0:
        return {"id": puz["id"], "best_len": None, "prog": None, "rc": 0, "stat": "empty"}
    c = np.zeros(nV + nE); c[:nV] = 1.0
    rows, cols, data, lb, ub = [], [], [], [], []
    rc = 0; in_e = defaultdict(list)
    for ei, (v, op, a, b) in enumerate(edges):
        in_e[v].append(ei)
        rows.extend([rc, rc]); cols.extend([nV + ei, nidx[v]]); data.extend([1.0, -1.0]); lb.append(-np.inf); ub.append(0.0); rc += 1
        if a in nidx:
            rows.extend([rc, rc]); cols.extend([nV + ei, nidx[a]]); data.extend([1.0, -1.0]); lb.append(-np.inf); ub.append(0.0); rc += 1
        if b != a and b in nidx:
            rows.extend([rc, rc]); cols.extend([nV + ei, nidx[b]]); data.extend([1.0, -1.0]); lb.append(-np.inf); ub.append(0.0); rc += 1
    for vi, v in enumerate(nodes):
        if v in tset:
            rows.append(rc); cols.append(vi); data.append(1.0); lb.append(1.0); ub.append(1.0); rc += 1
        es = in_e[v]
        if es:
            for ei in es: rows.append(rc); cols.append(nV + ei); data.append(1.0)
            rows.append(rc); cols.append(vi); data.append(-1.0); lb.append(0.0); ub.append(np.inf); rc += 1
    cuts = 0; best_l = None; best_p = None; st_str = ""
    while time.time() - t0 < budget - 0.5:
        A = csc_matrix((data, (rows, cols)), shape=(rc, nV + nE))
        res = milp(c=c, integrality=np.ones(nV + nE, dtype=int),
                   bounds=Bounds(np.zeros(nV + nE), np.ones(nV + nE)),
                   constraints=LinearConstraint(A, lb, ub),
                   options={"time_limit": max(0.5, budget - (time.time() - t0)), "presolve": True})
        if res.x is None: st_str = f"no_sol_{res.status}"; break
        chosen = {}; cidx = {}
        for ei, (v, op, a, b) in enumerate(edges):
            if res.x[nV + ei] > 0.5 and v not in chosen:
                chosen[v] = (op, a, b); cidx[v] = ei
        color = {}; cyc = None
        for v in list(chosen):
            if color.get(v, 0): continue
            path = []; pos = {}; stk = [(v, 0)]
            while stk:
                u, s_ = stk.pop()
                if s_ == 0:
                    if color.get(u, 0) == 2: continue
                    color[u] = 1; pos[u] = len(path); path.append(u); stk.append((u, 1))
                    for w in (chosen[u][1], chosen[u][2]):
                        if w in chosen:
                            if color.get(w, 0) == 1: cyc = [cidx[z] for z in path[pos[w]:]]; break
                            elif color.get(w, 0) == 0: stk.append((w, 0))
                    if cyc is not None: break
                else: color[u] = 2; path.pop(); del pos[u]
            if cyc is not None: break
        if cyc is not None:
            for ei in cyc: rows.append(rc); cols.append(nV + ei); data.append(1.0)
            lb.append(-np.inf); ub.append(float(len(cyc) - 1)); rc += 1; cuts += 1; continue
        pr = min_peak_schedule(puz, chosen)
        if pr is not None:
            try:
                L, _ = verify_and_values(puz, pr)
                best_l = L; best_p = pr; st_str = f"acyc_ok_{L}"
            except Exception:
                st_str = "verify_fail"
        else:
            st_str = f"reg_spill_48_len{len(chosen)}"
        break
    return {"id": puz["id"], "best_len": best_l, "prog": best_p, "rc": 0,
            "stat": f"nV={nV} nE_obs={nE_obs} nE={nE} cuts={cuts} {st_str}"}


def save_csv(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            w.writerow([pid, json.dumps(best[pid], separators=(",", ":"))])
    os.replace(tmp, path)


def main():
    print("=== Santa 2026 Step 5: Disjoint Holdout Validation (step5_50, 3 seeds) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    all_puz = load_puzzles(puzzles_csv)
    puzzles = {pid: all_puz[pid] for pid in STEP5_IDS}

    beam_cpp = WORK / "beam_w48.cpp"; beam_cpp.write_text(BEAM_CPP_SRC, encoding="utf-8")
    exe_beam = WORK / "beam_w48"
    subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", str(beam_cpp), "-o", str(exe_beam)], check=True)
    run_cwd = WORK / "run_dual"; (run_cwd / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(puzzles_csv, run_cwd / "data" / "puzzles.csv")
    exe_long, eng_dir = build_jone520_long()

    # Harvest best public portfolio (v9 = 123,730) + near-frontier diverse parents (<= v9+16)
    best_all = {}
    pool_near = defaultdict(dict)  # pid -> {tuple(vals): (L, prog)}
    skip_tokens = ("puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
                   "provenance", "credits", "sources", "lengths", "history", "race", "regcheck", "search_stats", "families")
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
                    if pid not in all_puz: continue
                    if is_bank and pid not in STEP5_SET: continue
                    try:
                        pr = json.loads(row[ip])
                        L, sv = verify_and_values(all_puz[pid], pr)
                    except Exception:
                        continue
                    if pid not in best_all or L < len(best_all[pid]): best_all[pid] = pr
                    if pid in STEP5_SET:
                        k = tuple(sv)
                        if k not in pool_near[pid] or L < pool_near[pid][k][0]:
                            pool_near[pid][k] = (L, pr)
        except Exception:
            pass
    tot_in = sum(len(best_all[p]) for p in all_puz)
    v9_lens = {pid: len(best_all[pid]) for pid in STEP5_IDS}
    v9_vals = {pid: verify_and_values(puzzles[pid], best_all[pid])[1] for pid in STEP5_IDS}
    print(f"[PUBLIC BASELINE] total_1000={tot_in}  step5_50_sum={sum(v9_lens.values())}", flush=True)

    # Filter strictly near-frontier programs (L <= v9 + 16) + synthesize 4 SSA-rewritten fresh parents per puzzle!
    near_parents = {}
    near_progs = {}
    for pid in STEP5_IDS:
        bl = v9_lens[pid]; bsv = v9_vals[pid]; bk = tuple(bsv)
        items = [(L, k, pr) for k, (L, pr) in pool_near[pid].items() if L <= bl + 16]
        items.sort(key=lambda x: x[0])
        near_progs[pid] = [pr for _, _, pr in items[:40]]
        sel = [bsv]; sel_s = [set(bsv)]
        cands = [(L, k) for L, k, _ in items if k != bk][:120]
        while cands and len(sel) < 28:
            bi = max(range(len(cands)), key=lambda i: min(min(len(set(cands[i][1]) ^ s) for s in sel_s[-6:]), 120) - 2.5 * (cands[i][0] - bl))
            sel.append(list(cands.pop(bi)[1])); sel_s.append(set(sel[-1]))
        # Add up to 4 fresh SSA-rewritten same-length parents from rewrite.py!
        for rs in range(4):
            rv = ssa_rewrite_vals(puzzles[pid], best_all[pid], seed=7000 + rs)
            if rv and tuple(rv) != bk and len(rv) + len(puzzles[pid]["starts"]) <= 505:
                sel.append(rv)
        near_parents[pid] = sel

    out = {"public_total_1000": tot_in, "step5_v9_lens": v9_lens, "groups": STEP5_GROUPS,
           "seeds": SEEDS, "beam_only_cold": {}, "hybrid_beam_to_long": {},
           "long_splice_warm_v9": {}, "milp_cross_near_v9": {}, "own_wins": []}
    wins = []

    def checkpoint():
        (WORK / "step5_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 1) beam_only_cold (3 seeds x 24s) — pure own search baseline!
    for sd in SEEDS:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rows = list(ex.map(lambda pid: run_beam(exe_beam, puzzles[pid], 24.0, sd), STEP5_IDS))
        lens = {r["id"]: r["best_len"] for r in rows}
        errs = sum(1 for r in rows if r["rc"] != 0 or r["best_len"] is None)
        gaps = [lens[p] - v9_lens[p] for p in STEP5_IDS if lens[p] is not None]
        out["beam_only_cold"][str(sd)] = {"lens": lens, "errs": errs, "mean_gap_v9": round(sum(gaps) / len(gaps), 2) if gaps else None}
        print(f"[BEAM_ONLY seed={sd}] solved={50-errs}/50 mean_gap_v9={out['beam_only_cold'][str(sd)]['mean_gap_v9']}", flush=True)
        checkpoint()

    # 2) hybrid_beam_to_long (3 seeds x (8s beam + 16s long.cpp)) — pure own search, 0 public parents!
    def run_hybrid_one(pid, sd):
        rb = run_beam(exe_beam, puzzles[pid], 8.0, sd)
        if rb["prog"] is None:
            return {"id": pid, "beam_len": None, "best_len": None, "prog": None, "rc": rb["rc"]}
        bl, bsv = verify_and_values(puzzles[pid], rb["prog"])
        rl = run_long(exe_long, run_cwd, puzzles[pid], 16.0, sd + 17, [bsv], bl, mode=6)
        if rl["prog"] is not None and rl["best_len"] < bl:
            return {"id": pid, "beam_len": bl, "best_len": rl["best_len"], "prog": rl["prog"], "rc": rl["rc"]}
        return {"id": pid, "beam_len": bl, "best_len": bl, "prog": rb["prog"], "rc": rl["rc"]}

    for sd in SEEDS:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rows = list(ex.map(lambda pid: run_hybrid_one(pid, sd), STEP5_IDS))
        lens = {r["id"]: r["best_len"] for r in rows}
        errs = sum(1 for r in rows if r["rc"] != 0 or r["best_len"] is None)
        gaps = [lens[p] - v9_lens[p] for p in STEP5_IDS if lens[p] is not None]
        saved_vs_beam = sum(out["beam_only_cold"][str(sd)]["lens"][p] - lens[p]
                            for p in STEP5_IDS
                            if out["beam_only_cold"][str(sd)]["lens"][p] is not None and lens[p] is not None)
        for r in rows:
            if r["prog"] is not None and r["best_len"] < len(best_all[r["id"]]):
                wins.append(("hybrid_cold", sd, r["id"], len(best_all[r["id"]]), r["best_len"]))
                best_all[r["id"]] = r["prog"]
        out["hybrid_beam_to_long"][str(sd)] = {
            "lens": lens, "errs": errs,
            "mean_gap_v9": round(sum(gaps) / len(gaps), 2) if gaps else None,
            "saved_vs_beam_only": saved_vs_beam,
        }
        print(f"[HYBRID_BEAM->LONG seed={sd}] solved={50-errs}/50 mean_gap_v9={out['hybrid_beam_to_long'][str(sd)]['mean_gap_v9']} saved_vs_beam_only={saved_vs_beam:+d}", flush=True)
        checkpoint()

    # 3) long_splice_warm_v9 (3 seeds x 30s) — own search on live frontier + rewrite.py SSA basins!
    for sd in SEEDS:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rows = list(ex.map(lambda pid: run_long(exe_long, run_cwd, puzzles[pid], 30.0, sd + 1000, near_parents[pid], v9_lens[pid], mode=6), STEP5_IDS))
        saved_v9 = 0; errs = 0
        row_sum = []
        for r in rows:
            pid = r["id"]
            if r["rc"] != 0: errs += 1
            if r["prog"] is not None and r["best_len"] < v9_lens[pid]:
                saved_v9 += (v9_lens[pid] - r["best_len"])
                if r["best_len"] < len(best_all[pid]):
                    wins.append(("long_warm_v9", sd, pid, len(best_all[pid]), r["best_len"]))
                    best_all[pid] = r["prog"]
                row_sum.append({"id": pid, "v9": v9_lens[pid], "new": r["best_len"], "rc": r["rc"]})
        out["long_splice_warm_v9"][str(sd)] = {"saved_vs_v9": saved_v9, "errs": errs, "wins": row_sum}
        print(f"[LONG_WARM_V9 seed={sd}] saved_vs_v9={saved_v9} errs={errs} wins={row_sum}", flush=True)
        checkpoint()

    # 4) milp_cross_near_v9 (1 deterministic pass x 20s) — strictly near-frontier cross-program edges!
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        mrows = list(ex.map(lambda pid: run_milp_cross(puzzles[pid], near_progs[pid], v9_lens[pid], 20.0), STEP5_IDS))
    msaved = 0; msum = []
    for r in mrows:
        pid = r["id"]
        if r["prog"] is not None and r["best_len"] < v9_lens[pid]:
            msaved += (v9_lens[pid] - r["best_len"])
            if r["best_len"] < len(best_all[pid]):
                wins.append(("milp_cross", 0, pid, len(best_all[pid]), r["best_len"]))
                best_all[pid] = r["prog"]
        msum.append({"id": pid, "v9": v9_lens[pid], "new": r["best_len"], "stat": r["stat"]})
    out["milp_cross_near_v9"] = {"saved_vs_v9": msaved, "rows": msum}
    print(f"[MILP_CROSS_NEAR_V9] saved_vs_v9={msaved}", flush=True)

    # Save validated submission & summary
    out["own_wins"] = wins
    out["final_total_1000"] = sum(len(best_all[p]) for p in all_puz)
    out["own_search_gain_total"] = tot_in - out["final_total_1000"]
    out["elapsed_sec"] = round(time.time() - T0, 1)
    out["hybrid_summary"] = {
        "mean_saved_vs_beam": round(statistics.mean(out["hybrid_beam_to_long"][str(s)]["saved_vs_beam_only"] for s in SEEDS), 1),
        "std_saved_vs_beam": round(statistics.pstdev(out["hybrid_beam_to_long"][str(s)]["saved_vs_beam_only"] for s in SEEDS), 1),
    }
    checkpoint()
    save_csv(all_puz, best_all, WORK / "submission.csv")

    # Clean temp build trees using Path (fixed from Step 4!)
    shutil.rmtree(eng_dir, ignore_errors=True)
    shutil.rmtree(run_cwd, ignore_errors=True)
    beam_cpp.unlink(missing_ok=True)
    exe_beam.unlink(missing_ok=True)
    Path(exe_long).unlink(missing_ok=True)
    print(f"=== STEP 5 DONE: public_in={tot_in} final={out['final_total_1000']} own_gain={out['own_search_gain_total']} elapsed={out['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
