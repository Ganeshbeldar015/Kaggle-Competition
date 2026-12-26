#!/usr/bin/env python3
"""
Santa 2026 Step 4 Head-to-Head Benchmark (4-core CPU, equal 30s/puzzle/method budget).
Compares all 6 requested methods on the exact 20 puzzles from Step 3 (step4_20):
  short (6): scored_0560, scored_0029, scored_0500, scored_0118, scored_0178, scored_0835
  med   (8): scored_0963, scored_0691, scored_0164, scored_0833, scored_0089, scored_0557, scored_0488, scored_0670
  long  (6): scored_0692, scored_0179, scored_0357, scored_0580, scored_0744, scored_0209

Methods tested (each gets 30.0s per puzzle on 1 core; 4 puzzles run in parallel):
  a) beam_back        : C++20 backward beam search from targets (cold)
  b) shared_helper    : C++20 forward shared-helper construction from scratch (cold)
  c) lns_sa_sideways  : jone520 long.cpp dual-trajectory slow cooling + splice (warm v8 + cold common_init)
  d) swap_2for1_3for2 : C++20 exact value-graph 2-for-1, 3-for-2, and sideways 2-for-2 swaps (warm v8 + cold common_init)
  e) exact_bfs        : C++20 exact BFS over reachable value sets (cold)
  f) milp_recomb      : Python + HiGHS (scipy.optimize.milp) hypergraph recombination over pooled public programs

Reports BOTH:
  - saved vs v8 frontier (123,731) per core-hour
  - saved vs common_init (unoptimized shared baseline from 1s greedy pass) per core-hour
Every candidate program is strictly validated by arbitrary-precision Python replay.
"""
import concurrent.futures, csv, glob, json, os, shutil, subprocess, time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

csv.field_size_limit(1 << 28)
WORK = Path("/kaggle/working")
T0 = time.time()
BUDGET_S = 30.0
VALID_OPS = {"+", "-", "*", "/"}

STEP4_GROUPS = {
    "scored_0560": "short", "scored_0029": "short", "scored_0500": "short",
    "scored_0118": "short", "scored_0178": "short", "scored_0835": "short",
    "scored_0963": "med",   "scored_0691": "med",   "scored_0164": "med",
    "scored_0833": "med",   "scored_0089": "med",   "scored_0557": "med",
    "scored_0488": "med",   "scored_0670": "med",
    "scored_0692": "long",  "scored_0179": "long",  "scored_0357": "long",
    "scored_0580": "long",  "scored_0744": "long",  "scored_0209": "long",
}
STEP4_IDS = list(STEP4_GROUPS.keys())
STEP4_SET = set(STEP4_IDS)

CPP_METHODS_SRC = r'''
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <climits>
#include <numeric>
#include <queue>
#include <random>
#include <set>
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

// Compute topological schedule using up to nregs registers (evicts dead values first, else furthest-next-use).
static bool compile_dag(const Puz& p, const unordered_map<u64, Def>& defs, vector<Ins>& out_prog) {
    // Collect needed values by backward DFS from targets.
    unordered_set<u64> need;
    vector<u64> st;
    for (u64 t : p.targets) {
        if (!p.start_set.count(t) && !need.count(t)) {
            if (!defs.count(t)) return false;
            need.insert(t);
            st.push_back(t);
        }
    }
    while (!st.empty()) {
        u64 v = st.back(); st.pop_back();
        auto it = defs.find(v);
        if (it == defs.end()) return false;
        for (u64 x : {it->second.a, it->second.b}) {
            if (!p.start_set.count(x) && !need.count(x)) {
                if (!defs.count(x)) return false;
                need.insert(x);
                st.push_back(x);
            }
        }
    }
    // Kahn topological order (prefer smallest/earliest).
    unordered_map<u64, int> indeg;
    unordered_map<u64, vector<u64>> adj;
    for (u64 v : need) {
        const Def& df = defs.at(v);
        int deg = 0;
        if (need.count(df.a)) { adj[df.a].push_back(v); deg++; }
        if (df.b != df.a && need.count(df.b)) { adj[df.b].push_back(v); deg++; }
        indeg[v] = deg;
    }
    vector<u64> ready;
    for (u64 v : need) if (indeg[v] == 0) ready.push_back(v);
    vector<u64> order;
    order.reserve(need.size());
    while (!ready.empty()) {
        sort(ready.begin(), ready.end());
        u64 v = ready.back(); ready.pop_back();
        order.push_back(v);
        for (u64 nxt : adj[v]) {
            if (--indeg[nxt] == 0) ready.push_back(nxt);
        }
    }
    if (order.size() != need.size()) return false;

    // Register allocation (Belady furthest-next-use; targets only need to appear once!).
    int m = (int)order.size();
    unordered_map<u64, int> last_use;
    for (int idx = 0; idx < m; ++idx) {
        const Def& df = defs.at(order[idx]);
        last_use[df.a] = max(last_use[df.a], idx);
        last_use[df.b] = max(last_use[df.b], idx);
    }
    vector<u64> reg_val(p.regs, 0);
    unordered_map<u64, int> val_reg;
    for (size_t i = 0; i < p.starts.size(); ++i) {
        reg_val[i] = p.starts[i];
        val_reg[p.starts[i]] = (int)i;
    }
    out_prog.clear();
    out_prog.reserve(m);
    for (int idx = 0; idx < m; ++idx) {
        u64 v = order[idx];
        const Def& df = defs.at(v);
        auto ia = val_reg.find(df.a), ib = val_reg.find(df.b);
        if (ia == val_reg.end() || ib == val_reg.end()) return false;
        int ra = ia->second, rb = ib->second;
        int rd = -1;
        for (int r = 0; r < p.regs; ++r) {
            if (reg_val[r] == 0) { rd = r; break; }
        }
        if (rd < 0) {
            for (int r = 0; r < p.regs; ++r) {
                u64 rv = reg_val[r];
                if (last_use.find(rv) == last_use.end() || last_use[rv] <= idx) {
                    rd = r; break;
                }
            }
        }
        if (rd < 0) return false;
        if (reg_val[rd] != 0) val_reg.erase(reg_val[rd]);
        reg_val[rd] = v;
        val_reg[v] = rd;
        out_prog.push_back({df.op, ra, rb, rd});
    }
    return true;
}

// Reconstruct valid defs from a value set (BFS derivations from starts), pruning unused.
static bool defs_from_set(const Puz& p, const vector<u64>& vals, unordered_map<u64, Def>& defs) {
    defs.clear();
    unordered_set<u64> reach(p.starts.begin(), p.starts.end());
    unordered_set<u64> vset(vals.begin(), vals.end());
    for (u64 s : p.starts) vset.erase(s);
    vector<u64> cur(reach.begin(), reach.end());
    bool progress = true;
    while (progress && !vset.empty()) {
        progress = false;
        vector<u64> added;
        // Check each unreached target v in vset against cur.
        vector<u64> rem;
        for (u64 v : vset) {
            bool ok = false;
            Def df{'+', 0, 0};
            for (size_t i = 0; i < cur.size() && !ok; ++i) {
                u64 a = cur[i];
                if (v > a && reach.count(v - a)) { df = {'+', a, v - a}; ok = true; }
                else if (v <= p.limit - a && reach.count(v + a)) { df = {'-', v + a, a}; ok = true; }
                else if (a > 0 && v % a == 0 && reach.count(v / a)) { df = {'*', a, v / a}; ok = true; }
                else if ((u128)v * (u128)a <= (u128)p.limit && reach.count(v * a)) { df = {'/', v * a, a}; ok = true; }
            }
            if (ok) {
                defs[v] = df;
                added.push_back(v);
                progress = true;
            } else {
                rem.push_back(v);
            }
        }
        for (u64 v : added) { reach.insert(v); cur.push_back(v); }
        vset.clear();
        for (u64 v : rem) vset.insert(v);
    }
    for (u64 t : p.targets) if (!reach.count(t)) return false;
    return true;
}

static void emit_prog(const string& tag, const vector<Ins>& prog) {
    printf("%s %zu", tag.c_str(), prog.size());
    for (auto& ins : prog) printf(" %c %d %d %d", ins.op, ins.i, ins.j, ins.d);
    printf("\n");
    fflush(stdout);
}

// Helper: greedy single-target chain from current known set using binary doubling + base-B quotient/remainder.
static void build_scalar_chain(u64 t, const Puz& p, unordered_set<u64>& have,
                               vector<u64>& order, unordered_map<u64, Def>& defs,
                               mt19937_64& rng, bool rand_mode) {
    if (have.count(t)) return;
    // Try direct 1-step first.
    vector<u64> hv(have.begin(), have.end());
    for (u64 a : hv) {
        if (t > a && have.count(t - a)) { defs[t] = {'+', a, t - a}; have.insert(t); order.push_back(t); return; }
        if (t <= p.limit - a && have.count(t + a)) { defs[t] = {'-', t + a, a}; have.insert(t); order.push_back(t); return; }
        if (a > 0 && t % a == 0 && have.count(t / a)) { defs[t] = {'*', a, t / a}; have.insert(t); order.push_back(t); return; }
        if ((u128)t * (u128)a <= (u128)p.limit && have.count(t * a)) { defs[t] = {'/', t * a, a}; have.insert(t); order.push_back(t); return; }
    }
    // Check best exact/near division by an existing helper a > 1.
    u64 best_base = 0, best_q = 0; int best_sign = 0; u64 best_rem = UINT64_MAX;
    bool best_mul = false;
    for (u64 a : hv) {
        if (a <= 1) continue;
        if (t % a == 0) {
            u64 q = t / a;
            if (q < t && (!best_mul || q < best_q)) {
                best_mul = true; best_base = a; best_q = q; best_rem = 0; best_sign = 0;
            }
        }
        if (!best_mul) {
            u64 q = t / a, r = t % a;
            if (q >= 1 && r < best_rem && have.count(r)) {
                best_base = a; best_q = q; best_rem = r; best_sign = 1;
            }
            u64 r2 = a - r;
            if (q + 1 >= 1 && r2 < best_rem && have.count(r2) && (u128)(q + 1) * (u128)a <= (u128)p.limit) {
                best_base = a; best_q = q + 1; best_rem = r2; best_sign = -1;
            }
        }
    }
    // Prefer doubling / halving decomposition or nearest helper + small delta.
    if (best_mul && best_base > 1) {
        build_scalar_chain(best_q, p, have, order, defs, rng, rand_mode);
        if (!have.count(t)) {
            defs[t] = {'*', best_base, best_q}; have.insert(t); order.push_back(t);
        }
        return;
    }
    if (best_base > 1 && best_rem <= 1000 && have.count(best_rem) && (!rand_mode || (rng() % 3 != 0))) {
        u64 prod = best_q * best_base;
        if (prod >= 1 && prod <= p.limit && prod != t) {
            build_scalar_chain(best_q, p, have, order, defs, rng, rand_mode);
            if (!have.count(prod)) {
                defs[prod] = {'*', best_base, best_q}; have.insert(prod); order.push_back(prod);
            }
            if (!have.count(t)) {
                defs[t] = (best_sign == 1) ? Def{'+', prod, best_rem} : Def{'-', prod, best_rem};
                have.insert(t); order.push_back(t);
            }
            return;
        }
    }
    // Fallback: binary/windowed chain from 1 (or closest smaller value already in have).
    if (!have.count(1)) {
        u64 s = p.starts[0];
        defs[1] = {'/', s, s}; have.insert(1); order.push_back(1);
    }
    // Check small delta from any existing value.
    u64 best_v = 0, best_d = UINT64_MAX;
    for (u64 a : hv) {
        u64 d = (t > a) ? (t - a) : (a - t);
        if (d > 0 && d < best_d) { best_d = d; best_v = a; }
    }
    if (best_v > 0 && best_d < t / 4 && (!rand_mode || (rng() % 4 != 0))) {
        build_scalar_chain(best_d, p, have, order, defs, rng, rand_mode);
        if (!have.count(t)) {
            defs[t] = (t > best_v) ? Def{'+', best_v, best_d} : Def{'-', best_v, best_d};
            have.insert(t); order.push_back(t);
        }
        return;
    }
    // Standard binary / NAF build from 1.
    u64 cur = 1;
    int bits = 63 - __builtin_clzll(t);
    int start_b = bits;
    // Try starting from largest power-of-2 or existing value <= t.
    for (u64 a : hv) {
        if (a <= t && a > cur && (!rand_mode || (rng() % 2 == 0))) { cur = a; }
    }
    if (cur == 1) {
        for (int b = start_b - 1; b >= 0; --b) {
            u64 dbl = cur * 2;
            if (!have.count(dbl) && dbl <= p.limit) {
                defs[dbl] = {'+', cur, cur}; have.insert(dbl); order.push_back(dbl);
            }
            cur = dbl;
            if ((t >> b) & 1ULL) {
                u64 nxt = cur + 1;
                if (!have.count(nxt) && nxt <= p.limit) {
                    defs[nxt] = {'+', cur, 1}; have.insert(nxt); order.push_back(nxt);
                }
                cur = nxt;
            }
        }
    } else {
        // Build t by finding max shift of cur <= t, then adding remainder.
        u64 base = cur;
        while (base <= t / 2 && base <= p.limit / 2) {
            u64 dbl = base * 2;
            if (!have.count(dbl)) { defs[dbl] = {'+', base, base}; have.insert(dbl); order.push_back(dbl); }
            base = dbl;
        }
        if (base == t) return;
        u64 rem = t - base;
        build_scalar_chain(rem, p, have, order, defs, rng, rand_mode);
        if (!have.count(t)) {
            defs[t] = {'+', base, rem}; have.insert(t); order.push_back(t);
        }
    }
}

// METHOD (b): Shared-helper construction from scratch.
static void run_shared_helper(const Puz& p, double budget, u64 seed) {
    double deadline = now_s() + budget;
    mt19937_64 rng(seed);
    vector<Ins> best_prog;
    int best_len = INT_MAX;
    int restarts = 0;

    while (now_s() < deadline || restarts == 0) {
        restarts++;
        bool rand_mode = (restarts > 1);
        unordered_set<u64> have(p.starts.begin(), p.starts.end());
        vector<u64> order;
        unordered_map<u64, Def> defs;

        // Seed shared helpers: 1, 2, 4, ..., 2^k powers up to 64 + pairwise target gcds!
        if (!have.count(1)) { defs[1] = {'/', p.starts[0], p.starts[0]}; have.insert(1); order.push_back(1); }
        int max_pow = rand_mode ? (int)(rng() % 5) + 2 : 4;
        if (restarts % 3 == 0) max_pow = 0;
        u64 pw = 1;
        for (int k = 0; k < max_pow && pw * 2 <= p.limit; ++k) {
            u64 nxt = pw * 2;
            if (!have.count(nxt)) { defs[nxt] = {'+', pw, pw}; have.insert(nxt); order.push_back(nxt); }
            pw = nxt;
        }
        // Add common pairwise target gcd / difference helpers when informative (> 100).
        if (restarts % 2 == 1) {
            vector<u64> gcds;
            for (size_t i = 0; i < p.targets.size(); ++i) {
                for (size_t j = i + 1; j < p.targets.size(); ++j) {
                    u64 g = std::gcd(p.targets[i], p.targets[j]);
                    if (g > 100 && g < min(p.targets[i], p.targets[j])) gcds.push_back(g);
                }
            }
            sort(gcds.begin(), gcds.end());
            gcds.erase(unique(gcds.begin(), gcds.end()), gcds.end());
            if (gcds.size() > 8) gcds.resize(8);
            for (u64 g : gcds) build_scalar_chain(g, p, have, order, defs, rng, rand_mode);
        }

        // Order targets: ascending, descending, or shuffled.
        vector<u64> ts = p.targets;
        if (restarts == 1) sort(ts.begin(), ts.end());
        else if (restarts % 3 == 2) sort(ts.rbegin(), ts.rend());
        else shuffle(ts.begin(), ts.end(), rng);

        // Greedy shared-helper build: add small window helpers from targets / diffs.
        for (u64 t : ts) build_scalar_chain(t, p, have, order, defs, rng, rand_mode);

        vector<Ins> prog;
        if (compile_dag(p, defs, prog) && (int)prog.size() < best_len) {
            best_len = (int)prog.size();
            best_prog = std::move(prog);
            emit_prog("BEST", best_prog);
        }
        if (now_s() >= deadline) break;
    }
    printf("STAT restarts=%d best=%d elapsed=%.3f\n", restarts, best_len, budget);
    fflush(stdout);
}

// METHOD (a): Backward beam search from targets.
static void run_beam_back(const Puz& p, double budget, u64 seed) {
    double deadline = now_s() + budget;
    mt19937_64 rng(seed);
    vector<Ins> best_prog;
    int best_len = INT_MAX;
    int beams_run = 0, nodes_exp = 0;

    struct State {
        vector<u64> need; // sorted distinct unreached values
        unordered_map<u64, Def> defs;
        double score;
    };

    auto h_score = [&](const vector<u64>& need, int ops_used) -> double {
        double h = (double)ops_used;
        for (u64 v : need) h += 0.65 * log2((double)v + 1.0);
        // Reward shared factors / close differences among needed values.
        for (size_t i = 1; i < need.size(); ++i) {
            u64 d = need[i] - need[i - 1];
            if (d > 0 && d < need[i] / 16) h -= 0.4;
        }
        return h;
    };

    const int W = 32;
    while (now_s() < deadline || beams_run == 0) {
        beams_run++;
        State init;
        for (u64 t : p.targets) if (!p.start_set.count(t)) init.need.push_back(t);
        sort(init.need.begin(), init.need.end());
        init.need.erase(unique(init.need.begin(), init.need.end()), init.need.end());
        init.score = h_score(init.need, 0);
        if (init.need.empty()) {
            best_len = 0; emit_prog("BEST", {}); break;
        }
        vector<State> beam = {init};
        bool solved = false;
        int max_steps = min(400, (best_len < INT_MAX ? best_len - 1 : 400));
        for (int step = 1; step <= max_steps && now_s() < deadline && !beam.empty(); ++step) {
            vector<State> nxt;
            unordered_set<u64> seen_hash;
            for (const auto& st : beam) {
                if (now_s() >= deadline) break;
                nodes_exp++;
                // Expand largest needed value (or random high one for diversity).
                size_t pick = st.need.size() - 1;
                if (beams_run > 1 && st.need.size() > 1 && (rng() % 3 == 0))
                    pick = rng() % st.need.size();
                u64 v = st.need[pick];
                // Helper lambda to propose predecessor (op, a, b).
                auto propose = [&](char op, u64 a, u64 b) {
                    if (a < 1 || b < 1 || a > p.limit || b > p.limit) return;
                    if (a == v || b == v) return;
                    if (st.defs.count(a) || st.defs.count(b)) return;
                    vector<u64> nn;
                    nn.reserve(st.need.size() + 2);
                    for (size_t i = 0; i < st.need.size(); ++i) if (i != pick) nn.push_back(st.need[i]);
                    for (u64 x : {a, b}) {
                        if (!p.start_set.count(x) && !st.defs.count(x)) {
                            if (!binary_search(nn.begin(), nn.end(), x)) nn.push_back(x);
                        }
                    }
                    sort(nn.begin(), nn.end());
                    nn.erase(unique(nn.begin(), nn.end()), nn.end());
                    u64 hh = 1469598103934665603ULL;
                    for (u64 x : nn) { hh ^= x; hh *= 1099511628211ULL; }
                    if (!seen_hash.insert(hh).second) return;
                    State ns;
                    ns.need = std::move(nn);
                    ns.defs = st.defs;
                    ns.defs[v] = {op, a, b};
                    ns.score = h_score(ns.need, step) + (beams_run > 1 ? ((double)(rng() % 100) * 0.008) : 0.0);
                    if (ns.need.empty()) {
                        vector<Ins> prog;
                        if (compile_dag(p, ns.defs, prog) && (int)prog.size() < best_len) {
                            best_len = (int)prog.size();
                            best_prog = std::move(prog);
                            emit_prog("BEST", best_prog);
                            solved = true;
                        }
                    } else {
                        nxt.push_back(std::move(ns));
                    }
                };
                // 1) Self halving / squaring / -1 / +1
                if (v % 2 == 0) propose('+', v / 2, v / 2);
                else {
                    propose('+', v - 1, 1);
                    if (v + 1 <= p.limit) propose('-', v + 1, 1);
                }
                u64 sq = (u64)llround(sqrt((long double)v));
                if (sq >= 2 && (u128)sq * sq == v) propose('*', sq, sq);
                // 2) Reverse via starts and already-needed values
                for (u64 s : p.starts) {
                    if (v > s) propose('+', v - s, s);
                    if (v <= p.limit - s) propose('-', v + s, s);
                    if (s > 1 && v % s == 0) propose('*', v / s, s);
                    if (s > 1 && (u128)v * s <= p.limit) propose('/', v * s, s);
                }
                for (size_t i = 0; i < st.need.size(); ++i) {
                    if (i == pick) continue;
                    u64 u = st.need[i];
                    if (v > u && v - u < v / 2) propose('+', u, v - u);
                    if (u > 1 && v % u == 0) propose('*', u, v / u);
                    if (u > v && u - v < u / 2) propose('-', u, u - v);
                }
                // 3) Small factorizations (2,3,5,7,11,13,16,32,64)
                for (u64 d : {3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL, 9ULL, 10ULL, 16ULL, 32ULL, 64ULL}) {
                    if (v > d && v % d == 0) propose('*', v / d, d);
                }
                // 4) Pairwise gcd / near-diff reuse with other needed values
                if (st.need.size() > 1) {
                    for (size_t j = 0; j < st.need.size() && j < 8; ++j) {
                        if (j == pick) continue;
                        u64 g = std::gcd(v, st.need[j]);
                        if (g > 10 && g < v) propose('*', v / g, g);
                    }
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
    printf("STAT beams=%d nodes=%d best=%d elapsed=%.3f\n", beams_run, nodes_exp, best_len, budget);
    fflush(stdout);
}

// METHOD (d): Exact value-graph 2-for-1, 3-for-2, and sideways 2-for-2 helper swaps.
static bool check_can_derive(u64 v, const vector<u64>& cur, const unordered_set<u64>& cset, u64 limit, Def& out) {
    for (u64 a : cur) {
        if (v > a && cset.count(v - a)) { out = {'+', a, v - a}; return true; }
        if (v <= limit - a && cset.count(v + a)) { out = {'-', v + a, a}; return true; }
        if (a > 0 && v % a == 0 && cset.count(v / a)) { out = {'*', a, v / a}; return true; }
        if ((u128)v * (u128)a <= (u128)limit && cset.count(v * a)) { out = {'/', v * a, a}; return true; }
    }
    return false;
}

static void all_pair_results(const vector<u64>& base, u64 limit, unordered_map<u64, int>& cnt) {
    int n = (int)base.size();
    for (int i = 0; i < n; ++i) {
        u64 a = base[i];
        u64 v = a + a; if (v >= 1 && v <= limit) cnt[v]++;
        if ((u128)a * a <= limit) cnt[a * a]++;
        cnt[1]++;
        for (int j = i + 1; j < n; ++j) {
            u64 b = base[j];
            if (a + b <= limit) cnt[a + b]++;
            u64 lo = min(a, b), hi = max(a, b);
            if (hi > lo) cnt[hi - lo]++;
            if ((u128)a * b <= limit) cnt[a * b]++;
            if (lo > 0 && hi % lo == 0) cnt[hi / lo]++;
        }
    }
}

static void run_helper_swaps(const Puz& p, const vector<u64>& init_vals, double budget, u64 seed) {
    double deadline = now_s() + budget;
    mt19937_64 rng(seed);
    vector<u64> best_set = init_vals;
    int best_len = (int)init_vals.size();
    unordered_map<u64, Def> best_defs;
    vector<Ins> best_prog;
    if (defs_from_set(p, best_set, best_defs) && compile_dag(p, best_defs, best_prog)) {
        best_len = (int)best_prog.size();
        emit_prog("BEST", best_prog);
    }

    auto try_accept = [&](const vector<u64>& cand) -> bool {
        unordered_map<u64, Def> df;
        if (!defs_from_set(p, cand, df)) return false;
        vector<Ins> pr;
        if (!compile_dag(p, df, pr)) return false;
        if ((int)pr.size() < best_len) {
            best_len = (int)pr.size();
            best_set.clear();
            unordered_set<u64> used;
            for (auto& kv : df) used.insert(kv.first);
            for (u64 v : used) best_set.push_back(v);
            sort(best_set.begin(), best_set.end());
            best_prog = std::move(pr);
            emit_prog("BEST", best_prog);
            return true;
        }
        return false;
    };

    vector<u64> cur = best_set;
    ll_t evals = 0;
    long long sw21 = 0, sw32 = 0, sw22 = 0;
    while (now_s() < deadline) {
        bool improved = false;
        vector<u64> rem_cands;
        for (u64 v : cur) if (!p.target_set.count(v) && !p.start_set.count(v)) rem_cands.push_back(v);
        int m = (int)rem_cands.size();

        // Phase 1: Full 2-for-1 sweep (remove u, v; insert one w that repairs everything!).
        vector<int> idx(m); for (int i = 0; i < m; ++i) idx[i] = i;
        shuffle(idx.begin(), idx.end(), rng);
        for (int ii = 0; ii < m && now_s() < deadline && !improved; ++ii) {
            int i = idx[ii];
            u64 u = rem_cands[i];
            for (int jj = ii + 1; jj < m && now_s() < deadline && !improved; ++jj) {
                u64 v = rem_cands[idx[jj]];
                evals++;
                // Build reduced set = starts + cur \ {u, v}.
                vector<u64> base = p.starts;
                unordered_set<u64> bset(p.starts.begin(), p.starts.end());
                for (u64 x : cur) if (x != u && x != v && !bset.count(x)) { base.push_back(x); bset.insert(x); }
                // Find values in base+targets NOT derivable directly from base.
                vector<u64> broken;
                Def tmp;
                for (u64 x : cur) {
                    if (x == u || x == v || p.start_set.count(x)) continue;
                    // Check if x needs u or v to be derived? Quick filter: try deriving from base \ {x}.
                    vector<u64> others; others.reserve(base.size());
                    unordered_set<u64> oset;
                    for (u64 y : base) if (y != x) { others.push_back(y); oset.insert(y); }
                    if (!check_can_derive(x, others, oset, p.limit, tmp)) broken.push_back(x);
                }
                if (broken.empty()) {
                    vector<u64> nc; for (u64 x : cur) if (x != u && x != v) nc.push_back(x);
                    if (try_accept(nc)) { cur = best_set; improved = true; sw21++; }
                    continue;
                }
                if (broken.size() > 6) continue;
                // Generate w candidates that can derive broken[0] together with base!
                unordered_set<u64> wcands;
                u64 b0 = broken[0];
                for (u64 a : base) {
                    if (b0 > a) wcands.insert(b0 - a);
                    if (b0 <= p.limit - a) wcands.insert(b0 + a);
                    if (a > 0 && b0 % a == 0) wcands.insert(b0 / a);
                    if ((u128)b0 * a <= p.limit) wcands.insert(b0 * a);
                }
                for (u64 w : wcands) {
                    if (w < 1 || w > p.limit || bset.count(w)) continue;
                    // Check if w itself is derivable from base!
                    if (!check_can_derive(w, base, bset, p.limit, tmp)) continue;
                    // Quick check: can w + base derive all broken?
                    vector<u64> nc; for (u64 x : cur) if (x != u && x != v) nc.push_back(x);
                    nc.push_back(w);
                    if (try_accept(nc)) { cur = best_set; improved = true; sw21++; break; }
                }
            }
        }
        if (improved) continue;

        // Phase 2: Targeted 3-for-2 random replacement probes!
        if (m >= 3) {
            for (int t = 0; t < 200 && now_s() < deadline && !improved; ++t) {
                int i1 = (int)(rng() % m), i2 = (int)(rng() % m), i3 = (int)(rng() % m);
                if (i1 == i2 || i1 == i3 || i2 == i3) continue;
                u64 r1 = rem_cands[i1], r2 = rem_cands[i2], r3 = rem_cands[i3];
                vector<u64> base = p.starts;
                unordered_set<u64> bset(p.starts.begin(), p.starts.end());
                vector<u64> nc;
                for (u64 x : cur) if (x != r1 && x != r2 && x != r3) { nc.push_back(x); if (!bset.count(x)) { base.push_back(x); bset.insert(x); } }
                evals++;
                // Check which values became broken
                vector<u64> broken; Def tmp;
                for (u64 x : nc) {
                    if (p.start_set.count(x)) continue;
                    vector<u64> o; unordered_set<u64> os;
                    for (u64 y : base) if (y != x) { o.push_back(y); os.insert(y); }
                    if (!check_can_derive(x, o, os, p.limit, tmp)) broken.push_back(x);
                }
                if (broken.empty()) {
                    if (try_accept(nc)) { cur = best_set; improved = true; sw32++; }
                    continue;
                }
                if (broken.size() > 3) continue;
                // Intersect pair-derivable candidates for broken[0] and broken[1] (if >=2)
                vector<u64> deriv;
                u64 z = broken[0];
                for (u64 a : base) {
                    if (z > a && z - a != r1 && z - a != r2 && z - a != r3) deriv.push_back(z - a);
                    if (z <= p.limit - a) deriv.push_back(z + a);
                    if (a > 0 && z % a == 0) deriv.push_back(z / a);
                    if ((u128)z * a <= p.limit) deriv.push_back(z * a);
                }
                sort(deriv.begin(), deriv.end());
                deriv.erase(unique(deriv.begin(), deriv.end()), deriv.end());
                vector<u64> w1_list;
                for (u64 w : deriv) {
                    if (w >= 1 && w <= p.limit && !bset.count(w) && check_can_derive(w, base, bset, p.limit, tmp)) {
                        w1_list.push_back(w);
                        if (w1_list.size() >= 12) break;
                    }
                }
                for (u64 w1 : w1_list) {
                    if (now_s() >= deadline || improved) break;
                    vector<u64> nc1 = nc; nc1.push_back(w1);
                    if (try_accept(nc1)) { cur = best_set; improved = true; sw32++; break; }
                    if (broken.size() >= 2) {
                        u64 z2 = broken[1];
                        vector<u64> b2 = base; b2.push_back(w1);
                        unordered_set<u64> bs2 = bset; bs2.insert(w1);
                        for (u64 a : b2) {
                            u64 cands[4] = {z2 > a ? z2 - a : 0, z2 <= p.limit - a ? z2 + a : 0,
                                            (a > 0 && z2 % a == 0) ? z2 / a : 0,
                                            ((u128)z2 * a <= p.limit) ? z2 * a : 0};
                            for (u64 w2 : cands) {
                                if (w2 < 1 || w2 > p.limit || bs2.count(w2)) continue;
                                if (!check_can_derive(w2, b2, bs2, p.limit, tmp)) continue;
                                vector<u64> nc2 = nc1; nc2.push_back(w2);
                                evals++;
                                if (try_accept(nc2)) { cur = best_set; improved = true; sw32++; break; }
                            }
                            if (improved) break;
                        }
                    }
                }
            }
        }
        if (improved) continue;

        // Phase 3: Sideways 1-for-1 / 2-for-2 perturbation to walk plateaus.
        if (m >= 1) {
            u64 r = rem_cands[rng() % m];
            vector<u64> base = p.starts; unordered_set<u64> bset(p.starts.begin(), p.starts.end());
            vector<u64> nc;
            for (u64 x : cur) if (x != r) { nc.push_back(x); if (!bset.count(x)) { base.push_back(x); bset.insert(x); } }
            unordered_map<u64, int> cnt;
            all_pair_results(base, p.limit, cnt);
            vector<u64> pool;
            for (auto& kv : cnt) if (kv.second >= 2 && !bset.count(kv.first)) pool.push_back(kv.first);
            if (!pool.empty()) {
                u64 w = pool[rng() % pool.size()];
                nc.push_back(w);
                unordered_map<u64, Def> df;
                vector<Ins> pr;
                if (defs_from_set(p, nc, df) && compile_dag(p, df, pr) && (int)pr.size() == (int)cur.size()) {
                    cur = nc; sw22++;
                }
            }
        }
    }
    printf("STAT evals=%lld sw21=%lld sw32=%lld sw22=%lld best=%d elapsed=%.3f\n",
           evals, sw21, sw32, sw22, best_len, budget);
    fflush(stdout);
}

// METHOD (e): Exact BFS over reachable value sets.
static void run_exact_bfs(const Puz& p, double budget) {
    double deadline = now_s() + budget;
    unordered_set<u64> need;
    for (u64 t : p.targets) if (!p.start_set.count(t)) need.insert(t);
    if (need.empty()) { emit_prog("BEST", {}); printf("STAT exact=1 depth=0 states=1\n"); return; }
    vector<u64> init = p.starts;
    sort(init.begin(), init.end());
    init.erase(unique(init.begin(), init.end()), init.end());

    struct VecHash {
        size_t operator()(const vector<u64>& v) const {
            size_t h = 1469598103934665603ULL;
            for (u64 x : v) { h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); }
            return h;
        }
    };
    vector<vector<u64>> frontier = {init};
    unordered_set<vector<u64>, VecHash> seen;
    seen.insert(init);
    long long states = 1;
    int max_d = 0;
    bool timed_out = false;
    const size_t MAX_STATES = 400000;

    for (int d = 1; d <= 16 && !frontier.empty(); ++d) {
        max_d = d;
        vector<vector<u64>> nxt;
        for (const auto& st : frontier) {
            if (now_s() >= deadline || seen.size() >= MAX_STATES) { timed_out = true; break; }
            int n = (int)st.size();
            vector<u64> cands;
            for (int i = 0; i < n; ++i) {
                u64 a = st[i];
                if (a + a <= p.limit) cands.push_back(a + a);
                if ((u128)a * a <= p.limit) cands.push_back(a * a);
                cands.push_back(1);
                for (int j = i + 1; j < n; ++j) {
                    u64 b = st[j];
                    if (a + b <= p.limit) cands.push_back(a + b);
                    if (b > a) {
                        cands.push_back(b - a);
                        if (a > 0 && b % a == 0) cands.push_back(b / a);
                    }
                    if ((u128)a * b <= p.limit) cands.push_back(a * b);
                }
            }
            sort(cands.begin(), cands.end());
            cands.erase(unique(cands.begin(), cands.end()), cands.end());
            int rem = 0;
            for (u64 t : need) if (!binary_search(st.begin(), st.end(), t)) rem++;
            for (u64 v : cands) {
                if (binary_search(st.begin(), st.end(), v)) continue;
                int hit = need.count(v) ? 1 : 0;
                if (rem == 1 && hit) {
                    vector<u64> fin = st; fin.push_back(v);
                    unordered_map<u64, Def> df;
                    vector<Ins> pr;
                    if (defs_from_set(p, fin, df) && compile_dag(p, df, pr)) emit_prog("BEST", pr);
                    printf("STAT exact=1 depth=%d states=%lld\n", d, states);
                    return;
                }
                if (seen.size() >= MAX_STATES || now_s() >= deadline) { timed_out = true; break; }
                vector<u64> ns = st;
                ns.insert(lower_bound(ns.begin(), ns.end(), v), v);
                if (seen.insert(ns).second) {
                    nxt.push_back(std::move(ns));
                    states++;
                }
            }
            if (timed_out) break;
        }
        if (timed_out) break;
        frontier = std::move(nxt);
    }
    printf("STAT exact=0 timeout=%d depth=%d states=%lld\n", timed_out ? 1 : 0, max_d, states);
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    string method;
    double budget;
    u64 seed;
    int ns, nt, ninit;
    Puz p;
    if (!(cin >> method >> p.id >> p.limit >> p.regs >> budget >> seed >> ns >> nt >> ninit)) return 1;
    p.starts.resize(ns);
    for (int i = 0; i < ns; ++i) { cin >> p.starts[i]; p.start_set.insert(p.starts[i]); }
    p.targets.resize(nt);
    for (int i = 0; i < nt; ++i) { cin >> p.targets[i]; p.target_set.insert(p.targets[i]); }
    vector<u64> init_vals(ninit);
    for (int i = 0; i < ninit; ++i) cin >> init_vals[i];
    if (method == "beam_back") run_beam_back(p, budget, seed);
    else if (method == "shared_helper") run_shared_helper(p, budget, seed);
    else if (method == "swap_2for1_3for2") run_helper_swaps(p, init_vals, budget, seed);
    else if (method == "exact_bfs") run_exact_bfs(p, budget);
    else return 2;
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
            pid = row["id"]
            if pid not in STEP4_SET:
                continue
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


def parse_best_prog(stdout: str, puz: dict):
    best_p = None
    best_l = None
    stat = ""
    for ln in stdout.splitlines():
        if ln.startswith("BEST ") or ln.startswith("PLAN "):
            toks = ln.split()
            if ln.startswith("BEST "):
                n = int(toks[1]); body = toks[2:]
            else:
                n = int(toks[3]); body = toks[4:]
            if len(body) == 4 * n:
                prog = [[body[4 * k], int(body[4 * k + 1]), int(body[4 * k + 2]), int(body[4 * k + 3])] for k in range(n)]
                try:
                    L, _ = verify_and_values(puz, prog)
                    if best_l is None or L < best_l:
                        best_l = L; best_p = prog
                except Exception:
                    pass
        elif ln.startswith("STAT ") or ln.startswith("DONE "):
            stat = ln
    return best_l, best_p, stat


def run_cpp_method(args):
    exe, method, puz, budget, seed, init_vals = args
    lines = [
        f"{method} {puz['id']} {puz['limit']} {puz['regs']} {budget:.1f} {seed} {len(puz['starts'])} {len(puz['targets'])} {len(init_vals)}",
        " ".join(str(x) for x in puz["starts"]),
        " ".join(str(x) for x in puz["targets"]),
        " ".join(str(x) for x in init_vals) if init_vals else "",
    ]
    t0 = time.time()
    try:
        r = subprocess.run([exe], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=int(budget) + 30)
        rc = r.returncode
        L, prog, stat = parse_best_prog(r.stdout, puz)
    except subprocess.TimeoutExpired:
        rc = -9; L = None; prog = None; stat = "TIMEOUT"
    return {"id": puz["id"], "best_len": L, "prog": prog, "rc": rc, "elapsed": round(time.time() - t0, 2), "stat": stat}


def run_long_splice(args):
    exe, cwd, puz, budget, seed, parents, base_len = args
    lines = [f"{puz['id']} {seed} 5 {base_len} 1 {budget:.1f} {max(5.0, budget / 5.0):.1f} {len(parents)}"]
    for vs in parents:
        lines.append(f"{len(vs)} " + " ".join(str(x) for x in vs))
    t0 = time.time()
    try:
        r = subprocess.run([exe], input="\n".join(lines) + "\n", cwd=cwd, capture_output=True, text=True, timeout=int(budget) + 45)
        rc = r.returncode
        L, prog, stat = parse_best_prog(r.stdout, puz)
    except subprocess.TimeoutExpired:
        rc = -9; L = None; prog = None; stat = "TIMEOUT"
    return {"id": puz["id"], "best_len": L, "prog": prog, "rc": rc, "elapsed": round(time.time() - t0, 2), "stat": stat}


def schedule_dag_py(puz: dict, defs: dict):
    """Topological order + Belady register allocation (max 48 regs)."""
    start_set = set(puz["starts"])
    need = set()
    stack = [t for t in puz["targets"] if t not in start_set]
    while stack:
        v = stack.pop()
        if v in need or v in start_set:
            continue
        if v not in defs:
            return None
        need.add(v)
        _, a, b = defs[v]
        if a not in start_set: stack.append(a)
        if b not in start_set: stack.append(b)
    indeg = {}
    adj = defaultdict(list)
    for v in need:
        _, a, b = defs[v]
        d = 0
        if a in need: adj[a].append(v); d += 1
        if b != a and b in need: adj[b].append(v); d += 1
        indeg[v] = d
    ready = sorted([v for v in need if indeg[v] == 0])
    order = []
    while ready:
        v = ready.pop()
        order.append(v)
        for nxt in adj[v]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if len(order) != len(need):
        return None
    last_use = {}
    for idx, v in enumerate(order):
        _, a, b = defs[v]
        last_use[a] = idx
        last_use[b] = idx
    nregs = puz["regs"]
    reg_val = [None] * nregs
    val_reg = {}
    for i, s in enumerate(puz["starts"]):
        reg_val[i] = s; val_reg[s] = i
    prog = []
    for idx, v in enumerate(order):
        op, a, b = defs[v]
        if a not in val_reg or b not in val_reg:
            return None
        ra, rb = val_reg[a], val_reg[b]
        rd = next((r for r in range(nregs) if reg_val[r] is None), None)
        if rd is None:
            rd = next((r for r in range(nregs) if last_use.get(reg_val[r], -1) <= idx), None)
        if rd is None:
            return None
        if reg_val[rd] is not None:
            del val_reg[reg_val[rd]]
        reg_val[rd] = v
        val_reg[v] = rd
        prog.append([op, ra, rb, rd])
    return prog


def run_milp_recomb(args):
    """METHOD (f): Exact HiGHS MILP recombination over the union hypergraph of pooled public programs."""
    puz, pool_progs, base_len, budget = args
    t0 = time.time()
    start_set = set(puz["starts"])
    target_set = set(puz["targets"])
    # Collect all hyperedges (v, op, a, b) observed in verified pooled programs!
    edges_set = set()
    vset = set(start_set)
    for pr in pool_progs:
        regs = [None] * puz["regs"]
        for i, s in enumerate(puz["starts"]):
            regs[i] = s
        for op, i, j, d in pr:
            a, b = regs[i], regs[j]
            if op == "+": v = a + b
            elif op == "-": v = a - b
            elif op == "*": v = a * b
            else: v = a // b
            regs[d] = v
            if v not in start_set:
                aa, bb = (a, b) if (op in ("+", "*") and a > b) else (a, b)
                if op in ("+", "*") and a > b:
                    aa, bb = b, a
                edges_set.add((v, op, aa, bb))
                vset.add(v)
    nodes = sorted(vset - start_set)
    node_idx = {v: k for k, v in enumerate(nodes)}
    edges = sorted(edges_set)
    nV = len(nodes)
    nE = len(edges)
    if nV == 0 or nE == 0:
        return {"id": puz["id"], "best_len": None, "prog": None, "rc": 0, "elapsed": 0.0, "stat": "empty_pool"}

    # Variables: [y_0..y_{nV-1}, x_0..x_{nE-1}] all binary!
    # Minimize sum y_v
    c = np.zeros(nV + nE, dtype=float)
    c[:nV] = 1.0
    integrality = np.ones(nV + nE, dtype=int)
    bounds = Bounds(np.zeros(nV + nE), np.ones(nV + nE))

    rows, cols, data, lb, ub = [], [], [], [], []
    rc = 0
    in_edges = defaultdict(list)
    for ei, (v, op, a, b) in enumerate(edges):
        in_edges[v].append(ei)
        # x_e <= y_v
        rows.extend([rc, rc]); cols.extend([nV + ei, node_idx[v]]); data.extend([1.0, -1.0]); lb.append(-np.inf); ub.append(0.0); rc += 1
        # x_e <= y_a (if a not start)
        if a in node_idx:
            rows.extend([rc, rc]); cols.extend([nV + ei, node_idx[a]]); data.extend([1.0, -1.0]); lb.append(-np.inf); ub.append(0.0); rc += 1
        # x_e <= y_b (if b not start and b != a)
        if b != a and b in node_idx:
            rows.extend([rc, rc]); cols.extend([nV + ei, node_idx[b]]); data.extend([1.0, -1.0]); lb.append(-np.inf); ub.append(0.0); rc += 1
    for vi, v in enumerate(nodes):
        if v in target_set:
            # y_v == 1
            rows.append(rc); cols.append(vi); data.append(1.0); lb.append(1.0); ub.append(1.0); rc += 1
        # sum_{e in in_edges[v]} x_e >= y_v
        es = in_edges[v]
        if es:
            for ei in es:
                rows.append(rc); cols.append(nV + ei); data.append(1.0)
            rows.append(rc); cols.append(vi); data.append(-1.0)
            lb.append(0.0); ub.append(np.inf); rc += 1
        else:
            # unreachable
            rows.append(rc); cols.append(vi); data.append(1.0); lb.append(0.0); ub.append(0.0); rc += 1

    # Also enforce upper bound <= base_len? No, keep unconstrained so we get true LB_pool!
    cuts = 0
    best_len = None
    best_prog = None
    lb_pool = None
    status_str = ""
    while time.time() - t0 < budget - 0.5:
        A = csc_matrix((data, (rows, cols)), shape=(rc, nV + nE))
        rem_t = max(0.5, budget - (time.time() - t0))
        res = milp(c=c, integrality=integrality, bounds=bounds,
                   constraints=LinearConstraint(A, lb, ub),
                   options={"time_limit": rem_t, "presolve": True, "mip_rel_gap": 0.0})
        if lb_pool is None and hasattr(res, "mip_dual_bound") and res.mip_dual_bound is not None:
            lb_pool = round(float(res.mip_dual_bound), 2)
        if res.x is None:
            status_str = f"no_sol_{res.status}"
            break
        # Extract chosen derivation edges
        chosen_defs = {}
        chosen_edge_idx = {}
        for ei, (v, op, a, b) in enumerate(edges):
            if res.x[nV + ei] > 0.5 and v not in chosen_defs:
                chosen_defs[v] = (op, a, b)
                chosen_edge_idx[v] = ei
        # Detect cycle if any
        color = {}
        cycle_edges = None
        for v in list(chosen_defs.keys()):
            if color.get(v, 0) != 0:
                continue
            path = []
            pos = {}
            cur = v
            stk = [(v, 0)]
            while stk:
                u, state = stk.pop()
                if state == 0:
                    if color.get(u, 0) == 2: continue
                    color[u] = 1; pos[u] = len(path); path.append(u)
                    stk.append((u, 1))
                    _, a, b = chosen_defs[u]
                    for w in (a, b):
                        if w in chosen_defs:
                            if color.get(w, 0) == 1:
                                cyc = path[pos[w]:]
                                cycle_edges = [chosen_edge_idx[z] for z in cyc]
                                break
                            elif color.get(w, 0) == 0:
                                stk.append((w, 0))
                    if cycle_edges is not None: break
                else:
                    color[u] = 2; path.pop(); del pos[u]
            if cycle_edges is not None:
                break
        if cycle_edges is not None:
            # Add cycle-elimination cut: sum_{ei in cycle} x_ei <= len(cycle) - 1
            for ei in cycle_edges:
                rows.append(rc); cols.append(nV + ei); data.append(1.0)
            lb.append(-np.inf); ub.append(float(len(cycle_edges) - 1)); rc += 1
            cuts += 1
            continue
        # Acyclic! Schedule registers & replay verify!
        prog = schedule_dag_py(puz, chosen_defs)
        if prog is not None:
            try:
                L, _ = verify_and_values(puz, prog)
                if best_len is None or L < best_len:
                    best_len = L; best_prog = prog
                status_str = f"opt_acyc_st={res.status}"
                break
            except Exception:
                status_str = "verify_fail"
                break
        else:
            status_str = "reg_spill_48"
            break
    stat = f"pool_progs={len(pool_progs)} nV={nV} nE={nE} cuts={cuts} lb_pool={lb_pool} st={status_str}"
    return {"id": puz["id"], "best_len": best_len, "prog": best_prog, "rc": 0,
            "elapsed": round(time.time() - t0, 2), "stat": stat}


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
            return str(exe), eng_dir
    raise RuntimeError("Failed to compile long.cpp: " + rb.stderr[:1000])


def main():
    print("=== Santa 2026 Step 4: Fair 6-Method Benchmark on step4_20 (30s/puzzle/method) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)
    assert len(puzzles) == 20, f"Expected 20, got {len(puzzles)}"

    # Compile our standalone C++20 methods binary (a, b, d, e).
    src_cpp = WORK / "step4_methods.cpp"
    src_cpp.write_text(CPP_METHODS_SRC.replace("ll_t", "long long"), encoding="utf-8")
    exe_cpp = WORK / "step4_methods"
    rb = subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", str(src_cpp), "-o", str(exe_cpp)],
                        capture_output=True, text=True)
    if rb.returncode != 0:
        raise RuntimeError("Failed to compile step4_methods.cpp: " + rb.stderr[:1500])
    print("[BUILD step4_methods OK]", flush=True)

    # Compile jone520 long.cpp (c).
    run_cwd = WORK / "run_dual"
    (run_cwd / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(puzzles_csv, run_cwd / "data" / "puzzles.csv")
    exe_long, eng_dir = build_jone520_long()

    # Harvest v8 best + diverse verified programs for step4_20 from attached public CSVs.
    best_v8 = {}
    pool_progs = defaultdict(list)
    parent_sets = defaultdict(dict)
    skip_tokens = ("puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size",
                   "provenance", "credits", "sources", "lengths")
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        bn = os.path.basename(path).lower()
        if any(s in bn for s in skip_tokens):
            continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f)
                hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr:
                    continue
                ii, ip = hdr.index("id"), hdr.index("program")
                for row in rdr:
                    if len(row) <= max(ii, ip):
                        continue
                    pid = row[ii].strip()
                    if pid not in STEP4_SET:
                        continue
                    try:
                        pr = json.loads(row[ip])
                        L, sv = verify_and_values(puzzles[pid], pr)
                    except Exception:
                        continue
                    key = tuple(sv)
                    if key not in parent_sets[pid] or L < parent_sets[pid][key]:
                        parent_sets[pid][key] = L
                        if len(pool_progs[pid]) < 120:
                            pool_progs[pid].append(pr)
                    if pid not in best_v8 or L < len(best_v8[pid]):
                        best_v8[pid] = pr
        except Exception:
            pass
    v8_lens = {pid: len(best_v8[pid]) for pid in STEP4_IDS}
    v8_vals = {pid: verify_and_values(puzzles[pid], best_v8[pid])[1] for pid in STEP4_IDS}
    print(f"[BASELINE v8] total={sum(v8_lens.values())} avg_pool_progs={sum(len(pool_progs[p]) for p in STEP4_IDS)/20:.1f}", flush=True)

    # Create a single common unoptimized starting program per puzzle (1s shared_helper single pass).
    common_init_prog = {}
    common_init_vals = {}
    common_init_lens = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_cpp_method, (str(exe_cpp), "shared_helper", puzzles[pid], 1.0, 4201, [])) for pid in STEP4_IDS]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            pid = r["id"]
            assert r["prog"] is not None, f"common_init failed on {pid}"
            L, sv = verify_and_values(puzzles[pid], r["prog"])
            common_init_prog[pid] = r["prog"]
            common_init_vals[pid] = sv
            common_init_lens[pid] = L
    print(f"[COMMON_INIT (1s greedy)] total={sum(common_init_lens.values())} (gap vs v8=+{sum(common_init_lens.values()) - sum(v8_lens.values())})", flush=True)

    # Run each arm cleanly (4 workers in parallel, exact BUDGET_S=30s per puzzle).
    results = {}

    def summarize_arm(name, rows, fallback_lens=None):
        if fallback_lens is not None:
            for r in rows:
                if r["best_len"] is None:
                    r["best_len"] = fallback_lens[r["id"]]
                    r["kept_incumbent"] = True
        t_core_hr = (len(rows) * BUDGET_S) / 3600.0
        sv_v8 = sum(max(0, v8_lens[r["id"]] - r["best_len"]) for r in rows if r["best_len"] is not None)
        sv_ci = sum(max(0, common_init_lens[r["id"]] - r["best_len"]) for r in rows if r["best_len"] is not None)
        valid_rows = [r for r in rows if r["best_len"] is not None]
        by_grp = {}
        for g in ("short", "med", "long"):
            gr = [r for r in rows if STEP4_GROUPS[r["id"]] == g]
            g_v8 = sum(max(0, v8_lens[r["id"]] - r["best_len"]) for r in gr if r["best_len"] is not None)
            g_ci = sum(max(0, common_init_lens[r["id"]] - r["best_len"]) for r in gr if r["best_len"] is not None)
            gv = [r["best_len"] - v8_lens[r["id"]] for r in gr if r["best_len"] is not None]
            g_hr = (len(gr) * BUDGET_S) / 3600.0
            by_grp[g] = {
                "n": len(gr), "solved": len(gv),
                "saved_v8": g_v8, "saved_v8_per_ch": round(g_v8 / g_hr, 1),
                "saved_ci": g_ci, "saved_ci_per_ch": round(g_ci / g_hr, 1),
                "mean_gap_v8": round(sum(gv) / len(gv), 2) if gv else None,
            }
        tot_gap = [r["best_len"] - v8_lens[r["id"]] for r in valid_rows]
        summary = {
            "method": name,
            "budget_per_puz_s": BUDGET_S,
            "core_hours": round(t_core_hr, 4),
            "solved": len(valid_rows),
            "saved_vs_v8": sv_v8,
            "saved_vs_v8_per_ch": round(sv_v8 / t_core_hr, 1),
            "saved_vs_ci": sv_ci,
            "saved_vs_ci_per_ch": round(sv_ci / t_core_hr, 1),
            "mean_gap_v8": round(sum(tot_gap) / len(tot_gap), 2) if tot_gap else None,
            "by_group": by_grp,
            "rows": [{k: v for k, v in r.items() if k != "prog"} for r in sorted(rows, key=lambda x: x["id"])],
        }
        results[name] = summary
        print(f"[ARM {name:20s}] solved={len(valid_rows):2d}/20 saved_v8={sv_v8:3d} ({summary['saved_vs_v8_per_ch']:6.1f}/ch) "
              f"saved_ci={sv_ci:4d} ({summary['saved_vs_ci_per_ch']:7.1f}/ch) mean_gap_v8={summary['mean_gap_v8']}", flush=True)
        return summary

    # Prepare diverse parents for (c_v8)
    parents_v8 = {}
    for pid in STEP4_IDS:
        bk = tuple(v8_vals[pid]); bs = set(v8_vals[pid])
        others = [(L, k) for k, L in parent_sets[pid].items() if k != bk and L <= v8_lens[pid] + 16]
        sel = [v8_vals[pid]]; sel_s = [bs]
        pool = sorted(others, key=lambda x: x[0])[:100]
        while pool and len(sel) < 30:
            bi = max(range(len(pool)), key=lambda i: min(min(len(set(pool[i][1]) ^ s) for s in sel_s[-6:]), 120) - 2.5 * (pool[i][0] - v8_lens[pid]))
            sel.append(list(pool.pop(bi)[1])); sel_s.append(set(sel[-1]))
        parents_v8[pid] = sel

    arms = [
        ("a_beam_back_cold", lambda pid: run_cpp_method((str(exe_cpp), "beam_back", puzzles[pid], BUDGET_S, 41001, [])), None),
        ("b_shared_helper_cold", lambda pid: run_cpp_method((str(exe_cpp), "shared_helper", puzzles[pid], BUDGET_S, 42001, [])), None),
        ("c_lns_sa_warm_v8", lambda pid: run_long_splice((str(exe_long), str(run_cwd), puzzles[pid], BUDGET_S, 43001, parents_v8[pid], v8_lens[pid])), v8_lens),
        ("c_lns_sa_from_init", lambda pid: run_long_splice((str(exe_long), str(run_cwd), puzzles[pid], BUDGET_S, 43501, [common_init_vals[pid]], common_init_lens[pid])), common_init_lens),
        ("d_swap_21_32_warm_v8", lambda pid: run_cpp_method((str(exe_cpp), "swap_2for1_3for2", puzzles[pid], BUDGET_S, 44001, v8_vals[pid])), v8_lens),
        ("d_swap_21_32_from_init", lambda pid: run_cpp_method((str(exe_cpp), "swap_2for1_3for2", puzzles[pid], BUDGET_S, 44501, common_init_vals[pid])), common_init_lens),
        ("e_exact_bfs_cold", lambda pid: run_cpp_method((str(exe_cpp), "exact_bfs", puzzles[pid], BUDGET_S, 45001, [])), None),
        ("f_milp_recomb_pool", lambda pid: run_milp_recomb((puzzles[pid], pool_progs[pid], v8_lens[pid], BUDGET_S)), v8_lens),
    ]

    for arm_name, fn, fb in arms:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rows = list(ex.map(fn, STEP4_IDS))
        summarize_arm(arm_name, rows, fallback_lens=fb)
        # Checkpoint summary after every arm
        (WORK / "step4_results.json").write_text(json.dumps({
            "v8_lens": v8_lens, "common_init_lens": common_init_lens,
            "groups": STEP4_GROUPS, "arms": results,
            "elapsed_sec": round(time.time() - T0, 1),
        }, indent=2), encoding="utf-8")

    # Cleanup temp build trees
    shutil.rmtree(eng_dir, ignore_errors=True)
    shutil.rmtree(run_cwd, ignore_errors=True)
    exe_cpp.unlink(missing_ok=True)
    Path(exe_long).unlink(missing_ok=True)
    src_cpp.unlink(missing_ok=True)
    print(f"=== STEP 4 BENCHMARK DONE elapsed={time.time()-T0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
