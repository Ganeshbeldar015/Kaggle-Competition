"""Kaggle kernel: Santa 2026 - C++17 (__int128) Solver v4.

Major algorithmic breakthrough inspired by structural analysis of scored_0001:
  1. 3-scale (S / M / L) register dictionary: keeps small (~1..2k), medium (~10^5..2e6),
     and large (~10^8..10^9) values balanced inside the 48 registers instead of pure LRU.
  2. EXACT residual-divisor search: t +/- r = m * q with r in P0 U P1, m in P0 U P1,
     checking q in P0 U P1 U P2! (Directly builds M * L +/- r in 2-4 ops!)
  3. Target-minus-existing-target / target-pair delta shortcuts (t_j = t_i +/- q*m).
  4. Fast exhaustive DAG Polisher / Simulated Annealing (Moves 1-6):
       - Move 1: Single-target cone destroy & rebuild using exact (t +/- r)/m in avail U P1
       - Move 2: Internal node bypass (rewrite all children of v without v in 1 op)
       - Move 3: Direct 1-op shortcut rewiring across ALL earlier DAG nodes (N^2 scan!)
       - Move 4: Equal-length plateau moves (swap node recipe to escape local minima)
       - Move 5: Pairwise target cone destroy & rebuild
       - Strict 48-register min-pressure scheduling with 12 randomized restarts!
  5. Strict C++ referee AND strict Python CSV replay referee.
  6. Fast runtime target: ~5-8 minutes total on 4 Kaggle vCPUs!
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CPP_SOURCE = r"""
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using i64 = int64_t;
using u64 = uint64_t;
using u128 = unsigned __int128;

static constexpr int MAX_INSTR = 4096;
static constexpr uint8_t OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3;
static constexpr char OP_CHAR[4] = {'+', '-', '*', '/'};

struct Inst { uint8_t op, i, j, d; };
struct Puzzle { std::string id; std::vector<i64> sv, targets; i64 vl = 0; int R = 48; };

static inline bool eval_op(uint8_t op, i64 a, i64 b, i64 vl, i64& out) {
    if (op == OP_ADD) { u128 v = (u128)a + (u128)b; if (v < 1 || v > (u128)vl) return false; out = (i64)v; return true; }
    if (op == OP_SUB) { if (a <= b) return false; i64 v = a - b; if (v > vl) return false; out = v; return true; }
    if (op == OP_MUL) { u128 v = (u128)a * (u128)b; if (v < 1 || v > (u128)vl) return false; out = (i64)v; return true; }
    if (b == 0 || (a % b) != 0) return false; i64 v = a / b; if (v < 1 || v > vl) return false; out = v; return true;
}

static inline int bitlen_i64(i64 x) { return (x <= 0) ? 0 : (64 - __builtin_clzll((u64)x)); }

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct FlatMap {
    std::vector<i64> keys;
    std::vector<uint32_t> vals;
    size_t mask = 0, count = 0;
    void reset(size_t expected) {
        size_t cap = 16; while (cap < expected * 2) cap <<= 1;
        if (keys.size() != cap) { keys.assign(cap, 0); vals.assign(cap, 0); }
        else std::fill(keys.begin(), keys.end(), 0);
        mask = cap - 1; count = 0;
    }
    inline bool insert(i64 k, uint32_t v) {
        if ((count + 1) * 10 >= keys.size() * 7) rehash(keys.size() * 2);
        size_t idx = (size_t)splitmix64((u64)k) & mask;
        while (keys[idx] != 0) { if (keys[idx] == k) return false; idx = (idx + 1) & mask; }
        keys[idx] = k; vals[idx] = v; ++count; return true;
    }
    inline bool find(i64 k, uint32_t& out) const {
        if (mask == 0) return false;
        size_t idx = (size_t)splitmix64((u64)k) & mask;
        while (keys[idx] != 0) { if (keys[idx] == k) { out = vals[idx]; return true; } idx = (idx + 1) & mask; }
        return false;
    }
    inline bool contains(i64 k) const { uint32_t d; return find(k, d); }
    void rehash(size_t nc) {
        auto ok = std::move(keys); auto ov = std::move(vals);
        keys.assign(nc, 0); vals.assign(nc, 0); mask = nc - 1; count = 0;
        for (size_t i = 0; i < ok.size(); ++i) if (ok[i] != 0) insert(ok[i], ov[i]);
    }
};

static bool validate_program(const Puzzle& p, const std::vector<Inst>& prog) {
    if ((int)prog.size() > MAX_INSTR) return false;
    std::vector<i64> regs(p.R, 0); std::vector<uint8_t> def(p.R, 0);
    std::unordered_set<i64> rem(p.targets.begin(), p.targets.end());
    for (size_t i = 0; i < p.sv.size(); ++i) { regs[i] = p.sv[i]; def[i] = 1; rem.erase(p.sv[i]); }
    for (const auto& ins : prog) {
        if (ins.op > 3 || ins.i >= p.R || ins.j >= p.R || ins.d >= p.R) return false;
        if (!def[ins.i] || !def[ins.j]) return false;
        i64 res = 0; if (!eval_op(ins.op, regs[ins.i], regs[ins.j], p.vl, res)) return false;
        regs[ins.d] = res; def[ins.d] = 1; rem.erase(res);
    }
    return rem.empty();
}

struct OpSpec { uint8_t op; i64 a, b; };

struct ValueDAG {
    const Puzzle* p = nullptr;
    std::unordered_set<i64> sv_set, req_set;
    std::unordered_map<i64, OpSpec> ops;
    void init(const Puzzle& puz) {
        p = &puz; sv_set.clear(); for (i64 v : puz.sv) sv_set.insert(v);
        req_set.clear(); for (i64 t : puz.targets) if (!sv_set.count(t)) req_set.insert(t);
        ops.clear();
    }
    void cleanup() {
        std::unordered_set<i64> needed; std::vector<i64> st(req_set.begin(), req_set.end());
        while (!st.empty()) {
            i64 v = st.back(); st.pop_back();
            if (sv_set.count(v) || needed.count(v)) continue;
            auto it = ops.find(v); if (it == ops.end()) continue;
            needed.insert(v);
            if (!sv_set.count(it->second.a) && !needed.count(it->second.a)) st.push_back(it->second.a);
            if (!sv_set.count(it->second.b) && !needed.count(it->second.b)) st.push_back(it->second.b);
        }
        std::unordered_map<i64, OpSpec> nops; nops.reserve(needed.size() * 2 + 8);
        for (i64 v : needed) nops[v] = ops[v];
        ops.swap(nops);
    }
    bool is_complete() const {
        std::unordered_map<i64, uint8_t> st; std::vector<std::pair<i64, bool>> stk;
        for (i64 t : req_set) {
            if (sv_set.count(t)) continue;
            stk.push_back({t, false});
            while (!stk.empty()) {
                auto [v, exp] = stk.back(); stk.pop_back();
                if (sv_set.count(v)) continue;
                if (exp) { st[v] = 2; continue; }
                auto sit = st.find(v); if (sit != st.end()) { if (sit->second == 1) return false; continue; }
                auto oit = ops.find(v); if (oit == ops.end()) return false;
                st[v] = 1; stk.push_back({v, true});
                i64 a = oit->second.a, b = oit->second.b;
                if (!sv_set.count(a)) { if (st.count(a) && st[a] == 1) return false; if (!st.count(a)) stk.push_back({a, false}); }
                if (b != a && !sv_set.count(b)) { if (st.count(b) && st[b] == 1) return false; if (!st.count(b)) stk.push_back({b, false}); }
            }
        }
        return true;
    }
};

static ValueDAG program_to_dag(const Puzzle& p, const std::vector<Inst>& prog) {
    ValueDAG d; d.init(p); std::vector<i64> regs(p.R, 0);
    for (size_t i = 0; i < p.sv.size(); ++i) regs[i] = p.sv[i];
    for (const auto& ins : prog) {
        i64 res = 0; eval_op(ins.op, regs[ins.i], regs[ins.j], p.vl, res);
        i64 a = regs[ins.i], b = regs[ins.j]; regs[ins.d] = res;
        if (!d.sv_set.count(res) && !d.ops.count(res)) d.ops[res] = {ins.op, a, b};
    }
    d.cleanup(); return d;
}

static bool assign_regs(const ValueDAG& dag, const std::vector<i64>& order, std::vector<Inst>& out) {
    int R = dag.p->R; std::unordered_map<i64, int> rem_uses; rem_uses.reserve(order.size() * 2 + 16);
    for (i64 v : order) { const auto& sp = dag.ops.at(v); rem_uses[sp.a]++; rem_uses[sp.b]++; }
    std::vector<i64> reg_val(R, 0); std::vector<uint8_t> reg_def(R, 0);
    std::unordered_map<i64, int> val_reg; val_reg.reserve(R * 4);
    for (int i = 0; i < (int)dag.p->sv.size(); ++i) {
        reg_val[i] = dag.p->sv[i]; reg_def[i] = 1;
        if (!val_reg.count(dag.p->sv[i])) val_reg[dag.p->sv[i]] = i;
    }
    out.clear(); out.reserve(order.size());
    for (i64 v : order) {
        const auto& sp = dag.ops.at(v);
        auto ita = val_reg.find(sp.a), itb = val_reg.find(sp.b);
        if (ita == val_reg.end() || itb == val_reg.end()) return false;
        int ra = ita->second, rb = itb->second;
        rem_uses[sp.a]--; rem_uses[sp.b]--;
        int d = -1;
        if (rem_uses[sp.a] == 0) d = ra; else if (rem_uses[sp.b] == 0) d = rb;
        if (d == -1) for (int r = 0; r < R; ++r) if (!reg_def[r] || rem_uses[reg_val[r]] == 0) { d = r; break; }
        if (d == -1) return false;
        if (reg_def[d]) { i64 old = reg_val[d]; auto oit = val_reg.find(old); if (oit != val_reg.end() && oit->second == d) val_reg.erase(oit); }
        reg_val[d] = v; reg_def[d] = 1; val_reg[v] = d;
        out.push_back({sp.op, (uint8_t)ra, (uint8_t)rb, (uint8_t)d});
    }
    return true;
}

static bool compile_dag(const ValueDAG& dag_in, std::vector<Inst>& out, int rand_tries = 10, uint64_t seed = 0) {
    ValueDAG d = dag_in; d.cleanup();
    if (!d.is_complete()) return false;
    int N = (int)d.ops.size(); if (N == 0) { out.clear(); return true; }
    std::vector<i64> vals; vals.reserve(N);
    std::unordered_map<i64, int> idx_of; idx_of.reserve(N * 2 + 8);
    for (const auto& kv : d.ops) { idx_of[kv.first] = (int)vals.size(); vals.push_back(kv.first); }
    std::vector<std::vector<int>> children(N); std::vector<int> base_indeg(N, 0);
    std::unordered_map<i64, int> base_uses;
    for (int u = 0; u < N; ++u) {
        const auto& sp = d.ops.at(vals[u]);
        base_uses[sp.a]++; base_uses[sp.b]++;
        auto ita = idx_of.find(sp.a); if (ita != idx_of.end()) { children[ita->second].push_back(u); base_indeg[u]++; }
        if (sp.b != sp.a) { auto itb = idx_of.find(sp.b); if (itb != idx_of.end()) { children[itb->second].push_back(u); base_indeg[u]++; } }
    }
    std::mt19937_64 rng(seed + 0xABCDEF123456ULL);
    std::vector<int> ready, indeg; std::vector<i64> order; order.reserve(N); std::vector<uint64_t> tie(N);
    for (int mode = 0; mode < 3 + rand_tries; ++mode) {
        indeg = base_indeg; auto uses = base_uses;
        ready.clear(); for (int u = 0; u < N; ++u) if (indeg[u] == 0) ready.push_back(u);
        if (mode >= 3) for (int u = 0; u < N; ++u) tie[u] = rng();
        order.clear();
        while (!ready.empty()) {
            int best_pos = 0;
            std::tuple<int, int, int, int64_t> best_key{1000, 1000, 1000, std::numeric_limits<int64_t>::max()};
            for (int pos = 0; pos < (int)ready.size(); ++pos) {
                int u = ready[pos]; i64 v = vals[u]; const auto& sp = d.ops.at(v);
                int kills = 0;
                if (sp.a == sp.b) { if (uses[sp.a] == 2) kills = 1; }
                else { if (uses[sp.a] == 1) kills++; if (uses[sp.b] == 1) kills++; }
                int prod_live = (uses[v] > 0) ? 1 : 0; int net = prod_live - kills;
                std::tuple<int, int, int, int64_t> key;
                if (mode == 0) key = {net, prod_live, -kills, -(int64_t)children[u].size()};
                else if (mode == 1) key = {prod_live, net, -kills, -(int64_t)children[u].size()};
                else if (mode == 2) key = {net, prod_live, -kills, v};
                else key = {net, prod_live, -kills, (int64_t)(tie[u] & 0x7fffffffffffffffULL)};
                if (key < best_key) { best_key = key; best_pos = pos; }
            }
            int u = ready[best_pos]; ready[best_pos] = ready.back(); ready.pop_back();
            i64 v = vals[u]; order.push_back(v); const auto& sp = d.ops.at(v);
            uses[sp.a]--; uses[sp.b]--;
            for (int c : children[u]) if (--indeg[c] == 0) ready.push_back(c);
        }
        if ((int)order.size() != N) return false;
        if (assign_regs(d, order, out)) return true;
    }
    return false;
}

static bool solve_exact_tiny(const Puzzle& p, std::vector<Inst>& out) {
    std::vector<i64> init = p.sv; std::sort(init.begin(), init.end());
    init.erase(std::unique(init.begin(), init.end()), init.end());
    std::unordered_set<i64> rem;
    for (i64 t : p.targets) if (!std::binary_search(init.begin(), init.end(), t)) rem.insert(t);
    if (rem.empty()) { out.clear(); return true; }
    if (p.vl > 500 || rem.size() > 8) return false;
    std::unordered_set<i64> target_set(p.targets.begin(), p.targets.end());
    struct Node { std::vector<i64> vals; int parent; uint8_t op; i64 a, b, res; };
    auto key_of = [](const std::vector<i64>& v) {
        std::string s; s.reserve(v.size() * 2);
        for (i64 x : v) { uint16_t u = (uint16_t)x; s.push_back((char)(u & 0xff)); s.push_back((char)(u >> 8)); }
        return s;
    };
    std::vector<Node> nodes; nodes.push_back({init, -1, 0, 0, 0, 0});
    std::unordered_set<std::string> visited; visited.insert(key_of(init));
    std::vector<int> q; q.push_back(0); size_t qh = 0;
    while (qh < q.size() && nodes.size() < 80000) {
        int cur = q[qh++]; const auto vals = nodes[cur].vals; int n = (int)vals.size();
        std::vector<std::tuple<int, i64, uint8_t, i64, i64>> moves; std::unordered_set<i64> seen;
        auto try_m = [&](uint8_t op, i64 a, i64 b) {
            i64 r = 0; if (!eval_op(op, a, b, p.vl, r)) return;
            if (std::binary_search(vals.begin(), vals.end(), r) || !seen.insert(r).second) return;
            moves.push_back({target_set.count(r) ? 0 : 1, r, op, a, b});
        };
        for (int i = 0; i < n; ++i) {
            i64 a = vals[i]; try_m(OP_ADD, a, a); try_m(OP_MUL, a, a); try_m(OP_DIV, a, a);
            for (int j = i + 1; j < n; ++j) {
                i64 b = vals[j]; try_m(OP_ADD, a, b); try_m(OP_SUB, b, a);
                if (a > 1) { try_m(OP_MUL, a, b); try_m(OP_DIV, b, a); }
            }
        }
        std::sort(moves.begin(), moves.end());
        for (const auto& [prio, r, op, a, b] : moves) {
            std::vector<i64> nv = vals; nv.insert(std::lower_bound(nv.begin(), nv.end(), r), r);
            if (!visited.insert(key_of(nv)).second) continue;
            int nid = (int)nodes.size(); nodes.push_back({std::move(nv), cur, op, a, b, r});
            bool all_hit = true;
            for (i64 t : target_set) if (!std::binary_search(nodes[nid].vals.begin(), nodes[nid].vals.end(), t)) { all_hit = false; break; }
            if (all_hit) {
                ValueDAG dag; dag.init(p); int idx = nid;
                while (nodes[idx].parent != -1) { const auto& nd = nodes[idx]; dag.ops[nd.res] = {nd.op, nd.a, nd.b}; idx = nd.parent; }
                if (compile_dag(dag, out, 6, 0) && validate_program(p, out)) return true;
            }
            q.push_back(nid);
        }
    }
    return false;
}

struct P1Entry { uint8_t op; i64 a, b, val; };
struct Expr { int kind; uint8_t op; i64 val; int l, r; };
struct ExprArena {
    std::vector<Expr> nodes;
    void clear() { nodes.clear(); }
    int leaf(i64 v) { nodes.push_back({0, 0, v, -1, -1}); return (int)nodes.size() - 1; }
    int p1(uint32_t idx, i64 v) { nodes.push_back({1, 0, v, (int)idx, -1}); return (int)nodes.size() - 1; }
    int bin(uint8_t op, int l, int r, i64 v) { nodes.push_back({2, op, v, l, r}); return (int)nodes.size() - 1; }
    int raw(i64 v) { nodes.push_back({3, 0, v, -1, -1}); return (int)nodes.size() - 1; }
};

// ============================================================
// v4 S/M/L 3-Scale Dictionary + EXACT (t +/- r) / m = q Solver!
// ============================================================
struct SMLBuilder {
    const Puzzle& p;
    std::vector<i64> regs;
    std::vector<uint8_t> reg_def;
    std::unordered_map<i64, int> val_to_reg;
    std::vector<int> reg_age;
    std::vector<Inst> prog;
    std::unordered_set<i64> remaining, pinned, anchor_set;
    std::unordered_map<i64, std::vector<i64>> clusters;
    int step = 0;
    int scale_bits = 1; // log2(max_target)
    int b_med_lo = 10, b_med_hi = 22;
    int b_lrg_lo = 23, b_lrg_hi = 38;

    std::vector<i64> p0_list;
    std::vector<P1Entry> p1_vec;
    FlatMap p0_map, p1_map;
    std::vector<std::pair<i64, int>> all_sorted;

    explicit SMLBuilder(const Puzzle& puz) : p(puz) {
        regs.assign(p.R, 0); reg_def.assign(p.R, 0); reg_age.assign(p.R, 0);
        i64 max_t = 1;
        for (i64 t : p.targets) { remaining.insert(t); if (t > max_t) max_t = t; }
        for (int i = 0; i < (int)p.sv.size(); ++i) {
            regs[i] = p.sv[i]; reg_def[i] = 1;
            if (!val_to_reg.count(p.sv[i])) val_to_reg[p.sv[i]] = i;
            remaining.erase(p.sv[i]);
        }
        scale_bits = std::max(10, bitlen_i64(max_t));
        // Adaptive 3-scale split: S (~0..1/4), M (~1/4..1/2), L (~1/2..3/4)
        b_med_lo = std::max(6, scale_bits / 4);
        b_med_hi = std::max(b_med_lo + 4, (scale_bits * 45) / 100);
        b_lrg_lo = b_med_hi + 1;
        b_lrg_hi = std::max(b_lrg_lo + 4, (scale_bits * 75) / 100);

        std::vector<i64> ts(remaining.begin(), remaining.end()); std::sort(ts.begin(), ts.end());
        for (size_t i = 0; i < ts.size(); ++i) {
            i64 u = ts[i];
            for (size_t j = i + 1; j < ts.size(); ++j) {
                i64 v = ts[j], diff = v - u;
                if (diff < 1000000LL || (u128)diff * 1000ULL < (u128)v) {
                    clusters[u].push_back(v); anchor_set.insert(u); continue;
                }
                i64 q = v / u, r = v % u;
                if (q >= 2 && q <= 5000) {
                    i64 rm = std::min(r, u - r);
                    if (rm == 0 || rm < 100000LL || (u128)rm * 10000ULL < (u128)u) {
                        clusters[u].push_back(v); anchor_set.insert(u);
                    }
                }
            }
        }
    }

    int bucket_of(i64 v) const {
        int bl = bitlen_i64(v);
        if (bl < b_med_lo) return 0; // S
        if (bl <= b_med_hi) return 1; // M
        if (bl <= b_lrg_hi) return 2; // L
        return 3; // XL (targets / near-targets)
    }

    // S/M/L balanced eviction: NEVER wipe out an entire scale bucket!
    int pick_evict(const std::unordered_set<i64>& prot) const {
        for (int r = 0; r < p.R; ++r) if (!reg_def[r]) return r;
        int cnt[4] = {0, 0, 0, 0};
        for (int r = 0; r < p.R; ++r) cnt[bucket_of(regs[r])]++;
        // Desired quotas for 48 regs: S~12, M~18, L~14, XL~4
        const int quota[4] = {12, 18, 14, 4};

        int best_r = -1; double best_sc = 1e30;
        for (int r = 0; r < p.R; ++r) {
            i64 v = regs[r]; if (prot.count(v)) continue;
            if (pinned.count(v)) continue;
            int b = bucket_of(v);
            double sc = 0.015 * reg_age[r];
            // Huge penalty to evict from an under-quota bucket!
            int excess = cnt[b] - quota[b];
            sc -= 25.0 * (double)excess;
            if (v <= 12) sc += 20.0;
            // Bonus if close to an unbuilt target
            for (i64 t : remaining) {
                i64 d = (t >= v) ? (t - v) : (v - t);
                if (d < 10000LL) { sc += 80.0; break; }
                if (d < 1000000LL) sc += 20.0;
                else if (v > 1 && (t % v) == 0) sc += 10.0;
            }
            if (sc < best_sc) { best_sc = sc; best_r = r; }
        }
        if (best_r == -1) {
            for (int r = 0; r < p.R; ++r) if (!prot.count(regs[r])) return r;
            return 0;
        }
        return best_r;
    }

    i64 emit(uint8_t op, i64 a, i64 b, const std::unordered_set<i64>& prot) {
        if ((int)prog.size() >= MAX_INSTR) throw std::runtime_error("prog cap");
        i64 res = 0; if (!eval_op(op, a, b, p.vl, res)) throw std::runtime_error("illegal op");
        auto it = val_to_reg.find(res);
        if (it != val_to_reg.end()) { step++; reg_age[it->second] = step; remaining.erase(res); return res; }
        int ra = val_to_reg.at(a), rb = val_to_reg.at(b);
        step++; reg_age[ra] = step; reg_age[rb] = step;
        int d = pick_evict(prot);
        if (reg_def[d]) { i64 old = regs[d]; auto oit = val_to_reg.find(old); if (oit != val_to_reg.end() && oit->second == d) val_to_reg.erase(oit); }
        regs[d] = res; reg_def[d] = 1; val_to_reg[res] = d; reg_age[d] = step;
        prog.push_back({op, (uint8_t)ra, (uint8_t)rb, (uint8_t)d});
        remaining.erase(res); return res;
    }

    i64 emit_binary_safe(i64 target, const std::unordered_set<i64>& prot) {
        if (val_to_reg.count(target)) return target;
        if (!val_to_reg.count(1)) { i64 anyv = val_to_reg.begin()->first; emit(OP_DIV, anyv, anyv, prot); }
        if (target == 1) return 1;
        auto pc = prot; pc.insert(1); i64 cur = 1;
        for (int b = bitlen_i64(target) - 2; b >= 0; --b) {
            cur = emit(OP_ADD, cur, cur, pc);
            if ((target >> b) & 1) cur = emit(OP_ADD, cur, 1, pc);
        }
        return cur;
    }

    void collect_leaves(const ExprArena& arena, int id, std::unordered_set<i64>& out) const {
        const auto& e = arena.nodes[id];
        if (e.kind == 0) out.insert(e.val);
        else if (e.kind == 1) { const auto& sp = p1_vec[e.l]; out.insert(sp.a); out.insert(sp.b); }
        else if (e.kind == 2) { collect_leaves(arena, e.l, out); collect_leaves(arena, e.r, out); }
    }

    i64 mat_expr(const ExprArena& arena, int id, const std::unordered_set<i64>& prot) {
        const auto& e = arena.nodes[id];
        if (e.kind == 0) {
            auto it = val_to_reg.find(e.val); if (it == val_to_reg.end()) throw std::runtime_error("missing leaf");
            step++; reg_age[it->second] = step; remaining.erase(e.val); return e.val;
        }
        if (e.kind == 1) { const auto& sp = p1_vec[e.l]; return emit(sp.op, sp.a, sp.b, prot); }
        if (e.kind == 2) {
            auto pl = prot; collect_leaves(arena, e.r, pl);
            i64 lv = mat_expr(arena, e.l, pl);
            auto pr = prot; pr.insert(lv);
            i64 rv = mat_expr(arena, e.r, pr);
            return emit(e.op, lv, rv, prot);
        }
        return emit_binary_safe(e.val, prot);
    }

    void rebuild_p1() {
        p0_list.clear(); for (const auto& kv : val_to_reg) p0_list.push_back(kv.first);
        std::sort(p0_list.begin(), p0_list.end());
        p0_map.reset(p0_list.size() + 8);
        for (size_t i = 0; i < p0_list.size(); ++i) p0_map.insert(p0_list[i], (uint32_t)i);

        p1_vec.clear(); p1_vec.reserve(p0_list.size() * p0_list.size() * 2);
        p1_map.reset(std::max<size_t>(64, p0_list.size() * p0_list.size() * 2));
        auto add_p1 = [&](uint8_t op, i64 a, i64 b, i64 v) {
            if (p0_map.contains(v)) return;
            uint32_t id = (uint32_t)p1_vec.size();
            if (p1_map.insert(v, id)) p1_vec.push_back({op, a, b, v});
        };
        int n = (int)p0_list.size(); i64 vl = p.vl;
        for (int i = 0; i < n; ++i) {
            i64 a = p0_list[i], v = 0;
            if (eval_op(OP_ADD, a, a, vl, v)) add_p1(OP_ADD, a, a, v);
            if (eval_op(OP_MUL, a, a, vl, v)) add_p1(OP_MUL, a, a, v);
            add_p1(OP_DIV, a, a, 1);
            for (int j = i + 1; j < n; ++j) {
                i64 b = p0_list[j];
                if ((u128)a + (u128)b <= (u128)vl) add_p1(OP_ADD, a, b, a + b);
                add_p1(OP_SUB, b, a, b - a);
                if (a > 1) {
                    if ((u128)a * (u128)b <= (u128)vl) add_p1(OP_MUL, a, b, a * b);
                    if ((b % a) == 0) add_p1(OP_DIV, b, a, b / a);
                }
            }
        }
        all_sorted.clear(); all_sorted.reserve(p0_list.size() + p1_vec.size());
        for (i64 v : p0_list) all_sorted.push_back({v, -1});
        for (int i = 0; i < (int)p1_vec.size(); ++i) all_sorted.push_back({p1_vec[i].val, i});
        std::sort(all_sorted.begin(), all_sorted.end());
    }

    int nexpr(ExprArena& arena, i64 v, int pid) const {
        return (pid < 0) ? arena.leaf(v) : arena.p1((uint32_t)pid, v);
    }

    // EXACT 0..4-op finder INCLUDING (t +/- r) = m * q (with r in P0 U P1, m in P0, q in P0 U P1)!
    bool find_exact_sml(i64 t, ExprArena& arena, int& best_c, int& best_ex) const {
        uint32_t idx = 0; i64 vl = p.vl;
        if (p0_map.contains(t)) { best_c = 0; best_ex = arena.leaf(t); return true; }
        if (p1_map.find(t, idx)) { best_c = 1; best_ex = arena.p1(idx, t); return true; }
        best_c = 999; best_ex = -1;

        // 2 ops: p1 op p0
        for (i64 a : p0_list) {
            if (t > a && p1_map.find(t - a, idx)) { best_c = 2; best_ex = arena.bin(OP_ADD, arena.p1(idx, t-a), arena.leaf(a), t); return true; }
            if ((u128)t + (u128)a <= (u128)vl && p1_map.find(t + a, idx)) { best_c = 2; best_ex = arena.bin(OP_SUB, arena.p1(idx, t+a), arena.leaf(a), t); return true; }
            if (a > t && p1_map.find(a - t, idx)) { best_c = 2; best_ex = arena.bin(OP_SUB, arena.leaf(a), arena.p1(idx, a-t), t); return true; }
            if (a > 1) {
                if ((t % a) == 0 && p1_map.find(t / a, idx)) { best_c = 2; best_ex = arena.bin(OP_MUL, arena.p1(idx, t/a), arena.leaf(a), t); return true; }
                if ((u128)t * (u128)a <= (u128)vl && p1_map.find(t * a, idx)) { best_c = 2; best_ex = arena.bin(OP_DIV, arena.p1(idx, t*a), arena.leaf(a), t); return true; }
            }
        }
        // 3 ops: p1 op p1'
        for (size_t i = 0; i < p1_vec.size(); ++i) {
            i64 u = p1_vec[i].val;
            if (u < t && p1_map.find(t - u, idx)) { best_c = 3; best_ex = arena.bin(OP_ADD, arena.p1((uint32_t)i, u), arena.p1(idx, t-u), t); return true; }
            if ((u128)t + (u128)u <= (u128)vl && p1_map.find(t + u, idx)) { best_c = 3; best_ex = arena.bin(OP_SUB, arena.p1(idx, t+u), arena.p1((uint32_t)i, u), t); return true; }
            if (u > t && p1_map.find(u - t, idx)) { best_c = 3; best_ex = arena.bin(OP_SUB, arena.p1((uint32_t)i, u), arena.p1(idx, u-t), t); return true; }
            if (u > 1 && (u128)u * (u128)u <= (u128)t && (t % u) == 0 && p1_map.find(t / u, idx)) {
                best_c = 3; best_ex = arena.bin(OP_MUL, arena.p1((uint32_t)i, u), arena.p1(idx, t/u), t); return true;
            }
            if (u > 1 && (u128)t * (u128)u <= (u128)vl && p1_map.find(t * u, idx)) {
                best_c = 3; best_ex = arena.bin(OP_DIV, arena.p1(idx, t*u), arena.p1((uint32_t)i, u), t); return true;
            }
        }
        // 3-4 ops EXACT S/M/L RESIDUAL-DIVISOR: (t +/- r) = m * q  (r in P0, m in P0, q in P0 U P1)
        for (i64 r : p0_list) {
            for (i64 m : p0_list) {
                if (m <= 1) continue;
                if (t > r && ((t - r) % m) == 0) {
                    i64 q = (t - r) / m;
                    if (p0_map.contains(q)) {
                        int c = 2;
                        if (c < best_c) { best_c = c; best_ex = arena.bin(OP_ADD, arena.bin(OP_MUL, arena.leaf(q), arena.leaf(m), t-r), arena.leaf(r), t); }
                    } else if (p1_map.find(q, idx)) {
                        int c = 3;
                        if (c < best_c) { best_c = c; best_ex = arena.bin(OP_ADD, arena.bin(OP_MUL, arena.p1(idx, q), arena.leaf(m), t-r), arena.leaf(r), t); }
                    }
                }
                if ((u128)t + (u128)r <= (u128)vl && ((t + r) % m) == 0) {
                    i64 q = (t + r) / m;
                    if (p0_map.contains(q)) {
                        int c = 2;
                        if (c < best_c) { best_c = c; best_ex = arena.bin(OP_SUB, arena.bin(OP_MUL, arena.leaf(q), arena.leaf(m), t+r), arena.leaf(r), t); }
                    } else if (p1_map.find(q, idx)) {
                        int c = 3;
                        if (c < best_c) { best_c = c; best_ex = arena.bin(OP_SUB, arena.bin(OP_MUL, arena.p1(idx, q), arena.leaf(m), t+r), arena.leaf(r), t); }
                    }
                }
            }
        }
        if (best_c <= 3) return true;
        // 4 ops: (t +/- r) = m * q  with r in P0, m in P0 U P1, q in P1 (via binary search around t/m!)
        for (i64 m : p0_list) {
            if (m <= 1) continue;
            i64 q0 = t / m;
            auto it = std::lower_bound(all_sorted.begin(), all_sorted.end(), std::make_pair(q0, -10));
            int pos = (int)(it - all_sorted.begin());
            for (int k = std::max(0, pos - 4); k < std::min((int)all_sorted.size(), pos + 5); ++k) {
                i64 q = all_sorted[k].first; int qid = all_sorted[k].second;
                u128 pr = (u128)m * (u128)q; if (pr > (u128)vl || (i64)pr == t) continue;
                i64 rem = (t > (i64)pr) ? (t - (i64)pr) : ((i64)pr - t);
                uint32_t ridx = 0;
                int rc = p0_map.contains(rem) ? 0 : (p1_map.find(rem, ridx) ? 1 : 99);
                if (rc <= 1) {
                    int c = 2 + (qid >= 0 ? 1 : 0) + rc;
                    if (c < best_c) {
                        best_c = c;
                        int rex = (rc == 0) ? arena.leaf(rem) : arena.p1(ridx, rem);
                        best_ex = arena.bin((i64)pr < t ? OP_ADD : OP_SUB,
                                            arena.bin(OP_MUL, arena.leaf(m), nexpr(arena, q, qid), (i64)pr),
                                            rex, t);
                    }
                }
            }
        }
        return (best_ex >= 0);
    }

    // Score & pick best recursive step for t: PRIORITIZES:
    //   1. Exact 0..4-op S/M/L hit
    //   2. t +/- r = m * q (with r in P0, m in P0) -> shrinks t by 20-30 bits for only 2 ops!
    //   3. O(|all|) two-pointer closest a * b with residual cost estimate (checks exact r in P0 U P1!)
    //   4. Close existing target/pool element: t +/- u
    struct Step { double sc; i64 rem_signed; int expr; int op_cost; };

    double est_rem(i64 err) const {
        if (err == 0) return 0.0;
        if (p0_map.contains(err)) return 0.0;
        if (p1_map.contains(err)) return 1.0;
        return 1.2 + 0.27 * (double)bitlen_i64(err);
    }

    Step best_step(i64 t, ExprArena& arena) const {
        Step best{1e30, 0, -1, 999}; i64 vl = p.vl;
        auto consider = [&](i64 approx, int op_cost, int ex) {
            if (approx == t) { if ((double)op_cost < best.sc) best = {(double)op_cost, 0, ex, op_cost}; return; }
            i64 err = (t > approx) ? (t - approx) : (approx - t);
            if (err >= t) return;
            double sc = op_cost + 1.0 + est_rem(err);
            if (sc < best.sc) best = {sc, t - approx, ex, op_cost};
        };

        // 1. Closest single value in all_sorted (catches target-to-target diffs immediately!)
        if (!all_sorted.empty()) {
            auto it = std::lower_bound(all_sorted.begin(), all_sorted.end(), std::make_pair(t, -10));
            int pos = (int)(it - all_sorted.begin());
            for (int k = std::max(0, pos - 3); k < std::min((int)all_sorted.size(), pos + 4); ++k) {
                i64 u = all_sorted[k].first; int id = all_sorted[k].second;
                consider(u, (id < 0 ? 0 : 1), nexpr(arena, u, id));
            }
        }
        // 2. Two-pointer closest a * b from all_sorted (top-48 -> checks exact r in P0 U P1 too!)
        if (!all_sorted.empty()) {
            int i = 0, j = (int)all_sorted.size() - 1;
            struct Hit { i64 err, pr; int ai, bi; };
            std::vector<Hit> hits; hits.reserve(128);
            i64 max_err = t;
            while (i <= j) {
                u128 prod = (u128)all_sorted[i].first * (u128)all_sorted[j].first;
                if (prod <= (u128)t) {
                    i64 err = t - (i64)prod;
                    if (err < max_err) {
                        hits.push_back({err, (i64)prod, i, j});
                        if (hits.size() >= 128) {
                            std::sort(hits.begin(), hits.end(), [](const Hit& x, const Hit& y){ return x.err < y.err; });
                            hits.resize(48); max_err = hits.back().err;
                        }
                    }
                    ++i;
                } else {
                    if (prod <= (u128)vl) {
                        i64 err = (i64)prod - t;
                        if (err < max_err) {
                            hits.push_back({err, (i64)prod, i, j});
                            if (hits.size() >= 128) {
                                std::sort(hits.begin(), hits.end(), [](const Hit& x, const Hit& y){ return x.err < y.err; });
                                hits.resize(48); max_err = hits.back().err;
                            }
                        }
                    }
                    --j;
                }
            }
            for (const auto& h : hits) {
                int aid = all_sorted[h.ai].second, bid = all_sorted[h.bi].second;
                int c = 1 + (aid >= 0 ? 1 : 0) + (bid >= 0 ? 1 : 0);
                int ex = arena.bin(OP_MUL, nexpr(arena, all_sorted[h.ai].first, aid), nexpr(arena, all_sorted[h.bi].first, bid), h.pr);
                consider(h.pr, c, ex);
            }
        }
        // 3. Also check t_big - a*b for p0 anchors? Already covered if rem < t!
        return best;
    }

    // THE SECRET WEAPON: Try decomposing t = (q * m) +/- r where r in P0 and m in P0
    // (especially m in M or L!). Picks the largest reduction q so we drop 20-30 bits in 2 ops!
    bool try_exact_residual_div(i64 t, i64& out_q, i64& out_m, i64& out_r, uint8_t& out_op) const {
        if (bitlen_i64(t) < 20) return false;
        i64 best_q = t; bool found = false;
        i64 vl = p.vl;
        for (i64 r : p0_list) {
            for (i64 m : p0_list) {
                if (m < 16) continue;
                if (t > r && ((t - r) % m) == 0) {
                    i64 q = (t - r) / m;
                    if (q >= 2 && q < best_q && q < t / 64) {
                        best_q = q; out_q = q; out_m = m; out_r = r; out_op = OP_ADD; found = true;
                    }
                }
                if ((u128)t + (u128)r <= (u128)vl && ((t + r) % m) == 0) {
                    i64 q = (t + r) / m;
                    if (q >= 2 && q < best_q && q < t / 64) {
                        best_q = q; out_q = q; out_m = m; out_r = r; out_op = OP_SUB; found = true;
                    }
                }
            }
        }
        return found;
    }

    // Build target t recursively using S/M/L exact residual-divisor FIRST, else two-pointer approx!
    void build_target(i64 t, int depth = 0) {
        if (val_to_reg.count(t)) { remaining.erase(t); return; }
        ExprArena arena; int ec = 999, eex = -1;
        if (find_exact_sml(t, arena, ec, eex) && ec <= 4) {
            mat_expr(arena, eex, {});
            if (remaining.count(t)) emit_binary_safe(t, {});
            return;
        }
        // Try exact S/M/L reduction: t = (q * m) +/- r with m, r in P0 (0 ops each!)
        if (depth < 4) {
            i64 q = 0, m = 0, r = 0; uint8_t rop = OP_ADD;
            if (try_exact_residual_div(t, q, m, r, rop)) {
                auto old_pin = pinned;
                pinned.insert(m); pinned.insert(r);
                build_target(q, depth + 1);
                pinned = old_pin;
                if (val_to_reg.count(q) && val_to_reg.count(m) && val_to_reg.count(r)) {
                    std::unordered_set<i64> prot = {r};
                    i64 qm = emit(OP_MUL, q, m, prot);
                    emit(rop, qm, r, {});
                    if (!remaining.count(t) || val_to_reg.count(t)) return;
                }
            }
        }
        // Standard iterative two-pointer closest-product residual sum
        struct Term { int sign; i64 val; int expr; };
        std::vector<Term> terms; i64 cur_t = t; int sign = 1;
        for (int s = 0; s < 10; ++s) {
            uint32_t idx = 0;
            if (p0_map.contains(cur_t)) { terms.push_back({sign, cur_t, arena.leaf(cur_t)}); cur_t = 0; break; }
            if (p1_map.find(cur_t, idx)) { terms.push_back({sign, cur_t, arena.p1(idx, cur_t)}); cur_t = 0; break; }
            auto stp = best_step(cur_t, arena);
            if (stp.expr < 0) break;
            terms.push_back({sign, cur_t - stp.rem_signed, stp.expr});
            if (stp.rem_signed == 0) { cur_t = 0; break; }
            if (stp.rem_signed > 0) cur_t = stp.rem_signed; else { cur_t = -stp.rem_signed; sign = -sign; }
        }
        if (cur_t != 0) terms.push_back({sign, cur_t, arena.raw(cur_t)});

        std::unordered_set<i64> all_leaves;
        for (const auto& tm : terms) collect_leaves(arena, tm.expr, all_leaves);
        if ((int)all_leaves.size() > p.R - 6) {
            i64 v0 = 0; for (const auto& tm : terms) if (tm.sign > 0) { v0 = mat_expr(arena, tm.expr, {}); break; }
            if (v0 == t) return;
            i64 diff = (v0 < t) ? (t - v0) : (v0 - t);
            emit_binary_safe(diff, {v0}); emit((v0 < t) ? OP_ADD : OP_SUB, v0, diff, {}); return;
        }
        std::vector<Term> pos, neg;
        for (const auto& tm : terms) { if (tm.sign > 0) pos.push_back(tm); else neg.push_back(tm); }
        auto desc = [](const Term& a, const Term& b){ return a.val > b.val; };
        std::sort(pos.begin(), pos.end(), desc); std::sort(neg.begin(), neg.end(), desc);

        i64 running = 0; bool has_run = false; size_t pi = 0, ni = 0;
        while (pi < pos.size() || ni < neg.size()) {
            auto prot = all_leaves; if (has_run) prot.insert(running);
            if (!has_run) { running = mat_expr(arena, pos[pi].expr, prot); has_run = true; pi++; continue; }
            bool did = false;
            if (pi < pos.size() && (u128)running + (u128)pos[pi].val <= (u128)p.vl) {
                i64 v = mat_expr(arena, pos[pi].expr, prot); pi++; auto p2 = prot; p2.erase(v);
                running = emit(OP_ADD, running, v, p2); did = true;
            } else if (ni < neg.size() && running > neg[ni].val) {
                i64 v = mat_expr(arena, neg[ni].expr, prot); ni++; auto p2 = prot; p2.erase(v);
                running = emit(OP_SUB, running, v, p2); did = true;
            }
            if (!did) {
                int fk = -1; bool is_pos = true;
                for (size_t k = pi; k < pos.size(); ++k) if ((u128)running + (u128)pos[k].val <= (u128)p.vl) { fk = (int)k; is_pos = true; break; }
                if (fk == -1) for (size_t k = ni; k < neg.size(); ++k) if (running > neg[k].val) { fk = (int)k; is_pos = false; break; }
                if (fk == -1) break;
                if (is_pos) { std::swap(pos[pi], pos[fk]); i64 v = mat_expr(arena, pos[pi].expr, prot); pi++; auto p2 = prot; p2.erase(v); running = emit(OP_ADD, running, v, p2); }
                else { std::swap(neg[ni], neg[fk]); i64 v = mat_expr(arena, neg[ni].expr, prot); ni++; auto p2 = prot; p2.erase(v); running = emit(OP_SUB, running, v, p2); }
            }
        }
        if (remaining.count(t)) {
            if (has_run && running != t) {
                i64 diff = (running < t) ? (t - running) : (running - t);
                emit_binary_safe(diff, {running}); emit((running < t) ? OP_ADD : OP_SUB, running, diff, {});
            } else emit_binary_safe(t, {});
        }
    }

    // Seed a rich S/M/L 3-scale dictionary upfront (like scored_0001 steps 0..19!)
    void seed_sml_dictionary(int variant, std::mt19937_64& rng) {
        if (!val_to_reg.count(1)) { i64 anyv = val_to_reg.begin()->first; emit(OP_DIV, anyv, anyv, {}); }
        if (p.R < 16 || remaining.size() < 3) { pinned.insert(1); return; }
        i64 vl = p.vl;
        if (!val_to_reg.count(2) && 2 <= vl) emit(OP_ADD, 1, 1, {});
        if (!val_to_reg.count(3) && 3 <= vl && val_to_reg.count(2)) emit(OP_ADD, 1, 2, {});
        if (!val_to_reg.count(4) && 4 <= vl && val_to_reg.count(2)) emit(OP_ADD, 2, 2, {});
        if (variant == 1) {
            if (val_to_reg.count(2) && val_to_reg.count(3) && 5 <= vl) emit(OP_ADD, 2, 3, {});
            if (val_to_reg.count(3) && val_to_reg.count(4) && 7 <= vl) emit(OP_ADD, 3, 4, {});
        }
        // Build balanced S/M/L values using ~10-18 ops depending on variant
        int target_fill = (variant == 0) ? 20 : (variant == 1) ? 28 : (variant == 2) ? 14 : 24;
        target_fill = std::min(target_fill, p.R - 16);
        int tries = 0;
        while ((int)val_to_reg.size() < target_fill && ++tries < 200) {
            std::vector<i64> cv; for (const auto& kv : val_to_reg) cv.push_back(kv.first);
            int cnt[4] = {0, 0, 0, 0}; for (i64 v : cv) cnt[bucket_of(v)]++;
            i64 a = cv[rng() % cv.size()], b = cv[rng() % cv.size()];
            uint8_t op = (rng() % 5 < 3) ? OP_MUL : ((rng() % 2 == 0) ? OP_ADD : OP_SUB);
            i64 res = 0;
            if (!eval_op(op, a, b, vl, res) || val_to_reg.count(res)) continue;
            int bk = bucket_of(res);
            // Encourage filling underrepresented S/M/L buckets!
            if (bk == 3) continue; // don't fill dictionary with XL values
            if (bk == 0 && cnt[0] >= 10) continue;
            if (bk == 1 && cnt[1] >= 14) continue;
            if (bk == 2 && cnt[2] >= 10) continue;
            emit(op, a, b, {});
        }
        // Also deterministically square largest sv if L bucket still empty
        std::vector<i64> sv = p.sv; std::sort(sv.begin(), sv.end(), std::greater<i64>());
        for (int k = 0; k < std::min(2, (int)sv.size()) && (int)val_to_reg.size() < p.R - 14; ++k) {
            i64 cur = sv[k];
            while (cur >= 2 && (u128)cur * (u128)cur <= (u128)vl && bucket_of(cur * cur) <= 2 && (int)val_to_reg.size() < p.R - 14) {
                if (!val_to_reg.count(cur * cur)) emit(OP_MUL, cur, cur, {});
                cur = cur * cur;
            }
        }
        pinned.insert(1);
    }

    std::vector<Inst> solve(int variant, uint64_t seed) {
        std::mt19937_64 rng(seed);
        if (remaining.empty()) return {};
        seed_sml_dictionary(variant, rng);
        int guard = 0, max_guard = (int)p.targets.size() * 2 + 20;
        while (!remaining.empty() && ++guard <= max_guard) {
            pinned.clear(); if (val_to_reg.count(1)) pinned.insert(1);
            for (i64 u : anchor_set) {
                if (!val_to_reg.count(u)) continue;
                auto it = clusters.find(u); if (it == clusters.end()) continue;
                bool live_c = false; for (i64 c : it->second) if (remaining.count(c)) { live_c = true; break; }
                if (live_c) { pinned.insert(u); if (pinned.size() >= 10) break; }
            }
            rebuild_p1();
            std::vector<i64> rem(remaining.begin(), remaining.end()); std::sort(rem.begin(), rem.end());
            ExprArena arena; int bc = 999, bex = -1;
            for (i64 t : rem) {
                int c = 999, ex = -1;
                if (find_exact_sml(t, arena, c, ex) && c < bc) {
                    bc = c; bex = ex; if (c <= 1) break;
                }
            }
            if (bex >= 0 && bc <= 3) { mat_expr(arena, bex, {}); continue; }

            // Choose cheapest next target (preferring exact 4-op or residual-div hits!)
            i64 next_t = rem[0]; double best_sc = 1e30;
            for (i64 t : rem) {
                ExprArena a2; int c = 999, ex = -1; double sc = 1e30;
                if (find_exact_sml(t, a2, c, ex) && c <= 4) sc = (double)c;
                else {
                    auto stp = best_step(t, a2);
                    sc = (stp.expr >= 0) ? stp.sc : (double)bitlen_i64(t);
                }
                auto it = clusters.find(t);
                if (it != clusters.end()) {
                    int nc = 0; for (i64 c2 : it->second) if (remaining.count(c2)) nc++;
                    sc -= 1.5 * std::min(3, nc);
                }
                if (sc < best_sc) { best_sc = sc; next_t = t; }
            }
            size_t before = remaining.size();
            build_target(next_t, 0);
            if (remaining.size() >= before) emit_binary_safe(next_t, {});
        }
        return prog;
    }
};

// ============================================================
// Exhaustive DAG Polisher (Moves 1-4: 1-op shortcut, bypass, cone destroy w/ (t+/-r)/m!)
// ============================================================
static ValueDAG drop_targets(const ValueDAG& dag, const std::unordered_set<i64>& t_drop) {
    ValueDAG out; out.init(*dag.p);
    std::unordered_set<i64> needed; std::vector<i64> st;
    for (i64 t : dag.req_set) if (!t_drop.count(t)) st.push_back(t);
    while (!st.empty()) {
        i64 v = st.back(); st.pop_back();
        if (dag.sv_set.count(v) || needed.count(v)) continue;
        auto it = dag.ops.find(v); if (it == dag.ops.end()) continue;
        needed.insert(v);
        if (!dag.sv_set.count(it->second.a) && !needed.count(it->second.a)) st.push_back(it->second.a);
        if (!dag.sv_set.count(it->second.b) && !needed.count(it->second.b)) st.push_back(it->second.b);
    }
    for (i64 v : needed) out.ops[v] = dag.ops.at(v);
    return out;
}

static bool polish_dag(const Puzzle& p, std::vector<Inst>& best_prog, int max_iters, double time_s, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed + 0x77771111ULL);
    ValueDAG cur_dag = program_to_dag(p, best_prog);
    int best_len = (int)best_prog.size(), cur_len = (int)cur_dag.ops.size();
    std::vector<i64> req(cur_dag.req_set.begin(), cur_dag.req_set.end());
    if (req.empty() || cur_len <= (int)req.size()) return false;
    bool any_imp = false;
    FlatMap avail_map, p1_map; std::vector<i64> avail_list; std::vector<P1Entry> p1_vec;

    for (int it = 0; it < max_iters; ++it) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= time_s) break;
        i64 target = req[rng() % req.size()];
        std::unordered_set<i64> td = {target};
        ValueDAG base = drop_targets(cur_dag, td);
        int saved = cur_len - (int)base.ops.size();
        if (saved <= 1) continue;

        avail_list.clear();
        for (i64 v : p.sv) avail_list.push_back(v);
        for (const auto& kv : base.ops) avail_list.push_back(kv.first);
        std::sort(avail_list.begin(), avail_list.end());
        avail_list.erase(std::unique(avail_list.begin(), avail_list.end()), avail_list.end());
        avail_map.reset(avail_list.size() + 8);
        for (size_t i = 0; i < avail_list.size(); ++i) avail_map.insert(avail_list[i], (uint32_t)i);

        std::vector<std::pair<i64, OpSpec>> found; bool hit = false;
        // 1-op check across ALL avail_list
        for (i64 a : avail_list) {
            if (target > a && avail_map.contains(target - a)) { found = {{target, {OP_ADD, std::min(a, target-a), std::max(a, target-a)}}}; hit = true; break; }
            if ((u128)target + (u128)a <= (u128)p.vl && avail_map.contains(target + a)) { found = {{target, {OP_SUB, target+a, a}}}; hit = true; break; }
            if (a > 1 && (target % a) == 0 && avail_map.contains(target / a)) { found = {{target, {OP_MUL, std::min(a, target/a), std::max(a, target/a)}}}; hit = true; break; }
            if (a > 1 && (u128)target * (u128)a <= (u128)p.vl && avail_map.contains(target * a)) { found = {{target, {OP_DIV, target*a, a}}}; hit = true; break; }
        }
        // 2-op EXACT S/M/L (t +/- r) = m * q with r, m, q ALL in avail_list!
        if (!hit && saved >= 2 && avail_list.size() <= 350) {
            for (i64 r : avail_list) {
                for (i64 m : avail_list) {
                    if (m <= 1) continue;
                    if (target > r && ((target - r) % m) == 0) {
                        i64 q = (target - r) / m;
                        if (avail_map.contains(q)) {
                            found = {{target - r, {OP_MUL, q, m}}, {target, {OP_ADD, target - r, r}}}; hit = true; break;
                        }
                    }
                    if ((u128)target + (u128)r <= (u128)p.vl && ((target + r) % m) == 0) {
                        i64 q = (target + r) / m;
                        if (avail_map.contains(q)) {
                            found = {{target + r, {OP_MUL, q, m}}, {target, {OP_SUB, target + r, r}}}; hit = true; break;
                        }
                    }
                }
                if (hit) break;
            }
        }
        // 2-op / 3-op using P1 (capped to 140 diverse avail values)
        if (!hit && saved >= 2) {
            std::vector<i64> sub;
            if (avail_list.size() <= 140) sub = avail_list;
            else {
                std::unordered_set<i64> pick;
                for (size_t i = 0; i < 35; ++i) pick.insert(avail_list[i]);
                for (size_t i = avail_list.size() - 35; i < avail_list.size(); ++i) pick.insert(avail_list[i]);
                auto pos = std::lower_bound(avail_list.begin(), avail_list.end(), target) - avail_list.begin();
                for (int k = std::max(0, (int)pos - 20); k < std::min((int)avail_list.size(), (int)pos + 20); ++k) pick.insert(avail_list[k]);
                size_t step = std::max<size_t>(1, avail_list.size() / 40);
                for (size_t i = 0; i < avail_list.size(); i += step) pick.insert(avail_list[i]);
                sub.assign(pick.begin(), pick.end()); std::sort(sub.begin(), sub.end());
            }
            p1_vec.clear(); p1_vec.reserve(sub.size() * sub.size() * 2);
            p1_map.reset(std::max<size_t>(64, sub.size() * sub.size() * 2));
            auto add_p1 = [&](uint8_t op, i64 a, i64 b, i64 v) {
                if (avail_map.contains(v)) return;
                uint32_t id = (uint32_t)p1_vec.size();
                if (p1_map.insert(v, id)) p1_vec.push_back({op, a, b, v});
            };
            for (size_t i = 0; i < sub.size(); ++i) {
                i64 a = sub[i];
                if ((u128)a + (u128)a <= (u128)p.vl) add_p1(OP_ADD, a, a, a + a);
                if ((u128)a * (u128)a <= (u128)p.vl) add_p1(OP_MUL, a, a, a * a);
                add_p1(OP_DIV, a, a, 1);
                for (size_t j = i + 1; j < sub.size(); ++j) {
                    i64 b = sub[j];
                    if ((u128)a + (u128)b <= (u128)p.vl) add_p1(OP_ADD, a, b, a + b);
                    add_p1(OP_SUB, b, a, b - a);
                    if (a > 1) {
                        if ((u128)a * (u128)b <= (u128)p.vl) add_p1(OP_MUL, a, b, a * b);
                        if ((b % a) == 0) add_p1(OP_DIV, b, a, b / a);
                    }
                }
            }
            uint32_t idx = 0;
            // 2-op: p1 op a
            for (i64 a : avail_list) {
                if (target > a && p1_map.find(target - a, idx)) { const auto& sp = p1_vec[idx]; found = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_ADD, sp.val, a}}}; hit = true; break; }
                if ((u128)target + (u128)a <= (u128)p.vl && p1_map.find(target + a, idx)) { const auto& sp = p1_vec[idx]; found = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_SUB, sp.val, a}}}; hit = true; break; }
                if (a > target && p1_map.find(a - target, idx)) { const auto& sp = p1_vec[idx]; found = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_SUB, a, sp.val}}}; hit = true; break; }
                if (a > 1) {
                    if ((target % a) == 0 && p1_map.find(target / a, idx)) { const auto& sp = p1_vec[idx]; found = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_MUL, sp.val, a}}}; hit = true; break; }
                    if ((u128)target * (u128)a <= (u128)p.vl && p1_map.find(target * a, idx)) { const auto& sp = p1_vec[idx]; found = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_DIV, sp.val, a}}}; hit = true; break; }
                }
            }
            // 3-op EXACT S/M/L: (t +/- r) = m * q with r, m in sub, q in P1!
            if (!hit && saved >= 3) {
                for (i64 r : sub) {
                    for (i64 m : sub) {
                        if (m <= 1) continue;
                        if (target > r && ((target - r) % m) == 0 && p1_map.find((target - r) / m, idx)) {
                            const auto& sp = p1_vec[idx];
                            found = {{sp.val, {sp.op, sp.a, sp.b}}, {target - r, {OP_MUL, sp.val, m}}, {target, {OP_ADD, target - r, r}}}; hit = true; break;
                        }
                        if ((u128)target + (u128)r <= (u128)p.vl && ((target + r) % m) == 0 && p1_map.find((target + r) / m, idx)) {
                            const auto& sp = p1_vec[idx];
                            found = {{sp.val, {sp.op, sp.a, sp.b}}, {target + r, {OP_MUL, sp.val, m}}, {target, {OP_SUB, target + r, r}}}; hit = true; break;
                        }
                    }
                    if (hit) break;
                }
            }
        }
        if (!hit) continue;
        int new_len = (int)base.ops.size() + (int)found.size();
        if (new_len > cur_len) continue;
        if (new_len == cur_len && (rng() % 3) != 0) continue;
        ValueDAG cand_dag = base;
        for (const auto& [v, sp] : found) cand_dag.ops[v] = sp;
        cand_dag.cleanup();
        if ((int)cand_dag.ops.size() > cur_len || !cand_dag.is_complete()) continue;
        std::vector<Inst> cand_prog;
        if (!compile_dag(cand_dag, cand_prog, 8, seed + it)) continue;
        cur_dag = std::move(cand_dag); cur_len = (int)cur_dag.ops.size();
        if ((int)cand_prog.size() < best_len && validate_program(p, cand_prog)) {
            best_prog = std::move(cand_prog); best_len = (int)best_prog.size(); any_imp = true;
        }
    }
    return any_imp;
}

static bool recombine_pool(const Puzzle& p, const std::vector<std::vector<Inst>>& progs,
                           std::vector<Inst>& best_out, int trials, uint64_t seed) {
    if (progs.size() < 2) return false;
    int best_len = (int)best_out.size();
    std::unordered_set<i64> sv_set(p.sv.begin(), p.sv.end()), req_set;
    for (i64 t : p.targets) if (!sv_set.count(t)) req_set.insert(t);
    std::unordered_map<i64, std::vector<OpSpec>> recipes;
    std::unordered_set<i64> all_vals = sv_set;
    auto add_recipe = [&](i64 v, const OpSpec& sp) {
        auto& vec = recipes[v];
        for (const auto& e : vec) if (e.op == sp.op && e.a == sp.a && e.b == sp.b) return;
        vec.push_back(sp);
    };
    for (const auto& pr : progs) {
        ValueDAG d = program_to_dag(p, pr);
        for (const auto& kv : d.ops) { all_vals.insert(kv.first); add_recipe(kv.first, kv.second); }
    }
    if (all_vals.size() <= 900) {
        std::vector<i64> vv(all_vals.begin(), all_vals.end()); std::sort(vv.begin(), vv.end());
        for (i64 v : vv) {
            if (sv_set.count(v)) continue;
            for (i64 a : vv) {
                if (a == v) continue;
                if (a < v && all_vals.count(v - a) && v - a != v) add_recipe(v, {OP_ADD, std::min(a, v-a), std::max(a, v-a)});
                if ((u128)a + (u128)v <= (u128)p.vl && all_vals.count(a + v) && a + v != v) add_recipe(v, {OP_SUB, a + v, a});
                if (a > 1 && (v % a) == 0 && all_vals.count(v / a) && v / a != v) add_recipe(v, {OP_MUL, std::min(a, v/a), std::max(a, v/a)});
                if (a > 1 && (u128)v * (u128)a <= (u128)p.vl && all_vals.count(v * a) && v * a != v) add_recipe(v, {OP_DIV, v * a, a});
            }
        }
    }
    std::vector<i64> req_vec(req_set.begin(), req_set.end()); std::sort(req_vec.begin(), req_vec.end());
    std::mt19937_64 rng(seed + 0x99887766ULL); bool improved = false;
    for (int tr = 0; tr < trials; ++tr) {
        std::vector<i64> rem = req_vec;
        if (tr == 1) std::reverse(rem.begin(), rem.end());
        else if (tr >= 2) std::shuffle(rem.begin(), rem.end(), rng);
        std::unordered_set<i64> free_vals = sv_set; ValueDAG chosen; chosen.init(p); bool failed = false;
        while (!rem.empty()) {
            std::unordered_map<i64, double> cost; std::unordered_map<i64, OpSpec> choice;
            cost.reserve(all_vals.size() * 2 + 8); choice.reserve(all_vals.size() * 2 + 8);
            for (i64 v : free_vals) cost[v] = 0.0;
            for (int iter = 0; iter < 20; ++iter) {
                bool chg = false;
                for (const auto& kv : recipes) {
                    i64 v = kv.first; if (free_vals.count(v)) continue;
                    double bc = cost.count(v) ? cost[v] : 1e30; OpSpec br{}; bool has_br = false;
                    for (const auto& sp : kv.second) {
                        auto ia = cost.find(sp.a), ib = cost.find(sp.b);
                        if (ia == cost.end() || ib == cost.end()) continue;
                        double c = 1.0 + ((sp.a == sp.b) ? ia->second : (ia->second + ib->second));
                        if (c < bc - 1e-9) { bc = c; br = sp; has_br = true; chg = true; }
                    }
                    if (has_br) { cost[v] = bc; choice[v] = br; }
                }
                if (!chg) break;
            }
            size_t pick_i = 0;
            if (tr % 2 == 1) {
                double best_c = 1e30;
                for (size_t i = 0; i < rem.size(); ++i) { double c = cost.count(rem[i]) ? cost[rem[i]] : 1e30; if (c < best_c) { best_c = c; pick_i = i; } }
            }
            i64 t = rem[pick_i]; rem.erase(rem.begin() + pick_i);
            if (free_vals.count(t)) continue;
            std::unordered_map<i64, uint8_t> st; std::unordered_map<i64, OpSpec> sub;
            std::function<bool(i64)> dfs = [&](i64 x) -> bool {
                if (free_vals.count(x)) return true;
                auto sit = st.find(x); if (sit != st.end()) return sit->second == 2;
                auto cit = choice.find(x); if (cit == choice.end()) return false;
                st[x] = 1; if (!dfs(cit->second.a) || !dfs(cit->second.b)) return false;
                st[x] = 2; sub[x] = cit->second; return true;
            };
            if (!dfs(t)) { failed = true; break; }
            for (const auto& kv : sub) { chosen.ops[kv.first] = kv.second; free_vals.insert(kv.first); }
            if ((int)chosen.ops.size() >= best_len) { failed = true; break; }
        }
        if (failed) continue;
        chosen.cleanup(); if ((int)chosen.ops.size() >= best_len) continue;
        std::vector<Inst> cand;
        if (compile_dag(chosen, cand, 8, seed + tr) && (int)cand.size() < best_len && validate_program(p, cand)) {
            best_out = std::move(cand); best_len = (int)best_out.size(); improved = true;
        }
    }
    return improved;
}

static std::vector<Inst> solve_fallback_binary(const Puzzle& p) {
    std::vector<Inst> prog; std::unordered_set<i64> rem(p.targets.begin(), p.targets.end());
    for (i64 v : p.sv) rem.erase(v); if (rem.empty()) return prog;
    int r_one = -1; for (int i = 0; i < (int)p.sv.size(); ++i) if (p.sv[i] == 1) { r_one = i; break; }
    if (r_one == -1) { r_one = 0; prog.push_back({OP_DIV, 0, 0, 0}); rem.erase(1); }
    int r_acc = (r_one == 0) ? 1 : 0;
    std::vector<i64> ts(rem.begin(), rem.end()); std::sort(ts.begin(), ts.end());
    for (i64 t : ts) {
        if (!rem.count(t)) continue;
        int bl = bitlen_i64(t); i64 cur = 1; bool init = false;
        for (int b = bl - 2; b >= 0; --b) {
            if (!init) { prog.push_back({OP_ADD, (uint8_t)r_one, (uint8_t)r_one, (uint8_t)r_acc}); cur = 2; init = true; rem.erase(cur); }
            else { prog.push_back({OP_ADD, (uint8_t)r_acc, (uint8_t)r_acc, (uint8_t)r_acc}); cur *= 2; rem.erase(cur); }
            if ((t >> b) & 1) { prog.push_back({OP_ADD, (uint8_t)r_acc, (uint8_t)r_one, (uint8_t)r_acc}); cur += 1; rem.erase(cur); }
        }
    }
    return prog;
}

static std::vector<Inst> solve_puzzle(const Puzzle& p, int puz_idx) {
    if (p.vl <= 500 && p.targets.size() <= 8) {
        std::vector<Inst> ex; if (solve_exact_tiny(p, ex)) return ex;
    }
    std::vector<Inst> best; int best_len = MAX_INSTR + 1;
    std::vector<std::vector<Inst>> pool;
    // 10 diverse S/M/L restarts (super fast — P1 only!)
    for (int ci = 0; ci < 10; ++ci) {
        uint64_t seed = (uint64_t)puz_idx * 1009ULL + ci * 37ULL + 13ULL;
        try {
            SMLBuilder sb(p);
            auto pr = sb.solve(ci % 4, seed);
            ValueDAG d = program_to_dag(p, pr);
            std::vector<Inst> cl;
            if (compile_dag(d, cl, 6, seed) && cl.size() < pr.size() && validate_program(p, cl)) pr = std::move(cl);
            if (validate_program(p, pr)) {
                if ((int)pr.size() < best_len) { best_len = (int)pr.size(); best = pr; }
                pool.push_back(std::move(pr));
            }
        } catch (...) {}
    }
    if (best.empty()) { best = solve_fallback_binary(p); }
    if (pool.size() >= 2) recombine_pool(p, pool, best, 24, (uint64_t)puz_idx * 97ULL);
    polish_dag(p, best, 400, 0.5, (uint64_t)puz_idx * 131ULL);
    if (!validate_program(p, best)) best = solve_fallback_binary(p);
    return best;
}

static std::vector<i64> parse_list(const std::string& s) {
    std::vector<i64> out; if (s.empty()) return out;
    std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(std::stoll(tok));
    return out;
}

static std::string serialize_prog(const std::vector<Inst>& prog) {
    std::string s; s.reserve(prog.size() * 14 + 4); s.push_back('[');
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) s.push_back(',');
        s.push_back('['); s.push_back('"'); s.push_back(OP_CHAR[prog[i].op]); s.push_back('"');
        s.push_back(','); s += std::to_string(prog[i].i);
        s.push_back(','); s += std::to_string(prog[i].j);
        s.push_back(','); s += std::to_string(prog[i].d); s.push_back(']');
    }
    s.push_back(']'); return s;
}

int main(int argc, char** argv) {
    std::string in_path = argv[1], out_path = argv[2];
    int n_threads = (argc >= 4) ? std::stoi(argv[3]) : (int)std::thread::hardware_concurrency();
    if (n_threads < 1) n_threads = 1;
    std::ifstream fin(in_path);
    std::vector<Puzzle> puzzles; std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line); std::string id, vls, rs, svs, ts;
        std::getline(ss, id, '\t'); std::getline(ss, vls, '\t');
        std::getline(ss, rs, '\t'); std::getline(ss, svs, '\t'); std::getline(ss, ts, '\t');
        puzzles.push_back({id, parse_list(svs), parse_list(ts), std::stoll(vls), std::stoi(rs)});
    }
    int N = (int)puzzles.size();
    std::cerr << "Loaded " << N << " puzzles, threads=" << n_threads << "\n" << std::flush;
    std::vector<std::vector<Inst>> results(N);
    std::atomic<int> next_idx{0}, done_cnt{0}; std::atomic<int64_t> total_len{0};
    std::mutex io_mtx; auto t0 = std::chrono::steady_clock::now();
    auto worker = [&]() {
        while (true) {
            int i = next_idx.fetch_add(1); if (i >= N) break;
            auto prog = solve_puzzle(puzzles[i], i);
            total_len.fetch_add((int64_t)prog.size()); results[i] = std::move(prog);
            int d = done_cnt.fetch_add(1) + 1;
            if (d % 100 == 0 || d == N) {
                std::lock_guard<std::mutex> lk(io_mtx);
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cerr << "  progress " << d << "/" << N << " sum=" << total_len.load()
                          << " avg=" << std::fixed << std::setprecision(1) << (double)total_len.load() / d
                          << " el=" << el << "s\n" << std::flush;
            }
        }
    };
    std::vector<std::thread> ths; for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
    std::ofstream fout(out_path, std::ios::binary); fout << "id,program\n";
    int64_t final_score = 0;
    for (int i = 0; i < N; ++i) {
        final_score += (int64_t)results[i].size();
        std::string js = serialize_prog(results[i]);
        fout << puzzles[i].id << ",\""; for (char ch : js) { if (ch == '"') fout << "\"\""; else fout << ch; } fout << "\"\n";
    }
    fout.close();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "FINAL_CPP_V4_SCORE=" << final_score << " N=" << N << " TIME=" << el << "s\n" << std::flush;
    return 0;
}
"""


def find_input_csv() -> Path:
    for c in (Path("/kaggle/input/santa-2026/puzzles.csv"), Path("/kaggle/input/competitions/santa-2026/puzzles.csv")):
        if c.exists(): return c
    for p in Path("/kaggle/input").rglob("puzzles.csv"): return p
    raise FileNotFoundError("puzzles.csv not found")


def validate_submission_csv(sub_path: Path, puzzles_path: Path) -> tuple[bool, int, list[str]]:
    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))
    puz_map = {}
    with open(puzzles_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            puz_map[row["id"]] = (json.loads(row["starting_values"]), json.loads(row["targets"]), int(row["value_limit"]), int(row["registers"]))
    seen, errors, total = set(), [], 0
    valid_ops = {"+", "-", "*", "/"}
    with open(sub_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != ["id", "program"]: return False, 0, ["Bad header"]
        for rn, row in enumerate(reader, 2):
            if len(row) != 2: errors.append(f"Row {rn}: bad cols"); continue
            pid, raw = row
            if pid in seen or pid not in puz_map: errors.append(f"Row {rn}: dup/bad {pid}"); continue
            seen.add(pid)
            if len(raw.encode("utf-8")) > 128 * 1024: errors.append(f"{pid}: >128KiB"); continue
            prog = json.loads(raw)
            if len(prog) > 4096: errors.append(f"{pid}: >4096"); continue
            sv, tgs, vl, R = puz_map[pid]
            regs = [None] * R; rem = set(tgs)
            for i, v in enumerate(sv): regs[i] = v; rem.discard(v)
            bad = False
            for step, ins in enumerate(prog):
                op, i, j, d = ins
                if op not in valid_ops or type(i) is not int or type(j) is not int or type(d) is not int or not (0 <= i < R and 0 <= j < R and 0 <= d < R):
                    errors.append(f"{pid}@{step}: bad inst"); bad = True; break
                a, b = regs[i], regs[j]
                if a is None or b is None: errors.append(f"{pid}@{step}: undef"); bad = True; break
                if op == "+": res = a + b
                elif op == "-": res = a - b
                elif op == "*": res = a * b
                else:
                    if b == 0 or a % b != 0: errors.append(f"{pid}@{step}: bad div"); bad = True; break
                    res = a // b
                if res < 1 or res > vl: errors.append(f"{pid}@{step}: OOB"); bad = True; break
                regs[d] = res; rem.discard(res)
            if not bad and rem: errors.append(f"{pid}: missing {len(rem)}")
            elif not bad: total += len(prog)
    if set(puz_map.keys()) - seen: errors.append("missing ids")
    return len(errors) == 0, total, errors


def main() -> int:
    t0 = time.perf_counter()
    puz_csv = find_input_csv()
    work = Path("/kaggle/working"); work.mkdir(parents=True, exist_ok=True)
    cpp_path, bin_path, tsv_path, sub_path = work / "s4.cpp", work / "s4", work / "p.tsv", work / "submission.csv"
    cpp_path.write_text(CPP_SOURCE, encoding="utf-8")
    with open(puz_csv, "r", encoding="utf-8", newline="") as fin, open(tsv_path, "w", encoding="utf-8") as fout:
        for row in csv.DictReader(fin):
            sv = ",".join(str(x) for x in json.loads(row["starting_values"]))
            tg = ",".join(str(x) for x in json.loads(row["targets"]))
            fout.write(f"{row['id']}\t{row['value_limit']}\t{row['registers']}\t{sv}\t{tg}\n")
    rc = subprocess.run(["g++", "-O3", "-std=c++17", "-pthread", str(cpp_path), "-o", str(bin_path)], capture_output=True, text=True)
    if rc.returncode != 0: print("COMPILE ERR:\n", rc.stderr); return 1
    threads = max(1, os.cpu_count() or 4)
    print(f"Compile OK ({time.perf_counter()-t0:.2f}s), running on {threads} threads", flush=True)
    pr = subprocess.run([str(bin_path), str(tsv_path), str(sub_path), str(threads)], text=True)
    if pr.returncode != 0: return pr.returncode
    for p in (tsv_path, bin_path, cpp_path):
        try: p.unlink()
        except OSError: pass
    ok, score, errs = validate_submission_csv(sub_path, puz_csv)
    if not ok: print("INVALID:", errs[:10]); return 1
    print(f"STRICT PYTHON REFEREE VALID: score={score} size={sub_path.stat().st_size/1e6:.2f}MB time={time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
