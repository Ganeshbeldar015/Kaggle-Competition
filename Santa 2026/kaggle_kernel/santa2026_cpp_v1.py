"""Kaggle kernel: Santa 2026 - The Elf Calculator C++17 (__int128) solver v1.

Compiles a fast multi-threaded C++17 solver with:
  - 128-bit overflow-safe arithmetic (__uint128_t)
  - Active 48-register pool + future-aware / target-cluster-anchor eviction
  - Flat open-address hash table P1 (~2k vals) + P2_fast (~80k vals)
  - Exact 0..3-op MITM + fast 4..5-op residual search (P2_fast x P1, d*q +/- r)
  - Multi-seed diverse basis/order restarts + DAG cleanup + 48-reg scheduling
  - DAG pool recombination with cross-edges
  - Deep DAG LNS (exclusive-cone destroy/rebuild + internal node bypass)
  - Strict C++ AND strict Python CSV replay referee before finishing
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
#include <queue>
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
static constexpr uint8_t OP_ADD = 0;
static constexpr uint8_t OP_SUB = 1;
static constexpr uint8_t OP_MUL = 2;
static constexpr uint8_t OP_DIV = 3;
static constexpr char OP_CHAR[4] = {'+', '-', '*', '/'};

struct Inst {
    uint8_t op;
    uint8_t i, j, d;
};

struct Puzzle {
    std::string id;
    std::vector<i64> sv;
    std::vector<i64> targets;
    i64 vl = 0;
    int R = 48;
};

// Fast overflow-safe arithmetic (values always in [1, vl] <= 10^18)
static inline bool eval_op(uint8_t op, i64 a, i64 b, i64 vl, i64& out) {
    if (op == OP_ADD) {
        u128 v = (u128)a + (u128)b;
        if (v < 1 || v > (u128)vl) return false;
        out = (i64)v;
        return true;
    } else if (op == OP_SUB) {
        if (a <= b) return false;
        i64 v = a - b;
        if (v > vl) return false;
        out = v;
        return true;
    } else if (op == OP_MUL) {
        u128 v = (u128)a * (u128)b;
        if (v < 1 || v > (u128)vl) return false;
        out = (i64)v;
        return true;
    } else {
        if (b == 0 || (a % b) != 0) return false;
        i64 v = a / b;
        if (v < 1 || v > vl) return false;
        out = v;
        return true;
    }
}

static inline int bitlen_i64(i64 x) {
    if (x <= 0) return 0;
    return 64 - __builtin_clzll((u64)x);
}

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Fast open-addressing map: i64 key (always >= 1) -> uint32_t value (0 key means empty)
struct FlatMap {
    std::vector<i64> keys;
    std::vector<uint32_t> vals;
    size_t mask = 0;
    size_t count = 0;

    void reset(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2) cap <<= 1;
        if (keys.size() != cap) {
            keys.assign(cap, 0);
            vals.assign(cap, 0);
        } else {
            std::fill(keys.begin(), keys.end(), 0);
        }
        mask = cap - 1;
        count = 0;
    }

    inline bool insert(i64 k, uint32_t v) {
        if ((count + 1) * 10 >= keys.size() * 7) rehash(keys.size() * 2);
        size_t idx = (size_t)splitmix64((u64)k) & mask;
        while (keys[idx] != 0) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        vals[idx] = v;
        ++count;
        return true;
    }

    inline bool find(i64 k, uint32_t& out) const {
        if (mask == 0) return false;
        size_t idx = (size_t)splitmix64((u64)k) & mask;
        while (keys[idx] != 0) {
            if (keys[idx] == k) {
                out = vals[idx];
                return true;
            }
            idx = (idx + 1) & mask;
        }
        return false;
    }

    inline bool contains(i64 k) const {
        uint32_t dummy;
        return find(k, dummy);
    }

    void rehash(size_t new_cap) {
        std::vector<i64> ok = std::move(keys);
        std::vector<uint32_t> ov = std::move(vals);
        keys.assign(new_cap, 0);
        vals.assign(new_cap, 0);
        mask = new_cap - 1;
        count = 0;
        for (size_t i = 0; i < ok.size(); ++i) {
            if (ok[i] != 0) insert(ok[i], ov[i]);
        }
    }
};

// Strict C++ referee
static bool validate_program(const Puzzle& p, const std::vector<Inst>& prog, std::string* err = nullptr) {
    if ((int)prog.size() > MAX_INSTR) {
        if (err) *err = "too many instructions";
        return false;
    }
    std::vector<i64> regs(p.R, 0);
    std::vector<uint8_t> def(p.R, 0);
    std::unordered_set<i64> rem(p.targets.begin(), p.targets.end());
    for (size_t i = 0; i < p.sv.size(); ++i) {
        regs[i] = p.sv[i];
        def[i] = 1;
        rem.erase(p.sv[i]);
    }
    for (size_t s = 0; s < prog.size(); ++s) {
        const auto& ins = prog[s];
        if (ins.op > 3 || ins.i >= p.R || ins.j >= p.R || ins.d >= p.R) {
            if (err) *err = "bad op/reg";
            return false;
        }
        if (!def[ins.i] || !def[ins.j]) {
            if (err) *err = "undef reg";
            return false;
        }
        i64 res = 0;
        if (!eval_op(ins.op, regs[ins.i], regs[ins.j], p.vl, res)) {
            if (err) *err = "illegal arithmetic";
            return false;
        }
        regs[ins.d] = res;
        def[ins.d] = 1;
        rem.erase(res);
    }
    if (!rem.empty()) {
        if (err) *err = "missing targets";
        return false;
    }
    return true;
}

// ============================================================
// Value DAG + cleanup + 48-register scheduler/allocator
// ============================================================
struct OpSpec {
    uint8_t op;
    i64 a, b;
};

struct ValueDAG {
    const Puzzle* p = nullptr;
    std::unordered_set<i64> sv_set;
    std::unordered_set<i64> req_set;
    std::unordered_map<i64, OpSpec> ops;

    void init(const Puzzle& puz) {
        p = &puz;
        sv_set.clear();
        for (i64 v : puz.sv) sv_set.insert(v);
        req_set.clear();
        for (i64 t : puz.targets) if (!sv_set.count(t)) req_set.insert(t);
        ops.clear();
    }

    void cleanup() {
        std::unordered_set<i64> needed;
        std::vector<i64> st(req_set.begin(), req_set.end());
        while (!st.empty()) {
            i64 v = st.back();
            st.pop_back();
            if (sv_set.count(v) || needed.count(v)) continue;
            auto it = ops.find(v);
            if (it == ops.end()) continue;
            needed.insert(v);
            if (!sv_set.count(it->second.a) && !needed.count(it->second.a)) st.push_back(it->second.a);
            if (!sv_set.count(it->second.b) && !needed.count(it->second.b)) st.push_back(it->second.b);
        }
        std::unordered_map<i64, OpSpec> nops;
        nops.reserve(needed.size() * 2 + 8);
        for (i64 v : needed) nops[v] = ops[v];
        ops.swap(nops);
    }

    bool is_complete() const {
        std::unordered_map<i64, uint8_t> st;
        std::vector<std::pair<i64, bool>> stk;
        for (i64 t : req_set) {
            if (sv_set.count(t)) continue;
            stk.push_back({t, false});
            while (!stk.empty()) {
                auto [v, exp] = stk.back();
                stk.pop_back();
                if (sv_set.count(v)) continue;
                auto sit = st.find(v);
                if (exp) {
                    st[v] = 2;
                    continue;
                }
                if (sit != st.end()) {
                    if (sit->second == 1) return false;
                    continue;
                }
                auto oit = ops.find(v);
                if (oit == ops.end()) return false;
                st[v] = 1;
                stk.push_back({v, true});
                i64 a = oit->second.a, b = oit->second.b;
                if (!sv_set.count(a)) {
                    if (st.count(a) && st[a] == 1) return false;
                    if (!st.count(a)) stk.push_back({a, false});
                }
                if (b != a && !sv_set.count(b)) {
                    if (st.count(b) && st[b] == 1) return false;
                    if (!st.count(b)) stk.push_back({b, false});
                }
            }
        }
        return true;
    }
};

static ValueDAG program_to_dag(const Puzzle& p, const std::vector<Inst>& prog) {
    ValueDAG d;
    d.init(p);
    std::vector<i64> regs(p.R, 0);
    for (size_t i = 0; i < p.sv.size(); ++i) regs[i] = p.sv[i];
    for (const auto& ins : prog) {
        i64 res = 0;
        eval_op(ins.op, regs[ins.i], regs[ins.j], p.vl, res);
        i64 a = regs[ins.i], b = regs[ins.j];
        regs[ins.d] = res;
        if (!d.sv_set.count(res) && !d.ops.count(res)) {
            d.ops[res] = {ins.op, a, b};
        }
    }
    d.cleanup();
    return d;
}

static bool assign_regs(const ValueDAG& dag, const std::vector<i64>& order, std::vector<Inst>& out) {
    int R = dag.p->R;
    std::unordered_map<i64, int> rem_uses;
    rem_uses.reserve(order.size() * 2 + 16);
    for (i64 v : order) {
        const auto& sp = dag.ops.at(v);
        rem_uses[sp.a]++;
        rem_uses[sp.b]++;
    }
    std::vector<i64> reg_val(R, 0);
    std::vector<uint8_t> reg_def(R, 0);
    std::unordered_map<i64, int> val_reg;
    val_reg.reserve(R * 4);
    for (int i = 0; i < (int)dag.p->sv.size(); ++i) {
        reg_val[i] = dag.p->sv[i];
        reg_def[i] = 1;
        if (!val_reg.count(dag.p->sv[i])) val_reg[dag.p->sv[i]] = i;
    }
    out.clear();
    out.reserve(order.size());
    for (i64 v : order) {
        const auto& sp = dag.ops.at(v);
        auto ita = val_reg.find(sp.a);
        auto itb = val_reg.find(sp.b);
        if (ita == val_reg.end() || itb == val_reg.end()) return false;
        int ra = ita->second, rb = itb->second;
        rem_uses[sp.a]--;
        rem_uses[sp.b]--;
        int d = -1;
        if (rem_uses[sp.a] == 0) d = ra;
        else if (rem_uses[sp.b] == 0) d = rb;
        if (d == -1) {
            for (int r = 0; r < R; ++r) {
                if (!reg_def[r] || rem_uses[reg_val[r]] == 0) {
                    d = r;
                    break;
                }
            }
        }
        if (d == -1) return false;
        if (reg_def[d]) {
            i64 old = reg_val[d];
            auto oit = val_reg.find(old);
            if (oit != val_reg.end() && oit->second == d) val_reg.erase(oit);
        }
        reg_val[d] = v;
        reg_def[d] = 1;
        val_reg[v] = d;
        out.push_back({sp.op, (uint8_t)ra, (uint8_t)rb, (uint8_t)d});
    }
    return true;
}

static bool compile_dag(const ValueDAG& dag_in, std::vector<Inst>& out, int rand_tries = 4, uint64_t seed = 0) {
    ValueDAG d = dag_in;
    d.cleanup();
    if (!d.is_complete()) return false;
    int N = (int)d.ops.size();
    if (N == 0) {
        out.clear();
        return true;
    }
    // Index nodes 0..N-1 for speed
    std::vector<i64> vals;
    vals.reserve(N);
    std::unordered_map<i64, int> idx_of;
    idx_of.reserve(N * 2 + 8);
    for (const auto& kv : d.ops) {
        idx_of[kv.first] = (int)vals.size();
        vals.push_back(kv.first);
    }
    std::vector<std::vector<int>> children(N);
    std::vector<int> base_indeg(N, 0);
    std::unordered_map<i64, int> base_uses;
    for (int u = 0; u < N; ++u) {
        const auto& sp = d.ops.at(vals[u]);
        base_uses[sp.a]++;
        base_uses[sp.b]++;
        auto ita = idx_of.find(sp.a);
        if (ita != idx_of.end()) {
            children[ita->second].push_back(u);
            base_indeg[u]++;
        }
        if (sp.b != sp.a) {
            auto itb = idx_of.find(sp.b);
            if (itb != idx_of.end()) {
                children[itb->second].push_back(u);
                base_indeg[u]++;
            }
        }
    }

    // Try 3 deterministic modes + rand_tries randomized tie-breaks
    std::mt19937_64 rng(seed + 0xABCDEF123456ULL);
    int total_modes = 3 + rand_tries;
    std::vector<int> ready, indeg;
    std::vector<i64> order;
    order.reserve(N);
    std::vector<uint64_t> tie(N);
    for (int mode = 0; mode < total_modes; ++mode) {
        indeg = base_indeg;
        auto uses = base_uses;
        ready.clear();
        for (int u = 0; u < N; ++u) if (indeg[u] == 0) ready.push_back(u);
        if (mode >= 3) {
            for (int u = 0; u < N; ++u) tie[u] = rng();
        }
        order.clear();
        while (!ready.empty()) {
            int best_pos = 0;
            std::tuple<int, int, int, int64_t> best_key{1000, 1000, 1000, std::numeric_limits<int64_t>::max()};
            for (int pos = 0; pos < (int)ready.size(); ++pos) {
                int u = ready[pos];
                i64 v = vals[u];
                const auto& sp = d.ops.at(v);
                int kills = 0;
                if (sp.a == sp.b) {
                    if (uses[sp.a] == 2) kills = 1;
                } else {
                    if (uses[sp.a] == 1) kills++;
                    if (uses[sp.b] == 1) kills++;
                }
                int prod_live = (uses[v] > 0) ? 1 : 0;
                int net = prod_live - kills;
                std::tuple<int, int, int, int64_t> key;
                if (mode == 0) key = {net, prod_live, -kills, -(int64_t)children[u].size()};
                else if (mode == 1) key = {prod_live, net, -kills, -(int64_t)children[u].size()};
                else if (mode == 2) key = {net, prod_live, -kills, v};
                else key = {net, prod_live, -kills, (int64_t)(tie[u] & 0x7fffffffffffffffULL)};
                if (key < best_key) {
                    best_key = key;
                    best_pos = pos;
                }
            }
            int u = ready[best_pos];
            ready[best_pos] = ready.back();
            ready.pop_back();
            i64 v = vals[u];
            order.push_back(v);
            const auto& sp = d.ops.at(v);
            uses[sp.a]--;
            uses[sp.b]--;
            for (int c : children[u]) {
                if (--indeg[c] == 0) ready.push_back(c);
            }
        }
        if ((int)order.size() != N) return false;
        if (assign_regs(d, order, out)) return true;
    }
    return false;
}

// ============================================================
// Exact small BFS for tiny puzzles (proves optimality!)
// ============================================================
static bool solve_exact_tiny(const Puzzle& p, std::vector<Inst>& out) {
    std::vector<i64> init = p.sv;
    std::sort(init.begin(), init.end());
    init.erase(std::unique(init.begin(), init.end()), init.end());
    std::unordered_set<i64> rem;
    for (i64 t : p.targets) if (!std::binary_search(init.begin(), init.end(), t)) rem.insert(t);
    if (rem.empty()) {
        out.clear();
        return true;
    }
    if (p.vl > 500 || rem.size() > 8) return false;

    std::unordered_set<i64> target_set(p.targets.begin(), p.targets.end());
    struct Node {
        std::vector<i64> vals;
        int parent;
        uint8_t op;
        i64 a, b, res;
    };
    auto key_of = [](const std::vector<i64>& v) -> std::string {
        std::string s;
        s.reserve(v.size() * 3);
        for (i64 x : v) {
            uint16_t u = (uint16_t)x;
            s.push_back((char)(u & 0xff));
            s.push_back((char)((u >> 8) & 0xff));
        }
        return s;
    };
    std::vector<Node> nodes;
    nodes.reserve(100000);
    nodes.push_back({init, -1, 0, 0, 0, 0});
    std::unordered_set<std::string> visited;
    visited.insert(key_of(init));
    std::vector<int> q;
    q.push_back(0);
    size_t qh = 0;

    while (qh < q.size() && nodes.size() < 120000) {
        int cur = q[qh++];
        const auto vals = nodes[cur].vals;
        int n = (int)vals.size();
        std::vector<std::tuple<int, i64, uint8_t, i64, i64>> moves;
        std::unordered_set<i64> seen;
        auto try_m = [&](uint8_t op, i64 a, i64 b) {
            i64 r = 0;
            if (!eval_op(op, a, b, p.vl, r)) return;
            if (std::binary_search(vals.begin(), vals.end(), r)) return;
            if (!seen.insert(r).second) return;
            moves.push_back({target_set.count(r) ? 0 : 1, r, op, a, b});
        };
        for (int i = 0; i < n; ++i) {
            i64 a = vals[i];
            try_m(OP_ADD, a, a);
            try_m(OP_MUL, a, a);
            try_m(OP_DIV, a, a);
            for (int j = i + 1; j < n; ++j) {
                i64 b = vals[j];
                try_m(OP_ADD, a, b);
                try_m(OP_SUB, b, a);
                if (a > 1) {
                    try_m(OP_MUL, a, b);
                    try_m(OP_DIV, b, a);
                }
            }
        }
        std::sort(moves.begin(), moves.end());
        for (const auto& [prio, r, op, a, b] : moves) {
            std::vector<i64> nv = vals;
            nv.insert(std::lower_bound(nv.begin(), nv.end(), r), r);
            std::string k = key_of(nv);
            if (!visited.insert(k).second) continue;
            int nid = (int)nodes.size();
            nodes.push_back({std::move(nv), cur, op, a, b, r});
            bool all_hit = true;
            for (i64 t : target_set) {
                if (!std::binary_search(nodes[nid].vals.begin(), nodes[nid].vals.end(), t)) {
                    all_hit = false;
                    break;
                }
            }
            if (all_hit) {
                ValueDAG dag;
                dag.init(p);
                int idx = nid;
                while (nodes[idx].parent != -1) {
                    const auto& nd = nodes[idx];
                    dag.ops[nd.res] = {nd.op, nd.a, nd.b};
                    idx = nd.parent;
                }
                if (compile_dag(dag, out, 4, 0) && validate_program(p, out)) return true;
            }
            q.push_back(nid);
        }
    }
    return false;
}

// ============================================================
// Fast Pool + P1 + P2_fast expression representation
// ============================================================
struct P1Entry {
    uint8_t op;
    i64 a, b, val;
};

struct P2Entry {
    uint8_t op;       // val = p1 op p0 (or p0 op p1 if rev)
    uint8_t mode;     // 0: p1_idx op p0_val, 1: p0_val op p1_idx, 2: p1a_idx * p1b_idx? (unused here)
    uint32_t p1_idx;
    i64 p0_val;
    i64 val;
};

// Lightweight expression tree using indices or direct specs
struct Expr {
    int kind;   // 0=leaf(val), 1=p1(p1_idx), 2=p2(p2_idx), 3=bin(op, left_idx, right_idx), 4=binary_const(val)
    uint8_t op;
    i64 val;
    int l, r;
};

struct ExprArena {
    std::vector<Expr> nodes;
    void clear() { nodes.clear(); }
    int leaf(i64 v) { nodes.push_back({0, 0, v, -1, -1}); return (int)nodes.size() - 1; }
    int p1(uint32_t idx, i64 v) { nodes.push_back({1, 0, v, (int)idx, -1}); return (int)nodes.size() - 1; }
    int p2(uint32_t idx, i64 v) { nodes.push_back({2, 0, v, (int)idx, -1}); return (int)nodes.size() - 1; }
    int bin(uint8_t op, int l, int r, i64 v) { nodes.push_back({3, op, v, l, r}); return (int)nodes.size() - 1; }
    int raw(i64 v) { nodes.push_back({4, 0, v, -1, -1}); return (int)nodes.size() - 1; }
};

struct PoolBuilder {
    const Puzzle& p;
    std::vector<i64> regs;
    std::vector<uint8_t> reg_def;
    std::unordered_map<i64, int> val_to_reg;
    std::vector<int> reg_age;
    std::vector<Inst> prog;
    std::vector<i64> rem_vec;
    std::unordered_set<i64> remaining;
    std::unordered_set<i64> pinned;
    std::unordered_map<i64, std::vector<i64>> clusters;
    std::unordered_set<i64> anchor_set;
    int step = 0;
    int evict_mode = 0; // 0=future, 1=lru

    // Reusable P1/P2 buffers
    std::vector<i64> p0_list;
    std::vector<P1Entry> p1_vec;
    FlatMap p0_map;
    FlatMap p1_map;
    std::vector<std::pair<i64, int>> all_sorted; // (val, p1_idx or -1 if p0)

    std::vector<P2Entry> p2_vec;
    FlatMap p2_map;
    std::vector<std::pair<i64, uint32_t>> p2_sorted; // (val, p2_idx)

    explicit PoolBuilder(const Puzzle& puz, int ev_mode = 0) : p(puz), evict_mode(ev_mode) {
        regs.assign(p.R, 0);
        reg_def.assign(p.R, 0);
        reg_age.assign(p.R, 0);
        for (i64 t : p.targets) remaining.insert(t);
        for (int i = 0; i < (int)p.sv.size(); ++i) {
            regs[i] = p.sv[i];
            reg_def[i] = 1;
            if (!val_to_reg.count(p.sv[i])) val_to_reg[p.sv[i]] = i;
            remaining.erase(p.sv[i]);
        }
        analyze_clusters();
    }

    void analyze_clusters() {
        std::vector<i64> ts(remaining.begin(), remaining.end());
        std::sort(ts.begin(), ts.end());
        for (size_t i = 0; i < ts.size(); ++i) {
            i64 u = ts[i];
            for (size_t j = i + 1; j < ts.size(); ++j) {
                i64 v = ts[j];
                i64 diff = v - u;
                if (diff < 1000000LL || (u128)diff * 1000ULL < (u128)v) {
                    clusters[u].push_back(v);
                    anchor_set.insert(u);
                    continue;
                }
                i64 q = v / u, r = v % u;
                if (q >= 2 && q <= 5000) {
                    i64 rm = std::min(r, u - r);
                    if (rm == 0 || rm < 100000LL || (u128)rm * 10000ULL < (u128)u) {
                        clusters[u].push_back(v);
                        anchor_set.insert(u);
                    }
                }
            }
        }
    }

    double keep_score(i64 v, int r) const {
        if (pinned.count(v)) return 1e12;
        double sc = 0.02 * reg_age[r];
        if (evict_mode == 0 && !remaining.empty()) {
            if (v <= 16) sc += 6.0;
            else if (v <= 100) sc += 2.5;
            for (i64 t : remaining) {
                i64 d = (t >= v) ? (t - v) : (v - t);
                if (d < 10000LL) sc += 50.0;
                else if (d < 1000000LL) sc += 18.0;
                else if (v > 1 && (t % v) == 0) {
                    sc += 8.0;
                    break;
                }
            }
        } else {
            if (v <= 4) sc += 3.0;
        }
        return sc;
    }

    int pick_evict(const std::unordered_set<i64>& prot) const {
        for (int r = 0; r < p.R; ++r) if (!reg_def[r]) return r;
        int best_r = -1;
        double best_sc = 1e30;
        for (int r = 0; r < p.R; ++r) {
            i64 v = regs[r];
            if (prot.count(v)) continue;
            double sc = keep_score(v, r);
            if (sc < best_sc) {
                best_sc = sc;
                best_r = r;
            }
        }
        if (best_r == -1) {
            for (int r = 0; r < p.R; ++r) if (!prot.count(regs[r])) return r;
            return 0;
        }
        return best_r;
    }

    i64 emit(uint8_t op, i64 a, i64 b, const std::unordered_set<i64>& prot) {
        i64 res = 0;
        if (!eval_op(op, a, b, p.vl, res)) {
            throw std::runtime_error("illegal op in emit");
        }
        auto it = val_to_reg.find(res);
        if (it != val_to_reg.end()) {
            step++;
            reg_age[it->second] = step;
            remaining.erase(res);
            return res;
        }
        int ra = val_to_reg.at(a);
        int rb = val_to_reg.at(b);
        step++;
        reg_age[ra] = step;
        reg_age[rb] = step;
        int d = pick_evict(prot);
        if (reg_def[d]) {
            i64 old = regs[d];
            auto oit = val_to_reg.find(old);
            if (oit != val_to_reg.end() && oit->second == d) val_to_reg.erase(oit);
        }
        regs[d] = res;
        reg_def[d] = 1;
        val_to_reg[res] = d;
        reg_age[d] = step;
        prog.push_back({op, (uint8_t)ra, (uint8_t)rb, (uint8_t)d});
        remaining.erase(res);
        return res;
    }

    void collect_leaves(const ExprArena& arena, int id, std::unordered_set<i64>& out) const {
        const auto& e = arena.nodes[id];
        if (e.kind == 0) out.insert(e.val);
        else if (e.kind == 1) {
            const auto& sp = p1_vec[e.l];
            out.insert(sp.a);
            out.insert(sp.b);
        } else if (e.kind == 2) {
            const auto& sp = p2_vec[e.l];
            const auto& p1s = p1_vec[sp.p1_idx];
            out.insert(p1s.a);
            out.insert(p1s.b);
            out.insert(sp.p0_val);
        } else if (e.kind == 3) {
            collect_leaves(arena, e.l, out);
            collect_leaves(arena, e.r, out);
        }
    }

    i64 mat_expr(const ExprArena& arena, int id, const std::unordered_set<i64>& prot) {
        const auto& e = arena.nodes[id];
        if (e.kind == 0) {
            auto it = val_to_reg.find(e.val);
            if (it == val_to_reg.end()) throw std::runtime_error("missing leaf");
            step++;
            reg_age[it->second] = step;
            remaining.erase(e.val);
            return e.val;
        }
        if (e.kind == 1) {
            const auto& sp = p1_vec[e.l];
            return emit(sp.op, sp.a, sp.b, prot);
        }
        if (e.kind == 2) {
            const auto& sp = p2_vec[e.l];
            const auto& p1s = p1_vec[sp.p1_idx];
            auto prot2 = prot;
            prot2.insert(sp.p0_val);
            i64 mid = emit(p1s.op, p1s.a, p1s.b, prot2);
            if (sp.mode == 0) return emit(sp.op, mid, sp.p0_val, prot);
            return emit(sp.op, sp.p0_val, mid, prot);
        }
        if (e.kind == 3) {
            auto prot_l = prot;
            collect_leaves(arena, e.r, prot_l);
            i64 lv = mat_expr(arena, e.l, prot_l);
            auto prot_r = prot;
            prot_r.insert(lv);
            i64 rv = mat_expr(arena, e.r, prot_r);
            return emit(e.op, lv, rv, prot);
        }
        // kind == 4: binary fallback for exact int
        i64 target = e.val;
        if (val_to_reg.count(target)) return target;
        if (!val_to_reg.count(1)) {
            i64 anyv = val_to_reg.begin()->first;
            emit(OP_DIV, anyv, anyv, prot);
        }
        if (target == 1) return 1;
        auto prot_c = prot;
        prot_c.insert(1);
        i64 cur = 1;
        int bl = bitlen_i64(target);
        for (int b = bl - 2; b >= 0; --b) {
            cur = emit(OP_ADD, cur, cur, prot_c);
            if ((target >> b) & 1) cur = emit(OP_ADD, cur, 1, prot_c);
        }
        return cur;
    }

    void rebuild_pools(bool build_p2, size_t p2_cap = 90000) {
        p0_list.clear();
        for (const auto& kv : val_to_reg) p0_list.push_back(kv.first);
        std::sort(p0_list.begin(), p0_list.end());
        p0_map.reset(p0_list.size() + 8);
        for (size_t i = 0; i < p0_list.size(); ++i) p0_map.insert(p0_list[i], (uint32_t)i);

        p1_vec.clear();
        p1_vec.reserve(p0_list.size() * p0_list.size() * 2);
        p1_map.reset(std::max<size_t>(64, p0_list.size() * p0_list.size() * 2));
        auto add_p1 = [&](uint8_t op, i64 a, i64 b, i64 v) {
            if (p0_map.contains(v)) return;
            uint32_t id = (uint32_t)p1_vec.size();
            if (p1_map.insert(v, id)) p1_vec.push_back({op, a, b, v});
        };
        int n = (int)p0_list.size();
        i64 vl = p.vl;
        for (int i = 0; i < n; ++i) {
            i64 a = p0_list[i];
            i64 v = 0;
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
        all_sorted.clear();
        all_sorted.reserve(p0_list.size() + p1_vec.size());
        for (i64 v : p0_list) all_sorted.push_back({v, -1});
        for (int i = 0; i < (int)p1_vec.size(); ++i) all_sorted.push_back({p1_vec[i].val, i});
        std::sort(all_sorted.begin(), all_sorted.end());

        p2_vec.clear();
        p2_sorted.clear();
        if (!build_p2) return;

        // Build diverse P2_fast: prioritize MUL and ADD/SUB with p0 values!
        p2_vec.reserve(std::min<size_t>(p2_cap, p1_vec.size() * p0_list.size() * 2 + 16));
        p2_map.reset(p2_cap + 64);
        auto add_p2 = [&](uint8_t op, uint8_t mode, uint32_t p1i, i64 p0v, i64 v) -> bool {
            if (p2_vec.size() >= p2_cap) return false;
            if (p0_map.contains(v) || p1_map.contains(v)) return true;
            uint32_t id = (uint32_t)p2_vec.size();
            if (p2_map.insert(v, id)) p2_vec.push_back({op, mode, p1i, p0v, v});
            return true;
        };
        // Pass 1: p1 * p0 (best log-spread and biggest compression!)
        for (uint32_t i = 0; i < p1_vec.size() && p2_vec.size() < p2_cap; ++i) {
            i64 u = p1_vec[i].val;
            for (i64 a : p0_list) {
                if (a <= 1) continue;
                if ((u128)u * (u128)a <= (u128)vl) {
                    if (!add_p2(OP_MUL, 0, i, a, u * a)) break;
                } else {
                    break; // p0_list is sorted!
                }
            }
        }
        // Pass 2: p1 + p0 and p1 - p0 (dense coverage across all scales!)
        for (uint32_t i = 0; i < p1_vec.size() && p2_vec.size() < p2_cap; ++i) {
            i64 u = p1_vec[i].val;
            for (i64 a : p0_list) {
                if ((u128)u + (u128)a <= (u128)vl) {
                    if (!add_p2(OP_ADD, 0, i, a, u + a)) break;
                }
                if (u > a) {
                    if (!add_p2(OP_SUB, 0, i, a, u - a)) break;
                } else if (a > u) {
                    if (!add_p2(OP_SUB, 1, i, a, a - u)) break;
                }
            }
        }
        // Pass 3: exact p1 / p0
        for (uint32_t i = 0; i < p1_vec.size() && p2_vec.size() < p2_cap; ++i) {
            i64 u = p1_vec[i].val;
            for (i64 a : p0_list) {
                if (a <= 1 || a >= u) continue;
                if ((u % a) == 0) {
                    if (!add_p2(OP_DIV, 0, i, a, u / a)) break;
                }
            }
        }
        p2_sorted.reserve(p2_vec.size());
        for (uint32_t i = 0; i < p2_vec.size(); ++i) p2_sorted.push_back({p2_vec[i].val, i});
        std::sort(p2_sorted.begin(), p2_sorted.end());
    }

    int node_expr(ExprArena& arena, i64 val, int p1_idx) const {
        return (p1_idx < 0) ? arena.leaf(val) : arena.p1((uint32_t)p1_idx, val);
    }

    // Exact 0..4 op lookup using P0, P1, and P2_fast!
    bool find_short(i64 t, ExprArena& arena, int& out_cost, int& out_expr, int max_cost = 4) const {
        uint32_t idx = 0;
        if (p0_map.contains(t)) { out_cost = 0; out_expr = arena.leaf(t); return true; }
        if (p1_map.find(t, idx)) { out_cost = 1; out_expr = arena.p1(idx, t); return true; }
        if (max_cost < 2) return false;
        if (!p2_vec.empty() && p2_map.find(t, idx)) {
            out_cost = 2; out_expr = arena.p2(idx, t); return true;
        }
        i64 vl = p.vl;
        // 2 ops fallback if p2 disabled/capped
        for (i64 a : p0_list) {
            if (t > a && p1_map.find(t - a, idx)) {
                out_cost = 2; out_expr = arena.bin(OP_ADD, arena.p1(idx, t - a), arena.leaf(a), t); return true;
            }
            if ((u128)t + (u128)a <= (u128)vl && p1_map.find(t + a, idx)) {
                out_cost = 2; out_expr = arena.bin(OP_SUB, arena.p1(idx, t + a), arena.leaf(a), t); return true;
            }
            if (a > t && p1_map.find(a - t, idx)) {
                out_cost = 2; out_expr = arena.bin(OP_SUB, arena.leaf(a), arena.p1(idx, a - t), t); return true;
            }
            if (a > 1) {
                if ((t % a) == 0 && p1_map.find(t / a, idx)) {
                    out_cost = 2; out_expr = arena.bin(OP_MUL, arena.p1(idx, t / a), arena.leaf(a), t); return true;
                }
                if ((u128)t * (u128)a <= (u128)vl && p1_map.find(t * a, idx)) {
                    out_cost = 2; out_expr = arena.bin(OP_DIV, arena.p1(idx, t * a), arena.leaf(a), t); return true;
                }
            }
        }
        if (max_cost < 3) return false;

        // 3 ops: p1 op p1' OR p2 op p0
        for (size_t i = 0; i < p1_vec.size(); ++i) {
            i64 u = p1_vec[i].val;
            if (u < t && p1_map.find(t - u, idx)) {
                out_cost = 3; out_expr = arena.bin(OP_ADD, arena.p1((uint32_t)i, u), arena.p1(idx, t - u), t); return true;
            }
            if ((u128)t + (u128)u <= (u128)vl && p1_map.find(t + u, idx)) {
                out_cost = 3; out_expr = arena.bin(OP_SUB, arena.p1(idx, t + u), arena.p1((uint32_t)i, u), t); return true;
            }
            if (u > t && p1_map.find(u - t, idx)) {
                out_cost = 3; out_expr = arena.bin(OP_SUB, arena.p1((uint32_t)i, u), arena.p1(idx, u - t), t); return true;
            }
            if (u > 1 && (u128)u * (u128)u <= (u128)t && (t % u) == 0 && p1_map.find(t / u, idx)) {
                out_cost = 3; out_expr = arena.bin(OP_MUL, arena.p1((uint32_t)i, u), arena.p1(idx, t / u), t); return true;
            }
            if (u > 1 && (u128)t * (u128)u <= (u128)vl && p1_map.find(t * u, idx)) {
                out_cost = 3; out_expr = arena.bin(OP_DIV, arena.p1(idx, t * u), arena.p1((uint32_t)i, u), t); return true;
            }
        }
        if (!p2_vec.empty()) {
            for (i64 a : p0_list) {
                if (t > a && p2_map.find(t - a, idx)) {
                    out_cost = 3; out_expr = arena.bin(OP_ADD, arena.p2(idx, t - a), arena.leaf(a), t); return true;
                }
                if ((u128)t + (u128)a <= (u128)vl && p2_map.find(t + a, idx)) {
                    out_cost = 3; out_expr = arena.bin(OP_SUB, arena.p2(idx, t + a), arena.leaf(a), t); return true;
                }
                if (a > t && p2_map.find(a - t, idx)) {
                    out_cost = 3; out_expr = arena.bin(OP_SUB, arena.leaf(a), arena.p2(idx, a - t), t); return true;
                }
                if (a > 1) {
                    if ((t % a) == 0 && p2_map.find(t / a, idx)) {
                        out_cost = 3; out_expr = arena.bin(OP_MUL, arena.p2(idx, t / a), arena.leaf(a), t); return true;
                    }
                    if ((u128)t * (u128)a <= (u128)vl && p2_map.find(t * a, idx)) {
                        out_cost = 3; out_expr = arena.bin(OP_DIV, arena.p2(idx, t * a), arena.leaf(a), t); return true;
                    }
                }
            }
        }
        if (max_cost < 4) return false;

        // 4 ops: p2 op p1! (MASSIVE coverage: ~90k x 2k = 1.8e8 exact checks!)
        if (!p2_vec.empty()) {
            for (size_t i = 0; i < p1_vec.size(); ++i) {
                i64 u = p1_vec[i].val;
                if (u < t && p2_map.find(t - u, idx)) {
                    out_cost = 4; out_expr = arena.bin(OP_ADD, arena.p2(idx, t - u), arena.p1((uint32_t)i, u), t); return true;
                }
                if ((u128)t + (u128)u <= (u128)vl && p2_map.find(t + u, idx)) {
                    out_cost = 4; out_expr = arena.bin(OP_SUB, arena.p2(idx, t + u), arena.p1((uint32_t)i, u), t); return true;
                }
                if (u > t && p2_map.find(u - t, idx)) {
                    out_cost = 4; out_expr = arena.bin(OP_SUB, arena.p1((uint32_t)i, u), arena.p2(idx, u - t), t); return true;
                }
                if (u > 1 && (t % u) == 0 && p2_map.find(t / u, idx)) {
                    out_cost = 4; out_expr = arena.bin(OP_MUL, arena.p2(idx, t / u), arena.p1((uint32_t)i, u), t); return true;
                }
                if (u > 1 && (u128)t * (u128)u <= (u128)vl && p2_map.find(t * u, idx)) {
                    out_cost = 4; out_expr = arena.bin(OP_DIV, arena.p2(idx, t * u), arena.p1((uint32_t)i, u), t); return true;
                }
            }
        }
        return false;
    }

    // 5-op exact hit: p2 op p2' (checks p2_sorted? Only iterate first/sampled or ALL if small!)
    bool find_5op_p2_p2(i64 t, ExprArena& arena, int& out_expr) const {
        if (p2_vec.empty()) return false;
        uint32_t idx = 0;
        i64 vl = p.vl;
        // Iterate p2_vec (up to 90k -> ~0.3 ms with flat hash table!)
        size_t lim = std::min<size_t>(p2_vec.size(), 90000);
        for (size_t i = 0; i < lim; ++i) {
            i64 u = p2_vec[i].val;
            if (u < t) {
                if (p2_map.find(t - u, idx)) {
                    out_expr = arena.bin(OP_ADD, arena.p2((uint32_t)i, u), arena.p2(idx, t - u), t);
                    return true;
                }
                if (u > 1 && (u128)u * (u128)u <= (u128)t && (t % u) == 0 && p2_map.find(t / u, idx)) {
                    out_expr = arena.bin(OP_MUL, arena.p2((uint32_t)i, u), arena.p2(idx, t / u), t);
                    return true;
                }
            }
            if ((u128)t + (u128)u <= (u128)vl && p2_map.find(t + u, idx)) {
                out_expr = arena.bin(OP_SUB, arena.p2(idx, t + u), arena.p2((uint32_t)i, u), t);
                return true;
            }
            if (u > t && p2_map.find(u - t, idx)) {
                out_expr = arena.bin(OP_SUB, arena.p2((uint32_t)i, u), arena.p2(idx, u - t), t);
                return true;
            }
        }
        return false;
    }

    // Two-pointer closest products a * b from all_sorted OR (p2_sorted x all_sorted)!
    struct ApproxCand {
        double score = 1e30;
        i64 approx = 0;
        i64 rem_signed = 0;
        int expr = -1;
        int op_cost = 999;
    };

    double est_rem(i64 err) const {
        if (err == 0) return 0.0;
        if (p0_map.contains(err)) return 0.0;
        if (p1_map.contains(err)) return 1.0;
        if (!p2_vec.empty() && p2_map.contains(err)) return 2.0;
        return 1.2 + 0.27 * (double)bitlen_i64(err);
    }

    ApproxCand best_approx(i64 t, ExprArena& arena, bool use_p2_mul) const {
        ApproxCand best;
        i64 vl = p.vl;
        auto consider = [&](i64 approx, int op_cost, int expr) {
            if (approx == t) {
                if ((double)op_cost < best.score) {
                    best = {(double)op_cost, t, 0, expr, op_cost};
                }
                return;
            }
            i64 err = (t > approx) ? (t - approx) : (approx - t);
            if (err >= t) return;
            double sc = op_cost + 1.0 + est_rem(err);
            if (sc < best.score) {
                best = {sc, approx, t - approx, expr, op_cost};
            }
        };

        // 1. Closest single value in all_sorted and p2_sorted
        auto check_near = [&](const std::vector<std::pair<i64, int>>& arr, int base_c) {
            if (arr.empty()) return;
            auto it = std::lower_bound(arr.begin(), arr.end(), std::make_pair(t, -10));
            int pos = (int)(it - arr.begin());
            for (int k = std::max(0, pos - 2); k < std::min((int)arr.size(), pos + 3); ++k) {
                i64 u = arr[k].first;
                int id = arr[k].second;
                consider(u, (id < 0 ? 0 : base_c), (id < 0 ? arena.leaf(u) : arena.p1((uint32_t)id, u)));
            }
        };
        check_near(all_sorted, 1);
        if (!p2_sorted.empty()) {
            auto it = std::lower_bound(p2_sorted.begin(), p2_sorted.end(), std::make_pair(t, (uint32_t)0));
            int pos = (int)(it - p2_sorted.begin());
            for (int k = std::max(0, pos - 2); k < std::min((int)p2_sorted.size(), pos + 3); ++k) {
                i64 u = p2_sorted[k].first;
                uint32_t id = p2_sorted[k].second;
                consider(u, 2, arena.p2(id, u));
            }
        }

        // 2. Two-pointer closest a * b from all_sorted (top-24)
        if (!all_sorted.empty()) {
            int i = 0, j = (int)all_sorted.size() - 1;
            struct Hit { i64 err, pr; int ai, bi; };
            std::vector<Hit> hits;
            hits.reserve(64);
            i64 max_err = t;
            while (i <= j) {
                i64 a = all_sorted[i].first, b = all_sorted[j].first;
                u128 prod = (u128)a * (u128)b;
                if (prod <= (u128)t) {
                    i64 err = t - (i64)prod;
                    if (err < max_err) {
                        hits.push_back({err, (i64)prod, i, j});
                        if (hits.size() >= 64) {
                            std::sort(hits.begin(), hits.end(), [](const Hit& x, const Hit& y){ return x.err < y.err; });
                            hits.resize(24);
                            max_err = hits.back().err;
                        }
                    }
                    ++i;
                } else {
                    if (prod <= (u128)vl) {
                        i64 err = (i64)prod - t;
                        if (err < max_err) {
                            hits.push_back({err, (i64)prod, i, j});
                            if (hits.size() >= 64) {
                                std::sort(hits.begin(), hits.end(), [](const Hit& x, const Hit& y){ return x.err < y.err; });
                                hits.resize(24);
                                max_err = hits.back().err;
                            }
                        }
                    }
                    --j;
                }
            }
            for (const auto& h : hits) {
                int a_id = all_sorted[h.ai].second, b_id = all_sorted[h.bi].second;
                int c = 1 + (a_id >= 0 ? 1 : 0) + (b_id >= 0 ? 1 : 0);
                i64 a = all_sorted[h.ai].first, b = all_sorted[h.bi].first;
                int ex = arena.bin(OP_MUL, node_expr(arena, a, a_id), node_expr(arena, b, b_id), h.pr);
                consider(h.pr, c, ex);
            }
        }

        // 3. SUPERWEAPON: Two-pointer closest a * b with a in all_sorted (P0 U P1) and b in p2_sorted (~90k)!
        //    Tests ~1.8e8 products in O(|P1| + |P2|) ~ 0.15ms!
        if (use_p2_mul && !p2_sorted.empty() && !all_sorted.empty()) {
            int i = 0, j = (int)p2_sorted.size() - 1;
            struct Hit2 { i64 err, pr; int ai; uint32_t bj; };
            std::vector<Hit2> hits;
            hits.reserve(64);
            i64 max_err = t;
            while (i < (int)all_sorted.size() && j >= 0) {
                i64 a = all_sorted[i].first, b = p2_sorted[j].first;
                u128 prod = (u128)a * (u128)b;
                if (prod <= (u128)t) {
                    i64 err = t - (i64)prod;
                    if (err < max_err) {
                        hits.push_back({err, (i64)prod, i, (uint32_t)j});
                        if (hits.size() >= 64) {
                            std::sort(hits.begin(), hits.end(), [](const Hit2& x, const Hit2& y){ return x.err < y.err; });
                            hits.resize(24);
                            max_err = hits.back().err;
                        }
                    }
                    ++i;
                } else {
                    if (prod <= (u128)vl) {
                        i64 err = (i64)prod - t;
                        if (err < max_err) {
                            hits.push_back({err, (i64)prod, i, (uint32_t)j});
                            if (hits.size() >= 64) {
                                std::sort(hits.begin(), hits.end(), [](const Hit2& x, const Hit2& y){ return x.err < y.err; });
                                hits.resize(24);
                                max_err = hits.back().err;
                            }
                        }
                    }
                    --j;
                }
            }
            for (const auto& h : hits) {
                int a_id = all_sorted[h.ai].second;
                i64 a = all_sorted[h.ai].first;
                i64 b = p2_sorted[h.bj].first;
                uint32_t b_p2i = p2_sorted[h.bj].second;
                int c = 1 + (a_id >= 0 ? 1 : 0) + 2;
                int ex = arena.bin(OP_MUL, node_expr(arena, a, a_id), arena.p2(b_p2i, b), h.pr);
                consider(h.pr, c, ex);
            }
        }

        // 4. Exact small-anchor a * b for a in p0_list and b in p2_sorted
        if (!p2_sorted.empty()) {
            for (i64 a : p0_list) {
                if (a <= 1) continue;
                i64 q = t / a;
                auto it = std::lower_bound(p2_sorted.begin(), p2_sorted.end(), std::make_pair(q, (uint32_t)0));
                int pos = (int)(it - p2_sorted.begin());
                for (int k = std::max(0, pos - 2); k < std::min((int)p2_sorted.size(), pos + 3); ++k) {
                    i64 b = p2_sorted[k].first;
                    if ((u128)a * (u128)b <= (u128)vl) {
                        uint32_t b_p2i = p2_sorted[k].second;
                        int ex = arena.bin(OP_MUL, arena.leaf(a), arena.p2(b_p2i, b), a * b);
                        consider(a * b, 3, ex);
                    }
                }
            }
        }

        return best;
    }

    void build_target(i64 t, bool use_p2_mul) {
        ExprArena arena;
        int ex5 = -1;
        if (!p2_vec.empty() && find_5op_p2_p2(t, arena, ex5)) {
            mat_expr(arena, ex5, {});
            return;
        }

        struct Term { int sign; i64 val; int expr; };
        std::vector<Term> terms;
        i64 cur_t = t;
        int sign = 1;
        for (int s = 0; s < 12; ++s) {
            uint32_t idx = 0;
            if (p0_map.contains(cur_t)) { terms.push_back({sign, cur_t, arena.leaf(cur_t)}); cur_t = 0; break; }
            if (p1_map.find(cur_t, idx)) { terms.push_back({sign, cur_t, arena.p1(idx, cur_t)}); cur_t = 0; break; }
            if (!p2_vec.empty() && p2_map.find(cur_t, idx)) { terms.push_back({sign, cur_t, arena.p2(idx, cur_t)}); cur_t = 0; break; }
            auto cand = best_approx(cur_t, arena, use_p2_mul);
            if (cand.expr < 0) break;
            terms.push_back({sign, cand.approx, cand.expr});
            if (cand.rem_signed == 0) { cur_t = 0; break; }
            if (cand.rem_signed > 0) cur_t = cand.rem_signed;
            else { cur_t = -cand.rem_signed; sign = -sign; }
        }
        if (cur_t != 0) {
            terms.push_back({sign, cur_t, arena.raw(cur_t)});
        }

        // Collect all leaves needed across terms
        std::unordered_set<i64> all_leaves;
        for (const auto& tm : terms) collect_leaves(arena, tm.expr, all_leaves);
        if ((int)all_leaves.size() > p.R - 6) {
            // Safe fallback: materialize first positive term, then recurse binary delta
            i64 v0 = 0;
            for (const auto& tm : terms) if (tm.sign > 0) { v0 = mat_expr(arena, tm.expr, {}); break; }
            if (v0 == t) return;
            i64 rem_t = (v0 < t) ? (t - v0) : (v0 - t);
            ExprArena a2;
            int ex_raw = a2.raw(rem_t);
            std::unordered_set<i64> prot = {v0};
            mat_expr(a2, ex_raw, prot);
            emit((v0 < t) ? OP_ADD : OP_SUB, v0, rem_t, {});
            return;
        }

        std::vector<Term> pos, neg;
        for (const auto& tm : terms) {
            if (tm.sign > 0) pos.push_back(tm); else neg.push_back(tm);
        }
        auto by_val_desc = [](const Term& a, const Term& b){ return a.val > b.val; };
        std::sort(pos.begin(), pos.end(), by_val_desc);
        std::sort(neg.begin(), neg.end(), by_val_desc);

        i64 running = 0;
        bool has_run = false;
        size_t pi = 0, ni = 0;
        while (pi < pos.size() || ni < neg.size()) {
            auto prot = all_leaves;
            if (has_run) prot.insert(running);
            if (!has_run) {
                running = mat_expr(arena, pos[pi].expr, prot);
                has_run = true;
                pi++;
                continue;
            }
            bool did = false;
            if (pi < pos.size() && (u128)running + (u128)pos[pi].val <= (u128)p.vl) {
                i64 v = mat_expr(arena, pos[pi].expr, prot);
                pi++;
                auto prot2 = prot; prot2.erase(v);
                running = emit(OP_ADD, running, v, prot2);
                did = true;
            } else if (ni < neg.size() && running > neg[ni].val) {
                i64 v = mat_expr(arena, neg[ni].expr, prot);
                ni++;
                auto prot2 = prot; prot2.erase(v);
                running = emit(OP_SUB, running, v, prot2);
                did = true;
            }
            if (!did) {
                int fk = -1; bool is_pos = true;
                for (size_t k = pi; k < pos.size(); ++k) {
                    if ((u128)running + (u128)pos[k].val <= (u128)p.vl) { fk = (int)k; is_pos = true; break; }
                }
                if (fk == -1) {
                    for (size_t k = ni; k < neg.size(); ++k) {
                        if (running > neg[k].val) { fk = (int)k; is_pos = false; break; }
                    }
                }
                if (fk == -1) break;
                if (is_pos) {
                    std::swap(pos[pi], pos[fk]);
                    i64 v = mat_expr(arena, pos[pi].expr, prot);
                    pi++;
                    auto prot2 = prot; prot2.erase(v);
                    running = emit(OP_ADD, running, v, prot2);
                } else {
                    std::swap(neg[ni], neg[fk]);
                    i64 v = mat_expr(arena, neg[ni].expr, prot);
                    ni++;
                    auto prot2 = prot; prot2.erase(v);
                    running = emit(OP_SUB, running, v, prot2);
                }
            }
        }
    }

    void seed_basis(int mode, std::mt19937_64& rng) {
        if (!val_to_reg.count(1)) {
            i64 anyv = val_to_reg.begin()->first;
            emit(OP_DIV, anyv, anyv, {});
        }
        if (mode == 0 || p.R < 16 || remaining.size() < 3) {
            pinned.insert(1);
            return;
        }
        i64 vl = p.vl;
        if (!val_to_reg.count(2) && 2 <= vl) emit(OP_ADD, 1, 1, {});
        std::vector<i64> sv = p.sv;
        std::sort(sv.begin(), sv.end(), std::greater<i64>());
        if (mode == 1 || mode == 2 || mode == 4) { // logspread, dense_small, random_small
            if (!val_to_reg.count(3) && 3 <= vl && val_to_reg.count(2)) emit(OP_ADD, 1, 2, {});
            if (!val_to_reg.count(4) && 4 <= vl && val_to_reg.count(2)) emit(OP_ADD, 2, 2, {});
            if (mode == 2) {
                std::pair<i64,i64> pairs[] = {{2,3},{3,4},{4,7},{2,11}};
                for (auto [a,b] : pairs) {
                    if (val_to_reg.count(a) && val_to_reg.count(b) && a + b <= vl && (int)val_to_reg.size() < p.R - 26)
                        emit(OP_ADD, a, b, {});
                }
            }
            if (mode == 4) {
                // Random small basis extension (2-4 extra ops)
                for (int k = 0; k < 4 && (int)val_to_reg.size() < p.R - 24; ++k) {
                    std::vector<i64> cur_v;
                    for (const auto& kv : val_to_reg) cur_v.push_back(kv.first);
                    i64 a = cur_v[rng() % cur_v.size()];
                    i64 b = cur_v[rng() % cur_v.size()];
                    uint8_t op = (rng() % 3 == 0) ? OP_ADD : OP_MUL;
                    i64 r = 0;
                    if (eval_op(op, a, b, vl, r) && !val_to_reg.count(r)) emit(op, a, b, {});
                }
            }
            int limit_cnt = std::min(3, (int)sv.size());
            for (int k = 0; k < limit_cnt && (int)val_to_reg.size() < p.R - 24; ++k) {
                i64 cur = sv[k];
                while (cur >= 2 && (u128)cur * (u128)cur <= (u128)vl && (int)val_to_reg.size() < p.R - 24) {
                    i64 nxt = cur * cur;
                    if (!val_to_reg.count(nxt)) emit(OP_MUL, cur, cur, {});
                    cur = nxt;
                }
            }
            i64 cur = val_to_reg.count(4) ? 4 : (val_to_reg.count(2) ? 2 : 1);
            while (cur >= 2 && (u128)cur * (u128)cur <= (u128)vl && (int)val_to_reg.size() < p.R - 20) {
                i64 nxt = cur * cur;
                if (!val_to_reg.count(nxt)) emit(OP_MUL, cur, cur, {});
                cur = nxt;
            }
        } else if (mode == 3) { // powers_only
            int limit_cnt = std::min(2, (int)sv.size());
            for (int k = 0; k < limit_cnt && (int)val_to_reg.size() < p.R - 22; ++k) {
                i64 cur = sv[k];
                for (int s = 0; s < 4; ++s) {
                    if (cur >= 2 && (u128)cur * (u128)cur <= (u128)vl && (int)val_to_reg.size() < p.R - 22) {
                        emit(OP_MUL, cur, cur, {});
                        cur = cur * cur;
                    } else break;
                }
            }
        }
        pinned.insert(1);
    }

    std::vector<Inst> solve(int basis_mode, int order_mode, bool use_p2, size_t p2_cap, uint64_t seed) {
        std::mt19937_64 rng(seed);
        if (remaining.empty()) return {};
        seed_basis(basis_mode, rng);

        while (!remaining.empty()) {
            // Dynamically pin cluster anchors (up to 12)
            pinned.clear();
            if (val_to_reg.count(1)) pinned.insert(1);
            for (i64 u : anchor_set) {
                if (!val_to_reg.count(u)) continue;
                auto it = clusters.find(u);
                if (it == clusters.end()) continue;
                bool live_child = false;
                for (i64 c : it->second) if (remaining.count(c)) { live_child = true; break; }
                if (live_child) {
                    pinned.insert(u);
                    if (pinned.size() >= 12) break;
                }
            }

            rebuild_pools(use_p2, p2_cap);
            std::vector<i64> rem(remaining.begin(), remaining.end());
            std::sort(rem.begin(), rem.end());

            // 1. Grab any target reachable in 0..4 ops immediately!
            ExprArena arena;
            int best_c = 999, best_ex = -1;
            for (i64 t : rem) {
                int c = 999, ex = -1;
                if (find_short(t, arena, c, ex, use_p2 ? 4 : 3)) {
                    if (c < best_c) {
                        best_c = c; best_ex = ex;
                        if (c <= 1) break;
                    }
                }
            }
            if (best_ex >= 0) {
                mat_expr(arena, best_ex, {});
                continue;
            }

            // 2. Pick next target
            i64 next_t = rem[0];
            if (order_mode == 1) next_t = rem.front(); // asc
            else if (order_mode == 2) next_t = rem.back(); // desc
            else if (order_mode == 3) next_t = rem[rng() % rem.size()]; // rand
            else {
                double best_sc = 1e30;
                ExprArena a2;
                for (i64 t : rem) {
                    auto cand = best_approx(t, a2, false); // fast P1 scan for ordering
                    double sc = (cand.expr >= 0) ? cand.score : (double)bitlen_i64(t);
                    auto it = clusters.find(t);
                    if (it != clusters.end()) {
                        int nc = 0;
                        for (i64 c : it->second) if (remaining.count(c)) nc++;
                        sc -= 1.5 * std::min(3, nc);
                    }
                    if (sc < best_sc) { best_sc = sc; next_t = t; }
                }
            }
            build_target(next_t, use_p2);
        }
        return prog;
    }
};

// ============================================================
// DAG Pool Recombination
// ============================================================
static bool recombine_pool(const Puzzle& p, const std::vector<std::vector<Inst>>& progs,
                           std::vector<Inst>& best_out, int trials, uint64_t seed) {
    if (progs.size() < 2) return false;
    int best_len = (int)best_out.size();
    std::unordered_set<i64> sv_set(p.sv.begin(), p.sv.end());
    std::unordered_set<i64> req_set;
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
        for (const auto& kv : d.ops) {
            all_vals.insert(kv.first);
            add_recipe(kv.first, kv.second);
        }
    }
    // Add 1-op cross edges if pool is compact (<= 900 vals)
    if (all_vals.size() <= 900) {
        std::vector<i64> vl_vec(all_vals.begin(), all_vals.end());
        std::sort(vl_vec.begin(), vl_vec.end());
        for (i64 v : vl_vec) {
            if (sv_set.count(v)) continue;
            for (i64 a : vl_vec) {
                if (a == v) continue;
                if (a < v && all_vals.count(v - a) && v - a != v) {
                    i64 b = v - a;
                    add_recipe(v, {OP_ADD, std::min(a,b), std::max(a,b)});
                }
                if ((u128)a + (u128)v <= (u128)p.vl && all_vals.count(a + v) && a + v != v) {
                    add_recipe(v, {OP_SUB, a + v, a});
                }
                if (a > 1 && (v % a) == 0 && all_vals.count(v / a) && v / a != v) {
                    i64 q = v / a;
                    add_recipe(v, {OP_MUL, std::min(a,q), std::max(a,q)});
                }
                if (a > 1 && (u128)v * (u128)a <= (u128)p.vl && all_vals.count(v * a) && v * a != v) {
                    add_recipe(v, {OP_DIV, v * a, a});
                }
            }
        }
    }

    std::vector<i64> req_vec(req_set.begin(), req_set.end());
    std::sort(req_vec.begin(), req_vec.end());
    std::mt19937_64 rng(seed + 0x99887766ULL);
    bool improved = false;

    for (int tr = 0; tr < trials; ++tr) {
        std::vector<i64> rem = req_vec;
        if (tr == 1) std::reverse(rem.begin(), rem.end());
        else if (tr >= 2) std::shuffle(rem.begin(), rem.end(), rng);

        std::unordered_set<i64> free_vals = sv_set;
        ValueDAG chosen;
        chosen.init(p);
        bool failed = false;

        while (!rem.empty()) {
            // Fixed-point tree cost DP
            std::unordered_map<i64, double> cost;
            std::unordered_map<i64, OpSpec> choice;
            cost.reserve(all_vals.size() * 2 + 8);
            choice.reserve(all_vals.size() * 2 + 8);
            for (i64 v : free_vals) cost[v] = 0.0;
            for (int iter = 0; iter < 25; ++iter) {
                bool chg = false;
                for (const auto& kv : recipes) {
                    i64 v = kv.first;
                    if (free_vals.count(v)) continue;
                    double bc = cost.count(v) ? cost[v] : 1e30;
                    OpSpec br{};
                    bool has_br = false;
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
                for (size_t i = 0; i < rem.size(); ++i) {
                    double c = cost.count(rem[i]) ? cost[rem[i]] : 1e30;
                    if (c < best_c) { best_c = c; pick_i = i; }
                }
            }
            i64 t = rem[pick_i];
            rem.erase(rem.begin() + pick_i);
            if (free_vals.count(t)) continue;

            // Extract subtree for t
            std::unordered_map<i64, uint8_t> st;
            std::unordered_map<i64, OpSpec> sub;
            std::function<bool(i64)> dfs = [&](i64 x) -> bool {
                if (free_vals.count(x)) return true;
                auto sit = st.find(x);
                if (sit != st.end()) return sit->second == 2;
                auto cit = choice.find(x);
                if (cit == choice.end()) return false;
                st[x] = 1;
                if (!dfs(cit->second.a) || !dfs(cit->second.b)) return false;
                st[x] = 2;
                sub[x] = cit->second;
                return true;
            };
            if (!dfs(t)) { failed = true; break; }
            for (const auto& kv : sub) {
                chosen.ops[kv.first] = kv.second;
                free_vals.insert(kv.first);
            }
            if ((int)chosen.ops.size() >= best_len) { failed = true; break; }
        }
        if (failed) continue;
        chosen.cleanup();
        if ((int)chosen.ops.size() >= best_len) continue;
        std::vector<Inst> cand;
        if (compile_dag(chosen, cand, 6, seed + tr) && (int)cand.size() < best_len && validate_program(p, cand)) {
            best_out = std::move(cand);
            best_len = (int)best_out.size();
            improved = true;
        }
    }
    return improved;
}

// ============================================================
// Deep DAG LNS (exclusive-cone destroy/rebuild with 0..4-op MITM!)
// ============================================================
static ValueDAG drop_target_cone(const ValueDAG& dag, i64 t_drop) {
    ValueDAG out;
    out.init(*dag.p);
    std::unordered_set<i64> needed;
    std::vector<i64> st;
    for (i64 t : dag.req_set) if (t != t_drop) st.push_back(t);
    while (!st.empty()) {
        i64 v = st.back(); st.pop_back();
        if (dag.sv_set.count(v) || needed.count(v)) continue;
        auto it = dag.ops.find(v);
        if (it == dag.ops.end()) continue;
        needed.insert(v);
        if (!dag.sv_set.count(it->second.a) && !needed.count(it->second.a)) st.push_back(it->second.a);
        if (!dag.sv_set.count(it->second.b) && !needed.count(it->second.b)) st.push_back(it->second.b);
    }
    for (i64 v : needed) out.ops[v] = dag.ops.at(v);
    return out;
}

static bool lns_improve(const Puzzle& p, std::vector<Inst>& best_prog, int max_iters, double time_limit_s, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed + 0x55AA1122ULL);
    ValueDAG cur_dag = program_to_dag(p, best_prog);
    int best_len = (int)best_prog.size();
    int cur_len = (int)cur_dag.ops.size();
    std::vector<i64> req(cur_dag.req_set.begin(), cur_dag.req_set.end());
    if (req.empty() || cur_len <= (int)req.size()) return false;
    bool any_imp = false;

    // Reusable FlatMaps
    FlatMap avail_map, p1_map;
    std::vector<i64> avail_list;
    std::vector<P1Entry> p1_vec;

    for (int it = 0; it < max_iters; ++it) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= time_limit_s) break;

        i64 target = req[rng() % req.size()];
        ValueDAG base = drop_target_cone(cur_dag, target);
        int saved = cur_len - (int)base.ops.size();
        if (saved <= 1) continue;

        // Build avail from base
        avail_list.clear();
        for (i64 v : p.sv) avail_list.push_back(v);
        for (const auto& kv : base.ops) avail_list.push_back(kv.first);
        std::sort(avail_list.begin(), avail_list.end());
        avail_list.erase(std::unique(avail_list.begin(), avail_list.end()), avail_list.end());
        avail_map.reset(avail_list.size() + 8);
        for (size_t i = 0; i < avail_list.size(); ++i) avail_map.insert(avail_list[i], (uint32_t)i);

        // Quick 1-op check across ALL avail_list!
        std::vector<std::pair<i64, OpSpec>> found_ops;
        bool hit = false;
        auto check_1op = [&](i64 t) -> bool {
            for (i64 a : avail_list) {
                if (t > a && avail_map.contains(t - a)) {
                    found_ops.push_back({t, {OP_ADD, std::min(a, t-a), std::max(a, t-a)}}); return true;
                }
                if ((u128)t + (u128)a <= (u128)p.vl && avail_map.contains(t + a)) {
                    found_ops.push_back({t, {OP_SUB, t+a, a}}); return true;
                }
                if (a > 1 && (t % a) == 0 && avail_map.contains(t / a)) {
                    found_ops.push_back({t, {OP_MUL, std::min(a, t/a), std::max(a, t/a)}}); return true;
                }
                if (a > 1 && (u128)t * (u128)a <= (u128)p.vl && avail_map.contains(t * a)) {
                    found_ops.push_back({t, {OP_DIV, t*a, a}}); return true;
                }
            }
            if (t == 1 && !avail_list.empty()) {
                found_ops.push_back({1, {OP_DIV, avail_list[0], avail_list[0]}}); return true;
            }
            return false;
        };
        hit = check_1op(target);

        // If not 1-op, build P1 over up to 140 values and check 2..3-op exact hit!
        if (!hit && saved >= 2) {
            std::vector<i64> sub;
            if (avail_list.size() <= 140) sub = avail_list;
            else {
                std::unordered_set<i64> pick;
                for (size_t i = 0; i < 35; ++i) pick.insert(avail_list[i]);
                for (size_t i = avail_list.size() - 35; i < avail_list.size(); ++i) pick.insert(avail_list[i]);
                auto pos = std::lower_bound(avail_list.begin(), avail_list.end(), target) - avail_list.begin();
                for (int k = std::max(0, (int)pos - 20); k < std::min((int)avail_list.size(), (int)pos + 20); ++k)
                    pick.insert(avail_list[k]);
                size_t step = std::max<size_t>(1, avail_list.size() / 45);
                for (size_t i = 0; i < avail_list.size(); i += step) pick.insert(avail_list[i]);
                sub.assign(pick.begin(), pick.end());
                std::sort(sub.begin(), sub.end());
            }
            p1_vec.clear();
            p1_vec.reserve(sub.size() * sub.size() * 2);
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
            // 2 ops
            for (i64 a : avail_list) {
                if (target > a && p1_map.find(target - a, idx)) {
                    const auto& sp = p1_vec[idx];
                    found_ops = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_ADD, sp.val, a}}}; hit = true; break;
                }
                if ((u128)target + (u128)a <= (u128)p.vl && p1_map.find(target + a, idx)) {
                    const auto& sp = p1_vec[idx];
                    found_ops = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_SUB, sp.val, a}}}; hit = true; break;
                }
                if (a > target && p1_map.find(a - target, idx)) {
                    const auto& sp = p1_vec[idx];
                    found_ops = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_SUB, a, sp.val}}}; hit = true; break;
                }
                if (a > 1) {
                    if ((target % a) == 0 && p1_map.find(target / a, idx)) {
                        const auto& sp = p1_vec[idx];
                        found_ops = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_MUL, sp.val, a}}}; hit = true; break;
                    }
                    if ((u128)target * (u128)a <= (u128)p.vl && p1_map.find(target * a, idx)) {
                        const auto& sp = p1_vec[idx];
                        found_ops = {{sp.val, {sp.op, sp.a, sp.b}}, {target, {OP_DIV, sp.val, a}}}; hit = true; break;
                    }
                }
            }
            // 3 ops: p1 op p1'
            if (!hit && saved >= 3) {
                for (size_t i = 0; i < p1_vec.size(); ++i) {
                    const auto& s1 = p1_vec[i];
                    i64 u = s1.val;
                    if (u < target && p1_map.find(target - u, idx)) {
                        const auto& s2 = p1_vec[idx];
                        found_ops = {{s1.val, {s1.op, s1.a, s1.b}}};
                        if (s2.val != s1.val) found_ops.push_back({s2.val, {s2.op, s2.a, s2.b}});
                        found_ops.push_back({target, {OP_ADD, s1.val, s2.val}});
                        hit = true; break;
                    }
                    if ((u128)target + (u128)u <= (u128)p.vl && p1_map.find(target + u, idx)) {
                        const auto& s2 = p1_vec[idx];
                        found_ops = {{s1.val, {s1.op, s1.a, s1.b}}, {s2.val, {s2.op, s2.a, s2.b}}, {target, {OP_SUB, s2.val, s1.val}}};
                        hit = true; break;
                    }
                    if (u > target && p1_map.find(u - target, idx)) {
                        const auto& s2 = p1_vec[idx];
                        found_ops = {{s1.val, {s1.op, s1.a, s1.b}}, {s2.val, {s2.op, s2.a, s2.b}}, {target, {OP_SUB, s1.val, s2.val}}};
                        hit = true; break;
                    }
                    if (u > 1 && (u128)u * (u128)u <= (u128)target && (target % u) == 0 && p1_map.find(target / u, idx)) {
                        const auto& s2 = p1_vec[idx];
                        found_ops = {{s1.val, {s1.op, s1.a, s1.b}}};
                        if (s2.val != s1.val) found_ops.push_back({s2.val, {s2.op, s2.a, s2.b}});
                        found_ops.push_back({target, {OP_MUL, s1.val, s2.val}});
                        hit = true; break;
                    }
                    if (u > 1 && (u128)target * (u128)u <= (u128)p.vl && p1_map.find(target * u, idx)) {
                        const auto& s2 = p1_vec[idx];
                        found_ops = {{s1.val, {s1.op, s1.a, s1.b}}, {s2.val, {s2.op, s2.a, s2.b}}, {target, {OP_DIV, s2.val, s1.val}}};
                        hit = true; break;
                    }
                }
            }
        }

        if (!hit) continue;
        int new_len = (int)base.ops.size() + (int)found_ops.size();
        if (new_len > cur_len) continue;
        if (new_len == cur_len && (rng() % 4) != 0) continue; // 25% plateau accept
        ValueDAG cand_dag = base;
        for (const auto& [v, sp] : found_ops) cand_dag.ops[v] = sp;
        cand_dag.cleanup();
        if ((int)cand_dag.ops.size() > cur_len || !cand_dag.is_complete()) continue;
        std::vector<Inst> cand_prog;
        if (!compile_dag(cand_dag, cand_prog, 6, seed + it)) continue;
        cur_dag = std::move(cand_dag);
        cur_len = (int)cur_dag.ops.size();
        if ((int)cand_prog.size() < best_len && validate_program(p, cand_prog)) {
            best_prog = std::move(cand_prog);
            best_len = (int)best_prog.size();
            any_imp = true;
        }
    }
    return any_imp;
}

// Guaranteed binary fallback (never fails!)
static std::vector<Inst> solve_fallback_binary(const Puzzle& p) {
    std::vector<Inst> prog;
    std::unordered_set<i64> rem(p.targets.begin(), p.targets.end());
    for (i64 v : p.sv) rem.erase(v);
    if (rem.empty()) return prog;
    int r_one = -1;
    for (int i = 0; i < (int)p.sv.size(); ++i) if (p.sv[i] == 1) { r_one = i; break; }
    if (r_one == -1) { r_one = 0; prog.push_back({OP_DIV, 0, 0, 0}); rem.erase(1); }
    int r_acc = (r_one == 0) ? 1 : 0;
    std::vector<i64> ts(rem.begin(), rem.end());
    std::sort(ts.begin(), ts.end());
    for (i64 t : ts) {
        if (!rem.count(t)) continue;
        int bl = bitlen_i64(t);
        i64 cur = 1;
        prog.push_back({OP_ADD, (uint8_t)r_one, (uint8_t)r_one, (uint8_t)r_acc});
        cur = 2;
        rem.erase(cur);
        for (int b = bl - 2; b >= 0; --b) {
            if (b != bl - 2) {
                prog.push_back({OP_ADD, (uint8_t)r_acc, (uint8_t)r_acc, (uint8_t)r_acc});
                cur *= 2;
                rem.erase(cur);
            }
            if ((t >> b) & 1) {
                if (b == bl - 2 && (t >> (bl - 1)) == 1) {
                    prog.push_back({OP_ADD, (uint8_t)r_acc, (uint8_t)r_one, (uint8_t)r_acc});
                    cur += 1;
                } else if (b != bl - 2) {
                    prog.push_back({OP_ADD, (uint8_t)r_acc, (uint8_t)r_one, (uint8_t)r_acc});
                    cur += 1;
                }
                rem.erase(cur);
            }
        }
        // Cleaner rewrite
    }
    // Just use super simple MSB-down
    prog.clear();
    rem.clear();
    for (i64 t : p.targets) rem.insert(t);
    for (i64 v : p.sv) rem.erase(v);
    r_one = -1;
    for (int i = 0; i < (int)p.sv.size(); ++i) if (p.sv[i] == 1) { r_one = i; break; }
    if (r_one == -1) { r_one = 0; prog.push_back({OP_DIV, 0, 0, 0}); rem.erase(1); }
    r_acc = (r_one == 0) ? 1 : 0;
    for (i64 t : ts) {
        if (!rem.count(t)) continue;
        int bl = bitlen_i64(t);
        // Set acc = 1 by r_one + r_one if bit bl-2==0 else r_one+r_one+r_one
        i64 cur = 1;
        bool init = false;
        for (int b = bl - 2; b >= 0; --b) {
            if (!init) {
                prog.push_back({OP_ADD, (uint8_t)r_one, (uint8_t)r_one, (uint8_t)r_acc});
                cur = 2; init = true; rem.erase(cur);
            } else {
                prog.push_back({OP_ADD, (uint8_t)r_acc, (uint8_t)r_acc, (uint8_t)r_acc});
                cur *= 2; rem.erase(cur);
            }
            if ((t >> b) & 1) {
                prog.push_back({OP_ADD, (uint8_t)r_acc, (uint8_t)r_one, (uint8_t)r_acc});
                cur += 1; rem.erase(cur);
            }
        }
    }
    return prog;
}

static std::vector<Inst> solve_puzzle(const Puzzle& p, int puz_idx) {
    // Tiny exact BFS
    if (p.vl <= 500 && p.targets.size() <= 8) {
        std::vector<Inst> ex;
        if (solve_exact_tiny(p, ex)) return ex;
    }

    std::vector<Inst> best;
    int best_len = MAX_INSTR + 1;
    std::vector<std::vector<Inst>> pool_progs;

    // Diverse configs: (basis_mode, order_mode, use_p2, p2_cap, evict_mode)
    struct Cfg { int basis, order; bool p2; size_t cap; int ev; };
    std::vector<Cfg> cfgs = {
        {1, 0, true,  90000, 0}, // logspread + smart + P2
        {2, 0, true,  90000, 0}, // dense_small + smart + P2
        {3, 0, true,  90000, 0}, // powers_only + smart + P2
        {1, 1, true,  60000, 0}, // logspread + asc + P2
        {1, 2, true,  60000, 0}, // logspread + desc + P2
        {4, 0, true,  80000, 0}, // rand_basis + smart + P2
        {1, 0, true,  90000, 1}, // logspread + smart + LRU
        {4, 3, true,  60000, 0}, // rand_basis + rand_order + P2
        {2, 3, true,  60000, 0}, // dense + rand_order + P2
        {3, 1, false, 0,     0}, // fast powers_only asc
    };

    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& c = cfgs[ci];
        uint64_t seed = (uint64_t)puz_idx * 1009ULL + ci * 31ULL + 7ULL;
        try {
            PoolBuilder pb(p, c.ev);
            auto pr = pb.solve(c.basis, c.order, c.p2, c.cap, seed);
            // Cleanup DAG
            ValueDAG d = program_to_dag(p, pr);
            std::vector<Inst> cl;
            if (compile_dag(d, cl, 6, seed) && cl.size() < pr.size() && validate_program(p, cl)) {
                pr = std::move(cl);
            }
            if (validate_program(p, pr)) {
                if ((int)pr.size() < best_len) {
                    best_len = (int)pr.size();
                    best = pr;
                }
                pool_progs.push_back(std::move(pr));
            }
        } catch (...) {
            // Skip failed config safely
        }
    }

    if (best.empty()) {
        best = solve_fallback_binary(p);
        best_len = (int)best.size();
    }

    // Recombine pool!
    if (pool_progs.size() >= 2) {
        recombine_pool(p, pool_progs, best, 24, (uint64_t)puz_idx * 97ULL);
    }

    // Deep DAG LNS!
    lns_improve(p, best, 500, 0.8, (uint64_t)puz_idx * 131ULL);

    // Final validation safety gate
    if (!validate_program(p, best)) {
        best = solve_fallback_binary(p);
    }
    return best;
}

// ============================================================
// Simple JSON/CSV I/O (expects pre-parsed flat TSV input from Python!)
// Format per line: id\tvl\tR\tsv1,sv2,...\tt1,t2,...
// ============================================================
static std::vector<i64> parse_list(const std::string& s) {
    std::vector<i64> out;
    if (s.empty()) return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoll(tok));
    }
    return out;
}

static std::string serialize_prog(const std::vector<Inst>& prog) {
    std::string s;
    s.reserve(prog.size() * 14 + 4);
    s.push_back('[');
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) s.push_back(',');
        s.push_back('[');
        s.push_back('"'); s.push_back(OP_CHAR[prog[i].op]); s.push_back('"');
        s.push_back(','); s += std::to_string(prog[i].i);
        s.push_back(','); s += std::to_string(prog[i].j);
        s.push_back(','); s += std::to_string(prog[i].d);
        s.push_back(']');
    }
    s.push_back(']');
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: santa_cpp <input.tsv> <output.csv> [threads]\n";
        return 2;
    }
    std::string in_path = argv[1];
    std::string out_path = argv[2];
    int n_threads = (argc >= 4) ? std::stoi(argv[3]) : (int)std::thread::hardware_concurrency();
    if (n_threads < 1) n_threads = 1;

    std::ifstream fin(in_path);
    if (!fin) { std::cerr << "Cannot open " << in_path << "\n"; return 1; }
    std::vector<Puzzle> puzzles;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string id, vls, rs, svs, ts;
        std::getline(ss, id, '\t');
        std::getline(ss, vls, '\t');
        std::getline(ss, rs, '\t');
        std::getline(ss, svs, '\t');
        std::getline(ss, ts, '\t');
        Puzzle pz;
        pz.id = id;
        pz.vl = std::stoll(vls);
        pz.R = std::stoi(rs);
        pz.sv = parse_list(svs);
        pz.targets = parse_list(ts);
        puzzles.push_back(std::move(pz));
    }
    int N = (int)puzzles.size();
    std::cerr << "Loaded " << N << " puzzles, threads=" << n_threads << "\n";

    std::vector<std::vector<Inst>> results(N);
    std::atomic<int> next_idx{0};
    std::atomic<int> done_cnt{0};
    std::atomic<int64_t> total_len{0};
    std::mutex io_mtx;
    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&]() {
        while (true) {
            int i = next_idx.fetch_add(1);
            if (i >= N) break;
            auto prog = solve_puzzle(puzzles[i], i);
            total_len.fetch_add((int64_t)prog.size());
            results[i] = std::move(prog);
            int d = done_cnt.fetch_add(1) + 1;
            if (d % 50 == 0 || d == N) {
                std::lock_guard<std::mutex> lk(io_mtx);
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cerr << "  progress " << d << "/" << N
                          << " partial_sum=" << total_len.load()
                          << " avg=" << std::fixed << std::setprecision(1) << (double)total_len.load() / d
                          << " elapsed=" << el << "s\n";
            }
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) { std::cerr << "Cannot write " << out_path << "\n"; return 1; }
    fout << "id,program\n";
    int64_t final_score = 0;
    for (int i = 0; i < N; ++i) {
        final_score += (int64_t)results[i].size();
        std::string js = serialize_prog(results[i]);
        // CSV-escape quotes
        fout << puzzles[i].id << ",\"";
        for (char ch : js) {
            if (ch == '"') fout << "\"\"";
            else fout << ch;
        }
        fout << "\"\n";
    }
    fout.close();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "FINAL_CPP_SCORE=" << final_score << " N=" << N << " TIME=" << el << "s\n";
    return 0;
}
"""


def find_input_csv() -> Path:
    candidates = [
        Path("/kaggle/input/santa-2026/puzzles.csv"),
        Path("/kaggle/input/competitions/santa-2026/puzzles.csv"),
    ]
    for c in candidates:
        if c.exists():
            return c
    for p in Path("/kaggle/input").rglob("puzzles.csv"):
        return p
    raise FileNotFoundError("Could not find puzzles.csv under /kaggle/input")


def validate_submission_csv(sub_path: Path, puzzles_path: Path) -> tuple[bool, int, list[str]]:
    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))
    puz_map = {}
    with open(puzzles_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            puz_map[row["id"]] = (
                json.loads(row["starting_values"]),
                json.loads(row["targets"]),
                int(row["value_limit"]),
                int(row["registers"]),
            )
    seen = set()
    errors = []
    total = 0
    valid_ops = {"+", "-", "*", "/"}
    with open(sub_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != ["id", "program"]:
            return False, 0, [f"Bad header: {header}"]
        for row_num, row in enumerate(reader, 2):
            if len(row) != 2:
                errors.append(f"Row {row_num}: len={len(row)}")
                continue
            pid, raw = row
            if pid in seen or pid not in puz_map:
                errors.append(f"Row {row_num}: bad/dup id {pid}")
                continue
            seen.add(pid)
            if len(raw.encode("utf-8")) > 128 * 1024:
                errors.append(f"{pid}: exceeds 128 KiB")
                continue
            prog = json.loads(raw)
            if len(prog) > 4096:
                errors.append(f"{pid}: len={len(prog)} > 4096")
                continue
            sv, tgs, vl, R = puz_map[pid]
            regs = [None] * R
            rem = set(tgs)
            for i, v in enumerate(sv):
                regs[i] = v
                rem.discard(v)
            bad = False
            for step, ins in enumerate(prog):
                op, i, j, d = ins
                if op not in valid_ops or type(i) is not int or type(j) is not int or type(d) is not int:
                    errors.append(f"{pid}@{step}: bad inst {ins}")
                    bad = True; break
                if not (0 <= i < R and 0 <= j < R and 0 <= d < R):
                    errors.append(f"{pid}@{step}: reg out of range")
                    bad = True; break
                a, b = regs[i], regs[j]
                if a is None or b is None:
                    errors.append(f"{pid}@{step}: undef reg")
                    bad = True; break
                if op == "+": res = a + b
                elif op == "-": res = a - b
                elif op == "*": res = a * b
                else:
                    if b == 0 or a % b != 0:
                        errors.append(f"{pid}@{step}: bad div {a}/{b}")
                        bad = True; break
                    res = a // b
                if res < 1 or res > vl:
                    errors.append(f"{pid}@{step}: out of range {res} (vl={vl})")
                    bad = True; break
                regs[d] = res
                rem.discard(res)
            if not bad and rem:
                errors.append(f"{pid}: missing {len(rem)} target(s)")
            elif not bad:
                total += len(prog)
    missing = set(puz_map.keys()) - seen
    if missing:
        errors.append(f"Missing {len(missing)} puzzle(s)")
    return len(errors) == 0, total, errors


def main() -> int:
    t0 = time.perf_counter()
    puz_csv = find_input_csv()
    print(f"Found puzzles: {puz_csv}", flush=True)
    print(f"CPU count: {os.cpu_count()}", flush=True)

    work = Path("/kaggle/working")
    work.mkdir(parents=True, exist_ok=True)
    cpp_path = work / "santa_cpp.cpp"
    bin_path = work / "santa_cpp"
    tsv_path = work / "puzzles.tsv"
    sub_path = work / "submission.csv"

    cpp_path.write_text(CPP_SOURCE, encoding="utf-8")

    # Convert puzzles.csv to simple TSV for C++
    n_puz = 0
    with open(puz_csv, "r", encoding="utf-8", newline="") as fin, open(tsv_path, "w", encoding="utf-8") as fout:
        for row in csv.DictReader(fin):
            sv = ",".join(str(x) for x in json.loads(row["starting_values"]))
            tg = ",".join(str(x) for x in json.loads(row["targets"]))
            fout.write(f"{row['id']}\t{row['value_limit']}\t{row['registers']}\t{sv}\t{tg}\n")
            n_puz += 1
    print(f"Wrote {n_puz} puzzles to {tsv_path}", flush=True)

    # Compile with g++ -O3 -std=c++17 -pthread
    cmd_compile = ["g++", "-O3", "-std=c++17", "-pthread", str(cpp_path), "-o", str(bin_path)]
    print(f"Compiling: {' '.join(cmd_compile)}", flush=True)
    res_c = subprocess.run(cmd_compile, capture_output=True, text=True)
    if res_c.returncode != 0:
        print("COMPILE STDOUT:\n", res_c.stdout)
        print("COMPILE STDERR:\n", res_c.stderr)
        return 1
    print(f"Compile OK in {time.perf_counter() - t0:.2f}s", flush=True)

    # Run solver across all CPU cores
    threads = max(1, os.cpu_count() or 4)
    cmd_run = [str(bin_path), str(tsv_path), str(sub_path), str(threads)]
    print(f"Running: {' '.join(cmd_run)}", flush=True)
    proc = subprocess.run(cmd_run, text=True)
    if proc.returncode != 0:
        print(f"Solver failed with code {proc.returncode}", flush=True)
        return proc.returncode

    # Clean up scratch files (keep submission.csv!)
    for p in (tsv_path, bin_path, cpp_path):
        try: p.unlink()
        except OSError: pass

    # Strict Python replay validation straight from submission.csv!
    print("Replaying submission.csv with strict Python referee...", flush=True)
    ok, score, errs = validate_submission_csv(sub_path, puz_csv)
    if not ok:
        print(f"VALIDATION FAILED ({len(errs)} errors):", errs[:10], flush=True)
        return 1
    size_mb = sub_path.stat().st_size / (1024 * 1024)
    print(f"STRICT PYTHON REFEREE VALID: score={score} size={size_mb:.2f} MB total_time={time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
