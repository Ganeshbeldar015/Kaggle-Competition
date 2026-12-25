"""Kaggle kernel: Santa 2026 Mega Pool Recombiner + C++17 (__int128) Deep Polisher v1.

Mounts publicly shared, free-to-all Santa 2026 program pools (Rule B.6(a)) plus our
own C++17 solver output, strictly validates EVERY single candidate program, records
exact attribution (imported baseline vs our own gains), then runs:
  1. Cross-lineage Recipe-Pool Recombination w/ 1-op cross-edges (60 Steiner trials)
  2. Exhaustive 1-Node Internal Bypass (out_degree 1..3, iterated to fixed point)
  3. 1-Target Cone Destroy & Rebuild (exact 0..3-op + (t +/- r) = m * q)
  4. 2-Target Joint Cone Destroy & Rebuild
  5. Equal-length Plateau Walk (rewire helper nodes to unlock new bypasses!)
  6. 128-try Randomized Min-Pressure 48-Register DAG Compiler
  7. Strict C++ referee AND strict Python CSV replay referee!
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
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
struct OpSpec { uint8_t op; i64 a, b; };
struct Puzzle {
    std::string id;
    std::vector<i64> sv, targets;
    i64 vl = 0;
    int R = 48;
    std::vector<std::vector<Inst>> candidates;
};

static inline bool eval_op(uint8_t op, i64 a, i64 b, i64 vl, i64& out) {
    if (op == OP_ADD) { u128 v = (u128)a + (u128)b; if (v < 1 || v > (u128)vl) return false; out = (i64)v; return true; }
    if (op == OP_SUB) { if (a <= b) return false; i64 v = a - b; if (v > vl) return false; out = v; return true; }
    if (op == OP_MUL) { u128 v = (u128)a * (u128)b; if (v < 1 || v > (u128)vl) return false; out = (i64)v; return true; }
    if (b == 0 || (a % b) != 0) return false; i64 v = a / b; if (v < 1 || v > vl) return false; out = v; return true;
}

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

static bool compile_dag(const ValueDAG& dag_in, std::vector<Inst>& out, int rand_tries = 48, uint64_t seed = 0) {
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
    for (int mode = 0; mode < 4 + rand_tries; ++mode) {
        indeg = base_indeg; auto uses = base_uses;
        ready.clear(); for (int u = 0; u < N; ++u) if (indeg[u] == 0) ready.push_back(u);
        if (mode >= 4) for (int u = 0; u < N; ++u) tie[u] = rng();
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
                else if (mode == 3) key = {net, -kills, prod_live, -(int64_t)children[u].size()};
                else if (mode % 3 == 0) key = {net, (int)(tie[u] & 0xff), prod_live, -kills}; // aggressive randomized exploration!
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

static std::unordered_map<i64, std::vector<i64>> build_children(const ValueDAG& dag) {
    std::unordered_map<i64, std::vector<i64>> ch;
    for (const auto& kv : dag.ops) {
        ch[kv.second.a].push_back(kv.first);
        if (kv.second.b != kv.second.a) ch[kv.second.b].push_back(kv.first);
    }
    return ch;
}

static std::unordered_set<i64> get_descendants(i64 root, const std::unordered_map<i64, std::vector<i64>>& ch) {
    std::unordered_set<i64> seen; std::vector<i64> st = {root};
    while (!st.empty()) {
        i64 x = st.back(); st.pop_back();
        auto it = ch.find(x); if (it == ch.end()) continue;
        for (i64 c : it->second) if (seen.insert(c).second) st.push_back(c);
    }
    return seen;
}

static bool find_1op(i64 t, const std::vector<i64>& avail, const FlatMap& amap, i64 vl, OpSpec& out) {
    for (i64 a : avail) {
        if (t > a && amap.contains(t - a)) { out = {OP_ADD, std::min(a, t-a), std::max(a, t-a)}; return true; }
        if ((u128)t + (u128)a <= (u128)vl && amap.contains(t + a)) { out = {OP_SUB, t+a, a}; return true; }
        if (a > 1 && (t % a) == 0 && amap.contains(t / a)) { out = {OP_MUL, std::min(a, t/a), std::max(a, t/a)}; return true; }
        if (a > 1 && (u128)t * (u128)a <= (u128)vl && amap.contains(t * a)) { out = {OP_DIV, t*a, a}; return true; }
    }
    if (t == 1 && !avail.empty()) { out = {OP_DIV, avail[0], avail[0]}; return true; }
    return false;
}

static void find_all_1op(i64 t, const std::vector<i64>& avail, const FlatMap& amap, i64 vl, std::vector<OpSpec>& out, size_t cap = 16) {
    out.clear();
    for (i64 a : avail) {
        if (t > a && a <= t - a && amap.contains(t - a)) { out.push_back({OP_ADD, a, t-a}); if (out.size() >= cap) return; }
        if ((u128)t + (u128)a <= (u128)vl && amap.contains(t + a)) { out.push_back({OP_SUB, t+a, a}); if (out.size() >= cap) return; }
        if (a > 1 && (t % a) == 0 && a <= t / a && amap.contains(t / a)) { out.push_back({OP_MUL, a, t/a}); if (out.size() >= cap) return; }
        if (a > 1 && (u128)t * (u128)a <= (u128)vl && amap.contains(t * a)) { out.push_back({OP_DIV, t*a, a}); if (out.size() >= cap) return; }
    }
}

struct P1Entry { uint8_t op; i64 a, b, val; };

static void build_p1_from(const std::vector<i64>& sub, const FlatMap& amap, i64 vl,
                          std::vector<P1Entry>& p1_vec, FlatMap& p1_map) {
    p1_vec.clear();
    size_t est = std::max<size_t>(64, sub.size() * sub.size() * 2);
    p1_vec.reserve(est);
    p1_map.reset(est);
    auto add = [&](uint8_t op, i64 a, i64 b, i64 v) {
        if (amap.contains(v)) return;
        uint32_t id = (uint32_t)p1_vec.size();
        if (p1_map.insert(v, id)) p1_vec.push_back({op, a, b, v});
    };
    for (size_t i = 0; i < sub.size(); ++i) {
        i64 a = sub[i];
        if ((u128)a + (u128)a <= (u128)vl) add(OP_ADD, a, a, a + a);
        if ((u128)a * (u128)a <= (u128)vl) add(OP_MUL, a, a, a * a);
        add(OP_DIV, a, a, 1);
        for (size_t j = i + 1; j < sub.size(); ++j) {
            i64 b = sub[j];
            if ((u128)a + (u128)b <= (u128)vl) add(OP_ADD, a, b, a + b);
            add(OP_SUB, b, a, b - a);
            if (a > 1) {
                if ((u128)a * (u128)b <= (u128)vl) add(OP_MUL, a, b, a * b);
                if ((b % a) == 0) add(OP_DIV, b, a, b / a);
            }
        }
    }
}

static bool find_up_to_3op(i64 target, const std::vector<i64>& avail, const FlatMap& amap,
                           const std::vector<P1Entry>& p1_vec, const FlatMap& p1_map,
                           i64 vl, int max_ops, std::vector<std::pair<i64, OpSpec>>& found) {
    found.clear();
    if (amap.contains(target)) return true;
    if (max_ops < 1) return false;
    OpSpec sp1{};
    if (find_1op(target, avail, amap, vl, sp1)) { found = {{target, sp1}}; return true; }
    if (max_ops < 2) return false;
    uint32_t idx = 0;
    if (p1_map.find(target, idx)) { const auto& e = p1_vec[idx]; found = {{target, {e.op, e.a, e.b}}}; return true; }
    // 2-op: (t +/- r) = m * q with r, m, q ALL in avail!
    if (avail.size() <= 350) {
        for (i64 r : avail) {
            for (i64 m : avail) {
                if (m <= 1) continue;
                if (target > r && ((target - r) % m) == 0 && amap.contains((target - r) / m)) {
                    found = {{target - r, {OP_MUL, (target - r) / m, m}}, {target, {OP_ADD, target - r, r}}}; return true;
                }
                if ((u128)target + (u128)r <= (u128)vl && ((target + r) % m) == 0 && amap.contains((target + r) / m)) {
                    found = {{target + r, {OP_MUL, (target + r) / m, m}}, {target, {OP_SUB, target + r, r}}}; return true;
                }
            }
        }
    }
    // 2-op: p1 op a
    for (i64 a : avail) {
        if (target > a && p1_map.find(target - a, idx)) { const auto& e = p1_vec[idx]; found = {{e.val, {e.op, e.a, e.b}}, {target, {OP_ADD, e.val, a}}}; return true; }
        if ((u128)target + (u128)a <= (u128)vl && p1_map.find(target + a, idx)) { const auto& e = p1_vec[idx]; found = {{e.val, {e.op, e.a, e.b}}, {target, {OP_SUB, e.val, a}}}; return true; }
        if (a > target && p1_map.find(a - target, idx)) { const auto& e = p1_vec[idx]; found = {{e.val, {e.op, e.a, e.b}}, {target, {OP_SUB, a, e.val}}}; return true; }
        if (a > 1) {
            if ((target % a) == 0 && p1_map.find(target / a, idx)) { const auto& e = p1_vec[idx]; found = {{e.val, {e.op, e.a, e.b}}, {target, {OP_MUL, e.val, a}}}; return true; }
            if ((u128)target * (u128)a <= (u128)vl && p1_map.find(target * a, idx)) { const auto& e = p1_vec[idx]; found = {{e.val, {e.op, e.a, e.b}}, {target, {OP_DIV, e.val, a}}}; return true; }
        }
    }
    if (max_ops < 3) return false;
    // 3-op: (t +/- r) = m * q with r, m in avail (capped 180), q in P1!
    size_t scan = std::min<size_t>(avail.size(), 180);
    for (size_t ri = 0; ri < scan; ++ri) {
        i64 r = avail[ri];
        for (size_t mi = 0; mi < scan; ++mi) {
            i64 m = avail[mi]; if (m <= 1) continue;
            if (target > r && ((target - r) % m) == 0 && p1_map.find((target - r) / m, idx)) {
                const auto& e = p1_vec[idx];
                found = {{e.val, {e.op, e.a, e.b}}, {target - r, {OP_MUL, e.val, m}}, {target, {OP_ADD, target - r, r}}}; return true;
            }
            if ((u128)target + (u128)r <= (u128)vl && ((target + r) % m) == 0 && p1_map.find((target + r) / m, idx)) {
                const auto& e = p1_vec[idx];
                found = {{e.val, {e.op, e.a, e.b}}, {target + r, {OP_MUL, e.val, m}}, {target, {OP_SUB, target + r, r}}}; return true;
            }
        }
    }
    // 3-op: p1 op p1'
    for (size_t i = 0; i < p1_vec.size(); ++i) {
        const auto& s1 = p1_vec[i]; i64 u = s1.val;
        if (u < target && p1_map.find(target - u, idx)) {
            const auto& s2 = p1_vec[idx]; found = {{s1.val, {s1.op, s1.a, s1.b}}};
            if (s2.val != s1.val) found.push_back({s2.val, {s2.op, s2.a, s2.b}});
            found.push_back({target, {OP_ADD, s1.val, s2.val}}); return true;
        }
        if ((u128)target + (u128)u <= (u128)vl && p1_map.find(target + u, idx)) {
            const auto& s2 = p1_vec[idx]; found = {{s1.val, {s1.op, s1.a, s1.b}}, {s2.val, {s2.op, s2.a, s2.b}}, {target, {OP_SUB, s2.val, s1.val}}}; return true;
        }
        if (u > target && p1_map.find(u - target, idx)) {
            const auto& s2 = p1_vec[idx]; found = {{s1.val, {s1.op, s1.a, s1.b}}, {s2.val, {s2.op, s2.a, s2.b}}, {target, {OP_SUB, s1.val, s2.val}}}; return true;
        }
        if (u > 1 && (u128)u * (u128)u <= (u128)target && (target % u) == 0 && p1_map.find(target / u, idx)) {
            const auto& s2 = p1_vec[idx]; found = {{s1.val, {s1.op, s1.a, s1.b}}};
            if (s2.val != s1.val) found.push_back({s2.val, {s2.op, s2.a, s2.b}});
            found.push_back({target, {OP_MUL, s1.val, s2.val}}); return true;
        }
        if (u > 1 && (u128)target * (u128)u <= (u128)vl && p1_map.find(target * u, idx)) {
            const auto& s2 = p1_vec[idx]; found = {{s1.val, {s1.op, s1.a, s1.b}}, {s2.val, {s2.op, s2.a, s2.b}}, {target, {OP_DIV, s2.val, s1.val}}}; return true;
        }
    }
    return false;
}

// Engine 1: Cross-lineage Recipe-Pool Recombination with 1-op cross-edges
static bool recombine_pool(const Puzzle& p, std::vector<Inst>& best_out, int trials, uint64_t seed) {
    if (p.candidates.size() < 2) return false;
    int best_len = (int)best_out.size();
    std::unordered_set<i64> sv_set(p.sv.begin(), p.sv.end()), req_set;
    for (i64 t : p.targets) if (!sv_set.count(t)) req_set.insert(t);

    std::unordered_map<i64, std::vector<OpSpec>> recipes;
    std::unordered_set<i64> all_vals = sv_set;
    auto add_r = [&](i64 v, const OpSpec& sp) {
        auto& vec = recipes[v];
        for (const auto& e : vec) if (e.op == sp.op && e.a == sp.a && e.b == sp.b) return;
        vec.push_back(sp);
    };
    for (const auto& pr : p.candidates) {
        ValueDAG d = program_to_dag(p, pr);
        for (const auto& kv : d.ops) { all_vals.insert(kv.first); add_r(kv.first, kv.second); }
    }
    // Discover 1-op cross-edges between values from DIFFERENT lineages!
    if (all_vals.size() <= 1600) {
        std::vector<i64> vv(all_vals.begin(), all_vals.end()); std::sort(vv.begin(), vv.end());
        FlatMap vmap; vmap.reset(vv.size() + 8);
        for (size_t i = 0; i < vv.size(); ++i) vmap.insert(vv[i], (uint32_t)i);
        for (i64 v : vv) {
            if (sv_set.count(v)) continue;
            for (i64 a : vv) {
                if (a == v) continue;
                if (a < v && a <= v - a && vmap.contains(v - a) && v - a != v) add_r(v, {OP_ADD, a, v - a});
                if ((u128)a + (u128)v <= (u128)p.vl && vmap.contains(a + v) && a + v != v) add_r(v, {OP_SUB, a + v, a});
                if (a > 1 && (v % a) == 0 && a <= v / a && vmap.contains(v / a) && v / a != v) add_r(v, {OP_MUL, a, v / a});
                if (a > 1 && (u128)v * (u128)a <= (u128)p.vl && vmap.contains(v * a) && v * a != v) add_r(v, {OP_DIV, v * a, a});
            }
        }
    }

    std::vector<i64> req_vec(req_set.begin(), req_set.end()); std::sort(req_vec.begin(), req_vec.end());
    std::mt19937_64 rng(seed + 0x11223344ULL);
    bool improved = false;
    for (int tr = 0; tr < trials; ++tr) {
        std::vector<i64> rem = req_vec;
        if (tr == 1) std::reverse(rem.begin(), rem.end());
        else if (tr >= 2) std::shuffle(rem.begin(), rem.end(), rng);
        std::unordered_set<i64> free_vals = sv_set; ValueDAG chosen; chosen.init(p); bool failed = false;
        while (!rem.empty()) {
            std::unordered_map<i64, double> cost; std::unordered_map<i64, OpSpec> choice;
            cost.reserve(all_vals.size() * 2 + 8); choice.reserve(all_vals.size() * 2 + 8);
            for (i64 v : free_vals) cost[v] = 0.0;
            for (int iter = 0; iter < 25; ++iter) {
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
            size_t pi = 0;
            if (tr % 3 == 1) {
                double bc = 1e30;
                for (size_t i = 0; i < rem.size(); ++i) { double c = cost.count(rem[i]) ? cost[rem[i]] : 1e30; if (c < bc) { bc = c; pi = i; } }
            }
            i64 t = rem[pi]; rem.erase(rem.begin() + pi); if (free_vals.count(t)) continue;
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
        if (compile_dag(chosen, cand, 64, seed + tr) && (int)cand.size() < best_len && validate_program(p, cand)) {
            best_out = std::move(cand); best_len = (int)best_out.size(); improved = true;
        }
    }
    return improved;
}

// Engine 2+3+4+5: Deep DAG Polish (bypass, plateau walk, 1-target & 2-target cone destroy w/ P1 & (t+/-r)=m*q)
static bool deep_polish(const Puzzle& p, std::vector<Inst>& best_prog, double time_s, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed + 0xDEADBEEF1234ULL);
    ValueDAG cur = program_to_dag(p, best_prog);
    int best_len = (int)best_prog.size(), cur_len = (int)cur.ops.size();
    std::vector<i64> req(cur.req_set.begin(), cur.req_set.end());
    if (req.empty() || cur_len <= (int)req.size()) return false;
    bool any_imp = false;

    FlatMap amap, p1_map; std::vector<i64> avail; std::vector<P1Entry> p1_vec;
    std::vector<std::pair<i64, OpSpec>> found;
    auto make_avail = [&](const ValueDAG& dag, const std::unordered_set<i64>& forbid) {
        avail.clear();
        for (i64 v : p.sv) if (!forbid.count(v)) avail.push_back(v);
        for (const auto& kv : dag.ops) if (!forbid.count(kv.first)) avail.push_back(kv.first);
        std::sort(avail.begin(), avail.end());
        avail.erase(std::unique(avail.begin(), avail.end()), avail.end());
        amap.reset(avail.size() + 8);
        for (size_t i = 0; i < avail.size(); ++i) amap.insert(avail[i], (uint32_t)i);
    };

    // Pass A: Exhaustive 1-node internal bypass (repeat until no improvement!)
    bool bypass_hit = true;
    while (bypass_hit) {
        bypass_hit = false;
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= time_s) break;
        auto ch = build_children(cur);
        std::vector<i64> nodes; for (const auto& kv : cur.ops) nodes.push_back(kv.first);
        for (i64 v : nodes) {
            if (!cur.ops.count(v) || cur.req_set.count(v)) continue;
            auto cit = ch.find(v);
            if (cit == ch.end() || cit->second.empty() || cit->second.size() > 4) continue;
            auto desc = get_descendants(v, ch);
            // Only bypass direct children; forbid v and all descendants of v
            auto forbid = desc; forbid.insert(v);
            make_avail(cur, forbid);
            std::vector<std::pair<i64, OpSpec>> repl; bool ok = true;
            for (i64 c : cit->second) {
                OpSpec sp{};
                if (!find_1op(c, avail, amap, p.vl, sp)) { ok = false; break; }
                repl.push_back({c, sp});
            }
            if (!ok) continue;
            ValueDAG cand = cur;
            for (const auto& [cv, csp] : repl) cand.ops[cv] = csp;
            cand.cleanup();
            if ((int)cand.ops.size() < cur_len && cand.is_complete()) {
                std::vector<Inst> cprog;
                if (compile_dag(cand, cprog, 64, seed + cand.ops.size()) && (int)cprog.size() < best_len && validate_program(p, cprog)) {
                    cur = std::move(cand); cur_len = (int)cur.ops.size();
                    best_prog = std::move(cprog); best_len = (int)best_prog.size();
                    any_imp = true; bypass_hit = true; break;
                }
            }
        }
    }

    // Pass B: Iterative LNS (plateau walk + 1-target cone + 2-target cone + bypass!)
    int iter = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < time_s) {
        ++iter;
        int roll = (int)(rng() % 100);
        if (roll < 15) {
            // Equal-length 1-op plateau walk on a random node!
            std::vector<i64> nodes; nodes.reserve(cur.ops.size());
            for (const auto& kv : cur.ops) nodes.push_back(kv.first);
            if (nodes.empty()) continue;
            i64 v = nodes[rng() % nodes.size()];
            auto ch = build_children(cur);
            auto forbid = get_descendants(v, ch); forbid.insert(v);
            make_avail(cur, forbid);
            std::vector<OpSpec> alts;
            find_all_1op(v, avail, amap, p.vl, alts, 12);
            if (alts.size() < 2) continue;
            OpSpec pick = alts[rng() % alts.size()];
            ValueDAG cand = cur; cand.ops[v] = pick; cand.cleanup();
            if ((int)cand.ops.size() <= cur_len && cand.is_complete()) {
                if ((int)cand.ops.size() < cur_len) {
                    std::vector<Inst> cprog;
                    if (compile_dag(cand, cprog, 64, seed + iter) && (int)cprog.size() < best_len && validate_program(p, cprog)) {
                        cur = std::move(cand); cur_len = (int)cur.ops.size();
                        best_prog = std::move(cprog); best_len = (int)best_prog.size(); any_imp = true;
                    }
                } else {
                    cur = std::move(cand);
                }
            }
        } else if (roll < 35) {
            // Randomized internal-node bypass (allows 1-op rewrite of children)
            std::vector<i64> nodes; for (const auto& kv : cur.ops) if (!cur.req_set.count(kv.first)) nodes.push_back(kv.first);
            if (nodes.empty()) continue;
            i64 v = nodes[rng() % nodes.size()];
            auto ch = build_children(cur); auto cit = ch.find(v);
            if (cit == ch.end() || cit->second.empty() || cit->second.size() > 3) continue;
            auto forbid = get_descendants(v, ch); forbid.insert(v);
            make_avail(cur, forbid);
            std::vector<std::pair<i64, OpSpec>> repl; bool ok = true;
            for (i64 c : cit->second) {
                OpSpec sp{}; if (!find_1op(c, avail, amap, p.vl, sp)) { ok = false; break; }
                repl.push_back({c, sp});
            }
            if (!ok) continue;
            ValueDAG cand = cur;
            for (const auto& [cv, csp] : repl) cand.ops[cv] = csp;
            cand.cleanup();
            if ((int)cand.ops.size() < cur_len && cand.is_complete()) {
                std::vector<Inst> cprog;
                if (compile_dag(cand, cprog, 64, seed + iter) && (int)cprog.size() < best_len && validate_program(p, cprog)) {
                    cur = std::move(cand); cur_len = (int)cur.ops.size();
                    best_prog = std::move(cprog); best_len = (int)best_prog.size(); any_imp = true;
                }
            }
        } else if (roll < 80) {
            // 1-target exclusive cone destroy & rebuild (exact 0..3-op + (t+/-r)=m*q!)
            i64 t = req[rng() % req.size()];
            ValueDAG base = drop_targets(cur, {t});
            int saved = cur_len - (int)base.ops.size();
            if (saved <= 1) continue;
            make_avail(base, {});
            int max_new = std::min(3, saved);
            bool hit = false;
            OpSpec sp1{};
            if (find_1op(t, avail, amap, p.vl, sp1)) { found = {{t, sp1}}; hit = true; }
            if (!hit && max_new >= 2) {
                build_p1_from(avail, amap, p.vl, p1_vec, p1_map);
                hit = find_up_to_3op(t, avail, amap, p1_vec, p1_map, p.vl, max_new, found);
            }
            if (!hit) continue;
            int nl = (int)base.ops.size() + (int)found.size();
            if (nl > cur_len) continue;
            if (nl == cur_len && (rng() % 3) != 0) continue;
            ValueDAG cand = base;
            for (const auto& [fv, fsp] : found) cand.ops[fv] = fsp;
            cand.cleanup();
            if ((int)cand.ops.size() > cur_len || !cand.is_complete()) continue;
            if ((int)cand.ops.size() < cur_len) {
                std::vector<Inst> cprog;
                if (compile_dag(cand, cprog, 64, seed + iter) && (int)cprog.size() < best_len && validate_program(p, cprog)) {
                    cur = std::move(cand); cur_len = (int)cur.ops.size();
                    best_prog = std::move(cprog); best_len = (int)best_prog.size(); any_imp = true;
                }
            } else {
                cur = std::move(cand);
            }
        } else {
            // 2-target simultaneous cone destroy & joint rebuild!
            if (req.size() < 2) continue;
            i64 t1 = req[rng() % req.size()], t2 = req[rng() % req.size()];
            if (t1 == t2) continue;
            ValueDAG base = drop_targets(cur, {t1, t2});
            int saved = cur_len - (int)base.ops.size();
            if (saved < 3) continue;
            if (rng() & 1) std::swap(t1, t2);
            make_avail(base, {});
            std::vector<std::pair<i64, OpSpec>> f1, f2;
            build_p1_from(avail, amap, p.vl, p1_vec, p1_map);
            if (!find_up_to_3op(t1, avail, amap, p1_vec, p1_map, p.vl, std::min(2, saved - 1), f1)) continue;
            ValueDAG mid = base;
            for (const auto& [fv, fsp] : f1) mid.ops[fv] = fsp;
            int rem_budget = saved - (int)f1.size();
            if (rem_budget < 1) continue;
            make_avail(mid, {});
            OpSpec sp2{};
            bool ok2 = false;
            if (find_1op(t2, avail, amap, p.vl, sp2)) { f2 = {{t2, sp2}}; ok2 = true; }
            else if (rem_budget >= 2) {
                build_p1_from(avail, amap, p.vl, p1_vec, p1_map);
                ok2 = find_up_to_3op(t2, avail, amap, p1_vec, p1_map, p.vl, std::min(2, rem_budget), f2);
            }
            if (!ok2) continue;
            ValueDAG cand = mid;
            for (const auto& [fv, fsp] : f2) cand.ops[fv] = fsp;
            cand.cleanup();
            if ((int)cand.ops.size() < cur_len && cand.is_complete()) {
                std::vector<Inst> cprog;
                if (compile_dag(cand, cprog, 64, seed + iter) && (int)cprog.size() < best_len && validate_program(p, cprog)) {
                    cur = std::move(cand); cur_len = (int)cur.ops.size();
                    best_prog = std::move(cprog); best_len = (int)best_prog.size(); any_imp = true;
                }
            }
        }
    }
    return any_imp;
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

static std::vector<i64> parse_i64_list(const std::string& s) {
    std::vector<i64> out; if (s.empty()) return out;
    std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(std::stoll(tok));
    return out;
}

// Program TSV encoding: "op,i,j,d;op,i,j,d;..."
static std::vector<Inst> parse_prog_str(const std::string& s) {
    std::vector<Inst> out; if (s.empty()) return out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t semi = s.find(';', pos);
        if (semi == std::string::npos) semi = s.size();
        if (semi > pos) {
            uint8_t op = (uint8_t)(s[pos] - '0');
            size_t c1 = s.find(',', pos + 2);
            size_t c2 = s.find(',', c1 + 1);
            int i = std::stoi(s.substr(pos + 2, c1 - (pos + 2)));
            int j = std::stoi(s.substr(c1 + 1, c2 - (c1 + 1)));
            int d = std::stoi(s.substr(c2 + 1, semi - (c2 + 1)));
            out.push_back({op, (uint8_t)i, (uint8_t)j, (uint8_t)d});
        }
        pos = semi + 1;
    }
    return out;
}

int main(int argc, char** argv) {
    std::string in_path = argv[1], out_path = argv[2];
    int n_threads = (argc >= 4) ? std::stoi(argv[3]) : (int)std::thread::hardware_concurrency();
    double time_per_puz = (argc >= 5) ? std::stod(argv[4]) : 1.5;
    if (n_threads < 1) n_threads = 1;

    std::ifstream fin(in_path);
    std::vector<Puzzle> puzzles;
    std::unordered_map<std::string, size_t> id_to_idx;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string kind; std::getline(ss, kind, '\t');
        if (kind == "P") {
            std::string id, vls, rs, svs, ts;
            std::getline(ss, id, '\t'); std::getline(ss, vls, '\t');
            std::getline(ss, rs, '\t'); std::getline(ss, svs, '\t'); std::getline(ss, ts, '\t');
            id_to_idx[id] = puzzles.size();
            puzzles.push_back({id, parse_i64_list(svs), parse_i64_list(ts), std::stoll(vls), std::stoi(rs), {}});
        } else if (kind == "C") {
            std::string id, pstr; std::getline(ss, id, '\t'); std::getline(ss, pstr, '\t');
            auto it = id_to_idx.find(id); if (it == id_to_idx.end()) continue;
            auto prog = parse_prog_str(pstr);
            if (validate_program(puzzles[it->second], prog)) puzzles[it->second].candidates.push_back(std::move(prog));
        }
    }
    int N = (int)puzzles.size();
    std::cerr << "Loaded " << N << " puzzles, threads=" << n_threads << " budget=" << time_per_puz << "s/puz\n" << std::flush;

    std::vector<std::vector<Inst>> results(N);
    std::atomic<int> next_idx{0}, done_cnt{0};
    std::atomic<int64_t> sum_in{0}, sum_rec{0}, sum_fin{0};
    std::atomic<int> imp_rec{0}, imp_pol{0};
    std::mutex io_mtx;
    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&]() {
        while (true) {
            int i = next_idx.fetch_add(1); if (i >= N) break;
            const auto& pz = puzzles[i];
            if (pz.candidates.empty()) continue;
            // Pick shortest seed
            size_t bi = 0;
            for (size_t k = 1; k < pz.candidates.size(); ++k) if (pz.candidates[k].size() < pz.candidates[bi].size()) bi = k;
            std::vector<Inst> best = pz.candidates[bi];
            int len_in = (int)best.size();
            sum_in.fetch_add(len_in);

            // Step 1: Cross-lineage recipe-pool recombination!
            if (pz.candidates.size() >= 2) {
                if (recombine_pool(pz, best, 48, (uint64_t)i * 101ULL + 7ULL)) imp_rec.fetch_add(1);
            }
            int len_rec = (int)best.size();
            sum_rec.fetch_add(len_rec);

            // Step 2: Deep DAG Polish (bypass + plateau + 1- & 2-target cone destroy)!
            if (pz.vl > 500 && len_rec > (int)pz.targets.size()) {
                double budget = (len_rec >= 120) ? (time_per_puz * 1.4) : (len_rec >= 60 ? time_per_puz : time_per_puz * 0.5);
                if (deep_polish(pz, best, budget, (uint64_t)i * 137ULL + 29ULL)) imp_pol.fetch_add(1);
            }
            if (!validate_program(pz, best) || (int)best.size() > len_in) best = pz.candidates[bi];
            int len_fin = (int)best.size();
            sum_fin.fetch_add(len_fin);
            if (len_fin < len_in) {
                std::lock_guard<std::mutex> lk(io_mtx);
                std::cerr << "  [IMP] " << pz.id << ": " << len_in << " -> " << len_rec << " -> " << len_fin
                          << " (cands=" << pz.candidates.size() << ")\n" << std::flush;
            }
            results[i] = std::move(best);
            int d = done_cnt.fetch_add(1) + 1;
            if (d % 100 == 0 || d == N) {
                std::lock_guard<std::mutex> lk(io_mtx);
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cerr << "  progress " << d << "/" << N << " in=" << sum_in.load()
                          << " rec=" << sum_rec.load() << " fin=" << sum_fin.load()
                          << " gain=" << (sum_in.load() - sum_fin.load()) << " el=" << el << "s\n" << std::flush;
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
    std::cout << "POLISH_SUMMARY IN=" << sum_in.load() << " AFTER_REC=" << sum_rec.load()
              << " FINAL=" << final_score << " GAIN_TOTAL=" << (sum_in.load() - final_score)
              << " IMP_REC=" << imp_rec.load() << " IMP_POL=" << imp_pol.load() << " TIME=" << el << "s\n" << std::flush;
    return 0;
}
"""


def find_puzzles_csv() -> Path:
    for c in (Path("/kaggle/input/santa-2026/puzzles.csv"), Path("/kaggle/input/competitions/santa-2026/puzzles.csv")):
        if c.exists(): return c
    for p in Path("/kaggle/input").rglob("puzzles.csv"): return p
    raise FileNotFoundError("puzzles.csv not found")


def check_prog_valid(sv, tgs, vl, R, prog) -> bool:
    if not isinstance(prog, list) or len(prog) > 4096: return False
    regs = [None] * R; rem = set(tgs)
    for i, v in enumerate(sv): regs[i] = v; rem.discard(v)
    for ins in prog:
        if not isinstance(ins, list) or len(ins) != 4: return False
        op, i, j, d = ins
        if op not in ("+", "-", "*", "/") or type(i) is not int or type(j) is not int or type(d) is not int: return False
        if not (0 <= i < R and 0 <= j < R and 0 <= d < R): return False
        a, b = regs[i], regs[j]
        if a is None or b is None: return False
        if op == "+": res = a + b
        elif op == "-": res = a - b
        elif op == "*": res = a * b
        else:
            if b == 0 or a % b != 0: return False
            res = a // b
        if res < 1 or res > vl: return False
        regs[d] = res; rem.discard(res)
    return not rem


def encode_prog(prog) -> str:
    om = {"+": "0", "-": "1", "*": "2", "/": "3"}
    return ";".join(f"{om[op]},{i},{j},{d}" for op, i, j, d in prog)


def validate_submission_csv(sub_path: Path, puzzles_path: Path) -> tuple[bool, int, list[str]]:
    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))
    puz_map = {}
    with open(puzzles_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            puz_map[row["id"]] = (json.loads(row["starting_values"]), json.loads(row["targets"]), int(row["value_limit"]), int(row["registers"]))
    seen, errors, total = set(), [], 0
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
            sv, tgs, vl, R = puz_map[pid]
            if not check_prog_valid(sv, tgs, vl, R, prog): errors.append(f"{pid}: invalid"); continue
            total += len(prog)
    if set(puz_map.keys()) - seen: errors.append("missing ids")
    return len(errors) == 0, total, errors


def main() -> int:
    t0 = time.perf_counter()
    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))
    puz_csv = find_puzzles_csv()
    puz_map = {}
    puz_order = []
    with open(puz_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            puz_order.append(pid)
            puz_map[pid] = (json.loads(row["starting_values"]), json.loads(row["targets"]), int(row["value_limit"]), int(row["registers"]))

    # Auto-discover ALL CSVs with (id, program) columns across mounted inputs
    cand_map: dict[str, dict[str, list]] = defaultdict(dict)  # pid -> {canonical_prog_str: prog}
    best_src: dict[str, tuple[int, str]] = {}
    loaded_files = []
    for path in sorted(Path("/kaggle/input").rglob("*.csv")):
        if path.name in ("puzzles.csv", "practice_puzzles.csv", "sample_submission.csv"):
            continue
        if path.stat().st_size > 25 * 1024 * 1024:
            continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                r = csv.reader(f)
                hdr = next(r, None)
                if not hdr or "id" not in hdr or "program" not in hdr:
                    continue
                i_id, i_pr = hdr.index("id"), hdr.index("program")
                ok_cnt = 0; bad_cnt = 0; file_score = 0
                src_label = f"{path.parent.name}/{path.name}"
                for row in r:
                    if len(row) <= max(i_id, i_pr): continue
                    pid, raw = row[i_id], row[i_pr]
                    if pid not in puz_map: continue
                    try:
                        prog = json.loads(raw)
                    except Exception:
                        bad_cnt += 1; continue
                    sv, tgs, vl, R = puz_map[pid]
                    if not check_prog_valid(sv, tgs, vl, R, prog):
                        bad_cnt += 1; continue
                    ok_cnt += 1; file_score += len(prog)
                    key = raw.replace(" ", "")
                    if len(cand_map[pid]) < 32 or pid not in best_src or len(prog) <= best_src[pid][0] + 8:
                        cand_map[pid][key] = prog
                    if pid not in best_src or len(prog) < best_src[pid][0]:
                        best_src[pid] = (len(prog), src_label)
                if ok_cnt > 0:
                    loaded_files.append((src_label, ok_cnt, bad_cnt, file_score))
        except Exception as exc:
            print(f"Skip {path}: {exc}", flush=True)

    print("=== DISCOVERED VALID SOURCES ===", flush=True)
    for lbl, okc, badc, fsc in loaded_files:
        print(f"  {lbl:55s} valid={okc:4d} bad={badc:3d} sum={fsc}", flush=True)

    missing = [pid for pid in puz_order if pid not in best_src]
    if missing:
        print(f"FATAL: missing {len(missing)} puzzles in pool!", flush=True)
        return 1

    imported_total = sum(best_src[pid][0] for pid in puz_order)
    wins = Counter(best_src[pid][1] for pid in puz_order)
    print(f"IMPORTED_BEST_TOTAL={imported_total} (unique_puzzles={len(best_src)})", flush=True)
    print(f"TOP SOURCES: {wins.most_common(10)}", flush=True)

    # Write flat TSV keeping up to 24 best/most-diverse candidates per puzzle
    work = Path("/kaggle/working"); work.mkdir(parents=True, exist_ok=True)
    tsv_path = work / "pool.tsv"
    cpp_path = work / "polish.cpp"
    bin_path = work / "polish"
    sub_path = work / "submission.csv"

    total_cands = 0
    with open(tsv_path, "w", encoding="utf-8") as fout:
        for pid in puz_order:
            sv, tgs, vl, R = puz_map[pid]
            fout.write(f"P\t{pid}\t{vl}\t{R}\t{','.join(map(str, sv))}\t{','.join(map(str, tgs))}\n")
            progs = sorted(cand_map[pid].values(), key=len)
            best_l = len(progs[0])
            # Keep all within +4 of best (up to 20), plus up to 4 diverse longer ones for cross-edges
            kept = [p for p in progs if len(p) <= best_l + 4][:20]
            if len(kept) < 24:
                for p in progs:
                    if len(p) > best_l + 4 and len(kept) < 24:
                        kept.append(p)
            for p in kept:
                fout.write(f"C\t{pid}\t{encode_prog(p)}\n")
                total_cands += 1
    print(f"Wrote TSV: {len(puz_order)} puzzles, {total_cands} distinct valid candidates", flush=True)

    cpp_path.write_text(CPP_SOURCE, encoding="utf-8")
    rc = subprocess.run(["g++", "-O3", "-std=c++17", "-pthread", str(cpp_path), "-o", str(bin_path)], capture_output=True, text=True)
    if rc.returncode != 0:
        print("COMPILE ERR:\n", rc.stderr, flush=True); return 1
    threads = max(1, os.cpu_count() or 4)
    print(f"Compile OK ({time.perf_counter()-t0:.1f}s), running polisher on {threads} threads (1.8s/puz)", flush=True)
    pr = subprocess.run([str(bin_path), str(tsv_path), str(sub_path), str(threads), "1.8"], text=True)
    if pr.returncode != 0:
        return pr.returncode

    for p in (tsv_path, bin_path, cpp_path):
        try: p.unlink()
        except OSError: pass

    ok, score, errs = validate_submission_csv(sub_path, puz_csv)
    if not ok:
        print("INVALID:", errs[:10], flush=True); return 1
    print(f"STRICT PYTHON REFEREE VALID: final={score} imported_best={imported_total} our_gain={imported_total-score} time={time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
