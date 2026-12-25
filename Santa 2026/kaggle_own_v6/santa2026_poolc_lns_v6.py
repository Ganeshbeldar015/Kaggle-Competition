"""Kaggle kernel: Santa 2026 From-Scratch PoolC + Streamed Depth-4 LNS v6.

Zero public CSV inputs: solves all 1,000 puzzles from scratch using:
  1. Shared-pool constructor (poolc.cpp, credited to prvsiyan/santa-is-not-happy under Rule B.6(a))
     with multi-config restarts (varying W, W2, HUB, JIT, PSKIP) and Belady rematerialization
  2. Streamed depth-4 LNS + helperMove + dominator-subtree destroy (lns.cpp)
     upgraded with our 48-try randomized min-pressure register scheduler
  3. Strict Python replay referee directly from submission.csv!
"""
from __future__ import annotations
import csv, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

POOLC_CPP = r"""// poolc.cpp: planted-pool recovery constructor (our own code).
// Grows a pool K of values (starts first). Each step adds the hidden value h in F1 = K (+) K (one op over K) that brings
// the most uncovered targets to one op (t = h op k, k in K). Targets that are one op away are taken at once.
// When no h helps any target, a two-helper construction (t = f op g, f, g in F1) is used, then a split encoder.
// Input lines: id lim ns nt starts... targets...   Output: JSON lines {"id":..,"program":[[op,i,j,d],..]}
// argv: [runs=8] [seed=1] [maxms per puzzle=4000]
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <iostream>
#include <chrono>
#include <functional>
#include <climits>
using namespace std;
typedef uint64_t u64; typedef __uint128_t u128;

struct HM {
    vector<u64> k; vector<int> v; u64 mask = 0; size_t cnt = 0;
    void init(int lg) { k.assign(1ull << lg, 0); v.assign(1ull << lg, -1); mask = (1ull << lg) - 1; cnt = 0; }
    static inline u64 hh(u64 x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
    inline int get(u64 x) const { u64 i = hh(x) & mask; while (k[i]) { if (k[i] == x) return v[i]; i = (i + 1) & mask; } return -1; }
    bool put(u64 x, int val) {
        if ((cnt + 1) * 2 > k.size()) grow();
        u64 i = hh(x) & mask;
        while (k[i]) { if (k[i] == x) return false; i = (i + 1) & mask; }
        k[i] = x; v[i] = val; cnt++; return true;
    }
    void set(u64 x, int val) { u64 i = hh(x) & mask; while (k[i]) { if (k[i] == x) { v[i] = val; return; } i = (i + 1) & mask; } put(x, val); }
    void grow() {
        vector<u64> ok = k; vector<int> ov = v; int lg = 0; while ((1ull << lg) < ok.size()) lg++;
        init(lg + 1); for (size_t i = 0; i < ok.size(); i++) if (ok[i]) put(ok[i], ov[i]);
    }
};

static inline bool app(int op, u64 a, u64 b, u64 lim, u64 &out) {
    switch (op) {
        case 0: out = a + b; return out <= lim;
        case 1: if (a <= b) return false; out = a - b; return true;
        case 2: { u128 p = (u128)a * b; if (p > lim) return false; out = (u64)p; return true; }
        default: if (b < 2 || a % b) return false; out = a / b; return true;
    }
}

struct Node { u64 v; int op, a, b; };
struct Cand { u64 v; int op, a, b; };   // a, b index nodes
struct R1E { u64 u; int t, op, k, next; }; // t = u op k  (k = -1: t = u op u)

struct Solver {
    u64 lim; vector<u64> starts, targets; u64 rng = 88172645463325252ULL;
    vector<Node> N; HM K;                 // value -> node index
    vector<Cand> F; HM FM;                // one-op values over K
    vector<R1E> R; HM RH;                 // R1 entries, head per key u
    vector<char> live; int nlive = 0; HM TM;  // target value -> target index
    int lastGain = 0; long ph[5] = {0, 0, 0, 0, 0};
    double W = 1.0, JIT = 0.3, PSKIP = 0.3;
    double urand() { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }
    double W2 = 0.0, EA = 0.6, EB = 5.3;
    int hits2(u64 P) {  // live targets t with t = (P op k1) op k2, k1, k2 in K (P would bring them to two ops)
        if (W2 <= 0) return 0;
        static vector<int> seen; seen.assign(targets.size(), 0); int c = 0;
        for (size_t j = 0; j < N.size(); j++) {
            u64 x = N[j].v, w[5]; int nw = 0;
            if (P + x <= lim) w[nw++] = P + x;
            if (P > x) w[nw++] = P - x; else if (x > P) w[nw++] = x - P;
            u128 pr = (u128)P * x; if (x >= 2 && pr <= lim) w[nw++] = (u64)pr;
            if (x >= 2 && P % x == 0) w[nw++] = P / x;
            for (int q = 0; q < nw; q++) {
                int h = RH.get(w[q]);
                while (h >= 0) { int t = R[h].t; if (live[t] && !seen[t]) { seen[t] = 1; c++; } h = R[h].next; }
            }
        }
        return c;
    }
    int hits(u64 u) {   // live targets with an R1 entry keyed u (t = u op k): u would make them one op away
        int h = RH.get(u), c = 0, lt = -1;
        while (h >= 0) { if (live[R[h].t] && R[h].t != lt) { c++; lt = R[h].t; } h = R[h].next; }
        return c;
    }
    u64 rnd() { rng ^= rng << 7; rng ^= rng >> 9; return rng; }

    void addF(u64 v, int op, int a, int b) {
        if (v < 2 || v > lim || K.get(v) >= 0) return;
        if (FM.get(v) >= 0) return;
        F.push_back({v, op, a, b}); FM.put(v, (int)F.size() - 1);
    }
    void addR(u64 u, int t, int op, int k) {
        if (u < 2 || u > lim) return;
        int h = RH.get(u);
        R.push_back({u, t, op, k, h}); RH.set(u, (int)R.size() - 1);
    }
    void r1_for(int t, int k) { // entries u with targets[t] = u op N[k]
        u64 T = targets[t], x = N[k].v, u;
        if (T > x) addR(T - x, t, 0, k);                  // t = u + x
        if (T + x <= lim) addR(T + x, t, 1, k);           // t = u - x
        if (x > T) addR(x - T, t, 5, k);                  // t = x - u
        if (x >= 2 && T % x == 0) addR(T / x, t, 2, k);   // t = u * x
        if (x >= 2 && app(2, T, x, lim, u)) addR(u, t, 3, k); // t = u / x
        if (T >= 2 && x % T == 0) addR(x / T, t, 6, k);   // t = x / u
    }
    int addN(u64 v, int op, int a, int b) {
        int id = (int)N.size(); N.push_back({v, op, a, b}); K.put(v, id);
        for (int j = 0; j <= id; j++) {
            u64 x = N[j].v, r;
            if (app(0, v, x, lim, r)) addF(r, 0, id, j);
            if (v > x) addF(v - x, 1, id, j); else if (x > v) addF(x - v, 1, j, id);
            if (app(2, v, x, lim, r)) addF(r, 2, id, j);
            if (x >= 2 && v % x == 0) addF(v / x, 3, id, j);
            if (v >= 2 && x % v == 0) addF(x / v, 3, j, id);
        }
        int ti = TM.get(v);
        if (ti >= 0 && live[ti]) { live[ti] = 0; nlive--; }
        for (int t = 0; t < (int)targets.size(); t++) if (live[t]) r1_for(t, id);
        return id;
    }
    int addCand(u64 v) { // v in F1 -> node
        int k = K.get(v); if (k >= 0) return k;
        int f = FM.get(v); const Cand &c = F[f];
        return addN(v, c.op, c.a, c.b);
    }
    void freeCovers() {
        bool any = true;
        while (any) {
            any = false;
            for (int t = 0; t < (int)targets.size(); t++)
                if (live[t] && FM.get(targets[t]) >= 0) { addCand(targets[t]); any = true; }
        }
    }
    bool inF(u64 v) const { return v >= 2 && v <= lim && FM.get(v) >= 0 && K.get(v) < 0; }
    // build u via helper option: return true if built
    bool bestHelper() {
        // count distinct live targets per key u in F1 \ K
        vector<pair<u64, int>> pr; pr.reserve(R.size() / 4);
        for (const R1E &e : R) if (live[e.t] && inF(e.u)) pr.push_back({e.u, e.t});
        if (pr.empty()) return false;
        sort(pr.begin(), pr.end()); pr.erase(unique(pr.begin(), pr.end()), pr.end());
        u64 bu = 0; int bc = 0; u64 bkey = 0;
        for (size_t i = 0; i < pr.size();) {
            size_t j = i; while (j < pr.size() && pr[j].first == pr[i].first) j++;
            int c = (int)(j - i); u64 key = rnd();
            if (c > bc || (c == bc && key < bkey)) { bc = c; bu = pr[i].first; bkey = key; }
            i = j;
        }
        lastGain = bc; addCand(bu); freeCovers(); return true;
    }
    // collision hub: a value u (not in K, not in F1) that is a virtual parent of >= 2 live targets; build it with the split encoder
    double HUB = 0.0;
    bool collisionHub() {
        if (HUB <= 0) return false;
        vector<pair<u64, int>> pr; pr.reserve(R.size() / 4);
        for (const R1E &e : R) if (live[e.t] && e.u > 64 && K.get(e.u) < 0) pr.push_back({e.u, e.t});
        if (pr.empty()) return false;
        sort(pr.begin(), pr.end()); pr.erase(unique(pr.begin(), pr.end()), pr.end());
        u64 bu = 0; double bs = 0;
        for (size_t i = 0; i < pr.size();) {
            size_t j = i; while (j < pr.size() && pr[j].first == pr[i].first) j++;
            int c = (int)(j - i);
            if (c >= 2) {
                double sv = 0; for (size_t q = i; q < j; q++) sv += est(targets[pr[q].second]) - 1;
                double g = sv - est(pr[i].first) * HUB - (c - 1) * 0.0 + 0.3 * urand();
                if (g > bs) { bs = g; bu = pr[i].first; }
            }
            i = j;
        }
        if (!bu) return false;
        build(bu); freeCovers(); return true;
    }
    // t = f op g with f, g in F1 (3 ops)
    bool twoHelpers(int t) {
        u64 T = targets[t];
        size_t n = F.size(); size_t off = rnd() % (n ? n : 1);
        for (size_t ii = 0; ii < n; ii++) {
            const Cand &c = F[(ii + off) % n]; u64 f = c.v;
            if (K.get(f) >= 0) continue;
            u64 g[4]; int ng = 0;
            if (T > f) g[ng++] = T - f;
            if (f > T) g[ng++] = f - T;
            if (T % f == 0) g[ng++] = T / f;
            u64 w; if (app(2, T, f, lim, w)) g[ng++] = w;
            for (int q = 0; q < ng; q++) if (g[q] != f && inF(g[q])) {
                addCand(f); addCand(g[q]); freeCovers();
                return true;
            }
        }
        return false;
    }
    double est(u64 v) {
        if (K.get(v) >= 0) return 0;
        if (FM.get(v) >= 0) return 1;
        double b = log2((double)v);
        return max(2.0, EA + b / EB);
    }
    // split encoder: build x (recursively); adds nodes
    void build(u64 x, int depth = 0) {
        if (K.get(x) >= 0) return;
        if (x == 1) { addN(1, 3, 0, 0); return; }
        if (FM.get(x) >= 0) { addCand(x); return; }
        // two-op: x = u op k with u in F1
        for (int k = (int)N.size() - 1; k >= 0; k--) {
            u64 kv = N[k].v, u;
            u64 cs[6]; int nc = 0;
            if (x > kv) cs[nc++] = x - kv;
            if (x + kv <= lim) cs[nc++] = x + kv;
            if (kv > x) cs[nc++] = kv - x;
            if (kv >= 2 && x % kv == 0) cs[nc++] = x / kv;
            if (kv >= 2 && app(2, x, kv, lim, u)) cs[nc++] = u;
            if (x >= 2 && kv % x == 0) cs[nc++] = kv / x;
            for (int q = 0; q < nc; q++) if (inF(cs[q])) { addCand(cs[q]); if (K.get(x) < 0) { if (FM.get(x) >= 0) addCand(x); } if (K.get(x) >= 0) return; }
        }
        // split x = q*B + r or q*B - r or B +- r, B in K or F1
        double best = 1e18; u64 bB = 0, bq = 0, br = 0; int bmode = -1;
        auto consider = [&](u64 B, double cB) {
            if (B < 2 || B > x + (x >> 1)) return;
            if (B <= x) {
                u64 q = x / B, r = x - q * B;
                if (q >= 2) {
                    double c = cB + 1 + (q == 1 ? 0 : est(q)) + (r ? 1 + est(r) : 0) + JIT * urand();
                    if (W > 0 && c < best + 3) c -= W * min(3, hits(q * B) + (est(q) > 1 ? hits(q) : 0) + (r && est(r) > 1 ? hits(r) : 0));
                    if (W2 > 0 && c < best + 1 && K.get(q * B) < 0) c -= W2 * min(4, hits2(q * B));
                    if (c < best) { best = c; bB = B; bq = q; br = r; bmode = 0; }
                    u128 p = (u128)(q + 1) * B;
                    if (p <= lim) { u64 r2 = (u64)p - x; double c2 = cB + 2 + est(q + 1) + est(r2) + JIT * urand();
                        if (W > 0 && c2 < best + 3) c2 -= W * min(3, hits((u64)p) + (est(q + 1) > 1 ? hits(q + 1) : 0) + (est(r2) > 1 ? hits(r2) : 0));
                        if (W2 > 0 && c2 < best + 1 && K.get((u64)p) < 0) c2 -= W2 * min(4, hits2((u64)p));
                        if (c2 < best) { best = c2; bB = B; bq = q + 1; br = r2; bmode = 1; } }
                } else {
                    double c = cB + (r ? 1 + est(r) : 0) + JIT * urand();
                    if (r && c < best) { best = c; bB = B; bq = 1; br = r; bmode = 2; }
                }
            } else {
                u64 r = B - x; double c = cB + 1 + est(r) + JIT * urand();
                if (c < best) { best = c; bB = B; bq = 1; br = r; bmode = 3; }
            }
        };
        for (auto &n : N) consider(n.v, 0);
        for (auto &c : F) if (K.get(c.v) < 0) consider(c.v, 1);
        if (bmode < 0) { // fall back to halving
            build(x / 2, depth + 1); build(x - x / 2, depth + 1);
            u64 a = x / 2, b = x - a; int ia = K.get(a), ib = K.get(b); addN(x, 0, ia, ib); return;
        }
        build(bB, depth + 1);
        if (bmode == 0 || bmode == 1) {
            build(bq, depth + 1);
            u64 P = bB * bq; int iP = K.get(P);
            if (iP < 0) iP = addN(P, 2, K.get(bB), K.get(bq));
            if (br) { build(br, depth + 1); if (K.get(x) < 0) addN(x, bmode == 0 ? 0 : 1, iP, K.get(br)); }
        } else {
            build(br, depth + 1);
            if (K.get(x) < 0) addN(x, bmode == 2 ? 0 : 1, K.get(bB), K.get(br));
        }
    }
    void run() {
        K.init(10); FM.init(14); RH.init(14); TM.init(8);
        live.assign(targets.size(), 1); nlive = (int)targets.size();
        for (int t = 0; t < (int)targets.size(); t++) TM.put(targets[t], t);
        for (u64 s : starts) addN(s, -1, -1, -1);
        for (int t = 0; t < (int)targets.size(); t++) if (live[t]) {   // t = u+u, u*u
            u64 T = targets[t];
            if (T % 2 == 0) addR(T / 2, t, 7, -1);
            u64 s = (u64)sqrtl((long double)T); while (s * s > T) s--; while ((s + 1) * (s + 1) <= T) s++;
            if (s * s == T) addR(s, t, 8, -1);
        }
        freeCovers();
        ph[4] += N.size();
        while (nlive > 0) {
            size_t n0 = N.size();
            if (bestHelper()) { ph[lastGain >= 2 ? 0 : 1] += N.size() - n0; continue; }
            if (collisionHub()) { ph[2] += N.size() - n0; continue; }
            // smallest live target first
            vector<int> order;
            for (int t = 0; t < (int)targets.size(); t++) if (live[t]) order.push_back(t);
            sort(order.begin(), order.end(), [&](int a, int b) { return targets[a] < targets[b]; });
            bool done = false;
            for (int t : order) if (twoHelpers(t)) { done = true; break; }
            if (done) { ph[2] += N.size() - n0; continue; }
            int pick = 0; while (pick + 1 < (int)order.size() && urand() < PSKIP) pick++;
            build(targets[order[pick]]); freeCovers(); ph[3] += N.size() - n0;
        }
    }
    // emit: prune to ancestors of first producers, DFS schedule, linear-scan registers
    bool emit(vector<array<int, 4>> &prog) {
        int n = (int)N.size(), ns = (int)starts.size();
        vector<int> first(targets.size(), -1);
        for (int i = 0; i < n; i++) { int t = TM.get(N[i].v); if (t >= 0 && first[t] < 0) first[t] = i; }
        // schedule: in node order, but each kept node is emitted right before its first kept user (as late as possible)
        vector<int> order; vector<char> done(n, 0);
        for (int i = 0; i < ns; i++) done[i] = 1;
        vector<int> tf; for (int f : first) if (f >= 0) tf.push_back(f);
        sort(tf.begin(), tf.end()); tf.erase(unique(tf.begin(), tf.end()), tf.end());
        for (int f : tf) {
            vector<int> stk{f};
            while (!stk.empty()) {
                int x = stk.back();
                if (done[x]) { stk.pop_back(); continue; }
                int a = N[x].a, b = N[x].b;
                if (!done[a] || !done[b]) { if (!done[b]) stk.push_back(b); if (!done[a]) stk.push_back(a); continue; }
                done[x] = 1; order.push_back(x); stk.pop_back();
            }
        }
        // Belady register allocation with rematerialization of evicted values
        int m = (int)order.size();
        vector<vector<int>> uses(n);
        for (int p = 0; p < m; p++) { int x = order[p]; uses[N[x].a].push_back(p); if (N[x].b != N[x].a) uses[N[x].b].push_back(p); }
        vector<int> up(n, 0), reg(n, -1), holder(48, -1);
        for (int i = 0; i < ns; i++) { reg[i] = i; holder[i] = i; }
        int cur = 0;
        auto nextUse = [&](int x) { while (up[x] < (int)uses[x].size() && uses[x][up[x]] < cur) up[x]++; return up[x] < (int)uses[x].size() ? uses[x][up[x]] : INT32_MAX; };
        auto alloc = [&](const vector<int> &prot) -> int {
            int best = -1, bnu = -1;
            for (int r = 0; r < 48; r++) {
                int h = holder[r]; if (h < 0) return r;
                if (h < ns || find(prot.begin(), prot.end(), h) != prot.end()) continue;
                int nu = nextUse(h);
                if (nu == INT32_MAX) { reg[h] = -1; holder[r] = -1; return r; }
                if (h < ns) continue;
                if (nu > bnu) { bnu = nu; best = r; }
            }
            if (best < 0) return -1;
            reg[holder[best]] = -1; holder[best] = -1; return best;
        };
        prog.clear(); int guard = 0;
        std::function<int(int, vector<int> &)> ensure = [&](int x, vector<int> &prot) -> int {
            if (reg[x] >= 0) return reg[x];
            if (x < ns || ++guard > 20000) return -1;
            int a = N[x].a, b = N[x].b;
            if (ensure(a, prot) < 0) return -1;
            prot.push_back(a);
            if (ensure(b, prot) < 0) return -1;
            prot.push_back(b);
            int d = alloc(prot); prot.pop_back(); prot.pop_back();
            if (d < 0) return -1;
            prog.push_back({N[x].op, reg[a], reg[b], d}); reg[x] = d; holder[d] = x; return d;
        };
        for (int p = 0; p < m; p++) {
            int x = order[p], a = N[x].a, b = N[x].b;
            cur = p; vector<int> prot;
            if (ensure(a, prot) < 0) return false;
            prot.push_back(a);
            if (ensure(b, prot) < 0) return false;
            int ra = reg[a], rb = reg[b];
            cur = p + 1; prot.clear();
            int d = alloc(prot); if (d < 0) return false;
            prog.push_back({N[x].op, ra, rb, d}); reg[x] = d; holder[d] = x;
        }
        return true;
    }
};

int main(int argc, char **argv) {
    int runs = argc > 1 ? atoi(argv[1]) : 8; u64 seed = argc > 2 ? strtoull(argv[2], 0, 10) : 1;
    double maxms = argc > 3 ? atof(argv[3]) : 4000;
    double W = argc > 4 ? atof(argv[4]) : 1.0, JIT = argc > 5 ? atof(argv[5]) : 0.3, PSKIP = argc > 6 ? atof(argv[6]) : 0.3, W2 = argc > 7 ? atof(argv[7]) : 0.0;
    double EA = argc > 8 ? atof(argv[8]) : 0.6, EB = argc > 9 ? atof(argv[9]) : 5.3, HUB = argc > 10 ? atof(argv[10]) : 0.0;
    string id; u64 lim; int ns, nt;
    while (cin >> id >> lim >> ns >> nt) {
        vector<u64> s(ns), t(nt);
        for (auto &x : s) cin >> x;
        for (auto &x : t) cin >> x;
        vector<array<int, 4>> best; bool have = false;
        auto t0 = chrono::steady_clock::now();
        for (int r = 0; r < runs; r++) {
            Solver S; S.lim = lim; S.starts = s; S.W = W; S.JIT = JIT; S.PSKIP = PSKIP; S.W2 = W2; S.EA = EA; S.EB = EB; S.HUB = HUB;
            if (r == 0) { S.JIT = 0; S.PSKIP = 0; }
            for (u64 x : t) { bool in = false; for (u64 y : s) if (x == y) in = true; if (!in) S.targets.push_back(x); }
            S.rng ^= (seed * 1000003ULL + r * 7919ULL + 1) * 0x9E3779B97F4A7C15ULL; if (!S.rng) S.rng = 1;
            S.run();
            vector<array<int, 4>> prog;
            bool ok = S.emit(prog);
            if (!ok) fprintf(stderr, "%s run %d emit failed (%zu nodes)\n", id.c_str(), r, S.N.size());
            if (ok && (!have || prog.size() < best.size())) { best = prog; have = true; }
            if (getenv("POOLC_STATS")) fprintf(stderr, "STAT %s run %d prog %zu nodes %zu free %ld helper2 %ld helper1 %ld two %ld build %ld\n", id.c_str(), r, prog.size(), S.N.size(), S.ph[4], S.ph[0], S.ph[1], S.ph[2], S.ph[3]);
            double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
            if (ms > maxms) break;
        }
        printf("{\"id\":\"%s\",\"program\":[", id.c_str());
        for (size_t i = 0; i < best.size(); i++) printf("%s[\"%c\",%d,%d,%d]", i ? "," : "", "+-*/"[best[i][0]], best[i][1], best[i][2], best[i][3]);
        printf("]}\n"); fflush(stdout);
    }
}
"""
LNS_CPP = r"""// lns.cpp: value-DAG large-neighbourhood search for Elf Calculator programs (our own code).
// Build: clang++ -std=c++17 -O3 -march=native -o lns lns.cpp   (g++ works too)
// Input (stdin), one block per puzzle:
//   P <id> <k> s1..sk <m> t1..tm <limit> <regs> <n>
//   then n lines: <op> <i> <j> <d>      (op is one of + - * /)
// Output (stdout), one block per improved puzzle:
//   R <id> <n_old> <n_new>
//   then n_new lines: <op> <i> <j> <d>
// Options: --time T (seconds per puzzle), --seed S, --deep D (0: depth<=3, 1: + streamed depth 4),
//          --eq P (probability of accepting equal-cost moves), --K k (pool size for the depth-4 stream)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
typedef unsigned long long u64;
typedef __int128 i128;

static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
static mt19937_64 rng(12345);

// ---------------- hash table: u64 key (>0) -> int ----------------
struct HT {
    vector<u64> k; vector<int> v; u64 mask = 0; size_t cnt = 0;
    void init(size_t n) {
        size_t cap = 16; while (cap < n * 2 + 16) cap <<= 1;
        if (k.size() != cap) { k.assign(cap, 0); v.assign(cap, -1); } else { fill(k.begin(), k.end(), 0); }
        mask = cap - 1; cnt = 0;
    }
    static inline u64 h(u64 x) { x ^= x >> 31; x *= 0x9e3779b97f4a7c15ULL; x ^= x >> 29; return x; }
    inline int get(u64 key) const {
        u64 i = h(key) & mask;
        while (true) { u64 kk = k[i]; if (kk == key) return v[i]; if (kk == 0) return -1; i = (i + 1) & mask; }
    }
    inline bool put(u64 key, int val) {  // insert if absent
        u64 i = h(key) & mask;
        while (true) {
            u64 kk = k[i];
            if (kk == key) return false;
            if (kk == 0) { k[i] = key; v[i] = val; cnt++; return true; }
            i = (i + 1) & mask;
        }
    }
};

// ops: 1 '+', 2 '-', 3 '*', 4 '/'
static const char OPC[5] = {'?', '+', '-', '*', '/'};
static inline bool apply_op(int op, u64 a, u64 b, u64 L, u64& r) {
    switch (op) {
        case 1: r = a + b; return r <= L;
        case 2: if (a <= b) return false; r = a - b; return true;
        case 3: { i128 p = (i128)a * b; if (p > (i128)L) return false; r = (u64)p; return true; }
        case 4: if (b == 0 || a % b) return false; r = a / b; return r >= 1;
    }
    return false;
}

struct Step { int op; u64 a, b, r; };  // r = a op b (values)

// inverse candidates: T = w op x (side 0) or T = x op w (side 1)
struct Inv { u64 w; int op; int side; };
static inline int inverses(u64 T, u64 x, u64 L, Inv* out) {
    int n = 0;
    if (T > x) out[n++] = {T - x, 1, 0};
    if (x <= L - T) out[n++] = {T + x, 2, 0};
    if (x > T) out[n++] = {x - T, 2, 1};
    if (x > 1 && T % x == 0) out[n++] = {T / x, 3, 0};
    if (x > 1) { i128 p = (i128)T * x; if (p <= (i128)L) out[n++] = {(u64)p, 4, 0}; }
    if (x > T && x % T == 0) out[n++] = {x / T, 4, 1};
    return n;
}
static inline Step mk(const Inv& iv, u64 x, u64 T) {
    if (iv.side == 0) return {iv.op, iv.w, x, T};
    return {iv.op, x, iv.w, T};
}

// ---------------- searcher over a value pool ----------------
struct Searcher {
    u64 L = 0;
    vector<u64> pool; HT poolH;
    vector<u64> f1v; vector<int> f1op, f1a, f1b; HT f1H;
    HT needH; vector<u64> needT; vector<Step> needS1, needS2; vector<int> needKind;  // for depth-4
    int K4 = 40; bool deep = false;

    void setPool(const vector<u64>& p, u64 lim) {
        L = lim; pool = p;
        poolH.init(pool.size());
        for (size_t i = 0; i < pool.size(); i++) poolH.put(pool[i], (int)i);
        buildF1();
    }
    void addF1(u64 r, int op, int a, int b) {
        if (poolH.get(r) >= 0) return;
        if (f1H.put(r, (int)f1v.size())) { f1v.push_back(r); f1op.push_back(op); f1a.push_back(a); f1b.push_back(b); }
    }
    void buildF1() {
        size_t n = pool.size();
        f1v.clear(); f1op.clear(); f1a.clear(); f1b.clear();
        f1H.init(n * n * 2 + 64);
        for (size_t i = 0; i < n; i++) for (size_t j = i; j < n; j++) {
            u64 a = pool[i], b = pool[j]; int ia = i, ib = j;
            if (a > b) { swap(a, b); swap(ia, ib); }
            u64 r;
            if (apply_op(1, a, b, L, r)) addF1(r, 1, ia, ib);
            if (apply_op(3, a, b, L, r)) addF1(r, 3, ia, ib);
            if (b > a) addF1(b - a, 2, ib, ia);
            if (b % a == 0) addF1(b / a, 4, ib, ia);
        }
    }
    // append a new value v (built earlier in this move) to the pool
    void extendPool(u64 v) {
        if (poolH.get(v) >= 0) return;
        int iv = pool.size(); pool.push_back(v); poolH.put(v, iv);
        // rehash if needed
        if (poolH.cnt * 2 + 16 > poolH.k.size()) { poolH.init(pool.size()); for (size_t i = 0; i < pool.size(); i++) poolH.put(pool[i], i); }
        // a value that was in F1 is now in the pool; leave its F1 entry (harmless: cost 1 > 0, we check pool first)
        size_t need = f1v.size() + pool.size() * 4 + 16;
        if (need * 2 > f1H.k.size()) { f1H.init(need * 2); for (size_t i = 0; i < f1v.size(); i++) f1H.put(f1v[i], i); }
        for (int j = 0; j <= iv; j++) {
            u64 a = pool[j], b = v; int ia = j, ib = iv;
            if (a > b) { swap(a, b); swap(ia, ib); }
            u64 r;
            if (apply_op(1, a, b, L, r)) addF1(r, 1, ia, ib);
            if (apply_op(3, a, b, L, r)) addF1(r, 3, ia, ib);
            if (b > a) addF1(b - a, 2, ib, ia);
            if (b % a == 0) addF1(b / a, 4, ib, ia);
        }
    }
    Step f1step(int idx) const { return {f1op[idx], pool[f1a[idx]], pool[f1b[idx]], f1v[idx]}; }
    inline bool inPool(u64 x) const { return poolH.get(x) >= 0; }
    inline int inF1(u64 x) const { return f1H.get(x); }

    // cheapest derivation of T with cost <= maxc (cost = number of new instructions). returns cost or -1.
    int find(u64 T, int maxc, vector<Step>& out) {
        out.clear();
        if (inPool(T)) return 0;
        if (maxc < 1) return -1;
        int id = inF1(T);
        if (id >= 0) { out.push_back(f1step(id)); return 1; }
        if (maxc < 2) return -1;
        Inv iv[6], iv2[6];
        size_t n = pool.size();
        // cost 2: T = u op x, u in F1
        for (size_t i = 0; i < n; i++) {
            u64 x = pool[i]; int c = inverses(T, x, L, iv);
            for (int q = 0; q < c; q++) {
                int u = inF1(iv[q].w);
                if (u >= 0) { out.push_back(f1step(u)); out.push_back(mk(iv[q], x, T)); return 2; }
            }
        }
        if (T % 2 == 0) { int u = inF1(T / 2); if (u >= 0) { out.push_back(f1step(u)); out.push_back({1, T / 2, T / 2, T}); return 2; } }
        { u64 s = (u64)sqrtl((long double)T); while (s * s > T) s--; while ((s + 1) * (s + 1) <= T) s++;
          if (s * s == T) { int u = inF1(s); if (u >= 0) { out.push_back(f1step(u)); out.push_back({3, s, s, T}); return 2; } } }
        if (maxc < 3) return -1;
        // cost 3a: tree T = u1 op u2 (both in F1)
        for (size_t a = 0; a < f1v.size(); a++) {
            u64 x = f1v[a]; if (inPool(x)) continue;
            int c = inverses(T, x, L, iv);
            for (int q = 0; q < c; q++) {
                if (iv[q].w == x) continue;
                int u = inF1(iv[q].w);
                if (u >= 0 && !inPool(iv[q].w)) { out.push_back(f1step(a)); out.push_back(f1step(u)); out.push_back(mk(iv[q], x, T)); return 3; }
            }
        }
        // cost 3b: chain T = (u op y) op x, u in F1
        for (size_t i = 0; i < n; i++) {
            u64 x = pool[i]; int c = inverses(T, x, L, iv);
            for (int q = 0; q < c; q++) {
                u64 w1 = iv[q].w; if (inPool(w1)) continue;
                for (size_t j = 0; j < n; j++) {
                    u64 y = pool[j]; int c2 = inverses(w1, y, L, iv2);
                    for (int q2 = 0; q2 < c2; q2++) {
                        int u = inF1(iv2[q2].w);
                        if (u >= 0 && !inPool(iv2[q2].w)) {
                            out.push_back(f1step(u)); out.push_back(mk(iv2[q2], y, w1)); out.push_back(mk(iv[q], x, T)); return 3;
                        }
                    }
                }
                // w1 = u + u or u * u
                if (w1 % 2 == 0) { int u = inF1(w1 / 2); if (u >= 0 && !inPool(w1 / 2)) { out.push_back(f1step(u)); out.push_back({1, w1 / 2, w1 / 2, w1}); out.push_back(mk(iv[q], x, T)); return 3; } }
            }
        }
        if (maxc < 4 || !deep) return -1;
        return find4(T, out);
    }

    // depth 4 by streaming F2 = F1 op pool[0..K) against a hash of needed values:
    //   kind 0: need = inv(T, u), u in F1           -> T = w op u      (w in F2, u in F1)
    //   kind 1: need = inv(inv(T, x), y), x,y pool  -> T = ((w op y) op x)
    int find4(u64 T, vector<Step>& out) {
        Inv iv[6], iv2[6];
        size_t n = pool.size();
        needT.clear(); needS1.clear(); needS2.clear(); needKind.clear();
        needH.init(f1v.size() * 3 + n * K4 * 12 + 64);
        for (size_t a = 0; a < f1v.size(); a++) {
            u64 x = f1v[a]; if (inPool(x)) continue;
            int c = inverses(T, x, L, iv);
            for (int q = 0; q < c; q++) {
                u64 w = iv[q].w; if (inPool(w) || inF1(w) >= 0) continue;
                if (needH.put(w, needT.size())) { needT.push_back(w); needS1.push_back(f1step(a)); needS2.push_back(mk(iv[q], x, T)); needKind.push_back(0); }
            }
        }
        for (size_t i = 0; i < n; i++) {
            u64 x = pool[i]; int c = inverses(T, x, L, iv);
            for (int q = 0; q < c; q++) {
                u64 w1 = iv[q].w; if (inPool(w1) || inF1(w1) >= 0) continue;
                for (size_t j = 0; j < min(n, (size_t)K4); j++) {
                    u64 y = pool[j]; int c2 = inverses(w1, y, L, iv2);
                    for (int q2 = 0; q2 < c2; q2++) {
                        u64 w = iv2[q2].w; if (inPool(w) || inF1(w) >= 0) continue;
                        if (needH.put(w, needT.size())) { needT.push_back(w); needS1.push_back(mk(iv2[q2], y, w1)); needS2.push_back(mk(iv[q], x, T)); needKind.push_back(1); }
                    }
                }
            }
        }
        // stream F2 = u op y, u in F1, y in first K pool entries (pool is sorted by usefulness by the caller)
        size_t K = min(n, (size_t)K4);
        for (size_t a = 0; a < f1v.size(); a++) {
            u64 u = f1v[a];
            for (size_t j = 0; j < K; j++) {
                u64 y = pool[j]; u64 r;
                for (int op = 1; op <= 4; op++) {
                    for (int side = 0; side < 2; side++) {
                        if (side == 1 && (op == 1 || op == 3)) continue;
                        bool ok = side == 0 ? apply_op(op, u, y, L, r) : apply_op(op, y, u, L, r);
                        if (!ok) continue;
                        int id = needH.get(r);
                        if (id < 0) continue;
                        // check that the needed partner does not collide with the F1 value itself
                        Step s0 = f1step(a);
                        Step s1 = side == 0 ? Step{op, u, y, r} : Step{op, y, u, r};
                        out.clear(); out.push_back(s0); out.push_back(s1);
                        if (needKind[id] == 0) {
                            // needS1 is the F1 partner step; needS2 makes T from r and partner
                            out.push_back(needS1[id]); out.push_back(needS2[id]);
                        } else {
                            out.push_back(needS1[id]); out.push_back(needS2[id]);
                        }
                        return 4;
                    }
                }
            }
        }
        out.clear();
        return -1;
    }
};

// ---------------- the value DAG ----------------
struct Node { u64 v; int op; int a, b; double pos; };  // op 0 = start value
struct Puzzle { string id; vector<u64> start, targets; u64 L; int regs; vector<array<int, 4>> prog; };

struct Dag {
    const Puzzle* P = nullptr;
    vector<Node> N;     // topological order; starts first
    int ks = 0;
    unordered_map<u64, int> idx;
    void reindex() { idx.clear(); for (int i = 0; i < (int)N.size(); i++) idx[N[i].v] = i; }
    int count() const { return (int)N.size() - ks; }

    bool fromProgram(const Puzzle& p) {
        P = &p; N.clear(); ks = p.start.size();
        vector<int> reg(p.regs, -1);
        unordered_map<u64, int> m;
        for (int k = 0; k < ks; k++) {
            if (m.count(p.start[k])) { reg[k] = m[p.start[k]]; continue; }
            N.push_back({p.start[k], 0, -1, -1, -1.0 + k * 1e-3}); m[p.start[k]] = N.size() - 1; reg[k] = N.size() - 1;
        }
        ks = N.size();
        for (size_t t = 0; t < p.prog.size(); t++) {
            auto& in = p.prog[t]; int op = 0;
            switch (in[0]) { case '+': op = 1; break; case '-': op = 2; break; case '*': op = 3; break; case '/': op = 4; break; }
            int a = reg[in[1]], b = reg[in[2]]; if (a < 0 || b < 0) return false;
            u64 r; if (!apply_op(op, N[a].v, N[b].v, p.L, r)) return false;
            auto it = m.find(r);
            if (it != m.end()) { reg[in[3]] = it->second; continue; }
            N.push_back({r, op, a, b, (double)t}); m[r] = N.size() - 1; reg[in[3]] = N.size() - 1;
        }
        clean();
        return true;
    }
    // keep target nodes + ancestors (starts always kept), keep order
    void clean() {
        int n = N.size(); vector<char> keep(n, 0);
        unordered_map<u64, int> m; for (int i = 0; i < n; i++) m[N[i].v] = i;
        vector<int> st;
        for (u64 t : P->targets) { auto it = m.find(t); if (it != m.end()) st.push_back(it->second); }
        while (!st.empty()) { int x = st.back(); st.pop_back(); if (keep[x]) continue; keep[x] = 1; if (N[x].op) { st.push_back(N[x].a); st.push_back(N[x].b); } }
        for (int i = 0; i < ks; i++) keep[i] = 1;
        vector<int> rem(n, -1); vector<Node> M;
        for (int i = 0; i < n; i++) if (keep[i]) { rem[i] = M.size(); M.push_back(N[i]); }
        for (auto& x : M) if (x.op) { x.a = rem[x.a]; x.b = rem[x.b]; }
        N.swap(M); reindex();
    }
    bool covers() const {
        for (u64 t : P->targets) if (!idx.count(t)) return false;
        return true;
    }
    // max register pressure of the current order (live values at each instruction, +1 for the result)
    int pressure() const {
        int n = N.size(); vector<int> last(n, -1);
        for (int i = 0; i < n; i++) if (N[i].op) { last[N[i].a] = max(last[N[i].a], i); last[N[i].b] = max(last[N[i].b], i); }
        vector<int> lastAt(n, 0);
        for (int i = 0; i < n; i++) if (last[i] > i) lastAt[last[i]]++;
        int cur = 0;
        for (int i = 0; i < n; i++) if (N[i].op == 0 && last[i] > i) cur++;
        int mx = cur;
        for (int i = 0; i < n; i++) {
            if (N[i].op == 0) continue;
            int need = cur - lastAt[i] + 1;
            mx = max(mx, need);
            cur -= lastAt[i];
            if (last[i] > i) cur++;
        }
        return mx;
    }
    // topological re-sort by pos (stable), then greedy list scheduling if pressure too high
    void topo() {
        int n = N.size(); vector<vector<int>> us(n); vector<int> indeg(n, 0);
        for (int i = 0; i < n; i++) if (N[i].op) { us[N[i].a].push_back(i); indeg[i]++; if (N[i].b != N[i].a) { us[N[i].b].push_back(i); indeg[i]++; } }
        priority_queue<pair<double, int>, vector<pair<double, int>>, greater<pair<double, int>>> pq;
        for (int i = 0; i < n; i++) if (!indeg[i]) pq.push({N[i].op ? N[i].pos : -1e9 + i, i});
        vector<int> ord;
        while (!pq.empty()) { int x = pq.top().second; pq.pop(); ord.push_back(x); for (int y : us[x]) if (--indeg[y] == 0) pq.push({N[y].pos, y}); }
        permute(ord);
    }
    void permute(const vector<int>& ord) {
        int n = N.size(); vector<int> rem(n); for (int i = 0; i < n; i++) rem[ord[i]] = i;
        vector<Node> M(n); for (int i = 0; i < n; i++) { M[i] = N[ord[i]]; M[i].pos = i; }
        for (auto& x : M) if (x.op) { x.a = rem[x.a]; x.b = rem[x.b]; }
        // starts must stay first in original order
        N.swap(M); reindex();
    }
    void listSchedule() {
        int n = N.size(); vector<vector<int>> us(n); vector<int> indeg(n, 0), remUses(n, 0);
        for (int i = 0; i < n; i++) if (N[i].op) {
            us[N[i].a].push_back(i); indeg[i]++; remUses[N[i].a]++;
            if (N[i].b != N[i].a) { us[N[i].b].push_back(i); indeg[i]++; remUses[N[i].b]++; }
        }
        vector<int> ord; vector<char> ready(n, 0), done(n, 0);
        for (int i = 0; i < ks; i++) { ord.push_back(i); done[i] = 1; }
        for (int i = 0; i < ks; i++) for (int y : us[i]) if (--indeg[y] == 0) ready[y] = 1;
        for (int step = ks; step < n; step++) {
            int best = -1; double bs = 1e18;
            for (int i = ks; i < n; i++) if (ready[i] && !done[i]) {
                int fr = 0;
                if (remUses[N[i].a] == 1) fr++;
                if (N[i].b != N[i].a && remUses[N[i].b] == 1) fr++;
                double s = (us[i].empty() ? 0 : 1) - fr + 1e-6 * N[i].pos;
                if (s < bs) { bs = s; best = i; }
            }
            if (best < 0) break;
            done[best] = 1; ready[best] = 0; ord.push_back(best);
            remUses[N[best].a]--; if (N[best].b != N[best].a) remUses[N[best].b]--;
            for (int y : us[best]) if (--indeg[y] == 0) ready[y] = 1;
        }
        if ((int)ord.size() == n) permute(ord);
    }
    void listScheduleRand(uint64_t sd, int mode) {
        int n = N.size(); vector<vector<int>> us(n); vector<int> indeg(n, 0), remUses(n, 0);
        for (int i = 0; i < n; i++) if (N[i].op) {
            us[N[i].a].push_back(i); indeg[i]++; remUses[N[i].a]++;
            if (N[i].b != N[i].a) { us[N[i].b].push_back(i); indeg[i]++; remUses[N[i].b]++; }
        }
        mt19937_64 rr(sd);
        vector<int> ord; ord.reserve(n); vector<char> ready(n, 0), done(n, 0);
        for (int i = 0; i < ks; i++) { ord.push_back(i); done[i] = 1; }
        for (int i = 0; i < ks; i++) for (int y : us[i]) if (--indeg[y] == 0) ready[y] = 1;
        for (int step = ks; step < n; step++) {
            int best = -1; double bs = 1e18;
            for (int i = ks; i < n; i++) if (ready[i] && !done[i]) {
                int fr = 0;
                if (remUses[N[i].a] == 1) fr++;
                if (N[i].b != N[i].a && remUses[N[i].b] == 1) fr++;
                int pl = us[i].empty() ? 0 : 1;
                double jit = ((double)(rr() & 0xffffULL) / 65536.0) * (mode == 0 ? 1e-4 : (mode == 1 ? 0.35 : 0.85));
                double s = (pl - fr) + jit;
                if (s < bs) { bs = s; best = i; }
            }
            if (best < 0) break;
            done[best] = 1; ready[best] = 0; ord.push_back(best);
            remUses[N[best].a]--; if (N[best].b != N[best].a) remUses[N[best].b]--;
            for (int y : us[best]) if (--indeg[y] == 0) ready[y] = 1;
        }
        if ((int)ord.size() == n) permute(ord);
    }
    bool fixPressure() {
        if (pressure() <= P->regs) return true;
        Dag c = *this; c.listSchedule();
        if (c.pressure() <= P->regs) { *this = c; return true; }
        for (int t = 0; t < 48; t++) {
            Dag c2 = *this;
            c2.listScheduleRand((uint64_t)(t * 1009 + 7 + (int)N.size()), t % 3);
            if (c2.pressure() <= P->regs) { *this = c2; return true; }
        }
        return false;
    }
    // emit with linear-scan register allocation
    bool emit(vector<array<int, 4>>& out) const {
        int n = N.size(); vector<int> last(n, -1);
        for (int i = 0; i < n; i++) if (N[i].op) { last[N[i].a] = max(last[N[i].a], i); last[N[i].b] = max(last[N[i].b], i); }
        vector<int> reg(n, -1); vector<int> occ(P->regs, -1);
        // start values sit in registers 0..k-1 by original position
        for (int k = 0; k < (int)P->start.size(); k++) {
            int id = idx.at(P->start[k]);
            if (reg[id] < 0) { reg[id] = k; occ[k] = id; }
        }
        for (int i = 0; i < ks; i++) if (last[i] < 0 && reg[i] >= 0) { occ[reg[i]] = -1; }
        out.clear();
        for (int i = ks; i < n; i++) {
            int a = N[i].a, b = N[i].b; int ra = reg[a], rb = reg[b];
            if (ra < 0 || rb < 0 || occ[ra] != a || occ[rb] != b) return false;
            if (last[a] == i) occ[ra] = -1;
            if (last[b] == i) occ[rb] = -1;
            int d = -1;
            for (int r = 0; r < P->regs; r++) if (occ[r] < 0) { d = r; break; }
            if (d < 0) return false;
            out.push_back({OPC[N[i].op], ra, rb, d});
            reg[i] = d; occ[d] = i;
            if (last[i] <= i) occ[d] = -1;
        }
        return true;
    }
};

// ---------------- LNS ----------------
struct LNS {
    const Puzzle& P; Dag G; Searcher S; double eqProb = 0.0; int deep = 0; bool deepNow = false;
    long long rejP = 0, rejB = 0, helperAcc = 0;
    long long evals = 0, accepts = 0;
    LNS(const Puzzle& p) : P(p) {}

    // apply: keep nodes not in R (by mask), add new steps; return new dag (unchecked)
    bool build(const vector<char>& inR, const vector<Step>& steps, const vector<double>& stepPos, Dag& out) {
        out.P = &P; out.ks = G.ks; out.N.clear();
        unordered_map<u64, int> m;
        int n = G.N.size();
        // nodes kept, operands resolved by value later
        struct Tmp { u64 v; int op; u64 a, b; double pos; };
        vector<Tmp> all;
        for (int i = 0; i < n; i++) if (!inR[i]) {
            auto& x = G.N[i];
            all.push_back({x.v, x.op, x.op ? G.N[x.a].v : 0, x.op ? G.N[x.b].v : 0, x.op ? x.pos : -1e9 + i});
        }
        for (size_t s = 0; s < steps.size(); s++) all.push_back({steps[s].r, steps[s].op, steps[s].a, steps[s].b, stepPos[s]});
        // starts first (they are kept), then others; dedupe by value
        for (auto& t : all) {
            if (m.count(t.v)) continue;
            m[t.v] = out.N.size(); out.N.push_back({t.v, t.op, -1, -1, t.pos});
        }
        // second pass: operands
        unordered_map<u64, const Tmp*> def;
        for (auto& t : all) if (!def.count(t.v)) def[t.v] = &t;
        for (auto& x : out.N) {
            if (!x.op) continue;
            const Tmp* t = def[x.v];
            auto ia = m.find(t->a), ib = m.find(t->b);
            if (ia == m.end() || ib == m.end()) return false;
            x.a = ia->second; x.b = ib->second;
        }
        // topological sort (detect cycles)
        int nn = out.N.size(); vector<vector<int>> us(nn); vector<int> indeg(nn, 0);
        for (int i = 0; i < nn; i++) if (out.N[i].op) { us[out.N[i].a].push_back(i); indeg[i]++; if (out.N[i].b != out.N[i].a) { us[out.N[i].b].push_back(i); indeg[i]++; } }
        priority_queue<pair<double, int>, vector<pair<double, int>>, greater<pair<double, int>>> pq;
        for (int i = 0; i < nn; i++) if (!indeg[i]) pq.push({out.N[i].op ? out.N[i].pos : -1e9 + i, i});
        vector<int> ord;
        while (!pq.empty()) { int x = pq.top().second; pq.pop(); ord.push_back(x); for (int y : us[x]) if (--indeg[y] == 0) pq.push({out.N[y].pos, y}); }
        if ((int)ord.size() != nn) return false;
        // starts must come first: they have no operands and pos -1e9, so they do
        out.permute(ord);
        out.clean();
        return out.covers();
    }

    // structures for the current dag
    int n = 0, nt = 0;
    vector<u64> ownMask;      // bitmask of targets depending on node
    vector<int> tnode;        // target index -> node
    vector<vector<int>> users;
    vector<int> idom; vector<int> domSize;
    vector<int> useCount;

    void analyse() {
        n = G.N.size();
        users.assign(n, {}); useCount.assign(n, 0);
        for (int i = 0; i < n; i++) if (G.N[i].op) { users[G.N[i].a].push_back(i); if (G.N[i].b != G.N[i].a) users[G.N[i].b].push_back(i); useCount[G.N[i].a]++; useCount[G.N[i].b]++; }
        tnode.clear();
        vector<char> isT(n, 0);
        for (u64 t : P.targets) { int id = G.idx.at(t); if (G.N[id].op && !isT[id]) { isT[id] = 1; tnode.push_back(id); } }
        nt = tnode.size();
        ownMask.assign(n, 0);
        for (int k = 0; k < nt; k++) ownMask[tnode[k]] |= 1ULL << k;
        for (int i = n - 1; i >= 0; i--) if (G.N[i].op) { ownMask[G.N[i].a] |= ownMask[i]; ownMask[G.N[i].b] |= ownMask[i]; }
        // dominators of the reversed dag (root -> target nodes -> operands)
        const int ROOT = n; idom.assign(n, -2); vector<int> depth(n + 1, 0);
        auto lca = [&](int a, int b) {
            while (a != b) {
                if (a == ROOT || b == ROOT) return ROOT;
                if (depth[a] < depth[b]) swap(a, b);
                a = idom[a];
            }
            return a;
        };
        for (int x = n - 1; x >= 0; x--) {
            int d = -2;
            if (isT[x]) d = ROOT;
            for (int u : users[x]) { if (idom[u] == -2) continue; d = (d == -2) ? u : lca(d, u); }
            if (d == -2) continue;
            idom[x] = d; depth[x] = (d == ROOT) ? 1 : depth[d] + 1;
        }
        domSize.assign(n, 0);
        for (int x = 0; x < n; x++) {
            if (!G.N[x].op || idom[x] == -2) continue;
            int y = x;
            while (y != ROOT && y >= 0) { domSize[y]++; y = idom[y]; }
        }
    }
    bool dominated(int x, int v) const {  // is x in the dominator subtree of v
        int y = x;
        while (y >= 0 && y != n) { if (y == v) return true; y = idom[y]; }
        return false;
    }

    // pool ordering: most used values first (used by the depth-4 stream)
    vector<u64> makePool(const vector<char>& excl) {
        vector<pair<int, int>> v;
        for (int i = 0; i < n; i++) if (!excl[i]) v.push_back({-(useCount[i] * 4 + (G.N[i].op ? 0 : 8) + (G.N[i].v < (1ULL << 20) ? 2 : 0)), i});
        sort(v.begin(), v.end());
        vector<u64> p; for (auto& x : v) p.push_back(G.N[x.second].v);
        return p;
    }

    // try to rebuild the values in Q (in order) given removal set R; budget = |R| - 1 (or |R| for equal)
    // returns new dag in out if success
    bool tryMove(const vector<char>& inR, const vector<int>& Q, int Rsize, bool allowEq, Dag& out, int& newCount) {
        evals++;
        int budget = Rsize - (allowEq ? 0 : 1);
        if (budget < (int)Q.size()) return false;
        // pool: nodes not in R, and not descendants of any Q node (Q nodes are in R; their descendants outside R use them)
        vector<char> excl = inR;
        // descendants of Q nodes cannot be operands (cycle)
        {
            vector<int> st(Q.begin(), Q.end());
            while (!st.empty()) { int x = st.back(); st.pop_back(); for (int u : users[x]) if (!excl[u]) { excl[u] = 1; st.push_back(u); } }
        }
        vector<u64> pool = makePool(excl);
        S.deep = deepNow; S.setPool(pool, P.L);
        vector<Step> steps, part; vector<double> pos;
        int used = 0;
        for (size_t qi = 0; qi < Q.size(); qi++) {
            int q = Q[qi];
            int left = Q.size() - qi - 1;
            int c = S.find(G.N[q].v, budget - used - left, part);
            if (c < 0) return false;
            double p0 = G.N[q].pos;
            for (size_t s = 0; s < part.size(); s++) {
                steps.push_back(part[s]); pos.push_back(p0 - 0.5 + 0.4 * (s + 1) / (part.size() + 1));
                if (s + 1 < part.size() || qi + 1 < Q.size()) S.extendPool(part[s].r);
            }
            if (qi + 1 < Q.size() && !part.empty()) S.extendPool(G.N[q].v);
            used += c;
        }
        if (!build(inR, steps, pos, out)) { rejB++; return false; }
        newCount = out.count();
        if (newCount > G.count() || (newCount == G.count() && !allowEq)) return false;
        if (!out.fixPressure()) { rejP++; return false; }
        return true;
    }


    // move: insert one shared helper h (one op over the pool) that lets >= 2 targets be rebuilt cheaply
    struct HC { int t; int cost; Step s1, s2; };
    bool helperMove(double deadline) {
        evals++;
        // private sets per target
        vector<int> rsT(nt, 0);
        vector<char> none(n, 0);
        for (int x = G.ks; x < n; x++) { u64 m = ownMask[x]; if (m && (m & (m - 1)) == 0) rsT[__builtin_ctzll(m)]++; }
        vector<u64> pool = makePool(none);
        S.deep = false; S.setPool(pool, P.L);
        unordered_map<u64, vector<HC>> cand;
        Inv iv[6], iv2[6];
        size_t np = S.pool.size(), K = min(np, (size_t)S.K4);
        for (int k = 0; k < nt; k++) {
            if (rsT[k] < 2) continue;
            if (now() > deadline) return false;
            int t = tnode[k]; u64 T = G.N[t].v; u64 bit = 1ULL << k;
            int hits = 0;
            for (size_t i = 0; i < np && hits < 4000; i++) {
                u64 x = S.pool[i]; int xi = G.idx.at(x); if (ownMask[xi] == bit) continue;
                int c = inverses(T, x, P.L, iv);
                for (int q = 0; q < c; q++) {
                    u64 w1 = iv[q].w; if (S.inPool(w1)) continue;
                    int u = S.inF1(w1);
                    if (u >= 0) { cand[w1].push_back({k, 1, mk(iv[q], x, T), {0, 0, 0, 0}}); hits++; continue; }
                    if (rsT[k] < 3) continue;
                    for (size_t j = 0; j < K; j++) {
                        u64 y = S.pool[j]; int yi = G.idx.at(y); if (ownMask[yi] == bit) continue;
                        int c2 = inverses(w1, y, P.L, iv2);
                        for (int q2 = 0; q2 < c2; q2++) {
                            u64 h = iv2[q2].w; if (S.inPool(h)) continue;
                            if (S.inF1(h) >= 0) { cand[h].push_back({k, 2, mk(iv2[q2], y, w1), mk(iv[q], x, T)}); hits++; }
                        }
                    }
                }
            }
        }
        // score helpers
        struct Opt { int gain; u64 h; vector<HC> use; };
        vector<Opt> opts;
        for (auto& kv : cand) {
            int hid0 = S.inF1(kv.first); if (hid0 < 0) continue;
            Step hs0 = S.f1step(hid0);
            u64 pa = ownMask[G.idx.at(hs0.a)], pb = ownMask[G.idx.at(hs0.b)];
            u64 bad = 0;  // targets that privately own a parent of h
            if (pa && (pa & (pa - 1)) == 0) bad |= pa;
            if (pb && (pb & (pb - 1)) == 0) bad |= pb;
            map<int, HC> bestT;
            for (auto& c : kv.second) {
                if (bad >> c.t & 1) continue;
                auto it = bestT.find(c.t); if (it == bestT.end() || c.cost < it->second.cost) bestT[c.t] = c;
            }
            if (bestT.size() < 2) continue;
            int g = -1; vector<HC> use;
            for (auto& b : bestT) { int d = rsT[b.first] - b.second.cost; if (d > 0) { g += d; use.push_back(b.second); } }
            if (use.size() >= 2 && g > 0) opts.push_back({g, kv.first, use});
        }
        sort(opts.begin(), opts.end(), [](const Opt& a, const Opt& b) { return a.gain > b.gain; });
        if (getenv("LNSDBG")) { size_t tot = 0; for (auto& kv : cand) tot += kv.second.size(); cerr << "helper cand " << cand.size() << " hits " << tot << " opts " << opts.size() << " top " << (opts.empty() ? 0 : opts[0].gain) << "\n"; }
        for (size_t o = 0; o < opts.size() && o < 12; o++) {
            if (now() > deadline) return false;
            auto& op = opts[o];
            int hid = S.inF1(op.h); if (hid < 0) continue;
            Step hs = S.f1step(hid);
            vector<char> inR(n, 0); u64 m = 0;
            for (auto& c : op.use) m |= 1ULL << c.t;
            for (int x = G.ks; x < n; x++) { u64 om = ownMask[x]; if (om && (om & (om - 1)) == 0 && (om & m)) inR[x] = 1; }
            // the helper's parents must survive
            if (inR[G.idx.at(hs.a)] || inR[G.idx.at(hs.b)]) { if (getenv("LNSDBG")) cerr << " hpar\n"; continue; }
            vector<Step> steps{hs}; vector<double> pos{G.N[tnode[op.use[0].t]].pos - 0.7};
            for (auto& c : op.use) {
                double p0 = G.N[tnode[c.t]].pos;
                steps.push_back(c.s1); pos.push_back(p0 - 0.3);
                if (c.cost == 2) { steps.push_back(c.s2); pos.push_back(p0 - 0.2); }
            }
            Dag nd;
            if (!build(inR, steps, pos, nd)) { rejB++; continue; }
            if (getenv("LNSDBG")) cerr << " try gain " << op.gain << " use " << op.use.size() << " cnt " << nd.count() << " vs " << G.count() << "\n";
            if (nd.count() >= G.count()) continue;
            if (!nd.fixPressure()) { rejP++; continue; }
            G = nd; accepts++; helperAcc++;
            return true;
        }
        return false;
    }

    int run(double tlimit) {
        double t0 = now();
        Dag best = G; int bestCount = G.count();
        int stall = 0; int phase = 0;  // 0: depth<=3, 1: depth 4 on big neighbourhoods
        while (now() - t0 < tlimit) {
            analyse();
            deepNow = (phase == 1);
            struct Qry { vector<int> Q; u64 mask; int rs; double key; };
            vector<Qry> qs;
            int minRs = deepNow ? 5 : 2;
            bool eqRound = eqProb > 0 && stall > 0;
            for (int v = G.ks; v < n; v++) {
                if (domSize[v] < minRs && !(eqRound && !deepNow && domSize[v] >= 1)) continue;
                qs.push_back({{v}, 0, domSize[v], (double)domSize[v] + (rng() % 1000) * 1e-4});
            }
            {
                set<u64> seen;
                for (int v = G.ks; v < n; v++) {
                    u64 m = ownMask[v]; int pc = __builtin_popcountll(m);
                    if (pc < 2 || pc > 4 || seen.count(m)) continue;
                    seen.insert(m);
                    int rs = 0; for (int x = G.ks; x < n; x++) if ((ownMask[x] & ~m) == 0) rs++;
                    vector<int> Q; for (int k = 0; k < nt; k++) if (m >> k & 1) { int t = tnode[k]; if ((ownMask[t] & ~m) == 0) Q.push_back(t); }
                    if (Q.empty() || rs - (int)Q.size() < (deepNow ? 3 : 1)) continue;
                    qs.push_back({Q, m, rs, (double)rs / Q.size() + (rng() % 1000) * 1e-4});
                }
            }
            shuffle(qs.begin(), qs.end(), rng);
            stable_sort(qs.begin(), qs.end(), [](const Qry& a, const Qry& b) { return a.key > b.key; });
            bool improved = false, moved = false;
            for (auto& q : qs) {
                if (now() - t0 > tlimit) break;
                vector<char> inR(n, 0); int rs = 0;
                if (q.mask == 0) {
                    int v = q.Q[0];
                    for (int x = G.ks; x < n; x++) if (dominated(x, v)) { inR[x] = 1; rs++; }
                } else {
                    for (int x = G.ks; x < n; x++) if ((ownMask[x] & ~q.mask) == 0) { inR[x] = 1; rs++; }
                }
                bool eq = eqRound && !deepNow && (rng() % 1000) < eqProb * 1000;
                vector<int> Q = q.Q;
                int tries = Q.size() > 1 ? 2 : 1;
                for (int tr = 0; tr < tries; tr++) {
                    if (tr == 1) reverse(Q.begin(), Q.end());
                    Dag nd; int nc;
                    if (tryMove(inR, Q, rs, eq, nd, nc)) {
                        bool strict = nc < G.count();
                        G = nd; accepts++;
                        if (strict) improved = true; else moved = true;
                        break;
                    }
                }
                if (improved || moved) break;
            }
            if (G.count() < bestCount) { best = G; bestCount = G.count(); stall = 0; }
            if (!improved && !moved && phase == 0 && now() - t0 < tlimit) {
                if (helperMove(t0 + tlimit)) { improved = true; }
            }
            if (G.count() < bestCount) { best = G; bestCount = G.count(); stall = 0; }
            if (improved) { if (phase == 1) phase = 0; continue; }
            if (moved) { stall++; if (stall > 40) { G = best; if (deep && phase == 0) { phase = 1; stall = 0; } else break; } continue; }
            // nothing moved this round
            if (phase == 0 && eqProb > 0 && stall < 3) { stall++; continue; }
            G = best;
            if (deep && phase == 0) { phase = 1; stall = 0; continue; }
            break;
        }
        G = best;
        return bestCount;
    }
};

static bool readPuzzle(istream& in, Puzzle& p) {
    string tag; if (!(in >> tag)) return false;
    if (tag != "P") return false;
    int k, m; in >> p.id >> k; p.start.resize(k); for (auto& x : p.start) in >> x;
    in >> m; p.targets.resize(m); for (auto& x : p.targets) in >> x;
    int n; in >> p.L >> p.regs >> n; p.prog.resize(n);
    for (auto& x : p.prog) { string op; in >> op >> x[1] >> x[2] >> x[3]; x[0] = op[0]; }
    return true;
}

int main(int argc, char** argv) {
    double tper = 5; double eq = 0.0; int deep = 0; int K = 24; u64 seed = 1;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--time") tper = atof(argv[++i]);
        else if (a == "--eq") eq = atof(argv[++i]);
        else if (a == "--deep") deep = atoi(argv[++i]);
        else if (a == "--K") K = atoi(argv[++i]);
        else if (a == "--seed") seed = atoll(argv[++i]);
    }
    rng.seed(seed);
    ios::sync_with_stdio(false);
    Puzzle p;
    while (readPuzzle(cin, p)) {
        LNS L(p); L.eqProb = eq; L.deep = deep; L.S.K4 = K;
        double t0 = now();
        if (!L.G.fromProgram(p)) { cerr << p.id << " parse-fail\n"; continue; }
        int n0 = p.prog.size();
        int c = L.run(tper);
        vector<array<int, 4>> out;
        if (!L.G.fixPressure() || !L.G.emit(out)) { cerr << p.id << " emit-fail\n"; continue; }
        cerr << p.id << " " << n0 << " -> " << out.size() << " evals " << L.evals << " acc " << L.accepts << " help " << L.helperAcc << " rejP " << L.rejP << " rejB " << L.rejB << " t " << fixed << setprecision(1) << now() - t0 << "\n";
        if ((int)out.size() < n0) {
            cout << "R " << p.id << " " << n0 << " " << out.size() << "\n";
            for (auto& x : out) cout << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
            cout.flush();
        }
        (void)c;
    }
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

def main() -> int:
    t0 = time.perf_counter()
    puz_csv = find_puzzles_csv()
    puz_order, puz_map = [], {}
    with open(puz_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]; puz_order.append(pid)
            puz_map[pid] = (json.loads(row["starting_values"]), json.loads(row["targets"]), int(row["value_limit"]), int(row["registers"]))

    work = Path("/kaggle/working"); work.mkdir(parents=True, exist_ok=True)
    pc_cpp, pc_bin = work / "poolc.cpp", work / "poolc"
    ln_cpp, ln_bin = work / "lns.cpp", work / "lns"
    pc_cpp.write_text(POOLC_CPP, encoding="utf-8")
    ln_cpp.write_text(LNS_CPP, encoding="utf-8")
    for src, bn in ((pc_cpp, pc_bin), (ln_cpp, ln_bin)):
        rc = subprocess.run(["g++", "-O3", "-std=c++17", str(src), "-o", str(bn)], capture_output=True, text=True)
        if rc.returncode != 0:
            print(f"COMPILE ERR {src}:\n", rc.stderr, flush=True); return 1
    threads = max(1, os.cpu_count() or 4)
    print(f"Compiled poolc + lns OK in {time.perf_counter()-t0:.1f}s (threads={threads})", flush=True)

    # Stage 1: Multi-config PoolC restarts across all 1,000 puzzles in parallel
    configs = [
        ("cfg1", 10, 101, 2000, 1.0, 0.30, 0.30, 0.0, 0.6, 5.3, 0.0),
        ("cfg2", 10, 202, 2000, 2.0, 0.35, 0.35, 0.5, 0.6, 5.3, 0.5),
        ("cfg3", 10, 303, 2000, 1.5, 0.40, 0.25, 1.0, 0.5, 5.8, 1.0),
    ]
    best_prog = {}
    chunks = [[] for _ in range(threads)]
    for i, pid in enumerate(puz_order):
        chunks[i % threads].append(pid)

    def fmt_poolc(pids):
        lines = []
        for pid in pids:
            sv, tgs, vl, R = puz_map[pid]
            lines.append(f"{pid} {vl} {len(sv)} {len(tgs)} " + " ".join(map(str, sv)) + " " + " ".join(map(str, tgs)))
        return "\n".join(lines) + "\n"

    for cname, runs, seed, maxms, W, JIT, PSKIP, W2, EA, EB, HUB in configs:
        print(f"=== POOLC {cname} ===", flush=True)
        def run_pc(wid):
            pr = subprocess.run(
                [str(pc_bin), str(runs), str(seed + wid * 17), str(maxms), str(W), str(JIT), str(PSKIP), str(W2), str(EA), str(EB), str(HUB)],
                input=fmt_poolc(chunks[wid]), capture_output=True, text=True, timeout=3600,
            )
            res = []
            for line in pr.stdout.splitlines():
                if not line.startswith("{"): continue
                obj = json.loads(line)
                res.append((obj["id"], obj["program"]))
            return res
        imp = 0
        with ThreadPoolExecutor(max_workers=threads) as ex:
            futs = [ex.submit(run_pc, w) for w in range(threads)]
            for fut in as_completed(futs):
                for pid, prog in fut.result():
                    sv, tgs, vl, R = puz_map[pid]
                    if prog is not None and check_prog_valid(sv, tgs, vl, R, prog):
                        if pid not in best_prog or len(prog) < len(best_prog[pid]):
                            best_prog[pid] = prog; imp += 1
        cur_tot = sum(len(best_prog[pid]) for pid in puz_order if pid in best_prog)
        print(f"  {cname} done: covered={len(best_prog)}/1000 score={cur_tot} improved={imp} el={time.perf_counter()-t0:.1f}s", flush=True)

    # Guarantee 1000/1000 coverage (binary fallback if any rare puzzle failed emit)
    for pid in puz_order:
        if pid in best_prog: continue
        sv, tgs, vl, R = puz_map[pid]
        prog = []
        r_one = sv.index(1) if 1 in sv else 0
        if 1 not in sv: prog.append(["/", 0, 0, 0])
        r_acc = 1 if r_one == 0 else 0
        for t in sorted(set(tgs) - set(sv)):
            if t == 1: continue
            bl = t.bit_length(); init = False
            for b in range(bl - 2, -1, -1):
                if not init: prog.append(["+", r_one, r_one, r_acc]); init = True
                else: prog.append(["+", r_acc, r_acc, r_acc])
                if (t >> b) & 1: prog.append(["+", r_acc, r_one, r_acc])
        assert check_prog_valid(sv, tgs, vl, R, prog)
        best_prog[pid] = prog

    after_pc = sum(len(best_prog[pid]) for pid in puz_order)
    print(f"AFTER_POOLC_TOTAL={after_pc} el={time.perf_counter()-t0:.1f}s", flush=True)

    # Stage 2: Depth-4 streamed LNS + helperMove across all puzzles!
    def fmt_lns(pids):
        lines = []
        for pid in pids:
            sv, tgs, vl, R = puz_map[pid]; pr = best_prog[pid]
            lines.append(f"P {pid} {len(sv)} " + " ".join(map(str, sv)) + f" {len(tgs)} " + " ".join(map(str, tgs)) + f" {vl} {R} {len(pr)}")
            for op, a, b, d in pr: lines.append(f"{op} {a} {b} {d}")
        return "\n".join(lines) + "\n"

    def run_ln(wid):
        pr = subprocess.run(
            [str(ln_bin), "--time", "3.0", "--eq", "0.25", "--deep", "1", "--K", "32", "--seed", str(701 + wid * 23)],
            input=fmt_lns(chunks[wid]), capture_output=True, text=True, timeout=3600,
        )
        out = []; lines = pr.stdout.splitlines(); i = 0
        while i < len(lines):
            if lines[i].startswith("R "):
                parts = lines[i].split(); pid, nnew = parts[1], int(parts[3])
                prog = [[l.split()[0], int(l.split()[1]), int(l.split()[2]), int(l.split()[3])] for l in lines[i+1:i+1+nnew]]
                out.append((pid, prog)); i += 1 + nnew
            else:
                i += 1
        return out

    imp_lns = 0
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(run_ln, w) for w in range(threads)]
        for fut in as_completed(futs):
            for pid, prog in fut.result():
                sv, tgs, vl, R = puz_map[pid]
                if len(prog) < len(best_prog[pid]) and check_prog_valid(sv, tgs, vl, R, prog):
                    best_prog[pid] = prog; imp_lns += 1

    sub_path = work / "submission.csv"
    with open(sub_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in puz_order:
            w.writerow([pid, json.dumps(best_prog[pid], separators=(",", ":"))])

    for p in (pc_cpp, pc_bin, ln_cpp, ln_bin):
        try: p.unlink()
        except OSError: pass

    ok_n = 0; final_score = 0
    with open(sub_path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f); assert next(r) == ["id", "program"]
        for pid, raw in r:
            sv, tgs, vl, R = puz_map[pid]
            prog = json.loads(raw)
            assert check_prog_valid(sv, tgs, vl, R, prog), f"INVALID {pid}"
            assert len(raw.encode("utf-8")) <= 128 * 1024
            final_score += len(prog); ok_n += 1
    assert ok_n == len(puz_order)
    print(f"STRICT PYTHON REFEREE VALID: poolc={after_pc} final={final_score} lns_gain={after_pc-final_score} imp_lns={imp_lns} time={time.perf_counter()-t0:.1f}s", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
