#!/usr/bin/env python3
"""Round 63 (CPU): 4-island C++ SA packer v2 with EXPLICIT producer-edge mutation for scored_0051 (259->258).

Round 62 plateaued at peak=49, over48=9 across 233M iters because pick_best_way() deterministically
locked producer edges. Round 63 stores explicit wi[x] in the SA state and mutates BOTH:
  - Move A: flip producer edge wi[x] to another valid pair (a, b) with pos[a],pos[b] < pos[x]
  - Move B: relocate node x from p1 to p2 (repairing affected consumers with valid alternatives)
  - Move C: swap two nearby nodes in perm when mutually feasible
Plus periodic ruin-and-recreate kicks when stuck.
"""
import base64
import csv
import json
import subprocess
import time
from pathlib import Path

WORK = Path("/kaggle/working")
T0 = time.time()

P51_B64 = "eyJpZCI6InNjb3JlZF8wMDUxIiwibGltaXQiOjk5NTE1MjA5NDE3Mzg5NTkwMCwic3RhcnRzIjpbMTI2LDE3MTFdLCJ0YXJnZXRzIjpbMTgzNjQ4NDkxMDg1MzgxNTY1LDE5NzA5MzgwODMzMzU4MjczNCwyMjA2NjIyNTY0NjcyMzE3NTMsMjI2MjY1OTEzMTU2NjExMzU1LDI1MDA3NTMyNzQ4NjA5NzU5MSwyNjg2NzYwODEzODE5MDQ4NDksMzQzNjQ0NDcyOTM5NjA5ODIzLDM4Mzg5MzI3NDE3NzY5MjI1Miw0NDY3NDM1OTY1NDU1MDE5NTQsNDUzNjc2MjQ2NzQ1NzQyOTc5LDQ1NDA5MTUxODM3OTUyMTI1OCw1MTU4NDA4NjA0MjE2MzU1ODksNTU2MTMwNjY3NTk3ODA5NDY2LDU3MTYyMzI0MzY5Mjg3MTc0Miw1ODIwOTAwMzU5NTQ1NTcxODEsNjExMzEyNzUxODMzMzkxMzU1LDYzMDA5MTM1ODg2MjQ0MDg5Niw2Njg4NTcxOTEyMzYwNzM3MzYsNjczMjY1NDgzNzg0NjE3NzU4LDc2MjM3Njg0NzY3NTU5OTQ1Miw4MDE4MzgyMDk5NjIxNjkwNTgsODIwNzAxNTAyMDgyMzgxNDA3LDgyODQzMjE1MzY1Nzk1ODc5MCw4NDQ3ODUwNzY1MjE4MTg2NTMsODcyMjYzMTI0OTYwNDA5MjAxLDg3ODY0NTc1MTY3MjIwNjIxNSw4ODEwNTU2MjE0NjYzNzI3MDUsODg1NDU5Mjk3NzYxMTQ5MTY5LDkyMjg1NTc4NzI2NDg5MjA5NSw5MjYwMDE3NjYwMDg4NjA1MjgsOTQ2NTgzMDAzODM2Nzg1NTk1LDk4Nzg1NTgyMjQ4NzEwNzM5NF0sInByb2ciOltbIi8iLDAsMCwyXSxbIioiLDAsMCwzXSxbIisiLDEsMyw0XSxbIisiLDIsMyw1XSxbIisiLDIsMiw2XSxbIisiLDYsNiw3XSxbIioiLDcsNyw4XSxbIisiLDgsMCw5XSxbIioiLDgsOCwxMF0sWyIqIiwwLDksMTFdLFsiLSIsMTAsMiwyXSxbIisiLDgsMTAsMTJdLFsiLSIsMywxMiwxM10sWyItIiw0LDcsMTRdLFsiKiIsNiwxNCwxNV0sWyIqIiw1LDE0LDE2XSxbIi0iLDExLDUsMTddLFsiKyIsMCw1LDE4XSxbIi0iLDExLDAsMTldLFsiKyIsMiwxMCwyMF0sWyItIiwxNSwyLDIxXSxbIioiLDEsMTUsMjJdLFsiKyIsMTgsMTEsMThdLFsiKyIsMTMsMTEsMjNdLFsiKiIsMjAsMTQsMjRdLFsiKyIsMTAsMTksMjVdLFsiLSIsMjEsMTgsMjFdLFsiKyIsMTQsMTEsMTFdLFsiKiIsNCwxOCwyNl0sWyItIiwxMSwyMSwyN10sWyIrIiwyNSwyNywyOF0sWyIqIiwxMCwxMCwyOV0sWyIqIiwyMCwyOSwzMF0sWyIqIiwxMSwyOCwxMV0sWyIrIiwxMiwyMiwzMV0sWyIqIiw3LDI4LDMyXSxbIioiLDEwLDMxLDMzXSxbIisiLDIxLDE2LDM0XSxbIisiLDE4LDI5LDM1XSxbIisiLDMwLDM0LDM2XSxbIioiLDE3LDI5LDM3XSxbIisiLDMxLDM3LDM4XSxbIi0iLDExLDcsMzldLFsiKiIsMzIsMzEsMzFdLFsiKiIsMzYsMzksNDBdLFsiKyIsMjEsMTcsNDFdLFsiLSIsMjQsMjgsNDJdLFsiLSIsMzksMTUsMzldLFsiLSIsMzcsMjMsNDNdLFsiKyIsNiwyOCw0NF0sWyItIiw0MiwzNSwzNV0sWyIrIiwxNywzNiwzNl0sWyItIiw0MCw0Miw0Ml0sWyIrIiwxLDE4LDQyXSxbIioiLDQ0LDQzLDQwXSxbIi0iLDMzLDM1LDM1XSxbIioiLDQyLDMzLDQ1XSxbIisiLDgsMTQsMTRdLFsiKyIsMTIsNDAsNDBdLFsiKiIsMjksNDAsNDBdLFsiLSIsMTQsMTAsMjldLFsiKiIsMTMsMzEsMzFdLFsiLSIsMjIsNCw0XSxbIioiLDYsNDMsNDNdLFsiLSIsNDAsNDIsNDJdLFsiLSIsMzMsOCw0Ml0sWyIqIiw0LDM1LDM1XSxbIisiLDI1LDQ1LDQ1XSxbIisiLDEwLDMxLDMxXSxbIioiLDMwLDQyLDEwXSxbIisiLDUsMTAsMTBdLFsiLSIsMzIsNDEsMTBdLFsiKiIsOCw0LDI1XSxbIisiLDIwLDE3LDIwXSxbIioiLDEyLDI5LDEyXSxbIi0iLDM1LDMyLDM1XSxbIisiLDI3LDM1LDM1XSxbIisiLDE4LDM3LDM3XSxbIisiLDEwLDQsMzVdLFsiLSIsMjIsMjgsNDBdLFsiKyIsMTcsMzUsMTddLFsiLSIsNCwxMCwxMF0sWyItIiwxNywxNSwxNV0sWyIrIiwzMiw0Myw0M10sWyIqIiwzNCwyNSw0XSxbIisiLDI4LDQsNF0sWyItIiw0MCwxOCwxOF0sWyIrIiwzMiwyNSw0XSxbIisiLDEyLDE4LDEyXSxbIisiLDQsNDIsNDZdLFsiKiIsMTcsNDYsMTddLFsiLSIsMTcsMTIsMTJdLFsiKiIsMiwyOSwxMl0sWyIrIiw3LDQyLDQyXSxbIi0iLDE4LDEyLDE4XSxbIi0iLDM0LDEyLDM0XSxbIi0iLDExLDMwLDExXSxbIioiLDYsNDYsNDZdLFsiLSIsNDYsMzQsNDZdLFsiKiIsMzIsNDYsNDZdLFsiKyIsMzgsMTYsMzJdLFsiKiIsMzIsMjUsMjVdLFsiKyIsMTIsMjUsMjVdLFsiKyIsMzMsMjUsMjVdLFsiLSIsMjEsNiwxMl0sWyIrIiwxMiwzLDE3XSxbIioiLDE3LDQ0LDQ3XSxbIi0iLDI1LDQ3LDI1XSxbIisiLDQ3LDMxLDMxXSxbIi0iLDQ3LDI4LDQ3XSxbIioiLDcsNDMsN10sWyIrIiwyMiwxNiwxNl0sWyItIiwyOCw5LDMxXSxbIi0iLDI4LDIsMjhdLFsiKiIsOCwzMSwzMV0sWyIrIiw4LDEyLDhdLFsiLSIsMTAsOCwxMF0sWyIqIiwyLDEwLDJdLFsiKyIsMTAsMzgsMTBdLFsiKyIsMywzNSwyNV0sWyIqIiwyNSwyLDJdLFsiLSIsMiw0MCw0MF0sWyIqIiw5LDM4LDM4XSxbIisiLDEzLDcsNDBdLFsiLSIsMTMsMSwxM10sWyIqIiwxMywyMywyXSxbIisiLDIsNywyXSxbIioiLDEwLDIsMTBdLFsiKyIsMiwzMywzM10sWyItIiw3LDI3LDddLFsiLSIsMjcsMSwyN10sWyIrIiwyNywxMCwxMF0sWyItIiwzOSwzMiwzOV0sWyItIiwyNCwyNywyN10sWyIqIiw0MSw0MSwxMF0sWyItIiwyMiwxMCwyMl0sWyItIiw0MywyNCw0M10sWyIrIiwxMCw0NywxMF0sWyIrIiwwLDUsMl0sWyItIiwxMCwyLDJdLFsiKiIsMiw3LDddLFsiKyIsNDIsNyw3XSxbIioiLDM2LDExLDM2XSxbIi0iLDM4LDM1LDQyXSxbIi0iLDMwLDI0LDI0XSxbIioiLDI0LDM4LDM4XSxbIi0iLDM4LDM1LDM1XSxbIisiLDEsNDcsMV0sWyIqIiw0Myw0Nyw0N10sWyItIiw0NywzMCw0N10sWyIqIiwxMiwyNCwyNF0sWyItIiwyNCwzLDI0XSxbIioiLDAsMywzXSxbIisiLDMsMzAsMzBdLFsiKiIsMjAsMjMsMzVdLFsiLSIsMzUsMywzXSxbIisiLDMsMzYsMzZdLFsiLSIsMjUsMjIsMjVdLFsiLyIsMyw2LDM2XSxbIi0iLDQ3LDM2LDQ3XSxbIisiLDgsMzksNDddLFsiLSIsMzYsMjAsMjBdLFsiKiIsMzcsNDcsNDddLFsiLSIsNDcsMjIsMjJdLFsiKyIsMywyMiwyMl0sWyItIiw0MywyOCwyOF0sWyIrIiw2LDEzLDZdLFsiLSIsMzEsMTMsMTNdLFsiKyIsMjEsMjEsMjJdLFsiKiIsMjIsNSw0N10sWyItIiwxNSw2LDE1XSxbIi0iLDcsNDcsN10sWyIqIiw4LDI5LDhdLFsiKyIsNDEsMzEsMzFdLFsiKyIsNDcsMzUsMzVdLFsiKyIsNDEsMzAsNDFdLFsiLSIsNDcsMTIsNDddLFsiKiIsNDcsNDIsNDJdLFsiKiIsMCwyMCwwXSxbIi0iLDIwLDQ3LDQ3XSxbIi0iLDI4LDEzLDEzXSxbIisiLDMwLDQsNF0sWyIrIiw0MSw0Myw0M10sWyItIiwxMywyNSwyMF0sWyIrIiw0MSwwLDBdLFsiKiIsNSw0Myw1XSxbIisiLDQ3LDEwLDQ3XSxbIisiLDIyLDQ0LDQxXSxbIi0iLDI2LDYsMjZdLFsiKiIsMzEsMCwzMV0sWyItIiwyNiwzLDNdLFsiKiIsMjIsMTksMTldLFsiKyIsMTcsMTksMTldLFsiKiIsNiwyOSwyMl0sWyItIiwyMCwxOCwxOF0sWyIrIiw2LDE3LDddLFsiKiIsNiw0MSw0MV0sWyIrIiwyOCw0MSw0MV0sWyIqIiwxNywyMywyM10sWyIrIiwxNSwzOSwzOV0sWyItIiwyNiw5LDI2XSxbIioiLDI5LDQ0LDQ0XSxbIioiLDM0LDQ0LDI5XSxbIi0iLDEwLDEzLDE3XSxbIisiLDM1LDI2LDZdLFsiLSIsMjAsMzAsMzBdLFsiLSIsMTEsMTUsMTFdLFsiKyIsNCw0NSw0NV0sWyIqIiwxNiw0MSwxNl0sWyIrIiwyOCw0NCw0NF0sWyIqIiwxOCw0NCw0NF0sWyItIiwzMCwxNCwxNF0sWyIrIiwyNyw0NCw0NF0sWyItIiwxNiwyNSwxNl0sWyItIiwxMSwzNCwzNF0sWyIqIiwyNiw0MCw0MF0sWyIrIiw0Myw0Niw0Nl0sWyItIiw0MiwyMiwyMl0sWyIrIiw0NiwyMiw0Nl0sWyItIiwxNywxMywxN10sWyItIiwxMSwzLDQyXSxbIioiLDIzLDM0LDM0XSxbIisiLDQyLDQyLDQyXSxbIisiLDM3LDQyLDM3XSxbIioiLDI3LDYsNl0sWyItIiwzMSwzNywzMV0sWyIrIiw0LDM3LDRdLFsiKiIsMTIsNDUsNDVdLFsiKyIsMywzNywzN10sWyIrIiw0Miw0NSw0NV0sWyIqIiwxOSwzMywzM10sWyIqIiwxLDQ3LDQ3XSxbIi0iLDE0LDIxLDFdLFsiKiIsNywzMiwzMl0sWyIqIiwxLDQsNF0sWyItIiwzNyw0MSw0MV0sWyIrIiwyMSwyMiwyMl0sWyIrIiwxMCw0LDRdLFsiLSIsNCw4LDhdLFsiLSIsMjIsNiw2XSxbIi0iLDYsMjUsMjVdLFsiKyIsMTEsMjksMjldLFsiKiIsMTcsNDEsMTddLFsiLSIsNSwxNCwxNF0sWyItIiw0NiwzMSw0Nl0sWyIrIiwzMSwzOCwzOF0sWyItIiw0MCwzNSwzNV0sWyIrIiwyLDI1LDI1XSxbIi0iLDMzLDQxLDQxXSxbIisiLDE0LDM4LDM4XSxbIi0iLDE3LDI0LDI0XSxbIisiLDE1LDI1LDI1XSxbIioiLDIzLDM5LDM5XSxbIi0iLDI0LDksOV0sWyIqIiw3LDMyLDMyXSxbIi0iLDMyLDM3LDM3XSxbIi0iLDQ3LDEzLDEzXSxbIi0iLDM5LDI4LDI4XSxbIi0iLDM0LDAsMF1dLCJsZW4iOjI1OX0="

CPP_SRC = r"""
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
using LL = __int128;

struct Way {
    char c;
    int a, b;
};

struct Op {
    char c;
    int a, b, d;
};

int A_cnt = 0, N = 0, K = 0;
ll L = 0;
vector<ll> ALL;
vector<char> IS_T;
vector<vector<Way>> WAYS;

struct State {
    vector<int> perm;
    vector<int> pos;
    vector<int> wi;       // explicit producer way index for each node x >= A_cnt
    vector<int> rem;      // consumer count for each node
    int peak_regs = 999;
    int over48 = 999;
    int excess = 999999;
    int at48 = 999;
    int at47 = 999;
    long long score = 0;
};

static inline bool eval_op(char c, ll u, ll v, ll& out) {
    if (c == '+') {
        LL z = (LL)u + v;
        if (z < 1 || z > L) return false;
        out = (ll)z; return true;
    } else if (c == '-') {
        if (u <= v) return false;
        ll z = u - v;
        if (z < 1 || z > L) return false;
        out = z; return true;
    } else if (c == '*') {
        LL z = (LL)u * v;
        if (z < 1 || z > L) return false;
        out = (ll)z; return true;
    } else {
        if (v == 0 || u % v != 0) return false;
        ll z = u / v;
        if (z < 1 || z > L) return false;
        out = z; return true;
    }
}

static void eval_metrics(State& st) {
    st.rem.assign(K, 0);
    for (int p = A_cnt; p < K; ++p) {
        int x = st.perm[p];
        const auto& w = WAYS[x][st.wi[x]];
        st.rem[w.a]++;
        if (w.b != w.a) st.rem[w.b]++;
    }
    int live = A_cnt;
    int peak = live, over48 = 0, excess = 0, at48 = 0, at47 = 0;
    for (int p = A_cnt; p < K; ++p) {
        int x = st.perm[p];
        const auto& w = WAYS[x][st.wi[x]];
        int a = w.a, b = w.b;
        st.rem[a]--;
        if (b != a) st.rem[b]--;
        int da = (st.rem[a] == 0) ? 1 : 0;
        int db = (b != a && st.rem[b] == 0) ? 1 : 0;
        int req = (da || db) ? live : (live + 1);
        if (req > peak) peak = req;
        if (req > 48) { over48++; excess += (req - 48); }
        else if (req == 48) at48++;
        else if (req == 47) at47++;
        live -= (da + db);
        if (st.rem[x] > 0) live++;
    }
    st.peak_regs = peak;
    st.over48 = over48;
    st.excess = excess;
    st.at48 = at48;
    st.at47 = at47;
    st.score = (long long)max(0, peak - 48) * 1000000LL
             + (long long)excess * 20000LL
             + (long long)over48 * 2000LL
             + (long long)at48 * 20LL
             + (long long)at47 * 2LL;
}

static bool emit_and_verify(const State& st, vector<Op>& prog) {
    vector<int> rem(K, 0);
    for (int p = A_cnt; p < K; ++p) {
        int x = st.perm[p];
        const auto& w = WAYS[x][st.wi[x]];
        rem[w.a]++;
        if (w.b != w.a) rem[w.b]++;
    }
    vector<int> val_reg(K, -1), reg_val(48, -1);
    for (int i = 0; i < A_cnt; ++i) { val_reg[i] = i; reg_val[i] = i; }
    prog.clear();
    prog.reserve(N);
    for (int p = A_cnt; p < K; ++p) {
        int x = st.perm[p];
        const auto& w = WAYS[x][st.wi[x]];
        int a = w.a, b = w.b;
        int ra = val_reg[a], rb = val_reg[b];
        if (ra < 0 || rb < 0) return false;
        rem[a]--;
        if (b != a) rem[b]--;
        int da = (rem[a] == 0) ? 1 : 0;
        int db = (b != a && rem[b] == 0) ? 1 : 0;
        int dst = -1;
        if (da) dst = ra;
        else if (db) dst = rb;
        else {
            for (int r = 0; r < 48; ++r) if (reg_val[r] < 0) { dst = r; break; }
        }
        if (dst < 0) return false;
        prog.push_back({w.c, ra, rb, dst});
        if (reg_val[dst] >= 0) { val_reg[reg_val[dst]] = -1; reg_val[dst] = -1; }
        if (da && val_reg[a] >= 0) { reg_val[val_reg[a]] = -1; val_reg[a] = -1; }
        if (db && val_reg[b] >= 0) { reg_val[val_reg[b]] = -1; val_reg[b] = -1; }
        if (rem[x] > 0) { val_reg[x] = dst; reg_val[dst] = x; }
    }
    // Exact arithmetic verification
    vector<ll> reg(48, -1);
    unordered_set<ll> seen;
    for (int i = 0; i < A_cnt; ++i) { reg[i] = ALL[i]; seen.insert(ALL[i]); }
    for (const auto& op : prog) {
        if (op.a < 0 || op.a >= 48 || op.b < 0 || op.b >= 48 || op.d < 0 || op.d >= 48) return false;
        if (reg[op.a] <= 0 || reg[op.b] <= 0) return false;
        ll z = 0;
        if (!eval_op(op.c, reg[op.a], reg[op.b], z)) return false;
        reg[op.d] = z;
        seen.insert(z);
    }
    for (int i = 0; i < K; ++i) if (IS_T[i] && !seen.count(ALL[i])) return false;
    return (int)prog.size() == N;
}

static atomic<bool> GLOBAL_SOLVED(false);
static mutex SOL_MTX;
static vector<Op> GLOBAL_PROG;
static int GLOBAL_BEST_PEAK = 999;
static int GLOBAL_BEST_OVER = 999;

static void worker_sa(int wid, const State& init_st, double sec_lim, uint64_t seed) {
    mt19937_64 rng(seed);
    uniform_real_distribution<double> u01(0.0, 1.0);
    auto t0 = chrono::steady_clock::now();
    auto sec = [&] { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };

    vector<int> multi_nodes;
    for (int x = A_cnt; x < K; ++x) if (WAYS[x].size() > 1) multi_nodes.push_back(x);

    State cur = init_st;
    State best = cur;
    State cand = cur;

    double t_start = (wid == 0 ? 50.0 : (wid == 1 ? 150.0 : (wid == 2 ? 400.0 : 900.0)));
    double t_end = 1.0;
    long long iters = 0, accepts = 0, edge_acc = 0, move_acc = 0, kicks = 0;
    long long last_improve_it = 0;

    vector<int> valid_ws;
    valid_ws.reserve(64);
    vector<pair<int,int>> repairs;
    repairs.reserve(16);

    while (!GLOBAL_SOLVED.load(memory_order_relaxed)) {
        iters++;
        if ((iters & 1023) == 0) {
            double el = sec();
            if (el >= sec_lim) break;
            if ((iters & 65535) == 0) {
                fprintf(stderr, "[w%d] t=%.1fs it=%lld peak=%d over=%d ex=%d at48=%d best_p=%d best_o=%d edge_acc=%lld move_acc=%lld kicks=%lld\n",
                        wid, el, iters, cur.peak_regs, cur.over48, cur.excess, cur.at48,
                        best.peak_regs, best.over48, edge_acc, move_acc, kicks);
            }
        }

        // Ruin-and-recreate kick if stuck for 400k iterations
        if (iters - last_improve_it > 400000) {
            kicks++;
            last_improve_it = iters;
            int flips = 15 + (int)(rng() % 25);
            for (int f = 0; f < flips; ++f) {
                int x = multi_nodes[rng() % multi_nodes.size()];
                valid_ws.clear();
                int px = cur.pos[x];
                for (int wi = 0; wi < (int)WAYS[x].size(); ++wi) {
                    const auto& w = WAYS[x][wi];
                    if (cur.pos[w.a] < px && cur.pos[w.b] < px) valid_ws.push_back(wi);
                }
                if (valid_ws.size() > 1) cur.wi[x] = valid_ws[rng() % valid_ws.size()];
            }
            eval_metrics(cur);
        }

        double frac = min(1.0, sec() / sec_lim);
        double cyc = fmod(frac * 6.0, 1.0);
        double temp = t_start * pow(t_end / t_start, cyc);

        double r = u01(rng);
        bool is_edge = false;
        int ex = -1, old_wi = -1, new_wi = -1;

        if (r < 0.50) {
            // Move A: flip producer edge wi[x] to a different valid way
            is_edge = true;
            ex = multi_nodes[rng() % multi_nodes.size()];
            int px = cur.pos[ex];
            valid_ws.clear();
            for (int wi = 0; wi < (int)WAYS[ex].size(); ++wi) {
                if (wi == cur.wi[ex]) continue;
                const auto& w = WAYS[ex][wi];
                if (cur.pos[w.a] < px && cur.pos[w.b] < px) valid_ws.push_back(wi);
            }
            if (valid_ws.empty()) continue;
            old_wi = cur.wi[ex];
            new_wi = valid_ws[rng() % valid_ws.size()];
            cur.wi[ex] = new_wi;
            long long prev_score = cur.score;
            eval_metrics(cur);
            long long dscore = cur.score - prev_score;
            if (dscore <= 0 || u01(rng) < exp(-(double)dscore / temp)) {
                accepts++; edge_acc++;
            } else {
                cur.wi[ex] = old_wi;
                cur.score = prev_score;
                continue;
            }
        } else {
            // Move B: relocate node x from p1 to p2 (repairing affected nodes)
            int p1 = A_cnt + (int)(rng() % N);
            int x = cur.perm[p1];
            int p2 = (u01(rng) < 0.65) ? (p1 + (int)(rng() % 81) - 40) : (A_cnt + (int)(rng() % N));
            if (p2 < A_cnt) p2 = A_cnt;
            if (p2 >= K) p2 = K - 1;
            if (p2 == p1) continue;

            // Compute new positions tentatively via helper
            auto new_pos_of = [&](int v) {
                int pv = cur.pos[v];
                if (v == x) return p2;
                if (p2 > p1) {
                    if (pv > p1 && pv <= p2) return pv - 1;
                } else {
                    if (pv >= p2 && pv < p1) return pv + 1;
                }
                return pv;
            };

            // Check x has a valid way at p2
            valid_ws.clear();
            for (int wi = 0; wi < (int)WAYS[x].size(); ++wi) {
                const auto& w = WAYS[x][wi];
                if (new_pos_of(w.a) < p2 && new_pos_of(w.b) < p2) valid_ws.push_back(wi);
            }
            if (valid_ws.empty()) continue;
            int x_new_wi = valid_ws[rng() % valid_ws.size()];

            // Check any consumer y of x in (p1..p2] when moving forward
            repairs.clear();
            bool ok = true;
            if (p2 > p1) {
                for (int p = p1 + 1; p <= p2; ++p) {
                    int y = cur.perm[p];
                    const auto& wy = WAYS[y][cur.wi[y]];
                    if (wy.a != x && wy.b != x) continue;
                    int py = p - 1;
                    int alt = -1;
                    int cnt = 0;
                    for (int wi = 0; wi < (int)WAYS[y].size(); ++wi) {
                        const auto& w = WAYS[y][wi];
                        if (new_pos_of(w.a) < py && new_pos_of(w.b) < py) {
                            cnt++;
                            if (rng() % cnt == 0) alt = wi;
                        }
                    }
                    if (alt < 0) { ok = false; break; }
                    repairs.push_back({y, alt});
                }
            }
            if (!ok) continue;

            cand.perm = cur.perm;
            if (p2 > p1) {
                for (int p = p1; p < p2; ++p) cand.perm[p] = cand.perm[p + 1];
                cand.perm[p2] = x;
            } else {
                for (int p = p1; p > p2; --p) cand.perm[p] = cand.perm[p - 1];
                cand.perm[p2] = x;
            }
            for (int p = 0; p < K; ++p) cand.pos[cand.perm[p]] = p;
            cand.wi = cur.wi;
            cand.wi[x] = x_new_wi;
            for (const auto& pr : repairs) cand.wi[pr.first] = pr.second;

            eval_metrics(cand);
            long long dscore = cand.score - cur.score;
            if (dscore <= 0 || u01(rng) < exp(-(double)dscore / temp)) {
                cur = cand;
                accepts++; move_acc++;
            } else {
                continue;
            }
        }

        if (cur.peak_regs < best.peak_regs ||
            (cur.peak_regs == best.peak_regs && cur.over48 < best.over48) ||
            (cur.peak_regs == best.peak_regs && cur.over48 == best.over48 && cur.score < best.score)) {
            best = cur;
            last_improve_it = iters;
            if (best.peak_regs <= 48) {
                vector<Op> prog;
                if (emit_and_verify(best, prog)) {
                    lock_guard<mutex> lk(SOL_MTX);
                    if (!GLOBAL_SOLVED.load()) {
                        GLOBAL_SOLVED.store(true);
                        GLOBAL_PROG = std::move(prog);
                        GLOBAL_BEST_PEAK = best.peak_regs;
                        GLOBAL_BEST_OVER = best.over48;
                        fprintf(stderr, "[SOLVED!] w%d t=%.2fs it=%lld peak=%d\n", wid, sec(), iters, best.peak_regs);
                    }
                    return;
                }
            }
            lock_guard<mutex> lk(SOL_MTX);
            if (best.peak_regs < GLOBAL_BEST_PEAK ||
                (best.peak_regs == GLOBAL_BEST_PEAK && best.over48 < GLOBAL_BEST_OVER)) {
                GLOBAL_BEST_PEAK = best.peak_regs;
                GLOBAL_BEST_OVER = best.over48;
            }
        }
    }
    fprintf(stderr, "[w%d DONE] it=%lld acc=%lld edge=%lld move=%lld best_p=%d best_o=%d best_ex=%d\n",
            wid, iters, accepts, edge_acc, move_acc, best.peak_regs, best.over48, best.excess);
}

int main(int argc, char** argv) {
    double sec_lim = (argc >= 2) ? atof(argv[1]) : 360.0;
    int n_workers = (argc >= 3) ? atoi(argv[2]) : 4;

    int t_cnt;
    cin >> L >> A_cnt;
    ALL.resize(A_cnt);
    for (int i = 0; i < A_cnt; ++i) cin >> ALL[i];
    cin >> t_cnt;
    vector<ll> T(t_cnt);
    for (int i = 0; i < t_cnt; ++i) cin >> T[i];
    cin >> N;
    ALL.resize(A_cnt + N);
    for (int i = 0; i < N; ++i) cin >> ALL[A_cnt + i];
    K = A_cnt + N;

    unordered_map<ll, int> idx;
    for (int i = 0; i < K; ++i) idx[ALL[i]] = i;
    IS_T.assign(K, 0);
    for (ll t : T) IS_T[idx[t]] = 1;

    WAYS.assign(K, {});
    for (int x = A_cnt; x < K; ++x) {
        ll xv = ALL[x];
        for (int i = 0; i < K; ++i) {
            if (i == x) continue;
            ll u = ALL[i];
            if (xv > u) {
                auto it = idx.find(xv - u);
                if (it != idx.end() && it->second != x && it->second >= i)
                    WAYS[x].push_back({'+', i, it->second});
            }
            if ((LL)xv + u <= L) {
                auto it = idx.find(xv + u);
                if (it != idx.end() && it->second != x)
                    WAYS[x].push_back({'-', it->second, i});
            }
            if (u != 0 && xv % u == 0) {
                auto it = idx.find(xv / u);
                if (it != idx.end() && it->second != x && it->second >= i)
                    WAYS[x].push_back({'*', i, it->second});
            }
            if (xv != 0 && (LL)xv * u <= L) {
                auto it = idx.find((ll)((LL)xv * u));
                if (it != idx.end() && it->second != x)
                    WAYS[x].push_back({'/', it->second, i});
            }
        }
    }

    State init_st;
    init_st.perm.resize(K);
    init_st.pos.resize(K);
    init_st.wi.assign(K, 0);
    for (int i = 0; i < K; ++i) { init_st.perm[i] = i; init_st.pos[i] = i; }
    for (int x = A_cnt; x < K; ++x) {
        int best_wi = -1, best_sc = INT_MAX;
        for (int wi = 0; wi < (int)WAYS[x].size(); ++wi) {
            const auto& w = WAYS[x][wi];
            if (w.a < x && w.b < x) {
                int sc = (x - w.a) + (x - w.b);
                if (sc < best_sc) { best_sc = sc; best_wi = wi; }
            }
        }
        init_st.wi[x] = best_wi;
    }
    eval_metrics(init_st);
    GLOBAL_BEST_PEAK = init_st.peak_regs;
    GLOBAL_BEST_OVER = init_st.over48;
    fprintf(stderr, "[INIT] K=%d N=%d peak=%d over48=%d excess=%d at48=%d at47=%d\n",
            K, N, init_st.peak_regs, init_st.over48, init_st.excess, init_st.at48, init_st.at47);

    vector<thread> th;
    for (int w = 0; w < n_workers; ++w) {
        th.emplace_back(worker_sa, w, cref(init_st), sec_lim, 20270163ULL + w * 10007ULL);
    }
    for (auto& t : th) t.join();

    if (GLOBAL_SOLVED.load()) {
        cout << "SOLVED " << GLOBAL_BEST_PEAK << " " << GLOBAL_PROG.size() << "\n";
        cout << "[";
        for (size_t i = 0; i < GLOBAL_PROG.size(); ++i) {
            if (i) cout << ",";
            const auto& op = GLOBAL_PROG[i];
            cout << "[\"" << op.c << "\"," << op.a << "," << op.b << "," << op.d << "]";
        }
        cout << "]\n";
    } else {
        cout << "UNSOLVED " << GLOBAL_BEST_PEAK << " " << GLOBAL_BEST_OVER << "\n";
    }
    return 0;
}
"""

def main():
    data = json.loads(base64.b64decode(P51_B64).decode("utf-8"))
    regs = {i: v for i, v in enumerate(data["starts"])}
    seen = set(data["starts"])
    vals = []
    for op, i, j, d in data["prog"]:
        u, v = regs[i], regs[j]
        z = u + v if op == "+" else (u - v if op == "-" else (u * v if op == "*" else u // v))
        regs[d] = z
        if z not in seen:
            seen.add(z)
            vals.append(z)

    cpp = WORK / "pack51_v2.cpp"
    exe = WORK / "pack51_v2"
    cpp.write_text(CPP_SRC, encoding="utf-8")
    b = subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-pthread", str(cpp), "-o", str(exe)], capture_output=True, text=True)
    if b.returncode != 0:
        print("[BUILD FAIL]", b.stderr, flush=True)
        return 1
    print("[BUILD OK] pack51_v2", flush=True)

    inp = "\n".join([
        f"{data['limit']} {len(data['starts'])}",
        " ".join(map(str, data["starts"])),
        str(len(data["targets"])),
        " ".join(map(str, data["targets"])),
        str(len(vals)),
        " ".join(map(str, vals)),
    ]) + "\n"

    res = subprocess.run([str(exe), "360", "4"], input=inp, text=True, capture_output=True, timeout=420)
    print("[STDERR]\n" + res.stderr, flush=True)
    lines = res.stdout.strip().splitlines()
    print("[STDOUT]", lines[0] if lines else "EMPTY", flush=True)

    summary = {
        "engine": "pack51_v2_edge_sa_4island",
        "puzzle": "scored_0051",
        "init_len": data["len"],
        "unique_vals": len(vals),
        "elapsed_sec": round(time.time() - T0, 1),
        "status": lines[0] if lines else "EMPTY",
        "solved": False,
    }
    if lines and lines[0].startswith("SOLVED ") and len(lines) >= 2:
        prog = json.loads(lines[1])
        regs = {i: v for i, v in enumerate(data["starts"])}
        seen = set(data["starts"])
        ok = len(prog) == len(vals)
        for op, i, j, d in prog:
            if not (0 <= i < 48 and 0 <= j < 48 and 0 <= d < 48) or i not in regs or j not in regs:
                ok = False; break
            u, v = regs[i], regs[j]
            if op == "+": z = u + v
            elif op == "-": z = u - v
            elif op == "*": z = u * v
            elif op == "/" and v and u % v == 0: z = u // v
            else: ok = False; break
            if z < 1 or z > data["limit"]: ok = False; break
            regs[d] = z; seen.add(z)
        if ok and all(t in seen for t in data["targets"]):
            summary["solved"] = True
            summary["new_len"] = len(prog)
            with open(WORK / "r63_wins.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["scored_0051", json.dumps(prog, separators=(",", ":"))])
            print(f"[WIN!] scored_0051: {data['len']} -> {len(prog)}!", flush=True)

    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[R63 DONE]", json.dumps(summary), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
