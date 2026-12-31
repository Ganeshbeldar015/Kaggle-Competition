#!/usr/bin/env python3
"""Round 62 (CPU): 4-island C++ SA packer to fit scored_0051's exact 258 unique values into <= 48 registers.

In submission_merge_v38.csv (123,518), scored_0051 is the ONLY puzzle with a rematerialized
duplicate (259 ops for 258 unique non-start values). Eliminating it gives 123,517 (-1 vs v38, -4 vs public).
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
    int a, b; // indices in all[], b may equal a
};

struct Op {
    char c;
    int a, b, d;
};

int A_cnt = 0; // number of start values
int K = 0;     // total values = A_cnt + N
int N = 0;     // unique non-start values (258)
ll L = 0;
vector<ll> ALL;
vector<char> IS_T;
vector<vector<Way>> WAYS;

// State: perm[0..K-1] is a total order with perm[0..A_cnt-1] = 0..A_cnt-1
// For each node x at pos[x] >= A_cnt, we pick the first/best valid way with pos[a] < pos[x] && pos[b] < pos[x].
struct State {
    vector<int> perm;
    vector<int> pos;
    vector<int> prod_a, prod_b;
    vector<char> prod_c;
    // Metrics
    int peak_regs = 999;     // exact register allocator peak (with dead-operand overwrite)
    int over48_steps = 999;  // number of steps requiring > 48 live regs
    int at48_steps = 999;    // number of steps requiring == 48 live regs
    int sum_excess = 999999; // sum max(0, req - 48)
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

static inline int pick_best_way(int x, const vector<int>& pos, const vector<int>& last_use_hint, bool use_hint) {
    int px = pos[x];
    int best = -1;
    int best_sc = INT_MAX;
    for (int wi = 0; wi < (int)WAYS[x].size(); ++wi) {
        const auto& w = WAYS[x][wi];
        int pa = pos[w.a], pb = pos[w.b];
        if (pa >= px || pb >= px) continue;
        // Prefer parents that are already close to px or have later last-use (don't extend short lifetimes!)
        int sc;
        if (use_hint) {
            int ea = (w.a < A_cnt || px <= last_use_hint[w.a]) ? 0 : (px - last_use_hint[w.a]);
            int eb = (w.b < A_cnt || px <= last_use_hint[w.b]) ? 0 : (px - last_use_hint[w.b]);
            sc = (ea + eb) * 10 + ((px - pa) + (px - pb));
        } else {
            sc = (px - pa) + (px - pb);
        }
        if (sc < best_sc) {
            best_sc = sc;
            best = wi;
        }
    }
    return best;
}

static bool eval_state_and_emit(State& st, vector<Op>* emit_prog = nullptr) {
    // Pass 1: choose producers greedily using last_use from previous pass (or distance)
    // Do 2 passes of producer selection for tighter lifetime coupling
    static thread_local vector<int> last_use;
    static thread_local vector<int> uses_left;
    last_use.assign(K, -1);

    for (int pass = 0; pass < 2; ++pass) {
        for (int p = A_cnt; p < K; ++p) {
            int x = st.perm[p];
            int wi = pick_best_way(x, st.pos, last_use, pass > 0);
            if (wi < 0) return false;
            const auto& w = WAYS[x][wi];
            st.prod_c[x] = w.c;
            st.prod_a[x] = w.a;
            st.prod_b[x] = w.b;
        }
        fill(last_use.begin(), last_use.end(), -1);
        for (int p = A_cnt; p < K; ++p) {
            int x = st.perm[p];
            int a = st.prod_a[x], b = st.prod_b[x];
            if (p > last_use[a]) last_use[a] = p;
            if (p > last_use[b]) last_use[b] = p;
        }
    }

    // Exact live-register simulation (allows overwriting a dead operand register in place!)
    static thread_local vector<int> rem;
    rem.assign(K, 0);
    for (int p = A_cnt; p < K; ++p) {
        int x = st.perm[p];
        rem[st.prod_a[x]]++;
        if (st.prod_b[x] != st.prod_a[x]) rem[st.prod_b[x]]++;
    }

    int live = A_cnt;
    int peak = live;
    int over48 = 0, at48 = 0, excess = 0;

    static thread_local vector<int> val_reg;
    static thread_local vector<int> reg_val;
    if (emit_prog) {
        emit_prog->clear();
        emit_prog->reserve(N);
        val_reg.assign(K, -1);
        reg_val.assign(64, -1);
        for (int i = 0; i < A_cnt; ++i) {
            val_reg[i] = i;
            reg_val[i] = i;
        }
    }

    for (int p = A_cnt; p < K; ++p) {
        int x = st.perm[p];
        int a = st.prod_a[x], b = st.prod_b[x];
        int ra = emit_prog ? val_reg[a] : 0;
        int rb = emit_prog ? val_reg[b] : 0;

        rem[a]--;
        if (b != a) rem[b]--;
        int dead_a = (rem[a] == 0) ? 1 : 0;
        int dead_b = (b != a && rem[b] == 0) ? 1 : 0;

        // If at least one operand dies at this step, x can overwrite it -> peak during instruction is `live`
        // If NO operand dies at this step, x needs a NEW register -> peak during instruction is `live + 1`
        int req = (dead_a || dead_b) ? live : (live + 1);
        if (req > peak) peak = req;
        if (req > 48) { over48++; excess += (req - 48); }
        else if (req == 48) at48++;

        int dst = -1;
        if (emit_prog) {
            if (dead_a) dst = ra;
            else if (dead_b) dst = rb;
            else {
                for (int r = 0; r < 64; ++r) {
                    if (reg_val[r] < 0) { dst = r; break; }
                }
            }
            if (dst < 0) return false;
            emit_prog->push_back({st.prod_c[x], ra, rb, dst});
            if (reg_val[dst] >= 0) { val_reg[reg_val[dst]] = -1; reg_val[dst] = -1; }
            if (dead_a && val_reg[a] >= 0) { reg_val[val_reg[a]] = -1; val_reg[a] = -1; }
            if (dead_b && val_reg[b] >= 0) { reg_val[val_reg[b]] = -1; val_reg[b] = -1; }
        }

        // Update live count after freeing dead operands and deciding if x itself is dead
        live -= (dead_a + dead_b);
        if (rem[x] > 0) {
            live++;
            if (emit_prog) {
                val_reg[x] = dst;
                reg_val[dst] = x;
            }
        }
    }

    st.peak_regs = peak;
    st.over48_steps = over48;
    st.at48_steps = at48;
    st.sum_excess = excess;
    st.score = (long long)max(0, peak - 48) * 1000000LL
             + (long long)excess * 10000LL
             + (long long)over48 * 500LL
             + (long long)at48 * 5LL
             + (long long)peak * 20LL;
    return true;
}

static bool verify_exact(const vector<Op>& prog) {
    if ((int)prog.size() != N) return false;
    vector<ll> reg(48, -1);
    for (int i = 0; i < A_cnt; ++i) reg[i] = ALL[i];
    unordered_set<ll> seen;
    for (int i = 0; i < A_cnt; ++i) seen.insert(ALL[i]);
    for (const auto& op : prog) {
        if (op.a < 0 || op.a >= 48 || op.b < 0 || op.b >= 48 || op.d < 0 || op.d >= 48) return false;
        if (reg[op.a] <= 0 || reg[op.b] <= 0) return false;
        ll z = 0;
        if (!eval_op(op.c, reg[op.a], reg[op.b], z)) return false;
        reg[op.d] = z;
        seen.insert(z);
    }
    for (int i = 0; i < K; ++i) {
        if (IS_T[i] && !seen.count(ALL[i])) return false;
    }
    return true;
}

// Check if moving x from p1 to p2 keeps at least one valid way for every affected node
static bool check_move_feasible(const State& st, int x, int p1, int p2) {
    // Quick check: x must have a valid way with parents < p2
    bool okx = false;
    for (const auto& w : WAYS[x]) {
        int pa = st.pos[w.a], pb = st.pos[w.b];
        if (pa == p1 || pb == p1) continue;
        if (pa > p1 && pa <= p2) pa--;
        if (pb > p1 && pb <= p2) pb--;
        if (pa < p2 && pb < p2) { okx = true; break; }
    }
    if (!okx) return false;

    // Any node that had x as a producer in [p1+1..p2] needs another valid way if moved forward
    if (p2 > p1) {
        for (int p = p1 + 1; p <= p2; ++p) {
            int y = st.perm[p];
            if (st.prod_a[y] != x && st.prod_b[y] != x) continue;
            int py = p - 1;
            bool oky = false;
            for (const auto& w : WAYS[y]) {
                if (w.a == x || w.b == x) continue;
                int pa = st.pos[w.a], pb = st.pos[w.b];
                if (pa > p1 && pa <= p2) pa--;
                if (pb > p1 && pb <= p2) pb--;
                if (pa < py && pb < py) { oky = true; break; }
            }
            if (!oky) return false;
        }
    }
    return true;
}

static atomic<bool> GLOBAL_SOLVED(false);
static mutex SOL_MTX;
static vector<Op> GLOBAL_PROG;
static int GLOBAL_BEST_PEAK = 999;

static void worker_sa(int wid, const State& init_st, double sec_lim, uint64_t seed) {
    mt19937_64 rng(seed);
    uniform_real_distribution<double> u01(0.0, 1.0);
    auto t0 = chrono::steady_clock::now();
    auto sec = [&] { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };

    State cur = init_st;
    eval_state_and_emit(cur, nullptr);
    State best = cur;
    {
        lock_guard<mutex> lk(SOL_MTX);
        if (best.peak_regs < GLOBAL_BEST_PEAK) GLOBAL_BEST_PEAK = best.peak_regs;
    }

    double t_start = (wid == 0 ? 40.0 : (wid == 1 ? 80.0 : (wid == 2 ? 150.0 : 250.0)));
    double t_end = 1.0;
    long long iters = 0, accepts = 0;

    State cand;
    cand.perm.resize(K);
    cand.pos.resize(K);
    cand.prod_a.resize(K);
    cand.prod_b.resize(K);
    cand.prod_c.resize(K);

    while (!GLOBAL_SOLVED.load(memory_order_relaxed)) {
        iters++;
        if ((iters & 255) == 0) {
            double el = sec();
            if (el >= sec_lim) break;
            if ((iters & 16383) == 0) {
                fprintf(stderr, "[w%d] t=%.1fs it=%lld peak=%d over48=%d excess=%d at48=%d best_peak=%d best_over=%d\n",
                        wid, el, iters, cur.peak_regs, cur.over48_steps, cur.sum_excess, cur.at48_steps,
                        best.peak_regs, best.over48_steps);
            }
        }

        double frac = min(1.0, sec() / sec_lim);
        // Periodic reheat to escape local minima
        double cyc = fmod(frac * 5.0, 1.0);
        double temp = t_start * pow(t_end / t_start, cyc);

        // Pick a move: relocate node x from p1 to p2 (biased toward moving nodes involved in >48 steps!)
        int p1 = A_cnt + (int)(rng() % N);
        int x = cur.perm[p1];
        int p2;
        if (u01(rng) < 0.70) {
            // Local move +-35
            int delta = (int)(rng() % 71) - 35;
            p2 = p1 + delta;
        } else {
            // Global move
            p2 = A_cnt + (int)(rng() % N);
        }
        if (p2 < A_cnt) p2 = A_cnt;
        if (p2 >= K) p2 = K - 1;
        if (p2 == p1) continue;

        if (!check_move_feasible(cur, x, p1, p2)) continue;

        cand.perm = cur.perm;
        if (p2 > p1) {
            for (int p = p1; p < p2; ++p) cand.perm[p] = cand.perm[p + 1];
            cand.perm[p2] = x;
        } else {
            for (int p = p1; p > p2; --p) cand.perm[p] = cand.perm[p - 1];
            cand.perm[p2] = x;
        }
        for (int p = 0; p < K; ++p) cand.pos[cand.perm[p]] = p;

        if (!eval_state_and_emit(cand, nullptr)) continue;

        long long dscore = cand.score - cur.score;
        if (dscore <= 0 || u01(rng) < exp(-(double)dscore / temp)) {
            cur = cand;
            accepts++;
            if (cur.peak_regs < best.peak_regs ||
                (cur.peak_regs == best.peak_regs && cur.score < best.score)) {
                best = cur;
                if (best.peak_regs <= 48) {
                    vector<Op> prog;
                    if (eval_state_and_emit(best, &prog) && verify_exact(prog)) {
                        lock_guard<mutex> lk(SOL_MTX);
                        if (!GLOBAL_SOLVED.load()) {
                            GLOBAL_SOLVED.store(true);
                            GLOBAL_PROG = std::move(prog);
                            GLOBAL_BEST_PEAK = best.peak_regs;
                            fprintf(stderr, "[SOLVED!] w%d at %.2fs it=%lld peak=%d\n", wid, sec(), iters, best.peak_regs);
                        }
                        return;
                    }
                }
                lock_guard<mutex> lk(SOL_MTX);
                if (best.peak_regs < GLOBAL_BEST_PEAK) GLOBAL_BEST_PEAK = best.peak_regs;
            }
        }
    }
    fprintf(stderr, "[w%d DONE] it=%lld acc=%lld best_peak=%d best_over=%d best_ex=%d\n",
            wid, iters, accepts, best.peak_regs, best.over48_steps, best.sum_excess);
}

int main(int argc, char** argv) {
    double sec_lim = (argc >= 2) ? atof(argv[1]) : 300.0;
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
    init_st.prod_a.assign(K, -1);
    init_st.prod_b.assign(K, -1);
    init_st.prod_c.assign(K, '+');
    for (int i = 0; i < K; ++i) { init_st.perm[i] = i; init_st.pos[i] = i; }
    eval_state_and_emit(init_st, nullptr);
    fprintf(stderr, "[INIT] K=%d N=%d peak=%d over48=%d excess=%d at48=%d\n",
            K, N, init_st.peak_regs, init_st.over48_steps, init_st.sum_excess, init_st.at48_steps);

    vector<thread> th;
    for (int w = 0; w < n_workers; ++w) {
        th.emplace_back(worker_sa, w, cref(init_st), sec_lim, 20270101ULL + w * 10007ULL);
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
        cout << "UNSOLVED " << GLOBAL_BEST_PEAK << " 0\n";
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

    cpp = WORK / "pack51.cpp"
    exe = WORK / "pack51"
    cpp.write_text(CPP_SRC, encoding="utf-8")
    b = subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-pthread", str(cpp), "-o", str(exe)], capture_output=True, text=True)
    if b.returncode != 0:
        print("[BUILD FAIL]", b.stderr, flush=True)
        return 1
    print("[BUILD OK] pack51", flush=True)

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
        "engine": "pack51_sa_4island",
        "puzzle": "scored_0051",
        "init_len": data["len"],
        "unique_vals": len(vals),
        "elapsed_sec": round(time.time() - T0, 1),
        "status": lines[0] if lines else "EMPTY",
        "solved": False,
    }
    if lines and lines[0].startswith("SOLVED ") and len(lines) >= 2:
        prog = json.loads(lines[1])
        # Strict verify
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
            with open(WORK / "r62_wins.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["scored_0051", json.dumps(prog, separators=(",", ":"))])
            print(f"[WIN!] scored_0051: {data['len']} -> {len(prog)}!", flush=True)

    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[R62 DONE]", json.dumps(summary), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
