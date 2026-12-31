#!/usr/bin/env python3
"""Round 61 (CPU): upgraded squeeze_v2.cpp with integrated multi-strategy 48-register DAG scheduler.

Targets 48 puzzles from submission_merge_v38.csv (123,518):
  - scored_0051 (180s budget): confirmed shorter value-set exists (just needed better 48-reg sched)
  - 7 unique/new wins (0117, 0386, 0440, 0508, 0587, 0622, 0836): 30s each
  - top 40 longest peak-48 puzzles in v38: 25s each
"""
import base64
import csv
import json
import os
import subprocess
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

WORK = Path("/kaggle/working")
HERE = Path(__file__).resolve().parent
T0 = time.time()

CPP_SRC = r"""
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
using LL = __int128;

ll L;
vector<ll> S, T;
unordered_set<ll> TG;

struct HashSet {
    vector<ll> k;
    size_t m = 0;
    HashSet() {}
    explicit HashSet(size_t n) {
        size_t sz = 16;
        while (sz < 4 * (n + 4)) sz <<= 1;
        k.assign(sz, 0);
        m = sz - 1;
    }
    inline void add(ll x) {
        if (x <= 0) return;
        size_t i = ((unsigned long long)x * 0x9E3779B97F4A7C15ULL >> 20) & m;
        while (k[i] && k[i] != x) i = (i + 1) & m;
        k[i] = x;
    }
    inline bool has(ll x) const {
        if (x <= 0) return false;
        size_t i = ((unsigned long long)x * 0x9E3779B97F4A7C15ULL >> 20) & m;
        while (k[i]) {
            if (k[i] == x) return true;
            i = (i + 1) & m;
        }
        return false;
    }
};

struct Op {
    char c;
    int a, b, d;
};

struct Way {
    char c;
    int a, b; // indices in all[]
};

static inline bool ways_val(ll x, ll r, const function<bool(ll)>& f) {
    if (x > r && f(x - r)) return true;
    if ((LL)x + r <= L && f(x + r)) return true;
    if (r > x && f(r - x)) return true;
    if (r != 0 && x % r == 0 && f(x / r)) return true;
    if ((LL)x * r <= L && f((ll)((LL)x * r))) return true;
    if (x != 0 && r % x == 0 && f(r / x)) return true;
    return false;
}

static inline bool makes_with_set(ll x, ll r, const HashSet& A) {
    if (x > r && A.has(x - r)) return true;
    if ((LL)x + r <= L && A.has(x + r)) return true;
    if (r > x && A.has(r - x)) return true;
    if (r != 0 && x % r == 0 && A.has(x / r)) return true;
    if ((LL)x * r <= L && A.has((ll)((LL)x * r))) return true;
    if (x != 0 && r % x == 0 && A.has(r / x)) return true;
    return false;
}

static inline bool eval_op(char c, ll u, ll v, ll& out) {
    if (c == '+') {
        LL z = (LL)u + v;
        if (z < 1 || z > L) return false;
        out = (ll)z;
        return true;
    } else if (c == '-') {
        if (u <= v) return false;
        ll z = u - v;
        if (z < 1 || z > L) return false;
        out = z;
        return true;
    } else if (c == '*') {
        LL z = (LL)u * v;
        if (z < 1 || z > L) return false;
        out = (ll)z;
        return true;
    } else {
        if (v == 0 || u % v != 0) return false;
        ll z = u / v;
        if (z < 1 || z > L) return false;
        out = z;
        return true;
    }
}

static bool verify_prog(const vector<Op>& prog) {
    vector<ll> reg(48, -1);
    for (size_t i = 0; i < S.size(); ++i) {
        if (i >= 48) return false;
        reg[i] = S[i];
    }
    unordered_set<ll> seen(S.begin(), S.end());
    for (const auto& op : prog) {
        if (op.a < 0 || op.a >= 48 || op.b < 0 || op.b >= 48 || op.d < 0 || op.d >= 48) return false;
        if (reg[op.a] <= 0 || reg[op.b] <= 0) return false;
        ll z = 0;
        if (!eval_op(op.c, reg[op.a], reg[op.b], z)) return false;
        reg[op.d] = z;
        seen.insert(z);
    }
    for (ll t : T) {
        if (!seen.count(t)) return false;
    }
    return true;
}

static bool reach_set(const vector<ll>& V) {
    HashSet A(V.size() + S.size() + 2);
    vector<ll> have = S;
    have.reserve(S.size() + V.size());
    for (ll s : S) A.add(s);
    vector<ll> todo = V, rest;
    rest.reserve(V.size());
    while (!todo.empty()) {
        rest.clear();
        for (ll x : todo) {
            bool ok = false;
            for (ll r : have) {
                if (makes_with_set(x, r, A)) { ok = true; break; }
            }
            if (ok) {
                A.add(x);
                have.push_back(x);
            } else {
                rest.push_back(x);
            }
        }
        if (rest.size() == todo.size()) return false;
        todo.swap(rest);
    }
    return true;
}

// Given a reachable value-set V (excluding S), try to schedule it into <= 48 registers
// without adding any extra instructions (pure DAG order + dead-register reuse).
static bool schedule_48(const vector<ll>& V, vector<Op>& best_prog, int max_tries, uint64_t seed) {
    int a = (int)S.size();
    vector<ll> all = S;
    all.insert(all.end(), V.begin(), V.end());
    int K = (int)all.size();
    if (K == a) { best_prog.clear(); return true; }

    unordered_map<ll, int> idx;
    idx.reserve(K * 2);
    for (int i = 0; i < K; ++i) idx[all[i]] = i;

    vector<char> is_target(K, 0);
    for (ll t : T) {
        auto it = idx.find(t);
        if (it == idx.end()) return false;
        is_target[it->second] = 1;
    }

    // Enumerate valid operations (a, b) -> x for each non-start value x
    vector<vector<Way>> ways(K);
    for (int x = a; x < K; ++x) {
        ll xv = all[x];
        auto add_way = [&](char c, int i, int j) {
            ways[x].push_back({c, i, j});
        };
        for (int i = 0; i < K; ++i) {
            if (i == x) continue;
            ll u = all[i];
            if (xv > u) {
                auto it = idx.find(xv - u);
                if (it != idx.end() && it->second != x && it->second >= i) add_way('+', i, it->second);
            }
            if ((LL)xv + u <= L) {
                auto it = idx.find(xv + u);
                if (it != idx.end() && it->second != x) add_way('-', it->second, i);
            }
            if (u != 0 && xv % u == 0) {
                auto it = idx.find(xv / u);
                if (it != idx.end() && it->second != x && it->second >= i) add_way('*', i, it->second);
            }
            if (xv != 0 && (LL)xv * u <= L) {
                auto it = idx.find((ll)((LL)xv * u));
                if (it != idx.end() && it->second != x) add_way('/', it->second, i);
            }
        }
        if (ways[x].empty()) return false;
    }

    // Build greedy DAGs with randomized producer choices + live-register minimizing topological order
    mt19937_64 rng(seed);
    vector<int> prod_a(K, -1), prod_b(K, -1);
    vector<char> prod_c(K, '+');
    vector<vector<int>> children(K);
    vector<int> indeg(K, 0), rem_uses(K, 0), val_reg(K, -1), reg_val(48, -1);

    for (int tr = 0; tr < max_tries; ++tr) {
        // Choose one valid acyclic producer per non-start node via forward wave
        vector<char> placed(K, 0);
        for (int i = 0; i < a; ++i) placed[i] = 1;
        int placed_cnt = a;
        int mode = tr % 5;

        vector<int> avail_nodes;
        vector<int> order_pick;
        order_pick.reserve(K);
        for (int i = a; i < K; ++i) order_pick.push_back(i);

        bool dag_ok = true;
        while (placed_cnt < K) {
            avail_nodes.clear();
            for (int x = a; x < K; ++x) {
                if (placed[x]) continue;
                bool ok = false;
                for (const auto& w : ways[x]) {
                    if (placed[w.a] && placed[w.b]) { ok = true; break; }
                }
                if (ok) avail_nodes.push_back(x);
            }
            if (avail_nodes.empty()) { dag_ok = false; break; }
            if (tr > 0) shuffle(avail_nodes.begin(), avail_nodes.end(), rng);
            for (int x : avail_nodes) {
                vector<int> good;
                for (int wi = 0; wi < (int)ways[x].size(); ++wi) {
                    if (placed[ways[x][wi].a] && placed[ways[x][wi].b]) good.push_back(wi);
                }
                int pick = good[0];
                if (mode != 0 && good.size() > 1) {
                    if (mode == 1) {
                        // prefer already-heavily-used parents (reuse existing values)
                        pick = good[rng() % good.size()];
                    } else if (mode == 2) {
                        // prefer smallest sum of parent indices (older/trunk values)
                        int best_s = INT_MAX;
                        for (int wi : good) {
                            int s = ways[x][wi].a + ways[x][wi].b;
                            if (s < best_s) { best_s = s; pick = wi; }
                        }
                    } else if (mode == 3) {
                        // prefer larger parent indices (newer values -> shorter lifetimes)
                        int best_s = -1;
                        for (int wi : good) {
                            int s = ways[x][wi].a + ways[x][wi].b;
                            if (s > best_s) { best_s = s; pick = wi; }
                        }
                    } else {
                        pick = good[rng() % good.size()];
                    }
                }
                prod_c[x] = ways[x][pick].c;
                prod_a[x] = ways[x][pick].a;
                prod_b[x] = ways[x][pick].b;
                placed[x] = 1;
                placed_cnt++;
            }
        }
        if (!dag_ok) continue;

        // Build adjacency and remaining use counts
        for (int i = 0; i < K; ++i) { children[i].clear(); indeg[i] = 0; rem_uses[i] = 0; }
        for (int x = a; x < K; ++x) {
            int u = prod_a[x], v = prod_b[x];
            children[u].push_back(x);
            rem_uses[u]++;
            indeg[x]++;
            if (v != u) {
                children[v].push_back(x);
                rem_uses[v]++;
                indeg[x]++;
            }
        }

        // Schedule with live-register minimizing priority
        vector<int> ready;
        for (int x = a; x < K; ++x) if (indeg[x] == 0) ready.push_back(x);

        fill(val_reg.begin(), val_reg.end(), -1);
        fill(reg_val.begin(), reg_val.end(), -1);
        int live = 0;
        for (int i = 0; i < a; ++i) {
            val_reg[i] = i;
            reg_val[i] = i;
            live++;
        }

        vector<Op> prog;
        prog.reserve(K - a);
        bool sched_ok = true;

        while (!ready.empty()) {
            // Compute net live delta for each ready node
            int best_ri = -1;
            int best_score = INT_MAX;
            int ties = 0;
            for (int ri = 0; ri < (int)ready.size(); ++ri) {
                int x = ready[ri];
                int u = prod_a[x], v = prod_b[x];
                int kill = 0;
                if (u == v) {
                    if (rem_uses[u] == 1 && !is_target[u]) kill = 1;
                } else {
                    if (rem_uses[u] == 1 && !is_target[u]) kill++;
                    if (rem_uses[v] == 1 && !is_target[v]) kill++;
                }
                int delta = (is_target[x] && children[x].empty() ? 0 : 1) - kill;
                // Prefer: lowest net delta, then nodes with fewer remaining consumers, then smaller ready fanout
                int sc = delta * 10000 - kill * 1000 + (int)children[x].size() * 10;
                if (is_target[x] && children[x].empty()) sc -= 500;
                if (mode == 4) sc += (int)(rng() % 3500);
                else if (tr > 0) sc += (int)(rng() % 1200);
                if (sc < best_score) {
                    best_score = sc;
                    best_ri = ri;
                    ties = 1;
                }
            }
            int x = ready[best_ri];
            ready[best_ri] = ready.back();
            ready.pop_back();

            int u = prod_a[x], v = prod_b[x];
            int ru = val_reg[u], rv = val_reg[v];
            if (ru < 0 || rv < 0) { sched_ok = false; break; }

            // Decrement remaining uses first so dead operands can be overwritten immediately
            rem_uses[u]--;
            if (v != u) rem_uses[v]--;

            int dst = -1;
            // If non-target x has no children, wait: target or intermediate
            // Try overwriting a dead operand register first
            if (rem_uses[u] == 0 && !is_target[u]) dst = ru;
            else if (v != u && rem_uses[v] == 0 && !is_target[v]) dst = rv;
            else {
                for (int r = 0; r < 48; ++r) {
                    if (reg_val[r] < 0) { dst = r; break; }
                }
            }
            if (dst < 0) { sched_ok = false; break; }

            // Free any other dead registers
            if (reg_val[dst] >= 0) {
                val_reg[reg_val[dst]] = -1;
                reg_val[dst] = -1;
                live--;
            }
            if (rem_uses[u] == 0 && !is_target[u] && val_reg[u] >= 0) {
                reg_val[val_reg[u]] = -1;
                val_reg[u] = -1;
                live--;
            }
            if (v != u && rem_uses[v] == 0 && !is_target[v] && val_reg[v] >= 0) {
                reg_val[val_reg[v]] = -1;
                val_reg[v] = -1;
                live--;
            }

            prog.push_back({prod_c[x], ru, rv, dst});

            // Wait: if x is target with no children, we don't even need to keep x live!
            // (Referee checks seen values after every instruction)
            if (is_target[x] && children[x].empty()) {
                // dst stays free!
            } else if (children[x].empty() && !is_target[x]) {
                // dead immediately
            } else {
                val_reg[x] = dst;
                reg_val[dst] = x;
                live++;
            }

            for (int ch : children[x]) {
                if (--indeg[ch] == 0) ready.push_back(ch);
            }
        }

        if (sched_ok && (int)prog.size() == K - a && verify_prog(prog)) {
            best_prog = std::move(prog);
            return true;
        }
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    double lim = atof(argv[1]);
    int sched_tries = atoi(argv[2]);
    auto t0 = chrono::steady_clock::now();
    auto sec = [&] { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };

    string id;
    int a, b, n;
    if (!(cin >> id >> L >> a)) return 1;
    S.resize(a);
    for (auto& x : S) cin >> x;
    cin >> b;
    T.resize(b);
    for (auto& x : T) { cin >> x; TG.insert(x); }
    cin >> n;
    vector<ll> V(n);
    for (auto& x : V) cin >> x;

    int init_n = n;
    int one = 0, two = 0, found_sets = 0, sched_ok = 0, sched_fail = 0;
    vector<Op> best_prog;
    bool have_prog = false;

    auto try_accept = [&](const vector<ll>& cand, bool is_one) {
        found_sets++;
        vector<Op> prog;
        if (schedule_48(cand, prog, sched_tries, 1234567ULL + found_sets * 997ULL)) {
            V = cand;
            best_prog = std::move(prog);
            have_prog = true;
            sched_ok++;
            if (is_one) one++; else two++;
            return true;
        }
        sched_fail++;
        return false;
    };

    auto pass1 = [&] {
        for (size_t i = 0; i < V.size(); ++i) {
            if (TG.count(V[i])) continue;
            if (sec() > lim) return false;
            vector<ll> W = V;
            W.erase(W.begin() + i);
            if (reach_set(W) && try_accept(W, true)) return true;
        }
        return false;
    };

    auto pass2 = [&] {
        if (sec() > lim) return false;
        vector<ll> all = S;
        all.insert(all.end(), V.begin(), V.end());
        int k = (int)all.size();
        unordered_map<ll, int> ix;
        ix.reserve(k * 2);
        for (int i = 0; i < k; ++i) ix[all[i]] = i;

        vector<vector<pair<int,int>>> W(k);
        for (int x = a; x < k; ++x) {
            for (int r = 0; r < k; ++r) {
                if (r == x) continue;
                ways_val(all[x], all[r], [&](ll q) {
                    auto it = ix.find(q);
                    if (it != ix.end() && it->second != x) W[x].push_back({r, it->second});
                    return false;
                });
            }
        }
        HashSet A(k + 4);
        for (ll x : all) A.add(x);
        HashSet R((size_t)k * k * 2 + 16);
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j <= i; ++j) {
                ll p = all[i], q = all[j];
                if ((LL)p + q <= L) R.add(p + q);
                if (p != q) R.add(llabs(p - q));
                if ((LL)p * q <= L) R.add((ll)((LL)p * q));
                if (q != 0 && p % q == 0) R.add(p / q);
                if (p != 0 && q % p == 0) R.add(q / p);
            }
        }

        vector<char> done(k, 0);
        vector<vector<pair<ll, vector<pair<int,int>>>>> near(k);

        for (int i = a; i < k; ++i) {
            if (TG.count(all[i])) continue;
            for (int j = i + 1; j < k; ++j) {
                if (TG.count(all[j])) continue;
                if (sec() > lim) return false;
                vector<int> lost;
                for (int x = a; x < k; ++x) {
                    if (x == i || x == j) continue;
                    bool ok = false;
                    for (auto& w : W[x]) {
                        if (w.first != i && w.first != j && w.second != i && w.second != j) { ok = true; break; }
                    }
                    if (!ok) lost.push_back(x);
                }
                if (lost.empty()) {
                    vector<ll> N;
                    for (int y = a; y < k; ++y) if (y != i && y != j) N.push_back(all[y]);
                    if (reach_set(N) && try_accept(N, false)) return true;
                    continue;
                }
                int f = lost[0];
                if (!done[f]) {
                    done[f] = 1;
                    set<ll> C;
                    auto put = [&](ll q) {
                        if (q > 0 && q <= L && !A.has(q) && R.has(q)) C.insert(q);
                        return false;
                    };
                    for (int r = 0; r < k; ++r) if (r != f) ways_val(all[f], all[r], put);
                    if (all[f] % 2 == 0) put(all[f] / 2);
                    ll sq = llround(sqrtl((long double)all[f]));
                    if ((LL)sq * sq == all[f]) put(sq);
                    for (ll x : C) {
                        vector<pair<int,int>> mk;
                        for (int r = 0; r < k; ++r) {
                            if (r == f) continue;
                            ways_val(x, all[r], [&](ll p) {
                                auto it = ix.find(p);
                                if (it != ix.end() && it->second != f && it->second <= r) mk.push_back({r, it->second});
                                return false;
                            });
                        }
                        if (!mk.empty()) near[f].push_back({x, mk});
                    }
                }
                auto gone = [&](int y) { return y == i || y == j || binary_search(lost.begin(), lost.end(), y); };
                ll hi = all[i], hj = all[j];
                for (auto& c : near[f]) {
                    ll x = c.first;
                    bool ok = false;
                    for (auto& m : c.second) if (!gone(m.first) && !gone(m.second)) { ok = true; break; }
                    if (!ok) continue;
                    for (size_t y = 0; y < lost.size() && ok; ++y) {
                        ll z = all[lost[y]];
                        ok = ((LL)x + x == z || (LL)x * x == z || ways_val(z, x, [&](ll p) { return p != z && p != hi && p != hj && A.has(p); }));
                    }
                    if (!ok) continue;
                    vector<ll> N;
                    N.reserve(k - a - 1);
                    for (int y = a; y < k; ++y) if (y != i && y != j) N.push_back(all[y]);
                    N.push_back(x);
                    if (reach_set(N) && try_accept(N, false)) return true;
                }
            }
        }
        return false;
    };

    while (sec() < lim && (pass1() || pass2())) {}

    cout << id << " " << init_n << " " << (int)V.size() << " " << one << " " << two
         << " " << found_sets << " " << sched_ok << " " << sched_fail
         << " " << (have_prog ? 1 : 0) << " " << (int)best_prog.size() << "\n";
    if (have_prog) {
        cout << "[";
        for (size_t i = 0; i < best_prog.size(); ++i) {
            if (i) cout << ",";
            const auto& op = best_prog[i];
            cout << "[\"" << op.c << "\"," << op.a << "," << op.b << "," << op.d << "]";
        }
        cout << "]\n";
    }
    return 0;
}
"""

PAYLOAD_B64 = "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"

def eval_prog_values(starts, prog):
    regs = {i: v for i, v in enumerate(starts)}
    vals = []
    seen = set(starts)
    for op, i, j, d in prog:
        u, v = regs[i], regs[j]
        if op == "+":
            z = u + v
        elif op == "-":
            z = u - v
        elif op == "*":
            z = u * v
        else:
            z = u // v
        regs[d] = z
        if z not in seen:
            seen.add(z)
            vals.append(z)
    return vals

def verify_strict(item, prog):
    if len(prog) >= item["len"]:
        return False, "not_shorter"
    regs = {i: v for i, v in enumerate(item["starts"])}
    seen = set(item["starts"])
    L = item["limit"]
    for op, i, j, d in prog:
        if not (0 <= i < 48 and 0 <= j < 48 and 0 <= d < 48):
            return False, "bad_reg"
        if i not in regs or j not in regs:
            return False, "undef_reg"
        u, v = regs[i], regs[j]
        if op == "+":
            z = u + v
        elif op == "-":
            z = u - v
        elif op == "*":
            z = u * v
        elif op == "/":
            if v == 0 or u % v != 0:
                return False, "bad_div"
            z = u // v
        else:
            return False, "bad_op"
        if z < 1 or z > L:
            return False, "range"
        regs[d] = z
        seen.add(z)
    for t in item["targets"]:
        if t not in seen:
            return False, "missing_target"
    return True, "ok"

def run_one(args):
    pid, item, lim, sched_tries, bin_path = args
    vals = eval_prog_values(item["starts"], item["prog"])
    inp_lines = [
        f"{pid} {item['limit']} {len(item['starts'])}",
        " ".join(map(str, item["starts"])),
        str(len(item["targets"])),
        " ".join(map(str, item["targets"])),
        str(len(vals)),
        " ".join(map(str, vals)),
    ]
    inp = "\n".join(inp_lines) + "\n"
    t0 = time.time()
    res = subprocess.run([bin_path, str(lim), str(sched_tries)], input=inp, text=True, capture_output=True, timeout=int(lim) + 120)
    dt = round(time.time() - t0, 1)
    if res.returncode != 0:
        return {"id": pid, "old": item["len"], "new": item["len"], "delta": 0, "dt": dt, "err": res.stderr[:200]}
    lines = res.stdout.strip().splitlines()
    if not lines:
        return {"id": pid, "old": item["len"], "new": item["len"], "delta": 0, "dt": dt, "err": "empty"}
    parts = lines[0].split()
    out = {
        "id": pid,
        "old": item["len"],
        "init_vals": int(parts[1]),
        "final_vals": int(parts[2]),
        "one": int(parts[3]),
        "two": int(parts[4]),
        "found_sets": int(parts[5]),
        "sched_ok": int(parts[6]),
        "sched_fail": int(parts[7]),
        "have_prog": int(parts[8]),
        "new": item["len"],
        "delta": 0,
        "dt": dt,
    }
    if out["have_prog"] == 1 and len(lines) >= 2:
        prog = json.loads(lines[1])
        ok, msg = verify_strict(item, prog)
        if ok:
            out["new"] = len(prog)
            out["delta"] = len(prog) - item["len"]
            out["prog_json"] = json.dumps(prog, separators=(",", ":"))
        else:
            out["verify_err"] = msg
    return out

def main():
    cpp_path = WORK / "squeeze_v2.cpp"
    bin_path = WORK / "squeeze_v2"
    cpp_path.write_text(CPP_SRC, encoding="utf-8")
    print("[BUILD] squeeze_v2.cpp", flush=True)
    b = subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", str(cpp_path), "-o", str(bin_path)], capture_output=True, text=True)
    if b.returncode != 0:
        print("[BUILD FAIL]", b.stderr, flush=True)
        return 1
    print("[BUILD OK]", flush=True)

    payload = json.loads(zlib.decompress(base64.b64decode(PAYLOAD_B64)).decode("utf-8"))
    priority_7 = {"scored_0117", "scored_0386", "scored_0440", "scored_0508", "scored_0587", "scored_0622", "scored_0836"}

    jobs = []
    for pid, item in payload.items():
        if pid == "scored_0051":
            lim, st = 180.0, 4000
        elif pid in priority_7:
            lim, st = 30.0, 1500
        else:
            lim, st = 25.0, 1200
        jobs.append((pid, item, lim, st, str(bin_path)))

    # Run scored_0051 first with priority
    jobs.sort(key=lambda j: (0 if j[0] == "scored_0051" else (1 if j[0] in priority_7 else 2), -j[1]["len"]))

    results = []
    wins = []
    workers = min(4, os.cpu_count() or 4)
    print(f"[RUN] {len(jobs)} puzzles on {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            tag = "WIN!" if r.get("delta", 0) < 0 else "ok"
            print(f"[{len(results):2d}/{len(jobs)}] {r['id']} old={r['old']} -> new={r['new']} (d={r.get('delta',0)}) sets={r.get('found_sets',0)} sok={r.get('sched_ok',0)} sfail={r.get('sched_fail',0)} t={r['dt']}s {tag}", flush=True)
            if r.get("delta", 0) < 0:
                wins.append(r)

    wins.sort(key=lambda x: x["delta"])
    if wins:
        csv_path = WORK / "r61_wins.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for r in wins:
                w.writerow([r["id"], r["prog_json"]])
        print(f"[WINS] {len(wins)} puzzles, total_saved={sum(r['delta'] for r in wins)}", flush=True)

    summary = {
        "engine": "squeeze_v2_sched48",
        "elapsed_sec": round(time.time() - T0, 1),
        "puzzles": len(results),
        "wins_count": len(wins),
        "total_saved": sum(r.get("delta", 0) for r in wins),
        "wins": [{k: v for k, v in r.items() if k != "prog_json"} for r in wins],
        "sched_fails": [{k: v for k, v in r.items() if k != "prog_json"} for r in results if r.get("sched_fail", 0) > 0],
    }
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[R61 DONE]", json.dumps(summary), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
