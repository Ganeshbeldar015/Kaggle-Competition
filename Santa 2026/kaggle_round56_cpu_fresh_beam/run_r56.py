#!/usr/bin/env python3
"""Round 56: Clean from-scratch C++20 multi-target beam/rollout pilot on Kaggle CPU."""
import csv
import glob
import json
import subprocess
import time
from pathlib import Path

WORK = Path("/kaggle/working")
TARGET_IDS = ["scored_0183", "scored_0218", "scored_0051", "scored_1000", "scored_0865"]
BENCH_V37 = {
    "scored_0183": 264,
    "scored_0218": 260,
    "scored_0051": 259,
    "scored_1000": 218,
    "scored_0865": 217,
}

CPP_SRC = r"""// Fresh from-scratch joint multi-target C++20 beam/rollout synthesizer for Santa 2026.
// Zero warm-start bias: builds brand-new lineages using 48 registers and joint
// target-covering + bilinear-residual potential.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

using i64 = long long;
using u64 = unsigned long long;
using i128 = __int128_t;

struct Inst {
    char op;
    int i, j, d;
};

struct Puzzle {
    std::string id;
    std::vector<i64> starts;
    std::vector<i64> targets;
    i64 limit;
    int regs;
};

static inline int bitlen(i64 x) {
    return x <= 0 ? 0 : 64 - __builtin_clzll((u64)x);
}

static std::string json_prog(const std::vector<Inst>& prog) {
    std::string s;
    s.reserve(prog.size() * 18 + 2);
    s.push_back('[');
    for (size_t k = 0; k < prog.size(); ++k) {
        if (k) s.push_back(',');
        s.push_back('[');
        s.push_back('"');
        s.push_back(prog[k].op);
        s.push_back('"');
        s.push_back(',');
        s += std::to_string(prog[k].i);
        s.push_back(',');
        s += std::to_string(prog[k].j);
        s.push_back(',');
        s += std::to_string(prog[k].d);
        s.push_back(']');
    }
    s.push_back(']');
    return s;
}

static bool verify_prog(const Puzzle& p, const std::vector<Inst>& prog) {
    std::vector<i64> r(p.regs, -1);
    std::unordered_set<i64> rem(p.targets.begin(), p.targets.end());
    for (size_t i = 0; i < p.starts.size(); ++i) {
        r[i] = p.starts[i];
        rem.erase(r[i]);
    }
    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= p.regs || ins.j < 0 || ins.j >= p.regs || ins.d < 0 || ins.d >= p.regs) return false;
        i64 a = r[ins.i], b = r[ins.j];
        if (a <= 0 || b <= 0) return false;
        i128 res = 0;
        if (ins.op == '+') res = (i128)a + b;
        else if (ins.op == '-') { if (a <= b) return false; res = (i128)a - b; }
        else if (ins.op == '*') res = (i128)a * b;
        else if (ins.op == '/') { if (b == 0 || a % b != 0) return false; res = a / b; }
        else return false;
        if (res < 1 || res > p.limit) return false;
        r[ins.d] = (i64)res;
        rem.erase((i64)res);
    }
    return rem.empty();
}

static double estimate_cost_to_target(i64 t, const std::vector<i64>& pool, i64 limit) {
    // Lower means closer: 0 = exact in pool, 1 = 1-op from pool, else log2(min residual)
    for (i64 x : pool) if (x == t) return 0.0;
    double best = (double)bitlen(t);
    int n = (int)pool.size();
    for (int i = 0; i < n; ++i) {
        i64 a = pool[i];
        if (a <= 0) continue;
        i64 diff = t > a ? t - a : a - t;
        if (diff > 0) {
            double d = 1.0 + 0.06 * bitlen(diff);
            if (d < best) best = d;
        }
        if (a >= 2) {
            if (t % a == 0) {
                i64 q = t / a;
                double d = 1.0 + 0.05 * bitlen(q);
                if (d < best) best = d;
            } else {
                i64 q = t / a;
                i64 rem = t - q * a;
                i64 rem2 = (q + 1) * a - t;
                i64 mr = std::min(rem, rem2);
                if (mr > 0) {
                    double d = 2.0 + 0.05 * bitlen(q) + 0.05 * bitlen(mr);
                    if (d < best) best = d;
                }
            }
        }
    }
    (void)limit;
    return best;
}

static bool has_1op_bridge(i64 c, i64 t, const std::unordered_set<i64>& pset, i64 limit) {
    if (c < t && pset.count(t - c)) return true;
    if (c > t && pset.count(c - t)) return true;
    if (t < c && pset.count(c - t)) return true;
    if (c >= 2 && t % c == 0 && pset.count(t / c)) return true;
    if (c >= 2 && (i128)c * t <= limit && pset.count(c * t)) return true;
    if (t >= 2 && c % t == 0 && pset.count(c / t)) return true;
    return false;
}

struct RolloutCfg {
    int max_steps;
    double w_exact_target;
    double w_1op_hit;
    double w_residual;
    double w_div_bonus;
    double w_spread;
    double noise;
    int warmup_steps;
};

static std::vector<Inst> run_rollout(const Puzzle& p, u64 seed, const RolloutCfg& cfg) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<i64> regs(p.regs, -1);
    std::vector<int> age(p.regs, 0);
    std::unordered_set<i64> live_set;
    std::unordered_set<i64> rem(p.targets.begin(), p.targets.end());
    for (size_t i = 0; i < p.starts.size(); ++i) {
        regs[i] = p.starts[i];
        live_set.insert(p.starts[i]);
        rem.erase(p.starts[i]);
    }

    int target_max_bits = 1;
    for (i64 t : p.targets) target_max_bits = std::max(target_max_bits, bitlen(t));

    // Pre-build a small random candidate pool of ops each step
    std::vector<Inst> prog;
    prog.reserve(cfg.max_steps);

    for (int step = 0; step < cfg.max_steps && !rem.empty(); ++step) {
        std::vector<int> live_idx;
        std::vector<i64> live_vals;
        live_idx.reserve(p.regs);
        live_vals.reserve(p.regs);
        int free_reg = -1;
        for (int r = 0; r < p.regs; ++r) {
            if (regs[r] > 0) {
                live_idx.push_back(r);
                live_vals.push_back(regs[r]);
            } else if (free_reg < 0) {
                free_reg = r;
            }
        }
        int L = (int)live_idx.size();

        // Check immediate exact target hits first (fast path!)
        bool found_exact = false;
        Inst exact_ins{'+', 0, 0, 0};
        i64 exact_val = 0;
        for (int a = 0; a < L && !found_exact; ++a) {
            i64 va = live_vals[a];
            for (int b = a; b < L && !found_exact; ++b) {
                i64 vb = live_vals[b];
                i128 s = (i128)va + vb;
                if (s <= p.limit && rem.count((i64)s)) {
                    exact_ins = {'+', live_idx[a], live_idx[b], 0}; exact_val = (i64)s; found_exact = true;
                } else if (va != vb) {
                    i64 d = va > vb ? va - vb : vb - va;
                    if (rem.count(d)) {
                        exact_ins = {'-', va > vb ? live_idx[a] : live_idx[b], va > vb ? live_idx[b] : live_idx[a], 0};
                        exact_val = d; found_exact = true;
                    }
                }
                if (!found_exact && (i128)va * vb <= p.limit && rem.count((i64)((i128)va * vb))) {
                    exact_ins = {'*', live_idx[a], live_idx[b], 0}; exact_val = (i64)((i128)va * vb); found_exact = true;
                }
                if (!found_exact && vb >= 2 && va % vb == 0 && rem.count(va / vb)) {
                    exact_ins = {'/', live_idx[a], live_idx[b], 0}; exact_val = va / vb; found_exact = true;
                }
                if (!found_exact && va >= 2 && vb % va == 0 && rem.count(vb / va)) {
                    exact_ins = {'/', live_idx[b], live_idx[a], 0}; exact_val = vb / va; found_exact = true;
                }
            }
        }

        auto pick_dest = [&](i64 val) -> int {
            if (free_reg >= 0) return free_reg;
            // Evict least-useful register (keep very small atoms 1,2,4,8 and diverse bit-widths)
            int best_d = 0;
            double worst_keep = 1e18;
            for (int r = 0; r < p.regs; ++r) {
                i64 v = regs[r];
                int bl = bitlen(v);
                double keep = 0.0;
                if (v <= 16) keep += 5.0;
                if (bl >= target_max_bits / 2 - 4 && bl <= target_max_bits / 2 + 4) keep += 2.0;
                keep -= 0.03 * (step - age[r]);
                // Slightly penalize near-duplicate bit-lengths
                if (keep < worst_keep) {
                    worst_keep = keep;
                    best_d = r;
                }
            }
            (void)val;
            return best_d;
        };

        if (found_exact) {
            exact_ins.d = pick_dest(exact_val);
            if (regs[exact_ins.d] > 0) live_set.erase(regs[exact_ins.d]);
            regs[exact_ins.d] = exact_val;
            age[exact_ins.d] = step;
            live_set.insert(exact_val);
            rem.erase(exact_val);
            prog.push_back(exact_ins);
            continue;
        }

        // Check 1-op bridges to any remaining target (2-step finish!)
        std::vector<i64> rem_vec(rem.begin(), rem.end());
        double best_score = -1e18;
        Inst best_ins{'+', 0, 0, 0};
        i64 best_val = -1;

        // Sample up to 600 candidate pairs (all pairs when L<=24)
        int max_eval = 650;
        int stride = (L * (L + 1) / 2 > max_eval) ? 2 : 1;
        int evaluated = 0;

        for (int a = 0; a < L && evaluated < max_eval; ++a) {
            i64 va = live_vals[a];
            for (int b = a; b < L && evaluated < max_eval; b += stride) {
                if (stride > 1 && u01(rng) < 0.25) continue;
                i64 vb = live_vals[b];
                // Try +, -, *, /
                struct Cand { char op; int i, j; i64 val; };
                Cand cands[4];
                int nc = 0;
                if ((i128)va + vb <= p.limit) cands[nc++] = {'+', live_idx[a], live_idx[b], va + vb};
                if (va != vb) {
                    i64 d = va > vb ? va - vb : vb - va;
                    cands[nc++] = {'-', va > vb ? live_idx[a] : live_idx[b], va > vb ? live_idx[b] : live_idx[a], d};
                }
                if ((i128)va * vb <= p.limit) cands[nc++] = {'*', live_idx[a], live_idx[b], va * vb};
                if (vb >= 2 && va % vb == 0) cands[nc++] = {'/', live_idx[a], live_idx[b], va / vb};
                else if (va >= 2 && vb % va == 0) cands[nc++] = {'/', live_idx[b], live_idx[a], vb / va};

                for (int ci = 0; ci < nc; ++ci) {
                    i64 cv = cands[ci].val;
                    if (cv < 1 || cv > p.limit || live_set.count(cv)) continue;
                    ++evaluated;
                    double sc = cfg.noise * (u01(rng) - 0.5);
                    if (cands[ci].op == '/') sc += cfg.w_div_bonus;

                    // 1-op bridge bonus (immediate finish in next step!)
                    int bridges = 0;
                    for (i64 t : rem_vec) {
                        if (has_1op_bridge(cv, t, live_set, p.limit)) {
                            ++bridges;
                        }
                    }
                    if (bridges > 0) sc += cfg.w_1op_hit * bridges;

                    // Desired bit-width spread during warmup vs target-finishing
                    int bl = bitlen(cv);
                    int want_lo = (step < cfg.warmup_steps) ? 1 : std::max(8, target_max_bits / 3);
                    int want_hi = (step < cfg.warmup_steps) ? std::max(16, target_max_bits / 2 + 4) : target_max_bits;
                    if (bl >= want_lo && bl <= want_hi) sc += cfg.w_spread;
                    if (step < cfg.warmup_steps && cv <= 16) sc += cfg.w_spread * 2.0;

                    // Residual proximity: best relative closeness of cv or cv*x to any target
                    if (step >= cfg.warmup_steps / 2) {
                        double best_r = 0.0;
                        int checked = 0;
                        for (i64 t : rem_vec) {
                            if (cv >= 2 && cv <= t) {
                                i64 q = t / cv;
                                i64 r1 = t - q * cv;
                                i64 r2 = (q + 1) * cv - t;
                                i64 mr = std::min(r1, r2);
                                double gain = (double)(target_max_bits - bitlen(mr));
                                if (gain > best_r) best_r = gain;
                                if (mr == 0) best_r += 25.0;
                            }
                            if (++checked >= 12) break;
                        }
                        sc += cfg.w_residual * best_r;
                    }

                    if (sc > best_score) {
                        best_score = sc;
                        best_ins = {cands[ci].op, cands[ci].i, cands[ci].j, 0};
                        best_val = cv;
                    }
                }
            }
        }

        if (best_val < 1) break;
        best_ins.d = pick_dest(best_val);
        if (regs[best_ins.d] > 0) live_set.erase(regs[best_ins.d]);
        regs[best_ins.d] = best_val;
        age[best_ins.d] = step;
        live_set.insert(best_val);
        rem.erase(best_val);
        prog.push_back(best_ins);
    }

    if (!rem.empty()) {
        // Fallback: not solved within max_steps
        return {};
    }
    return prog;
}

static std::vector<i64> parse_int_list(const std::string& s) {
    std::vector<i64> out;
    i64 cur = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + (c - '0');
            in_num = true;
        } else if (in_num) {
            out.push_back(cur);
            cur = 0;
            in_num = false;
        }
    }
    if (in_num) out.push_back(cur);
    return out;
}

int main(int argc, char** argv) {
    // Args: <input_txt> <output_jsonl> <rollouts> <max_steps>
    if (argc < 5) {
        std::cerr << "Usage: fresh_beam <puzzles.txt> <out.jsonl> <rollouts> <max_steps>\n";
        return 2;
    }
    std::ifstream in(argv[1]);
    std::ofstream out(argv[2]);
    int rollouts = std::stoi(argv[3]);
    int max_steps = std::stoi(argv[4]);

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        Puzzle p;
        std::string sv_s, tg_s;
        iss >> p.id >> sv_s >> tg_s >> p.limit >> p.regs;
        p.starts = parse_int_list(sv_s);
        p.targets = parse_int_list(tg_s);

        int best_len = 1000000;
        std::vector<Inst> best_prog;
        int solved = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (int k = 0; k < rollouts; ++k) {
            RolloutCfg cfg;
            cfg.max_steps = std::min(max_steps, best_len - 1);
            cfg.w_exact_target = 1000.0;
            cfg.w_1op_hit = 500.0;
            cfg.w_residual = 0.4 + 0.3 * (k % 5);
            cfg.w_div_bonus = 0.8 * (k % 3);
            cfg.w_spread = 1.5 + 0.5 * (k % 4);
            cfg.noise = 1.2 + 0.8 * (k % 7);
            cfg.warmup_steps = 18 + (k % 4) * 8;
            auto prog = run_rollout(p, 56000001ULL + k * 7919ULL, cfg);
            if (!prog.empty() && (int)prog.size() < best_len && verify_prog(p, prog)) {
                best_len = (int)prog.size();
                best_prog = std::move(prog);
                ++solved;
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << p.id << " solved=" << solved << "/" << rollouts
                  << " best=" << (best_prog.empty() ? -1 : best_len)
                  << " time=" << dt << "s\n";
        if (!best_prog.empty()) {
            out << "{\"id\":\"" << p.id << "\",\"len\":" << best_len
                << ",\"program\":" << json_prog(best_prog) << "}\n";
            out.flush();
        }
    }
    return 0;
}
"""


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def main():
    t0 = time.time()
    puzzles_csv = find_file("puzzles.csv")
    puz_txt = WORK / "puzzles_5.txt"
    with open(puzzles_csv, "r", encoding="utf-8") as f, open(puz_txt, "w", encoding="utf-8") as out:
        for r in csv.DictReader(f):
            if r["id"] in TARGET_IDS:
                sv = r["starting_values"].replace(" ", "")
                tg = r["targets"].replace(" ", "")
                out.write(f"{r['id']} {sv} {tg} {r['value_limit']} {r['registers']}\n")

    cpp_path = WORK / "fresh_beam.cpp"
    cpp_path.write_text(CPP_SRC, encoding="utf-8")

    bin_path = WORK / "fresh_beam"
    comp = subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++20", str(cpp_path), "-o", str(bin_path)],
        capture_output=True, text=True,
    )
    if comp.returncode != 0:
        raise RuntimeError(f"Compile failed:\n{comp.stderr}")
    print("[R56] Compiled fresh_beam successfully", flush=True)

    out_jsonl = WORK / "results.jsonl"
    run = subprocess.run(
        [str(bin_path), str(puz_txt), str(out_jsonl), "250", "450"],
        capture_output=True, text=True,
    )
    print(run.stdout, flush=True)
    if run.returncode != 0:
        print(run.stderr, flush=True)

    summary = {"elapsed_sec": round(time.time() - t0, 1), "results": []}
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            pid = obj["id"]
            b = BENCH_V37.get(pid, 9999)
            summary["results"].append({"id": pid, "fresh_len": obj["len"], "v37_len": b, "delta": obj["len"] - b})
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R56 DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
