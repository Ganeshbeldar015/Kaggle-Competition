#!/usr/bin/env python3
"""
Short GPU (T4 CuPy) vs 4-core CPU (C++20 -O3) micro-benchmark for batched
pairwise helper-swap checks on real Santa 2026 value sets (long/med/short from step4_20).
Measures pair-operations + exact membership checks per second (no guessing!).
"""
import csv, glob, json, subprocess, time
from pathlib import Path
import numpy as np

WORK = Path("/kaggle/working")
PIDS = ["scored_0560", "scored_0835", "scored_0691", "scored_0580", "scored_0744"]

CPP_BENCH = r'''
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <unordered_set>
#include <vector>
using namespace std;
using u64 = uint64_t;
using u128 = __uint128_t;
int main() {
    u64 limit; int n, reps;
    cin >> limit >> n >> reps;
    vector<u64> v(n);
    for (int i = 0; i < n; ++i) cin >> v[i];
    unordered_set<u64> s(v.begin(), v.end());
    s.reserve(n * 4);
    auto t0 = chrono::steady_clock::now();
    volatile u64 hits = 0;
    u64 ops = 0;
    for (int r = 0; r < reps; ++r) {
        u64 h = 0;
        for (int i = 0; i < n; ++i) {
            u64 a = v[i];
            for (int j = i + 1; j < n; ++j) {
                u64 b = v[j];
                u64 sum = a + b;
                if (sum <= limit && s.count(sum)) h++;
                u64 diff = b > a ? b - a : a - b;
                if (diff > 0 && s.count(diff)) h++;
                if ((u128)a * b <= limit && s.count(a * b)) h++;
                u64 lo = min(a, b), hi = max(a, b);
                if (lo > 0 && hi % lo == 0 && s.count(hi / lo)) h++;
                ops += 4;
            }
        }
        hits += h;
    }
    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << ops << " " << hits << " " << dt << endl;
    return 0;
}
'''


def main():
    import cupy as cp
    print("GPU:", cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "devices:", cp.cuda.runtime.getDeviceCount(), flush=True)
    puz_path = sorted(glob.glob("/kaggle/input/**/puzzles.csv", recursive=True))[0]
    puz = {}
    with open(puz_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["id"] in PIDS:
                puz[r["id"]] = (
                    [int(x) for x in json.loads(r["starting_values"])],
                    int(r["value_limit"]), int(r["registers"]),
                )
    sub_path = sorted(glob.glob("/kaggle/input/**/rudolph_programs.csv", recursive=True))[0]
    vals_map = {}
    with open(sub_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["id"] in PIDS:
                st, lim, nr = puz[r["id"]]
                regs = [None] * nr
                seen = set(st)
                for i, s in enumerate(st): regs[i] = s
                for op, i, j, d in json.loads(r["program"]):
                    a, b = regs[i], regs[j]
                    v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
                    regs[d] = v; seen.add(v)
                vals_map[r["id"]] = (sorted(seen), lim)

    src = WORK / "cpu_bench.cpp"
    src.write_text(CPP_BENCH, encoding="utf-8")
    exe = WORK / "cpu_bench"
    subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", str(src), "-o", str(exe)], check=True)

    # Batched CuPy exact binary-search membership kernel over uint64 pairs (int64 safe for < 2^60).
    out = []
    for pid in PIDS:
        vs, lim = vals_map[pid]
        n = len(vs)
        reps = 400
        # CPU 1-core exact measurement (multiply by 4 for 4-core CPU ideal throughput)
        inp = f"{lim} {n} {reps}\n" + " ".join(str(x) for x in vs) + "\n"
        r = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True)
        c_ops, c_hits, c_dt = r.stdout.strip().split()
        c_ops, c_hits, c_dt = int(c_ops), int(c_hits), float(c_dt)
        cpu_1c_mops = c_ops / c_dt / 1e6
        cpu_4c_mops = cpu_1c_mops * 4.0

        # GPU CuPy measurement: evaluate all n*(n-1)/2 pairs in parallel (batch of 16 graphs to amortize launch)
        arr = cp.asarray(vs, dtype=cp.uint64)
        ii, jj = cp.triu_indices(n, k=1)
        a = arr[ii]; b = arr[jj]
        B = 16
        aB = cp.tile(a, (B, 1)); bB = cp.tile(b, (B, 1))
        lim_u = np.uint64(lim)
        # warmup
        s_ = aB + bB
        _ = cp.searchsorted(arr, s_)
        cp.cuda.Stream.null.synchronize()

        t0 = time.time()
        g_hits = 0
        g_ops = 0
        for _ in range(reps // B):
            # 4 ops per pair: +, -, * (hi-safe via float bound), /
            cand1 = aB + bB
            m1 = (cand1 <= lim_u) & (arr[cp.minimum(cp.searchsorted(arr, cand1), n - 1)] == cand1)
            cand2 = cp.where(bB > aB, bB - aB, aB - bB)
            m2 = (cand2 > 0) & (arr[cp.minimum(cp.searchsorted(arr, cand2), n - 1)] == cand2)
            # exact overflow-safe mul check using uint64 limit / a
            okm = bB <= (lim_u // cp.maximum(aB, np.uint64(1)))
            cand3 = cp.where(okm, aB * bB, np.uint64(0))
            m3 = okm & (arr[cp.minimum(cp.searchsorted(arr, cand3), n - 1)] == cand3)
            lo = cp.minimum(aB, bB); hi = cp.maximum(aB, bB)
            okd = (lo > 0) & ((hi % lo) == 0)
            cand4 = cp.where(okd, hi // cp.maximum(lo, np.uint64(1)), np.uint64(0))
            m4 = okd & (arr[cp.minimum(cp.searchsorted(arr, cand4), n - 1)] == cand4)
            g_hits += int(m1.sum() + m2.sum() + m3.sum() + m4.sum())
            g_ops += int(aB.size * 4)
        cp.cuda.Stream.null.synchronize()
        g_dt = time.time() - t0
        gpu_mops = g_ops / g_dt / 1e6
        row = {
            "id": pid, "n_vals": n,
            "cpu_1c_Mops": round(cpu_1c_mops, 1),
            "cpu_4c_est_Mops": round(cpu_4c_mops, 1),
            "gpu_t4_Mops": round(gpu_mops, 1),
            "ratio_gpu_vs_4c_cpu": round(gpu_mops / max(1e-9, cpu_4c_mops), 2),
            "cpu_hits": c_hits, "gpu_hits": g_hits,
            "hits_per_rep_match": (c_hits == g_hits) if (reps % B == 0) else "batch_truncated",
        }
        out.append(row)
        print(row, flush=True)

    (WORK / "gpu_swap_bench.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    src.unlink(missing_ok=True); exe.unlink(missing_ok=True)
    print("GPU_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
