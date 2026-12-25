"""Phase 4 Round 8 CPU Kernel: Deep 40-min Delete-1 Hopper on k^2+1 Chain Roots (785 & 730)
+ Merge r6 (22.0499583583) with r3's best n=341 (18.936712374391462).

Why this targets the BIGGEST open LB gap:
  In sis-phase4-cpu-r3, 360s of delete-1 Hopper was STILL actively descending:
    - n=785 <- 786[1]:   28.51626 -> 28.51481 (-0.00145 in 360s! target 28.50909)
    - n=730 <- 731[241]: 27.51846 -> 27.51614 (-0.00232 in 360s! target 27.50920)
  Breaking either 730 or 785 cascades through 730 -> 785 -> 842 -> 901 -> 962!

4 parallel workers (40 min each, staged FreeComp(MU=0) every 5 min):
  W0: 785 <- 786[1]   standard Hopper (max_bar=12)
  W1: 785 <- 786[1]   wider-unweld Hopper (max_bar=24)
  W2: 730 <- 731[241] standard Hopper (max_bar=12)
  W3: 730 <- 731[241] wider-unweld Hopper (max_bar=24)
"""
import contextlib
import glob
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import mpmath
import numpy as np
import pandas as pd


def setup_sq_engine():
    try:
        import highspy  # noqa
    except ImportError:
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        wheels = sorted(glob.glob(f"/kaggle/input/**/highspy-*{tag}-{tag}-*.whl", recursive=True))
        if wheels:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", wheels[0]], check=True)
    hits = sorted(glob.glob("/kaggle/input/**/sq_engine.py", recursive=True))
    sys.path.insert(0, os.path.dirname(hits[0]))
    import sq_engine
    return sq_engine


# --- Exact official metric verifier ---
IVal = mpmath.ctx_iv.ivmpf
L_DPS = 60
_ESCALATION_SEQUENCE = [50, 100, 200, 500]
_AABB_PAD = 1e-7


@contextlib.contextmanager
def working_dps(dps: int):
    oi, om = mpmath.iv.dps, mpmath.mp.dps
    try:
        mpmath.iv.dps = dps
        mpmath.mp.dps = dps
        yield
    finally:
        mpmath.iv.dps = oi
        mpmath.mp.dps = om


def iv_min(values: Sequence[IVal]) -> IVal:
    return mpmath.iv.mpf([min(v.a for v in values), min(v.b for v in values)])


def iv_max(values: Sequence[IVal]) -> IVal:
    return mpmath.iv.mpf([max(v.a for v in values), max(v.b for v in values)])


def iv_le(a: IVal, b: IVal) -> bool | None:
    try:
        return a <= b
    except ValueError:
        return None


def certify_arrays(P: np.ndarray):
    n = len(P)
    rows = [(repr(float(P[i, 0])), repr(float(P[i, 1])), repr(float(P[i, 2]))) for i in range(n)]
    with working_dps(L_DPS):
        x0, y0, two_pi = mpmath.mpf(rows[0][0]), mpmath.mpf(rows[0][1]), 2 * mpmath.pi
        xs_mp, ys_mp, sq_f = [], [], []
        for xs, ys, as_ in rows:
            xm, ym, am = mpmath.mpf(xs), mpmath.mpf(ys), mpmath.mpf(as_)
            c, s, h = mpmath.cos(am), mpmath.sin(am), mpmath.mpf(1) / 2
            dx1, dy1 = h * c - h * s, h * s + h * c
            dx2, dy2 = -h * c - h * s, -h * s + h * c
            rx, ry = xm - x0, ym - y0
            for px, py in ((rx + dx1, ry + dy1), (rx + dx2, ry + dy2), (rx - dx1, ry - dy1), (rx - dx2, ry - dy2)):
                xs_mp.append(px)
                ys_mp.append(py)
            dfx, dfy, a_red = float(rx), float(ry), float(am % two_pi)
            cf, sf = math.cos(a_red), math.sin(a_red)
            hdx1, hdy1 = 0.5 * cf - 0.5 * sf, 0.5 * sf + 0.5 * cf
            hdx2, hdy2 = -0.5 * cf - 0.5 * sf, -0.5 * sf + 0.5 * cf
            corners = [(dfx + hdx1, dfy + hdy1), (dfx + hdx2, dfy + hdy2), (dfx - hdx1, dfy - hdy1), (dfx - hdx2, dfy - hdy2)]
            cxs = [p[0] for p in corners]
            cys = [p[1] for p in corners]
            sq_f.append((corners, (min(cxs) - _AABB_PAD, min(cys) - _AABB_PAD, max(cxs) + _AABB_PAD, max(cys) + _AABB_PAD), cf, sf, xs, ys, as_))
        s_f = float(max(max(xs_mp) - min(xs_mp), max(ys_mp) - min(ys_mp)))
    if s_f < math.sqrt(n) - 1e-7:
        return False, None, "below lower bound"
    order = sorted(range(n), key=lambda i: sq_f[i][1][0])
    undecided = []
    for ii in range(n):
        i = order[ii]
        ci, ai, cia, sia, _, _, _ = sq_f[i]
        for jj in range(ii + 1, n):
            j = order[jj]
            cj, aj, cja, sja, _, _, _ = sq_f[j]
            if aj[0] > ai[2]:
                break
            if aj[2] < ai[0] or aj[3] < ai[1] or ai[3] < aj[1]:
                continue
            min_ov = float('inf')
            sep = False
            for ax, ay in ((cia, sia), (-sia, cia), (cja, sja), (-sja, cja)):
                p1 = [ax * x + ay * y for x, y in ci]
                p2 = [ax * x + ay * y for x, y in cj]
                ov = min(max(p1), max(p2)) - max(min(p1), min(p2))
                if ov < -1e-8:
                    sep = True
                    break
                min_ov = min(min_ov, ov)
            if sep:
                continue
            if min_ov > 1e-8:
                return False, None, f"overlap float {i},{j}"
            undecided.append((i, j))
    if undecided:
        for dps in _ESCALATION_SEQUENCE:
            with working_dps(dps):
                still = []
                for i, j in undecided:
                    _, _, _, _, xi, yi, tai = sq_f[i]
                    _, _, _, _, xj, yj, taj = sq_f[j]
                    cxi, cyi, aiv = mpmath.iv.mpf(xi), mpmath.iv.mpf(yi), mpmath.iv.mpf(tai)
                    cxj, cyj, ajv = mpmath.iv.mpf(xj), mpmath.iv.mpf(yj), mpmath.iv.mpf(taj)
                    h = mpmath.iv.mpf('0.5')
                    c1, s1 = mpmath.iv.cos(aiv), mpmath.iv.sin(aiv)
                    c2, s2 = mpmath.iv.cos(ajv), mpmath.iv.sin(ajv)
                    d11, d12 = h * c1 - h * s1, h * s1 + h * c1
                    d21, d22 = -h * c1 - h * s1, -h * s1 + h * c1
                    ci_iv = [(cxi + d11, cyi + d12), (cxi + d21, cyi + d22), (cxi - d11, cyi - d12), (cxi - d21, cyi - d22)]
                    e11, e12 = h * c2 - h * s2, h * s2 + h * c2
                    e21, e22 = -h * c2 - h * s2, -h * s2 + h * c2
                    cj_iv = [(cxj + e11, cyj + e12), (cxj + e21, cyj + e22), (cxj - e11, cyj - e12), (cxj - e21, cyj - e22)]
                    has_u = False
                    sep = False
                    for ax, ay in ((c1, s1), (-s1, c1), (c2, s2), (-s2, c2)):
                        p1 = [ax * x + ay * y for x, y in ci_iv]
                        p2 = [ax * x + ay * y for x, y in cj_iv]
                        ov = iv_min([iv_max(p1), iv_max(p2)]) - iv_max([iv_min(p1), iv_min(p2)])
                        le = iv_le(ov, mpmath.iv.mpf('0'))
                        if le is True:
                            sep = True
                            break
                        if le is None:
                            has_u = True
                    if not sep:
                        if has_u:
                            still.append((i, j))
                        else:
                            return False, None, f"overlap certified {i},{j}"
                if not still:
                    return True, s_f, "ok"
                undecided = still
        return False, None, "undecided at max dps"
    return True, s_f, "ok"


E = None
BY_N = None
SIDE = None


def free_compact(P, iters=220):
    class FreeComp(E.Compactor):
        MU = 0.0
    best_P, best_S = E.to_origin(P), float(E.side(P))
    for tol in (1e-3, 1e-4, 1e-7):
        try:
            Q, S, ov = FreeComp(best_P, tol=tol).compact(best_P, max_iter=iters, patience=4)
            if ov < 2e-9 and S < best_S - 1e-11:
                best_P, best_S = Q, float(S)
        except Exception:
            pass
    return best_P, best_S


def _deep_del1_worker(args):
    n, rem, max_bar, seed, total_secs = args
    S0 = SIDE[n]
    P1 = BY_N[n + 1]
    Q = E.to_origin(np.delete(P1, rem, axis=0))
    Q, S_cur = free_compact(Q, iters=250)

    class CustomHopper(E.Hopper):
        def reset(self, P):
            t = time.perf_counter()
            body, kind, start, size = E.find_bodies(P, self.tol)
            core = size[body] <= 2
            free_ = core.copy()
            for i, j in E.neighbour_pairs(np.ascontiguousarray(P), 1.45):
                if core[i] and size[body[j]] <= max_bar:
                    free_[j] = True
                if core[j] and size[body[i]] <= max_bar:
                    free_[i] = True
            loose = np.where(free_)[0]
            self.C = E.Compactor(P, self.tol, singles=loose)
            self.P = self.C.P
            self.S = E.extent(self.P)[1]
            self.loose = np.zeros(len(P), bool)
            self.loose[loose] = True
            self.L = E.LocalLP(self.C)
            self.w = np.maximum(np.nan_to_num(self.L.loads(), nan=0.0, posinf=0.0, neginf=0.0), 0.0) * self.loose
            tilts = E.fold(self.P[:, 2])
            tilts = tilts[np.abs(tilts) > 0.02]
            self.palette = np.concatenate([[0.0], np.unique(np.round(tilts, 3))[:8]])
            self.cen = E.body_centres(self.P, self.C.body, self.C.size)
            self.C.direction(self.P, self.S)
            self.C.repair(self.P)
            self.warm = dict(self.C.basis)
            self.history.append((time.time() - self.t0, self.S))
            self.clock['reset'] += time.perf_counter() - t

    H = CustomHopper(E.to_origin(Q), seed=seed, tol=1e-3)
    stage_secs = 300
    n_stages = total_secs // stage_secs
    trace = []
    best_Q, best_S = Q, float(E.side(Q))
    for st in range(n_stages):
        if not H.applicable():
            print(f"  [W n={n} mb={max_bar}] stage {st}: not applicable, resetting after FreeComp", flush=True)
            Q_fc, _ = free_compact(best_Q, iters=200)
            H = CustomHopper(E.to_origin(Q_fc), seed=seed + st * 100, tol=1e-3)
            if not H.applicable():
                break
        Q_st, S_st = H.run(stage_secs)
        Q_fc, S_fc = free_compact(Q_st, iters=180)
        if S_fc < best_S - 1e-10:
            best_Q, best_S = Q_fc, S_fc
        trace.append((st, round(best_S, 9), round(best_S - S0, 6), int(H.stats['trials'])))
        print(f"  [W n={n} mb={max_bar} s={seed}] st={st+1}/{n_stages} S={best_S:.9f} (gap={best_S - S0:+.6f}) trials={H.stats['trials']}", flush=True)
        if best_S < S0 - 1e-9:
            print(f"  [BREAKTHROUGH!!] n={n} mb={max_bar} beat S0={S0:.9f} -> {best_S:.9f}!", flush=True)
    return (n, rem, max_bar, seed, S0, best_S, E.to_origin(E.open_contacts(best_Q)), trace, int(H.stats['trials']))


def main():
    global E, BY_N, SIDE
    t0 = time.time()
    E = setup_sq_engine()
    _pw = E.to_origin(np.array([[.5, .5, 0.], [1.5, .5, 0.], [.5, 1.5, 0.], [1.5, 1.5, 0.], [2.5, .5, 0.1]]))
    _hw = E.Hopper(_pw, seed=0)
    if _hw.applicable():
        _hw.run(1)

    sub_hits = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    r6_path = Path([p for p in sub_hits if 'sis-phase4-cpu-r6' in p][0])
    r3_path = Path([p for p in sub_hits if 'sis-phase4-cpu-r3' in p][0])
    print(f"Base r6: {r6_path}\nOverlay r3: {r3_path}", flush=True)

    df = pd.read_csv(r6_path, dtype=str, keep_default_na=False)
    BY_N, SIDE = {}, {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        n = int(n_val)
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = E.to_origin(g[['x', 'y', 'angle']].astype(np.float64).to_numpy())
        BY_N[n] = arr
        SIDE[n] = float(E.side(arr))

    # Merge r3's best n=341 (18.936712374391462 < r6's 18.93671237532772!)
    wins = {}
    df3 = pd.read_csv(r3_path, dtype=str, keep_default_na=False)
    g3 = df3[df3['n'].astype(int) == 341].copy()
    g3 = g3.assign(_sid=g3['square_id'].astype(int)).sort_values('_sid')
    arr3 = E.to_origin(g3[['x', 'y', 'angle']].astype(np.float64).to_numpy())
    ok3, sc3, _ = certify_arrays(arr3)
    if ok3 and sc3 < SIDE[341] - 1e-12:
        print(f"[MERGE r3] n=341: {SIDE[341]:.12f} -> {sc3:.12f}", flush=True)
        SIDE[341], BY_N[341] = sc3, arr3
        wins[341] = (sc3, arr3, "r3_ext_transplant(304,+1,+1,tol=0.0003)")

    # 4 parallel 40-min workers on the two descending k^2+1 chain roots!
    jobs = [
        (785, 1, 12, 101, 2400),
        (785, 1, 24, 102, 2400),
        (730, 241, 12, 201, 2400),
        (730, 241, 24, 202, 2400),
    ]
    print(f"Launching 4 parallel 40-min workers on 785<-786[1] and 730<-731[241]...", flush=True)
    worker_logs = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, rem, mb, seed, S0, best_S, Q, trace, trials in pool.imap_unordered(_deep_del1_worker, jobs, chunksize=1):
            won = False
            gain = 0.0
            if best_S < SIDE[n] - 1e-9:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < SIDE[n] - 1e-9:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    SIDE[n], BY_N[n] = s_cert, Q
                    wins[n] = (s_cert, Q, f"deep_del1({n+1}[{rem}],mb={mb},s={seed})")
                    won = True
            worker_logs.append({"n": n, "rem": rem, "max_bar": mb, "seed": seed, "S0": S0, "best_S": best_S, "gap": round(best_S - S0, 6), "trials": trials, "won": won, "gain": gain, "trace": trace})

    # Cascade L-lift + delete if 730 or 785 broke through!
    casc = []
    changed = True
    while changed:
        changed = False
        for n in range(1, 1000):
            s = SIDE[n]
            f = int(math.floor(s - 1e-9))
            n2 = n + 2 * f + 1
            if n2 <= 1000 and s + 1.0 + 1e-9 < SIDE[n2] - 1e-9:
                Q = E.to_origin(E.open_contacts(E.l_border(BY_N[n])))
                if len(Q) == n2:
                    ok, sc, _ = certify_arrays(Q)
                    if ok and sc < SIDE[n2] - 1e-9:
                        gain = (SIDE[n2] - sc) / math.sqrt(n2)
                        SIDE[n2], BY_N[n2] = sc, Q
                        wins[n2] = (sc, Q, f"L-lift({n})")
                        casc.append({"n": n2, "from": n, "op": "L-lift", "L": sc, "gain": gain})
                        print(f"  [CASCADE L-LIFT] {n}->{n2}: L={sc:.9f} (gain {gain:.3e})", flush=True)
                        changed = True

    out_dir = Path('/kaggle/working')
    if wins:
        n_col = df['n'].astype(int).to_numpy()
        sid_col = df['square_id'].astype(int).to_numpy()
        ix, iy, ia = df.columns.get_loc('x'), df.columns.get_loc('y'), df.columns.get_loc('angle')
        for n, (s_cert, arr, src) in wins.items():
            idxs = np.flatnonzero(n_col == n)
            sids = sid_col[idxs]
            df.iloc[idxs, ix] = [repr(float(arr[s, 0])) for s in sids]
            df.iloc[idxs, iy] = [repr(float(arr[s, 1])) for s in sids]
            df.iloc[idxs, ia] = [repr(float(arr[s, 2])) for s in sids]
        df.to_csv(out_dir / 'submission.csv', index=False)

    new_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    report = {
        "runtime_sec": round(time.time() - t0, 1),
        "n_wins": len(wins),
        "new_total_est": new_total,
        "wins": [{"n": n, "L": v[0], "src": v[2]} for n, v in sorted(wins.items())],
        "worker_logs": worker_logs,
        "cascades": casc,
    }
    (out_dir / 'phase4_cpu_r8_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 R8 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
