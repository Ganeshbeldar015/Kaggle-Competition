"""Phase 4 Round 5 CPU Kernel: Transplant Near-Miss Screen + Deep Hopper + 2-Step Transplant.

Why this is the highest-EV experiment right now:
  sq_engine.transplant(304, up) -> n=341 won -0.004947 (-2.679e-4 total!) in 30 seconds.
  Other (donor, op) -> m pairs land within [0, +0.015] of SIDE[m] — prime Hopper basins!
  This kernel:
    A. Scans ALL non-grid sizes for 1-step (up/dn) AND 2-step (up->up, dn->dn) transplants
       PLUS single-axis + L-border combos, recording EVERY direct win AND near-miss (gap < 0.015)!
    B. Runs 180s Hopper + MU=0 FreeComp on the TOP 16 closest near-misses (by gap * sqrt(m)!)
    C. Cascades L-lift + delete closure to fixed point, certifies with exact official metric!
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


def free_compact(P, iters=180):
    class FreeComp(E.Compactor):
        MU = 0.0
    best_P, best_S = E.to_origin(P), float(E.side(P))
    for tol in (1e-3, 1e-4, 1e-7):
        try:
            Q, S, ov = FreeComp(best_P, tol=tol).compact(best_P, max_iter=iters, patience=3)
            if ov < 2e-9 and S < best_S - 1e-11:
                best_P, best_S = Q, float(S)
        except Exception:
            pass
    return best_P, best_S


def _scan_worker(args):
    n, up = args
    found = []
    try:
        out1 = E.transplant(BY_N[n], up)
        if out1 is None:
            return found
        Q1, S1, _, _ = out1
        m1 = len(Q1)
        if 1 <= m1 <= 1000:
            gap1 = float(S1 - SIDE[m1])
            if gap1 < 0.015:
                found.append((gap1, m1, f"T1({n},{'up' if up else 'dn'})", float(S1), Q1))
            # Also try deleting 1 interior square from m1 -> m1-1!
            if m1 >= 2:
                hw = 0.5 * (np.abs(np.cos(Q1[:, 2])) + np.abs(np.sin(Q1[:, 2])))
                lx, hx = (Q1[:, 0] - hw).min(), (Q1[:, 0] + hw).max()
                ly, hy = (Q1[:, 1] - hw).min(), (Q1[:, 1] + hw).max()
                edge = np.minimum.reduce([Q1[:, 0] - hw - lx, hx - Q1[:, 0] - hw, Q1[:, 1] - hw - ly, hy - Q1[:, 1] - hw])
                drop = int(np.argmax(edge))
                Q1d = np.delete(Q1, drop, axis=0)
                if S1 - SIDE[m1 - 1] < 0.012:
                    found.append((float(S1 - SIDE[m1 - 1]), m1 - 1, f"T1d({n},{'up' if up else 'dn'})", float(S1), Q1d))
            # 2-step transplant!
            out2 = E.transplant(Q1, up)
            if out2 is not None:
                Q2, S2, _, _ = out2
                m2 = len(Q2)
                if 1 <= m2 <= 1000:
                    gap2 = float(S2 - SIDE[m2])
                    if gap2 < 0.015:
                        found.append((gap2, m2, f"T2({n},{'up' if up else 'dn'})", float(S2), Q2))
            # 1-step transplant + L-border!
            f1 = int(math.floor(S1 - 1e-9))
            ml = m1 + 2 * f1 + 1
            if ml <= 1000 and (S1 + 1.0 - SIDE[ml]) < 0.015:
                Ql = E.l_border(Q1)
                if len(Ql) == ml:
                    found.append((float(S1 + 1.0 - SIDE[ml]), ml, f"T1L({n},{'up' if up else 'dn'})", float(S1 + 1.0), Ql))
    except Exception:
        pass
    return found


def _hop_worker(args):
    gap0, m, tag, S_start, Q_start, seed, secs = args
    try:
        Q = E.to_origin(Q_start)
        Q, S, ov = E.Compactor(Q, tol=1e-3).compact(Q, max_iter=80, patience=2)
        H = E.Hopper(E.to_origin(Q), seed=seed, tol=1e-3)
        if not H.applicable():
            return (m, tag, gap0, S_start, None, None, 0)
        Q2, S2 = H.run(secs)
        Q2, S2 = free_compact(Q2, iters=180)
        Q2 = E.to_origin(E.open_contacts(Q2))
        return (m, tag, gap0, S_start, Q2, float(E.side(Q2)), int(H.stats['trials']))
    except Exception:
        return (m, tag, gap0, S_start, None, None, 0)


def apply_closures(wins):
    added = []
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
                        added.append({"n": n2, "from": n, "op": "L-lift", "L": sc, "gain": gain})
                        print(f"  [CASCADE L-LIFT] {n} -> {n2}: L={sc:.9f} (gain {gain:.3e})", flush=True)
                        changed = True
        for n in range(999, 0, -1):
            if SIDE[n + 1] < SIDE[n] - 1e-9:
                P1 = BY_N[n + 1]
                hw = 0.5 * (np.abs(np.cos(P1[:, 2])) + np.abs(np.sin(P1[:, 2])))
                lx, hx = (P1[:, 0] - hw).min(), (P1[:, 0] + hw).max()
                ly, hy = (P1[:, 1] - hw).min(), (P1[:, 1] + hw).max()
                edge = np.minimum.reduce([P1[:, 0] - hw - lx, hx - P1[:, 0] - hw, P1[:, 1] - hw - ly, hy - P1[:, 1] - hw])
                drop = int(np.argmax(edge))
                Q = E.to_origin(E.open_contacts(np.delete(P1, drop, axis=0)))
                ok, sc, _ = certify_arrays(Q)
                if ok and sc < SIDE[n] - 1e-9:
                    gain = (SIDE[n] - sc) / math.sqrt(n)
                    SIDE[n], BY_N[n] = sc, Q
                    wins[n] = (sc, Q, f"delete({n+1})")
                    added.append({"n": n, "from": n + 1, "op": "delete", "L": sc, "gain": gain})
                    print(f"  [CASCADE DELETE] {n+1} -> {n}: L={sc:.9f} (gain {gain:.3e})", flush=True)
                    changed = True
    return added


def main():
    global E, BY_N, SIDE
    t0 = time.time()
    E = setup_sq_engine()
    _pw = E.to_origin(np.array([[.5, .5, 0.], [1.5, .5, 0.], [.5, 1.5, 0.], [1.5, 1.5, 0.], [2.5, .5, 0.1]]))
    _hw = E.Hopper(_pw, seed=0)
    if _hw.applicable():
        _hw.run(1)

    sub_hits = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    r2_hits = [p for p in sub_hits if 'sis-phase4-cpu-r2' in p]
    base_path = Path(r2_hits[0] if r2_hits else [p for p in sub_hits if 'union-register' in p][0])
    print(f"Base: {base_path}", flush=True)
    df = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    BY_N, SIDE = {}, {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = g[['x', 'y', 'angle']].astype(np.float64).to_numpy()
        BY_N[int(n_val)] = arr
        SIDE[int(n_val)] = float(E.side(arr))

    non_grid = [n for n in range(100, 1001) if SIDE[n] < math.ceil(math.sqrt(n)) - 1e-6]
    jobs = [(n, up) for n in non_grid for up in (True, False)]
    print(f"[Phase A] Scanning {len(jobs)} 1-step + 2-step + L-border transplant starts...", flush=True)
    near_by_m = {}
    wins = {}
    direct_wins = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for lst in pool.imap_unordered(_scan_worker, jobs, chunksize=8):
            for gap, m, tag, sc, Q in lst:
                if gap < -1e-9:
                    Q_op = E.to_origin(E.open_contacts(Q))
                    ok, s_cert, _ = certify_arrays(Q_op)
                    if ok and s_cert < SIDE[m] - 1e-9:
                        gain = (SIDE[m] - s_cert) / math.sqrt(m)
                        print(f"  [DIRECT WIN] {tag} -> n={m}: {SIDE[m]:.9f} -> {s_cert:.9f} (gain {gain:.3e})", flush=True)
                        SIDE[m], BY_N[m] = s_cert, Q_op
                        wins[m] = (s_cert, Q_op, tag)
                        direct_wins.append({"tag": tag, "n": m, "L": s_cert, "gain": gain})
                elif gap > 1e-7:
                    # Keep tightest distinct donor per m!
                    if m not in near_by_m or gap < near_by_m[m][0]:
                        near_by_m[m] = (gap, m, tag, sc, Q)

    near_list = sorted(near_by_m.values(), key=lambda r: r[0])
    print(f"[Phase A] Found {len(direct_wins)} direct wins and {len(near_list)} near-misses (gap < 0.015).", flush=True)
    print("  Top 20 near-misses:", [(round(g, 6), m, tag, round(sc, 6)) for g, m, tag, sc, _ in near_list[:20]], flush=True)

    # Phase B: Hop the top 16 closest near-misses (180s each -> 12 min wall time!)
    hop_jobs = [
        (g, m, tag, sc, Q, 7000 + i, 180)
        for i, (g, m, tag, sc, Q) in enumerate(near_list[:16])
    ]
    hop_logs = []
    if hop_jobs:
        print(f"[Phase B] Hopping top {len(hop_jobs)} transplant near-misses (180s each)...", flush=True)
        with multiprocessing.get_context('fork').Pool(4) as pool:
            for m, tag, gap0, S_start, Q2, sc2, trials in pool.imap_unordered(_hop_worker, hop_jobs, chunksize=1):
                S0 = SIDE[m]
                won = False
                gain = 0.0
                if Q2 is not None and sc2 is not None and sc2 < S0 - 1e-9:
                    ok, s_cert, _ = certify_arrays(Q2)
                    if ok and s_cert < S0 - 1e-9:
                        gain = (S0 - s_cert) / math.sqrt(m)
                        SIDE[m], BY_N[m] = s_cert, Q2
                        wins[m] = (s_cert, Q2, f"{tag}+hop")
                        won = True
                rec = {"n": m, "tag": tag, "gap0": round(gap0, 6), "S0": S0, "S_end": sc2, "trials": trials, "won": won, "gain": gain}
                hop_logs.append(rec)
                print(f"  done n={m} [{tag}] gap0={gap0:.5f} -> S_end={sc2} (S0={S0:.6f}) trials={trials} {'WIN!' if won else ''}", flush=True)

    casc = apply_closures(wins)
    out_dir = Path('/kaggle/working')
    if wins:
        for n, (s_cert, arr, src) in wins.items():
            mask = (df['n'].astype(int) == n).to_numpy()
            idxs = np.flatnonzero(mask)
            sids = df['square_id'].to_numpy()[mask].astype(int)
            df.iloc[idxs, df.columns.get_loc('x')] = [repr(float(arr[s, 0])) for s in sids]
            df.iloc[idxs, df.columns.get_loc('y')] = [repr(float(arr[s, 1])) for s in sids]
            df.iloc[idxs, df.columns.get_loc('angle')] = [repr(float(arr[s, 2])) for s in sids]
        df.to_csv(out_dir / 'submission.csv', index=False)
        print(f"Wrote submission.csv with wins on {sorted(wins.keys())}", flush=True)

    new_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    report = {
        "runtime_sec": round(time.time() - t0, 1),
        "n_wins": len(wins),
        "new_total_est": new_total,
        "direct_wins": direct_wins,
        "top30_near_misses": [{"gap": round(g, 6), "n": m, "tag": tag, "S": round(sc, 6)} for g, m, tag, sc, _ in near_list[:30]],
        "hop_logs": hop_logs,
        "cascades": casc,
    }
    (out_dir / 'phase4_cpu_r5_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 R5 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
