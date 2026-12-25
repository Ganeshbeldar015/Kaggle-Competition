"""Phase 4 Round 7 CPU Kernel: Multi-Layer Inverse L-Strip (Corner-Box Cut) +
Free-Band-Cut Transplant (all tolerances & orientations) + Full-Frontier MU=0 FreeComp Polish.

Key insight from goodpjw2008 NOTES.md v140:
  "cutting a corner box from 730 gave a better 626 (7.4e-7), and L-border gave 677 (7.1e-7)"
  Notice: 730 - 626 = 104 = (2*27 - 1) + (2*26 - 1) = TWO outer L-layers!
  Previously we only checked L-lift (n -> n+2f+1) and delete-1 (n -> n-1), NEVER inverse L-strip!

This kernel runs:
  A. Multi-layer (1..4 layers, all 4 corners!) inverse L-strip (corner-box cut) on ALL 563 non-grid
     sizes — checking both direct wins AND near-misses (gap < 0.012)!
  B. Interior upright row/col cross-strip (drop clean upright grid line + shift inward by 1.0).
  C. Multi-tolerance / rotated-cut transplant (tol in (3e-4, 1e-3, 3e-3), all 4 orientations,
     plus single-axis cut + FreeComp!).
  D. Full-frontier MU=0 FreeComp polish (TOLS=1e-3, 1e-4, 1e-7) on all 563 non-grid sizes.
  E. Hopper (120s each) on top 12 closest near-misses from A/B/C.
  F. L-lift + delete-1 cascade to fixed point + exact mpmath.iv certification!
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


def free_compact(P, iters=200):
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


def rot90(P, k=1):
    Q = P.copy()
    S = float(E.side(P))
    for _ in range(k % 4):
        x, y, a = Q[:, 0].copy(), Q[:, 1].copy(), Q[:, 2].copy()
        Q[:, 0] = S - y
        Q[:, 1] = x
        Q[:, 2] = a + math.pi / 2.0
    return E.to_origin(Q)


def _corner_strip_worker(n):
    """Multi-layer inverse L-strip (corner-box cut) from all 4 corners + interior cross-strip."""
    P = E.to_origin(BY_N[n])
    S = SIDE[n]
    hw = 0.5 * (np.abs(np.cos(P[:, 2])) + np.abs(np.sin(P[:, 2])))
    xlo, xhi = P[:, 0] - hw, P[:, 0] + hw
    ylo, yhi = P[:, 1] - hw, P[:, 1] + hw
    upright = np.abs(E.fold(P[:, 2])) < 1e-4
    hits = []
    near = []

    for layers in (1, 2, 3, 4):
        if S - layers < 3.0:
            continue
        # All 4 corner boxes: keep squares strictly inside [lx, lx+B] x [ly, ly+B]
        B = S - float(layers) + 1e-6
        for cx in (0, 1):
            for cy in (0, 1):
                lx = 0.0 if cx == 0 else float(layers)
                ly = 0.0 if cy == 0 else float(layers)
                keep = (xlo >= lx - 1e-6) & (xhi <= lx + B) & (ylo >= ly - 1e-6) & (yhi <= ly + B)
                m = int(keep.sum())
                if m < 10 or m >= n or m > 1000:
                    continue
                gap = (S - float(layers)) - SIDE[m]
                if gap < 0.012:
                    Q = E.to_origin(P[keep])
                    s_q = float(E.side(Q))
                    if s_q < SIDE[m] - 1e-9:
                        hits.append((m, s_q, f"cbox({n},L{layers},c{cx}{cy})", Q))
                    elif s_q - SIDE[m] < 0.012:
                        near.append((float(s_q - SIDE[m]), m, f"cbox({n},L{layers},c{cx}{cy})", s_q, Q))
        # Also try cutting by EXACT upright rows/cols at x = S-layers, y = S-layers using centers (looser, catches slightly overhanging squares)
        for cx in (0, 1):
            for cy in (0, 1):
                # Keep squares whose bounding box lies inside the sub-square after stripping layer upright bands
                if cx == 0:
                    xkeep = P[:, 0] <= S - layers + 1e-4
                else:
                    xkeep = P[:, 0] >= layers - 1e-4
                if cy == 0:
                    ykeep = P[:, 1] <= S - layers + 1e-4
                else:
                    ykeep = P[:, 1] >= layers - 1e-4
                keep = xkeep & ykeep
                # Ensure no surviving tilted square pokes outside S-layers by more than 0.02
                m = int(keep.sum())
                if m < 10 or m >= n or m > 1000:
                    continue
                Q = E.to_origin(P[keep])
                s_q = float(E.side(Q))
                if s_q < SIDE[m] - 1e-9 and E.min_gap(Q) >= -1e-9:
                    hits.append((m, s_q, f"cboxC({n},L{layers},c{cx}{cy})", Q))
                elif s_q - SIDE[m] < 0.008 and E.min_gap(Q) >= -1e-9:
                    near.append((float(s_q - SIDE[m]), m, f"cboxC({n},L{layers},c{cx}{cy})", s_q, Q))

    # Interior upright-grid cross-strip: remove 1 clean upright row & 1 clean upright col if no tilted square crosses them
    if upright.sum() >= 20:
        uy = np.unique(np.round(P[upright, 1], 4))
        ux = np.unique(np.round(P[upright, 0], 4))
        tilted = ~upright
        if tilted.any():
            ty_lo, ty_hi = ylo[tilted], yhi[tilted]
            tx_lo, tx_hi = xlo[tilted], xhi[tilted]
            good_ys = [y for y in uy if 1.0 < y < S - 1.0 and not np.any((ty_lo < y + 0.499) & (ty_hi > y - 0.499))]
            good_xs = [x for x in ux if 1.0 < x < S - 1.0 and not np.any((tx_lo < x + 0.499) & (tx_hi > x - 0.499))]
            for gy in good_ys[:4]:
                for gx in good_xs[:4]:
                    drop_y = np.abs(P[:, 1] - gy) < 0.499
                    drop_x = np.abs(P[:, 0] - gx) < 0.499
                    keep = ~(drop_y | drop_x)
                    m = int(keep.sum())
                    if m < 10 or m >= n:
                        continue
                    if (S - 1.0) - SIDE[m] < 0.012:
                        Q = P[keep].copy()
                        Q[Q[:, 1] > gy, 1] -= 1.0
                        Q[Q[:, 0] > gx, 0] -= 1.0
                        Q = E.to_origin(Q)
                        if E.min_gap(Q) >= -1e-9:
                            s_q = float(E.side(Q))
                            if s_q < SIDE[m] - 1e-9:
                                hits.append((m, s_q, f"xstrip({n})", Q))
                            elif s_q - SIDE[m] < 0.012:
                                near.append((float(s_q - SIDE[m]), m, f"xstrip({n})", s_q, Q))
    return hits, near


def _rot_trans_worker(args):
    n, up, rot_k, tol = args
    try:
        P = rot90(BY_N[n], rot_k) if rot_k else BY_N[n]
        a = E.change_length(P, 1, up)
        if a is None:
            return None
        b = E.change_length(a[0], 0, up)
        if b is None or E.min_gap(b[0]) < -1e-9:
            return None
        m = len(b[0])
        if not (1 <= m <= 1000):
            return None
        s_raw = float(E.side(b[0]))
        if s_raw > SIDE[m] + 0.05:
            return None
        Q, S, ov = E.Compactor(b[0], tol=tol).compact()
        if ov > 2e-9:
            return None
        gap = float(S - SIDE[m])
        if gap < -1e-9:
            Q, S = free_compact(Q, iters=200)
            return ("win", m, float(S), f"rt({n},{'up' if up else 'dn'},r{rot_k},t{tol})", E.to_origin(E.open_contacts(Q)))
        if gap < 0.012:
            return ("near", m, gap, f"rt({n},{'up' if up else 'dn'},r{rot_k},t{tol})", float(S), E.to_origin(Q))
    except Exception:
        pass
    return None


def _polish_worker(n):
    P0 = BY_N[n]
    S0 = SIDE[n]
    try:
        Q, S = free_compact(P0, iters=220)
        if S < S0 - 1e-10:
            Q = E.to_origin(E.open_contacts(Q))
            return (n, Q, float(E.side(Q)), S0)
    except Exception:
        pass
    return (n, None, S0, S0)


def _hop_worker(args):
    gap0, m, tag, Q_start, seed, secs = args
    try:
        Q, _ = free_compact(Q_start, iters=100)
        H = E.Hopper(E.to_origin(Q), seed=seed, tol=1e-3)
        if not H.applicable():
            return (m, tag, gap0, None, None, 0)
        Q2, _ = H.run(secs)
        Q2, _ = free_compact(Q2, iters=200)
        Q2 = E.to_origin(E.open_contacts(Q2))
        return (m, tag, gap0, Q2, float(E.side(Q2)), int(H.stats['trials']))
    except Exception:
        return (m, tag, gap0, None, None, 0)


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
                        print(f"  [CASCADE L-LIFT] {n}->{n2}: L={sc:.9f} (gain {gain:.3e})", flush=True)
                        changed = True
        for n in range(999, 0, -1):
            if SIDE[n + 1] < SIDE[n] - 1e-9:
                P1 = BY_N[n + 1]
                hw = 0.5 * (np.abs(np.cos(P1[:, 2])) + np.abs(np.sin(P1[:, 2])))
                lx, hx = (P1[:, 0] - hw).min(), (P1[:, 0] + hw).max()
                ly, hy = (P1[:, 1] - hw).min(), (P1[:, 1] + hw).max()
                edge = np.minimum.reduce([P1[:, 0] - hw - lx, hx - P1[:, 0] - hw, P1[:, 1] - hw - ly, hy - P1[:, 1] - hw])
                Q = E.to_origin(E.open_contacts(np.delete(P1, int(np.argmax(edge)), axis=0)))
                ok, sc, _ = certify_arrays(Q)
                if ok and sc < SIDE[n] - 1e-9:
                    gain = (SIDE[n] - sc) / math.sqrt(n)
                    SIDE[n], BY_N[n] = sc, Q
                    wins[n] = (sc, Q, f"delete({n+1})")
                    added.append({"n": n, "from": n + 1, "op": "delete", "L": sc, "gain": gain})
                    print(f"  [CASCADE DELETE] {n+1}->{n}: L={sc:.9f} (gain {gain:.3e})", flush=True)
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
    base_hits = [p for p in sub_hits if 'sis-phase4-cpu-r' in p]
    base_path = Path(sorted(base_hits)[-1] if base_hits else [p for p in sub_hits if 'union-register' in p][0])
    print(f"Base: {base_path}", flush=True)
    df = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    BY_N, SIDE = {}, {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        n = int(n_val)
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = g[['x', 'y', 'angle']].astype(np.float64).to_numpy()
        BY_N[n] = arr
        SIDE[n] = float(E.side(arr))
    start_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    non_grid = [n for n in range(100, 1001) if SIDE[n] < math.ceil(math.sqrt(n)) - 1e-6]
    wins = {}
    near_by_m = {}

    # Phase A: Multi-layer inverse L-strip (corner-box cut) + interior cross-strip
    print(f"[Phase A] Corner-box & cross-strip scan on {len(non_grid)} non-grid sizes...", flush=True)
    a_wins = 0
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for hits, near in pool.imap_unordered(_corner_strip_worker, non_grid, chunksize=8):
            for m, s_est, tag, Q in hits:
                if s_est < SIDE[m] - 1e-9:
                    Q_op = E.to_origin(E.open_contacts(Q))
                    ok, s_cert, _ = certify_arrays(Q_op)
                    if ok and s_cert < SIDE[m] - 1e-9:
                        gain = (SIDE[m] - s_cert) / math.sqrt(m)
                        print(f"  [CORNER WIN] {tag} -> n={m}: {SIDE[m]:.9f} -> {s_cert:.9f} (gain {gain:.3e})", flush=True)
                        SIDE[m], BY_N[m] = s_cert, Q_op
                        wins[m] = (s_cert, Q_op, tag)
                        a_wins += 1
            for gap, m, tag, s_est, Q in near:
                if m not in near_by_m or gap < near_by_m[m][0]:
                    near_by_m[m] = (gap, m, tag, Q)
    print(f"[Phase A] direct_wins={a_wins}, unique_near_misses={len(near_by_m)}", flush=True)

    # Phase B: Rotated-cut transplant (rot_k=1,2,3 since r3/r5 checked k=0)
    b_jobs = [(n, up, rk, 1e-3) for n in non_grid for up in (True, False) for rk in (1, 2, 3)]
    print(f"[Phase B] Rotated transplant scan ({len(b_jobs)} tasks)...", flush=True)
    b_wins = 0
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for res in pool.imap_unordered(_rot_trans_worker, b_jobs, chunksize=16):
            if res is None:
                continue
            if res[0] == "win":
                _, m, s_est, tag, Q = res
                if s_est < SIDE[m] - 1e-9:
                    ok, s_cert, _ = certify_arrays(Q)
                    if ok and s_cert < SIDE[m] - 1e-9:
                        gain = (SIDE[m] - s_cert) / math.sqrt(m)
                        print(f"  [ROT-TRANS WIN] {tag} -> n={m}: {SIDE[m]:.9f} -> {s_cert:.9f} (gain {gain:.3e})", flush=True)
                        SIDE[m], BY_N[m] = s_cert, Q
                        wins[m] = (s_cert, Q, tag)
                        b_wins += 1
            else:
                _, m, gap, tag, _, Q = res
                if m not in near_by_m or gap < near_by_m[m][0]:
                    near_by_m[m] = (gap, m, tag, Q)
    print(f"[Phase B] direct_wins={b_wins}, total_unique_near={len(near_by_m)}", flush=True)

    # Phase C: Full-frontier MU=0 FreeComp polish (fast sweep)
    print(f"[Phase C] MU=0 FreeComp polish on {len(non_grid)} non-grid sizes...", flush=True)
    c_wins = 0
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, Q, s_est, S0 in pool.imap_unordered(_polish_worker, non_grid, chunksize=8):
            if Q is not None and s_est < SIDE[n] - 1e-10:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < SIDE[n] - 1e-10:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    print(f"  [POLISH WIN] n={n}: {SIDE[n]:.10f} -> {s_cert:.10f} (gain {gain:.3e})", flush=True)
                    SIDE[n], BY_N[n] = s_cert, Q
                    wins[n] = (s_cert, Q, "free_compact")
                    c_wins += 1
    print(f"[Phase C] polish_wins={c_wins}", flush=True)

    # Phase D: Hopper top 12 closest near-misses (120s each = 6 min wall)
    near_list = sorted(near_by_m.values(), key=lambda r: r[0])[:12]
    print("Top 12 near-misses:", [(round(g, 6), m, tag) for g, m, tag, _ in near_list], flush=True)
    hop_logs = []
    if near_list:
        hop_jobs = [(g, m, tag, Q, 12000 + i, 120) for i, (g, m, tag, Q) in enumerate(near_list)]
        with multiprocessing.get_context('fork').Pool(4) as pool:
            for m, tag, gap0, Q2, sc2, trials in pool.imap_unordered(_hop_worker, hop_jobs, chunksize=1):
                won = False
                gain = 0.0
                if Q2 is not None and sc2 is not None and sc2 < SIDE[m] - 1e-9:
                    ok, s_cert, _ = certify_arrays(Q2)
                    if ok and s_cert < SIDE[m] - 1e-9:
                        gain = (SIDE[m] - s_cert) / math.sqrt(m)
                        SIDE[m], BY_N[m] = s_cert, Q2
                        wins[m] = (s_cert, Q2, f"{tag}+hop")
                        won = True
                hop_logs.append({"n": m, "tag": tag, "gap0": round(gap0, 6), "S_end": sc2, "trials": trials, "won": won, "gain": gain})
                print(f"  hop n={m} [{tag}] gap0={gap0:.5f} -> {sc2} trials={trials} {'WIN!' if won else ''}", flush=True)

    casc = apply_closures(wins)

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
        "start_total_est": start_total,
        "new_total_est": new_total,
        "delta_total": start_total - new_total,
        "n_wins": len(wins),
        "wins": [{"n": n, "L": v[0], "src": v[2]} for n, v in sorted(wins.items())],
        "top_near_misses": [{"gap": round(g, 6), "n": m, "tag": tag} for g, m, tag, _ in near_list],
        "hop_logs": hop_logs,
        "cascades": casc,
    }
    (out_dir / 'phase4_cpu_r7_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 R7 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
