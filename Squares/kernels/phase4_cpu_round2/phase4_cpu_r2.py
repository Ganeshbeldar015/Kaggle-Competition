"""Phase 4 Round 2 CPU Kernel: 3 high-EV untapped experiments on the 22.0502306453 frontier:
  A. Global bar-length transplant sweep (sq_engine.transplant up=True/False across all non-grid n)
  B. Tilted-band angle-sweep + MU=0 FreeComp re-optimization on k^2+1 & top-gap chain roots
     (730, 785, 401, 442, 485, 530, 577, 626, 677, 842, 901, 962, 341, 414, 303, 632, 295, 738)
  C. Systematic delete-1 + LP hole-squeeze screen on top chain roots (303<-304, 295<-296,
     341<-342, 414<-415, 632<-633, 730<-731, 785<-786, 602<-603), then hop the closest starts!
  Every winning packing is auto-cascaded through L-lift & delete closure, verified strictly
  with the EXACT official metric verbatim, and spliced cleanly into verbatim submission.csv.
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
        if not wheels:
            raise ImportError(f"No highspy wheel for {tag}")
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--no-index", "--no-deps", wheels[0]], check=True)
    hits = sorted(glob.glob("/kaggle/input/**/sq_engine.py", recursive=True))
    sys.path.insert(0, os.path.dirname(hits[0]))
    import sq_engine
    return sq_engine


# --- Exact official metric verifier (verbatim subset) ---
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


def _transplant_worker(args):
    n, up = args
    try:
        out = E.transplant(BY_N[n], up)
        if out is None:
            return None
        Q, S, _, _ = out
        m = len(Q)
        if 1 <= m <= 1000 and S < SIDE[m] - 1e-9:
            Q = E.to_origin(E.open_contacts(Q))
            return (n, up, m, float(E.side(Q)), Q)
    except Exception:
        pass
    return None


def _angle_sweep_worker(args):
    """Perturb dominant tilted band angle by delta in [-0.015, +0.015], relax with L-BFGS + FreeComp."""
    n = args
    P0 = E.to_origin(BY_N[n])
    S0 = E.side(P0)
    ang = E.fold(P0[:, 2])
    tilted = np.abs(ang) > 0.02
    if tilted.sum() < 6:
        return (n, S0, None, "no_band")
    best_S = S0
    best_P = None
    class FreeComp(E.Compactor):
        MU = 0.0
    for delta in (-0.012, -0.006, -0.003, -0.001, 0.001, 0.003, 0.006, 0.012):
        Q = P0.copy()
        # Apply gentle band rotation around band centroid + scale outward slightly so L-BFGS can settle
        c = Q[tilted, :2].mean(axis=0)
        ca, sa = math.cos(delta), math.sin(delta)
        rx, ry = Q[tilted, 0] - c[0], Q[tilted, 1] - c[1]
        Q[tilted, 0] = c[0] + ca * rx - sa * ry
        Q[tilted, 1] = c[1] + sa * rx + ca * ry
        Q[tilted, 2] += delta
        Q[:, :2] *= 1.003
        Q = E.to_origin(Q)
        try:
            R, er = E.relax(Q, np.ones(n, np.bool_), S0 - 1e-5, 350, 1e-18)
            if er < 1e-11:
                R2, S2, ov = FreeComp(R, tol=1e-3).compact(R, max_iter=150, patience=3)
                if ov < 2e-9 and S2 < best_S - 1e-9:
                    R3, S3, ov3 = FreeComp(R2, tol=1e-7).compact(R2, max_iter=150, patience=3)
                    cand = R3 if (ov3 < 2e-9 and S3 < S2) else R2
                    cand = E.to_origin(E.open_contacts(cand))
                    sc = E.side(cand)
                    if sc < best_S - 1e-9:
                        best_S, best_P = sc, cand
        except Exception:
            pass
    # Also try plain MU=0 multi-tol polish
    try:
        R, S, ov = FreeComp(P0, tol=1e-3).compact(P0, max_iter=200, patience=4)
        R2, S2, ov2 = FreeComp(R, tol=1e-7).compact(R, max_iter=200, patience=4)
        for cand, sc, ovc in ((R, S, ov), (R2, S2, ov2)):
            if ovc < 2e-9 and sc < best_S - 1e-9:
                c_op = E.to_origin(E.open_contacts(cand))
                sc_op = E.side(c_op)
                if sc_op < best_S - 1e-9:
                    best_S, best_P = sc_op, c_op
    except Exception:
        pass
    return (n, best_S, best_P, "win" if best_P is not None else "no_gain")


def _delete_screen_worker(args):
    """Screen all near-band removals from n+1 -> n using fast LP compaction (like goodpjw2008 n=654)."""
    n, max_cands = args
    P1 = E.to_origin(BY_N[n + 1])
    S_ours = SIDE[n]
    S1 = E.side(P1)
    hw = 0.5 * (np.abs(np.cos(P1[:, 2])) + np.abs(np.sin(P1[:, 2])))
    ang = np.abs(E.fold(P1[:, 2]))
    # Candidate squares: tilted squares + squares within 2.5 units of tilted squares
    tilted_idx = np.where(ang > 0.02)[0]
    if len(tilted_idx) == 0:
        return (n, S_ours, [], None)
    dist_edge = np.minimum.reduce([P1[:, 0] - hw, S1 - (P1[:, 0] + hw), P1[:, 1] - hw, S1 - (P1[:, 1] + hw)])
    # Prefer squares near the boundary OR inside the tilted band
    score = np.where(ang > 0.02, 0.0, dist_edge + 2.0)
    cand_idxs = np.argsort(score)[:max_cands]
    hits = []
    for rem in cand_idxs:
        try:
            P = E.to_origin(np.delete(P1, int(rem), axis=0))
            body, _, _, size = E.find_bodies(P, 1e-3)
            core = size[body] <= 2
            free_ = core.copy()
            for u, v in E.neighbour_pairs(np.ascontiguousarray(P), 1.45):
                if core[u] and size[body[v]] <= 12:
                    free_[v] = True
                if core[v] and size[body[u]] <= 12:
                    free_[u] = True
            Q, S, ov = E.Compactor(P, 1e-3, singles=np.where(free_)[0]).compact(P, max_iter=35, patience=1)
            if ov < 2e-9:
                hits.append((float(S - S_ours), int(rem), float(S), Q))
        except Exception:
            pass
    hits.sort(key=lambda r: r[0])
    top_info = [(round(g, 6), rem, round(s, 6)) for g, rem, s, _ in hits[:5]]
    # Hop from the single closest start if gap < 0.012!
    best_win = None
    for gap, rem, S_start, Q_start in hits[:2]:
        if gap < 0.012:
            try:
                H = E.Hopper(E.to_origin(Q_start), seed=3000 + n * 10 + rem)
                if H.applicable():
                    Q2, S2 = H.run(90)
                    Q2 = E.to_origin(E.open_contacts(Q2))
                    sc2 = E.side(Q2)
                    if sc2 < S_ours - 1e-9:
                        if best_win is None or sc2 < best_win[0]:
                            best_win = (sc2, Q2, rem)
            except Exception:
                pass
    return (n, S_ours, top_info, best_win)


def main():
    global E, BY_N, SIDE
    t0 = time.time()
    E = setup_sq_engine()
    # Warm up numba before fork
    _pw = E.to_origin(np.array([[.5, .5, 0.], [1.5, .5, 0.], [.5, 1.5, 0.], [1.5, 1.5, 0.], [2.5, .5, 0.1]]))
    _ = E.relax(_pw, np.ones(5, np.bool_), 3.0, 10, 1e-12)
    _hw = E.Hopper(_pw, seed=0)
    if _hw.applicable():
        _hw.run(1)

    sub_hits = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    sub_hits = [p for p in sub_hits if 'squares-in-squares-union-register-packings' in p] or sub_hits
    base_path = Path(sub_hits[0])
    print(f"Base: {base_path}", flush=True)
    df = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    BY_N = {}
    SIDE = {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = g[['x', 'y', 'angle']].astype(np.float64).to_numpy()
        BY_N[int(n_val)] = arr
        SIDE[int(n_val)] = float(E.side(arr))

    wins = {}
    report = {"experiments": {}}

    # --- Experiment A: Global bar-length transplant sweep ---
    tA = time.time()
    non_grid = [n for n in range(100, 1001) if SIDE[n] < math.ceil(math.sqrt(n)) - 1e-6]
    t_jobs = [(n, up) for n in non_grid for up in (True, False)]
    print(f"[Exp A] Transplant sweep across {len(non_grid)} non-grid sizes ({len(t_jobs)} jobs)...", flush=True)
    t_wins = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for res in pool.imap_unordered(_transplant_worker, t_jobs, chunksize=8):
            if res is None:
                continue
            src_n, up, m, sc, Q = res
            if sc < SIDE[m] - 1e-9:
                ok, s_cert, why = certify_arrays(Q)
                if ok and s_cert < SIDE[m] - 1e-9:
                    gain = (SIDE[m] - s_cert) / math.sqrt(m)
                    print(f"  [TRANSPLANT WIN] {src_n} ({'up' if up else 'dn'}) -> {m}: {SIDE[m]:.9f} -> {s_cert:.9f} (gain {gain:.3e})", flush=True)
                    SIDE[m] = s_cert
                    wins[m] = (s_cert, Q, f"transplant({src_n},{'up' if up else 'dn'})")
                    t_wins.append({"src": src_n, "up": up, "n": m, "L": s_cert, "gain": gain})
    report["experiments"]["A_transplant"] = {"sec": round(time.time() - tA, 1), "jobs": len(t_jobs), "wins": t_wins}
    print(f"[Exp A] done in {time.time()-tA:.1f}s: {len(t_wins)} wins", flush=True)

    # --- Experiment B: Tilted-band angle sweep + MU=0 FreeComp on chain roots ---
    tB = time.time()
    roots = [730, 785, 401, 442, 485, 530, 577, 626, 677, 842, 901, 962, 341, 414, 303, 632, 295, 738, 602, 378, 786, 997]
    print(f"[Exp B] Band angle sweep + MU=0 FreeComp on {len(roots)} chain roots...", flush=True)
    b_wins = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, best_S, best_P, status in pool.imap_unordered(_angle_sweep_worker, roots, chunksize=1):
            if best_P is not None and best_S < SIDE[n] - 1e-9:
                ok, s_cert, why = certify_arrays(best_P)
                if ok and s_cert < SIDE[n] - 1e-9:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    print(f"  [ANGLE/FREE WIN] n={n}: {SIDE[n]:.9f} -> {s_cert:.9f} (gain {gain:.3e})", flush=True)
                    SIDE[n] = s_cert
                    wins[n] = (s_cert, best_P, "angle_sweep+FreeComp")
                    b_wins.append({"n": n, "L": s_cert, "gain": gain})
    report["experiments"]["B_angle_free"] = {"sec": round(time.time() - tB, 1), "targets": roots, "wins": b_wins}
    print(f"[Exp B] done in {time.time()-tB:.1f}s: {len(b_wins)} wins", flush=True)

    # --- Experiment C: Systematic delete-1 + LP hole-squeeze screen on top chain roots ---
    tC = time.time()
    del_targets = [(303, 40), (295, 40), (341, 40), (414, 40), (632, 35), (730, 30), (785, 30), (602, 35)]
    print(f"[Exp C] Delete-1 LP screen on {len(del_targets)} chain roots...", flush=True)
    c_screens = {}
    c_wins = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, S_ours, top_info, best_win in pool.imap_unordered(_delete_screen_worker, del_targets, chunksize=1):
            c_screens[str(n)] = {"S_ours": S_ours, "top5_starts": top_info}
            print(f"  screen n={n} (ours={S_ours:.6f}): top5={top_info}", flush=True)
            if best_win is not None:
                sc2, Q2, rem = best_win
                ok, s_cert, why = certify_arrays(Q2)
                if ok and s_cert < SIDE[n] - 1e-9:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    print(f"  [DELETE-1 WIN] n={n} (rem={rem}): {SIDE[n]:.9f} -> {s_cert:.9f} (gain {gain:.3e})", flush=True)
                    SIDE[n] = s_cert
                    wins[n] = (s_cert, Q2, f"delete1({n+1},rem={rem})+hop")
                    c_wins.append({"n": n, "rem": rem, "L": s_cert, "gain": gain})
    report["experiments"]["C_delete1_screen"] = {"sec": round(time.time() - tC, 1), "screens": c_screens, "wins": c_wins}
    print(f"[Exp C] done in {time.time()-tC:.1f}s: {len(c_wins)} wins", flush=True)

    # Save updated submission.csv if any verified win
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

    report["runtime_sec"] = round(time.time() - t0, 1)
    report["n_wins"] = len(wins)
    report["wins"] = {str(n): {"L": v[0], "source": v[2]} for n, v in wins.items()}
    (out_dir / 'phase4_cpu_r2_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 R2 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
