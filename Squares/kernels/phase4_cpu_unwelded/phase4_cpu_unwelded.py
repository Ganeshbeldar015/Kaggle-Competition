"""Phase 4 CPU Own-Work Engine: Selective Dual-Force Bar Unwelding Hopper + Delete-1 Screen
+ Zero-MU Free Compactor Polish (MU=0.0) + Exact Official Metric Certification.

Hypothesis (from qiuqiuh Contact-Graph Audit, discussion 765254, and our audit of sq_engine.py):
  Standard Hopper.reset() welds all tilted bars with size > 12 (or not adjacent to size <= 2
  loose squares), freezing 30-71% of the tilted band (e.g. n=997: 70.7%, n=786: 54%, n=602: 56%).
  Instead of unwelding ALL tilted squares (3x slower LP), we solve E.skeleton(P) to rank
  rigid tilted bars by contact-force dual load, and selectively unweld only the top-k (k=1,2)
  highest-load bars adjacent to the active arch!

Credit: Ross Wade's sq_engine.py (CC BY 4.0) + goodpjw2008 union dataset (CC BY 4.0).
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
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", wheels[0]], check=True)
    hits = sorted(glob.glob("/kaggle/input/**/sq_engine.py", recursive=True))
    if not hits:
        raise ImportError("sq_engine.py not found in /kaggle/input")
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


def _make_unwelded_hopper(P, seed=0, tol=1e-3, unweld_topk=2):
    """Subclass Ross Wade's Hopper to selectively unweld the top-k highest-load tilted bars."""
    class UnweldedHopper(E.Hopper):
        def reset(self, P_in):
            t = time.perf_counter()
            P_in = E.to_origin(P_in)
            body, kind, start, size = E.find_bodies(P_in, self.tol)
            core = size[body] <= 2
            free_ = core.copy()
            for i, j in E.neighbour_pairs(np.ascontiguousarray(P_in), 1.45):
                if core[i] and size[body[j]] <= 12:
                    free_[j] = True
                if core[j] and size[body[i]] <= 12:
                    free_[i] = True
            # Dual-force selective bar unwelding!
            if unweld_topk > 0:
                try:
                    _, forces, _ = E.skeleton(P_in)
                    bar_load = np.zeros(len(size), dtype=np.float64)
                    for ri, rj, lam in forces:
                        bar_load[body[ri]] += lam
                        if rj >= 0:
                            bar_load[body[rj]] += lam
                    tilt = np.zeros(len(size))
                    tilt[body] = E.fold(P_in[:, 2])
                    # Only consider locked tilted bars (size >= 3 and not already mostly free)
                    cand_bars = [
                        b for b in range(len(size))
                        if size[b] >= 3 and abs(tilt[b]) > 0.02 and bar_load[b] > 1e-6 and not np.all(free_[body == b])
                    ]
                    cand_bars.sort(key=lambda b: -bar_load[b])
                    for b in cand_bars[:unweld_topk]:
                        members = np.where(body == b)[0]
                        # If bar is very long (>18), unweld its 12 most-loaded squares to keep LP crisp
                        if len(members) > 18:
                            sq_load = np.zeros(len(P_in), dtype=np.float64)
                            for ri, rj, lam in forces:
                                if body[ri] == b:
                                    sq_load[ri] += lam
                                if rj >= 0 and body[rj] == b:
                                    sq_load[rj] += lam
                            top_m = members[np.argsort(-sq_load[members])[:12]]
                            free_[top_m] = True
                        else:
                            free_[members] = True
                except Exception:
                    pass
            loose = np.where(free_)[0]
            self.C = E.Compactor(P_in, self.tol, singles=loose)
            self.P = self.C.P
            self.S = E.extent(self.P)[1]
            self.loose = np.zeros(len(P_in), bool)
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

    return UnweldedHopper(P, seed=seed, tol=tol)


def _free_compact_polish(P):
    """Zero-MU free compaction at escalating tolerances (block_compact idea)."""
    class FreeComp(E.Compactor):
        MU = 0.0
    best_P = P
    best_S = E.side(P)
    for tol in (1e-3, 1e-4):
        try:
            Q, S, ov = FreeComp(best_P, tol=tol).compact(best_P, max_iter=150, patience=3)
            Q2, S2, ov2 = FreeComp(Q, tol=1e-7).compact(Q, max_iter=150, patience=3)
            for cand, sc, ovc in ((Q, S, ov), (Q2, S2, ov2)):
                if ovc < 2e-9 and sc < best_S - 1e-11:
                    best_P = cand
                    best_S = sc
        except Exception:
            pass
    return best_P, best_S


def _worker(job):
    n, P0, seed, seconds, unweld_topk, mode, del_idx = job
    try:
        P_start = P0.copy()
        if mode == 'delete1':
            P_start = E.to_origin(np.delete(P0, del_idx, axis=0))
            body, _, _, size = E.find_bodies(P_start, 1e-3)
            core = size[body] <= 2
            free_ = core.copy()
            for u, v in E.neighbour_pairs(np.ascontiguousarray(P_start), 1.45):
                if core[u] and size[body[v]] <= 12:
                    free_[v] = True
                if core[v] and size[body[u]] <= 12:
                    free_[u] = True
            P_start, _, _ = E.Compactor(P_start, 1e-3, singles=np.where(free_)[0]).compact(P_start, max_iter=60, patience=2)
        S_orig = E.side(E.to_origin(P0)) if mode != 'delete1' else None
        H = _make_unwelded_hopper(P_start, seed=seed, tol=1e-3, unweld_topk=unweld_topk)
        if not H.applicable():
            return (n, mode, seed, None, None, 0, "not_applicable")
        Q, S = H.run(seconds)
        Q, S = _free_compact_polish(Q)
        Q = E.to_origin(E.open_contacts(Q))
        return (n, mode, seed, Q, float(E.side(Q)), int(H.stats['trials']), "ok")
    except Exception as ex:
        return (n, mode, seed, None, None, 0, repr(ex)[:120])


def main():
    global E
    t0 = time.time()
    E = setup_sq_engine()
    # Warm up numba before forking!
    _p_warm = E.to_origin(np.array([[.5, .5, 0.], [1.5, .5, 0.], [.5, 1.5, 0.], [1.5, 1.5, 0.], [2.5, .5, 0.1]]))
    _h = _make_unwelded_hopper(_p_warm, seed=0, unweld_topk=1)
    if _h.applicable():
        _h.run(1)

    sub_hits = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    sub_hits = [p for p in sub_hits if 'squares-in-squares-union-register-packings' in p] or sub_hits
    base_path = Path(sub_hits[0])
    print(f"Base: {base_path}", flush=True)
    df = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    by_n = {}
    side_base = {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = g[['x', 'y', 'angle']].astype(np.float64).to_numpy()
        by_n[int(n_val)] = arr
        side_base[int(n_val)] = float(E.side(arr))

    # Build targeted job list (4 CPU cores -> 16 jobs ~ 4 rounds x 150s = ~10 min total!)
    # 1. Dual-force unwelded hopper on highest-lock open-gap puzzles (qiuqiuh 765254)
    locked_targets = [
        (997, 2), (786, 2), (602, 2), (378, 2),
        (730, 2), (842, 2), (901, 2), (962, 2),
        (341, 2), (234, 1), (261, 1), (332, 1),
    ]
    jobs = [(n, by_n[n], 1000 + i, 150, topk, 'unwelded', -1) for i, (n, topk) in enumerate(locked_targets)]

    # 2. Delete-1 near-miss targets from goodpjw2008/targets.csv (excluding already-won 654)
    tg_hits = sorted(glob.glob('/kaggle/input/**/targets.csv', recursive=True))
    if tg_hits:
        tg = pd.read_csv(tg_hits[0]).sort_values('gap')
        seen = set()
        for r in tg.itertuples():
            nn, rem = int(r.n), int(r.removed)
            if nn == 654 or (nn, rem) in seen:
                continue
            seen.add((nn, rem))
            jobs.append((nn, by_n[nn + 1], 2000 + len(seen), 150, 1, 'delete1', rem))
            if len(seen) >= 4:
                break

    print(f"Dispatching {len(jobs)} jobs across 4 CPU workers...", flush=True)
    wins = {}
    logs = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, mode, seed, Q, S_end, trials, status in pool.imap_unordered(_worker, jobs, chunksize=1):
            S0 = side_base[n]
            won = False
            gain = 0.0
            if Q is not None and S_end is not None and S_end < S0 - 1e-10:
                ok, s_cert, why = certify_arrays(Q)
                if ok and s_cert < S0 - 1e-10:
                    if n not in wins or s_cert < wins[n][0]:
                        wins[n] = (s_cert, Q)
                        side_base[n] = s_cert
                        won = True
                        gain = (S0 - s_cert) / math.sqrt(n)
            rec = {"n": n, "mode": mode, "seed": seed, "S0": S0, "S_end": S_end, "trials": trials, "status": status, "won": won, "gain_score": gain}
            logs.append(rec)
            print(f"  done n={n} [{mode} s={seed}] trials={trials} S0={S0:.9f} -> {S_end} {'WIN!' if won else ''}", flush=True)

    out_dir = Path('/kaggle/working')
    if wins:
        for n, (s_cert, arr) in wins.items():
            mask = (df['n'].astype(int) == n).to_numpy()
            idxs = np.flatnonzero(mask)
            sids = df['square_id'].to_numpy()[mask].astype(int)
            df.iloc[idxs, df.columns.get_loc('x')] = [repr(float(arr[s, 0])) for s in sids]
            df.iloc[idxs, df.columns.get_loc('y')] = [repr(float(arr[s, 1])) for s in sids]
            df.iloc[idxs, df.columns.get_loc('angle')] = [repr(float(arr[s, 2])) for s in sids]
        df.to_csv(out_dir / 'submission.csv', index=False)
        print(f"Wrote updated submission.csv with wins on {sorted(wins.keys())}", flush=True)

    report = {
        "runtime_sec": round(time.time() - t0, 1),
        "n_jobs": len(jobs),
        "n_wins": len(wins),
        "total_gain_score": sum(r["gain_score"] for r in logs),
        "wins": {str(n): s for n, (s, _) in wins.items()},
        "logs": logs,
    }
    (out_dir / 'phase4_cpu_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 CPU REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
