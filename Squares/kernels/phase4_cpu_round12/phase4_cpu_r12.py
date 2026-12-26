"""Phase 4 Round 12 CPU Kernel: Adaptive Weight-Optimized Curriculum Hopper (r11 winner!)
+ Fresh Merge (goodpjw2008 22.04729 + alexchilton + jinusun + r11) + Transplant + Cascade.

Built directly on r11's verified weight ablation (same 4 targets, same 120s, same seeds):
  #1 balanced_sqrt (MU=1e-5, alpha=0.5, floor=0.10, max_bar=18, room_p=0.75, eta=[0.05,0.22],
                    rho=[1.3,3.0], max_cluster=14): -2.4487e-6 (337x baseline!! 4/4 wins)
  #2 uniform_loose (MU=1e-4, alpha=0.1, floor=0.25, max_bar=16): -2.1492e-6 (296x baseline, 2.3x faster!)
  #3 mu0_sharp     (MU=0.0,  alpha=1.5, floor=0.02, max_bar=12): 0.429% prom_rate (61x baseline!)
  #5 baseline      (MU=1e-4, alpha=1.0, floor=0.00, max_bar=12): -7.2594e-9 (1x)

Efficiency upgrades in r12:
  1. Two-phase Curriculum Weight Schedule per target:
       Phase 1 (60% time): balanced_sqrt (best total gain, 337x baseline!)
       Phase 2 (40% time): mu0_focus (MU=0.0, alpha=1.2, floor=0.05, max_bar=14 — 61x prom_rate!)
       Early-exit if Phase 1 hits 0 promising moves after 90s on a stale target, saving CPU for fresh donors!
  2. Strict exact-certified merge (verbatim decimal strings kept for untouched rows) of:
       r11 + goodpjw2008 (22.04729, CC BY 4.0) + alexchilton (Apache 2.0) + jinusun (CC BY 4.0).
  3. Immediate transplant(up/dn) across ALL freshly improved donors (295, 966, 704, 759, 687, ...!).
  4. Removed dead tight_eps sweep (r11 proved 0 gains below 3e-12).
  5. Full L-lift + delete-1 + corner-box (1-2 layer) cascade + exact mpmath.iv certification!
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


def certify_rows(rows: list[tuple[str, str, str]], n: int):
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


def certify_arrays(P: np.ndarray):
    rows = [(repr(float(P[i, 0])), repr(float(P[i, 1])), repr(float(P[i, 2]))) for i in range(len(P))]
    return certify_rows(rows, len(P))


# --- Optimized weight profiles derived from r11 ablation ---
W_EXPLORE = {
    "mu": 1e-5, "alpha": 0.5, "floor": 0.10, "max_bar": 18,
    "room_p": 0.75, "eta_lo": 0.05, "eta_hi": 0.22,
    "rho_lo": 1.3, "rho_hi": 3.0, "max_cluster": 14, "pal_p": 0.30,
}
W_FOCUS = {
    "mu": 0.0, "alpha": 1.2, "floor": 0.05, "max_bar": 14,
    "room_p": 0.65, "eta_lo": 0.04, "eta_hi": 0.16,
    "rho_lo": 1.2, "rho_hi": 2.6, "max_cluster": 12, "pal_p": 0.30,
}

E = None
BY_N = None
SIDE = None


def free_compact(P, iters=320):
    class FreeComp(E.Compactor):
        MU = 0.0
    best_P, best_S = E.to_origin(P), float(E.side(P))
    for tol in (1e-3, 1e-4, 1e-7):
        try:
            Q, S, ov = FreeComp(best_P, tol=tol).compact(best_P, max_iter=iters, patience=5)
            if ov < 2e-9 and S < best_S - 1e-11:
                best_P, best_S = Q, float(S)
        except Exception:
            pass
    return best_P, best_S


def make_weighted_hopper(P, cfg, seed):
    mu_val = cfg["mu"]

    class WeightedComp(E.Compactor):
        MU = mu_val

    class WeightedHopper(E.Hopper):
        def reset(self, P_in):
            t = time.perf_counter()
            body, kind, start, size = E.find_bodies(P_in, self.tol)
            core = size[body] <= 2
            free_ = core.copy()
            max_bar = cfg["max_bar"]
            for i, j in E.neighbour_pairs(np.ascontiguousarray(P_in), 1.45):
                if core[i] and size[body[j]] <= max_bar:
                    free_[j] = True
                if core[j] and size[body[i]] <= max_bar:
                    free_[i] = True
            loose = np.where(free_)[0]
            self.C = WeightedComp(P_in, self.tol, singles=loose)
            self.P = self.C.P
            self.S = E.extent(self.P)[1]
            self.loose = np.zeros(len(P_in), bool)
            self.loose[loose] = True
            self.L = E.LocalLP(self.C)
            raw = np.maximum(np.nan_to_num(self.L.loads(), nan=0.0, posinf=0.0, neginf=0.0), 0.0) * self.loose
            pos_mean = float(raw[raw > 0].mean()) if np.any(raw > 0) else 0.0
            if pos_mean > 0.0:
                self.w = (np.power(raw, cfg["alpha"]) + cfg["floor"] * (pos_mean ** cfg["alpha"])) * self.loose
            else:
                self.w = self.loose.astype(float)
            tilts = E.fold(self.P[:, 2])
            tilts = tilts[np.abs(tilts) > 0.02]
            self.palette = np.concatenate([[0.0], np.unique(np.round(tilts, 3))[:8]])
            self.cen = E.body_centres(self.P, self.C.body, self.C.size)
            self.C.direction(self.P, self.S)
            self.C.repair(self.P)
            self.warm = dict(self.C.basis)
            self.history.append((time.time() - self.t0, self.S))
            self.clock['reset'] += time.perf_counter() - t

        def trial(self):
            rng = self.rng
            P_ = self.P
            S_ = self.S
            C = self.C
            self.stats['trials'] += 1
            i0 = rng.choice(len(P_), p=self.w / self.w.sum())
            c0 = P_[i0, :2] + rng.normal(0, 0.4, 2)
            rho = rng.uniform(cfg["rho_lo"], cfg["rho_hi"])
            d = np.hypot(P_[:, 0] - c0[0], P_[:, 1] - c0[1])
            cluster = np.where((d < rho) & self.loose)[0]
            if len(cluster) == 0 or len(cluster) > cfg["max_cluster"]:
                return False
            near = np.where(d < rho + 1.5)[0]
            ring = np.where((d >= rho + 1.5) & (d < rho + 3.9))[0]
            sub = np.concatenate([near, ring])
            free = np.zeros(len(sub), np.bool_)
            free[:len(near)] = self.loose[near] | (d[near] < rho)
            Q = P_.copy()
            room = rng.random() < cfg["room_p"]
            if room:
                eta = rng.uniform(cfg["eta_lo"], cfg["eta_hi"])
                axis = int(rng.integers(2))
                up = self.cen[C.body, axis] > c0[axis] + rng.uniform(-1.0, 1.0)
                Q[up, axis] += eta
                if E.min_gap_over(Q, C.near) < -1e-9:
                    return False
            pal_cut = 0.35 + cfg["pal_p"]
            for i in cluster:
                Q[i, :2] += rng.normal(0, 0.12 if rng.random() < 0.5 else 0.3, 2)
                u = rng.random()
                if u < 0.35:
                    pass
                elif u < pal_cut:
                    Q[i, 2] = rng.choice(self.palette)
                elif u < pal_cut + 0.20:
                    Q[i, 2] += rng.normal(0, 0.05)
                else:
                    Q[i, 2] = rng.uniform(-0.78, 0.78)
            t = time.perf_counter()
            R, E_val = E.relax(Q[sub], free, S_ + (eta if room else 0.0) + 1e-9, 250, 1e-16)
            if E_val <= 1e-14 and room:
                Q[near] = R[:len(near)]
                Q[up, axis] -= eta
                R, E_val = E.relax(Q[sub], free, S_ + 1e-9, 250, 1e-16)
            self.clock['relax'] += time.perf_counter() - t
            if E_val > 1e-14:
                return False
            Q[near] = R[:len(near)]
            shift = np.abs(Q[near] - P_[near]).max(axis=1)
            if shift.max() < 1e-3:
                return False
            Q[near[shift <= 1e-9]] = P_[near[shift <= 1e-9]]
            self.stats['fit'] += 1
            t = time.perf_counter()
            pred = self.L.evaluate(Q, near[shift > 1e-9])
            self.clock['local_lp'] += time.perf_counter() - t
            if pred is None or pred > S_ - 2e-8:
                return False
            self.stats['promising'] += 1
            t = time.perf_counter()
            C.basis = dict(self.warm)
            Q2, S2, ov = C.compact(Q, max_iter=60, patience=1)
            self.clock['compact'] += time.perf_counter() - t
            if ov > 2e-9 or S2 > S_ - 1e-8:
                if not np.array_equal(C.anchor, self.P[:, :2]):
                    C.build(self.P, np.where(self.loose)[0])
                C.P = self.P
                return False
            self.stats['wins'] += 1
            self.reset(Q2)
            return True

    return WeightedHopper(E.to_origin(P), seed=seed, tol=1e-3)


def _curriculum_worker(args):
    n, seed, secs1, secs2, is_fresh = args
    S0 = SIDE[n]
    P_cur = BY_N[n]
    S_cur = S0
    stats1 = {"trials": 0, "fit": 0, "promising": 0, "wins": 0}
    stats2 = {"trials": 0, "fit": 0, "promising": 0, "wins": 0}
    early_stopped = False
    try:
        # Phase 1: balanced_sqrt (r11 #1 winner — 337x baseline!)
        H1 = make_weighted_hopper(P_cur, W_EXPLORE, seed)
        if H1.applicable():
            Q1, S1 = H1.run(secs1)
            stats1 = dict(H1.stats)
            if S1 < S_cur - 1e-11:
                P_cur, S_cur = Q1, float(S1)
        # Early stop stale non-fresh targets with 0 promising moves to boost efficiency!
        if (not is_fresh) and stats1["promising"] == 0 and stats1["wins"] == 0:
            early_stopped = True
        else:
            # Phase 2: mu0_focus (MU=0.0, 61x baseline prom_rate!)
            H2 = make_weighted_hopper(P_cur, W_FOCUS, seed + 500)
            if H2.applicable():
                Q2, S2 = H2.run(secs2)
                stats2 = dict(H2.stats)
                if S2 < S_cur - 1e-11:
                    P_cur, S_cur = Q2, float(S2)
        Q_fc, S_fc = free_compact(P_cur, iters=320)
        Q_op = E.to_origin(E.open_contacts(Q_fc, target=3e-12))
        return (n, seed, S0, float(E.side(Q_op)), Q_op, stats1, stats2, early_stopped, None)
    except Exception as ex:
        return (n, seed, S0, None, None, stats1, stats2, early_stopped, str(ex))


def _load_df_by_n(path: Path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {'n', 'square_id', 'x', 'y', 'angle'}.issubset(df.columns):
        return {}
    out = {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        n = int(n_val)
        if not (1 <= n <= 1000) or len(g) != n:
            continue
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        if list(g['_sid']) != list(range(n)):
            continue
        rows = list(zip(g['x'].tolist(), g['y'].tolist(), g['angle'].tolist()))
        arr = E.to_origin(g[['x', 'y', 'angle']].astype(np.float64).to_numpy())
        out[n] = (rows, arr, float(E.side(arr)))
    return out


def _trans_worker(args):
    n, up = args
    try:
        out = E.transplant(BY_N[n], up)
        if out is None:
            return None
        Q, S, _, _ = out
        m = len(Q)
        if 1 <= m <= 1000 and S < SIDE[m] - 1e-9:
            Qp, Sp = free_compact(Q, iters=300)
            return (n, up, m, float(Sp), E.to_origin(E.open_contacts(Qp)))
    except Exception:
        pass
    return None


def apply_closures(own_wins, verbatim_wins):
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
                        own_wins[n2] = (sc, Q, f"L-lift({n})")
                        verbatim_wins.pop(n2, None)
                        added.append({"n": n2, "from": n, "op": "L-lift", "L": sc, "gain": gain})
                        print(f"  [CASCADE L-LIFT] {n}->{n2}: L={sc:.10f} (gain {gain:.3e})", flush=True)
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
                    own_wins[n] = (sc, Q, f"delete({n+1})")
                    verbatim_wins.pop(n, None)
                    added.append({"n": n, "from": n + 1, "op": "delete", "L": sc, "gain": gain})
                    print(f"  [CASCADE DELETE] {n+1}->{n}: L={sc:.10f} (gain {gain:.3e})", flush=True)
                    changed = True
        for n in range(100, 1001):
            P = BY_N[n]
            S = SIDE[n]
            if S < 6.0:
                continue
            hw = 0.5 * (np.abs(np.cos(P[:, 2])) + np.abs(np.sin(P[:, 2])))
            xlo, xhi, ylo, yhi = P[:, 0] - hw, P[:, 0] + hw, P[:, 1] - hw, P[:, 1] + hw
            for layers in (1, 2):
                B = S - float(layers) + 1e-6
                for cx in (0, 1):
                    for cy in (0, 1):
                        lx = 0.0 if cx == 0 else float(layers)
                        ly = 0.0 if cy == 0 else float(layers)
                        keep = (xlo >= lx - 1e-6) & (xhi <= lx + B) & (ylo >= ly - 1e-6) & (yhi <= ly + B)
                        m = int(keep.sum())
                        if 10 <= m < n and (S - float(layers)) < SIDE[m] - 1e-9:
                            Q = E.to_origin(E.open_contacts(P[keep]))
                            ok, sc, _ = certify_arrays(Q)
                            if ok and sc < SIDE[m] - 1e-9:
                                gain = (SIDE[m] - sc) / math.sqrt(m)
                                SIDE[m], BY_N[m] = sc, Q
                                own_wins[m] = (sc, Q, f"cbox({n},L{layers},c{cx}{cy})")
                                verbatim_wins.pop(m, None)
                                added.append({"n": m, "from": n, "op": f"cbox_L{layers}", "L": sc, "gain": gain})
                                print(f"  [CASCADE CBOX] {n}-L{layers}->{m}: L={sc:.10f} (gain {gain:.3e})", flush=True)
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

    all_csvs = sorted(glob.glob('/kaggle/input/**/*.csv', recursive=True))
    r11_path = Path([p for p in all_csvs if 'sis-phase4-cpu-r11' in p][0])
    df = pd.read_csv(r11_path, dtype=str, keep_default_na=False)
    BY_N, SIDE = {}, {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        n = int(n_val)
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = E.to_origin(g[['x', 'y', 'angle']].astype(np.float64).to_numpy())
        BY_N[n] = arr
        SIDE[n] = float(E.side(arr))
    start_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    print(f"Base r11 total (est): {start_total:.12f}", flush=True)

    # Phase A: Merge fresh CC BY 4.0 / Apache 2.0 datasets (verbatim strings, exact mpmath.iv!)
    cand_paths = [
        Path(p) for p in all_csvs
        if 'sis-phase4-cpu-r11' not in p
        and 'sample_submission' not in p
        and os.path.getsize(p) > 5_000_000
        and p.endswith('.csv')
    ]
    print("Public candidate CSVs:", [str(p) for p in cand_paths], flush=True)
    verbatim_wins = {}
    own_wins = {}
    merged_log = []
    fresh_gains = {}
    for cp in cand_paths:
        label = f"{cp.parent.name}/{cp.name}"
        loaded = _load_df_by_n(cp)
        cnt = 0
        for n, (rows, arr, s_est) in sorted(loaded.items()):
            if s_est < SIDE[n] - 1e-12:
                ok, s_cert, why = certify_rows(rows, n)
                if ok and s_cert < SIDE[n] - 1e-12:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    print(f"  [PUB MERGE] n={n}: {SIDE[n]:.10f} -> {s_cert:.10f} (gain {gain:.3e}) [{label}]", flush=True)
                    SIDE[n], BY_N[n] = s_cert, arr
                    verbatim_wins[n] = (rows, label, gain, s_cert)
                    merged_log.append({"n": n, "source": label, "L": s_cert, "gain": gain})
                    fresh_gains[n] = fresh_gains.get(n, 0.0) + gain
                    cnt += 1
        print(f"  {label}: merged {cnt} upgrades", flush=True)

    post_merge_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    fresh_ranked = [n for n, g in sorted(fresh_gains.items(), key=lambda kv: -kv[1]) if g > 1e-9]
    print(f"Post-merge total (est): {post_merge_total:.12f}, top fresh={fresh_ranked[:20]}", flush=True)

    casc = apply_closures(own_wins, verbatim_wins)
    for rec in casc:
        if rec["n"] not in fresh_ranked:
            fresh_ranked.append(rec["n"])

    # Phase B: Transplant sweep across ALL fresh donors (295, 966, 704, 759, 687, ...!)
    t_donors = sorted(set(fresh_ranked) | {295, 687, 689, 704, 759, 966, 976, 977, 806, 853})
    t_jobs = [(n, up) for n in t_donors for up in (True, False)]
    print(f"[Phase B] Transplant sweep on {len(t_donors)} donors ({len(t_jobs)} jobs)...", flush=True)
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for res in pool.imap_unordered(_trans_worker, t_jobs, chunksize=4):
            if res is None:
                continue
            n, up, m, s_est, Q = res
            if s_est < SIDE[m] - 1e-9:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < SIDE[m] - 1e-9:
                    gain = (SIDE[m] - s_cert) / math.sqrt(m)
                    print(f"  [OWN TRANSPLANT] {n}({'up' if up else 'dn'})->{m}: {SIDE[m]:.10f} -> {s_cert:.10f} (gain {gain:.3e})", flush=True)
                    SIDE[m], BY_N[m] = s_cert, Q
                    own_wins[m] = (s_cert, Q, f"transplant({n},{'up' if up else 'dn'})")
                    verbatim_wins.pop(m, None)
                    if m not in fresh_ranked:
                        fresh_ranked.insert(0, m)

    # Phase C: Curriculum Hopper (balanced_sqrt 60% -> mu0_focus 40% w/ early-exit!)
    # Top 8 fresh/high-value donors get 2 seeds x (150s + 100s); next 10 get 1 seed x (120s + 80s).
    hot_seed_list = []
    for n in fresh_ranked + [689, 806, 977, 976, 853, 687, 295, 966, 704, 759, 644, 808, 370]:
        if n in BY_N and n not in hot_seed_list:
            hot_seed_list.append(n)
    c_jobs = []
    for i, n in enumerate(hot_seed_list[:8]):
        is_f = n in fresh_gains and fresh_gains[n] > 1e-7
        c_jobs.append((n, 17000 + i * 10, 150, 100, is_f))
        c_jobs.append((n, 17000 + i * 10 + 1, 150, 100, is_f))
    for i, n in enumerate(hot_seed_list[8:18]):
        is_f = n in fresh_gains and fresh_gains[n] > 1e-7
        c_jobs.append((n, 17500 + i, 120, 80, is_f))

    print(f"[Phase C] Curriculum Hopper: {len(c_jobs)} jobs (max ~{sum(j[2]+j[3] for j in c_jobs)/4/60:.1f} min wall, faster w/ early-exit)...", flush=True)
    hop_logs = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, seed, S0, s_est, Q, st1, st2, es, err in pool.imap_unordered(_curriculum_worker, c_jobs, chunksize=1):
            won = False
            gain = 0.0
            if Q is not None and s_est is not None and s_est < SIDE[n] - 1e-11:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < SIDE[n] - 1e-11:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    print(f"  [CURRICULUM WIN!!] n={n} s={seed}: {SIDE[n]:.10f} -> {s_cert:.10f} (gain {gain:.3e}) st1={st1['wins']} st2={st2['wins']}", flush=True)
                    SIDE[n], BY_N[n] = s_cert, Q
                    own_wins[n] = (s_cert, Q, f"curriculum_s{seed}")
                    verbatim_wins.pop(n, None)
                    won = True
            hop_logs.append({"n": n, "seed": seed, "S0": S0, "S_end": s_est, "won": won, "gain": gain, "early_stopped": es, "st1": st1, "st2": st2, "err": err})
            print(f"  done n={n} s={seed} es={es} p1=(t={st1['trials']},pr={st1['promising']},w={st1['wins']}) p2=(t={st2['trials']},pr={st2['promising']},w={st2['wins']}) {'WIN!' if won else ''}", flush=True)

    casc.extend(apply_closures(own_wins, verbatim_wins))

    out_dir = Path('/kaggle/working')
    if verbatim_wins or own_wins:
        ix, iy, ia = df.columns.get_loc('x'), df.columns.get_loc('y'), df.columns.get_loc('angle')
        n_col = df['n'].astype(int).to_numpy()
        sid_col = df['square_id'].astype(int).to_numpy()
        for n, (rows, tag, gain, s_cert) in verbatim_wins.items():
            idxs = np.flatnonzero(n_col == n)
            sids = sid_col[idxs]
            df.iloc[idxs, ix] = [rows[s][0] for s in sids]
            df.iloc[idxs, iy] = [rows[s][1] for s in sids]
            df.iloc[idxs, ia] = [rows[s][2] for s in sids]
        for n, (s_cert, arr, src) in own_wins.items():
            idxs = np.flatnonzero(n_col == n)
            sids = sid_col[idxs]
            df.iloc[idxs, ix] = [repr(float(arr[s, 0])) for s in sids]
            df.iloc[idxs, iy] = [repr(float(arr[s, 1])) for s in sids]
            df.iloc[idxs, ia] = [repr(float(arr[s, 2])) for s in sids]
        df.to_csv(out_dir / 'submission.csv', index=False)
        print(f"Wrote submission.csv: {len(verbatim_wins)} public merges, {len(own_wins)} own wins", flush=True)

    new_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    report = {
        "runtime_sec": round(time.time() - t0, 1),
        "start_total_est": start_total,
        "post_merge_total_est": post_merge_total,
        "new_total_est": new_total,
        "delta_from_r11": start_total - new_total,
        "own_delta_beyond_merge": post_merge_total - new_total,
        "weights_used": {"explore": W_EXPLORE, "focus": W_FOCUS},
        "merged_log": merged_log,
        "hop_logs": hop_logs,
        "cascades": casc,
        "own_wins": [{"n": n, "L": v[0], "src": v[2]} for n, v in sorted(own_wins.items())],
    }
    (out_dir / 'phase4_cpu_r12_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 R12 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
