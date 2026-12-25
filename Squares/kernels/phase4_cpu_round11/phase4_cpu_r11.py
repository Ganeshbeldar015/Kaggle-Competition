"""Phase 4 Round 11 CPU Kernel: Controlled Weight Optimization & Ablation + Apply Best Profile.

Pure apples-to-apples benchmark anchored on r10 (22.048109846830226):
  Optimizes the 5 core continuous/discrete weights inside sq_engine (Ross Wade, CC BY 4.0):
    1. Compactor.MU      (LP movement-price penalty weight)
    2. Hopper force exp  (w = (load^alpha + eps*mean) * loose)
    3. max_bar           (bar-length unwelding threshold)
    4. Move geometry     (room prob, eta range, rho radius range, cluster cap)
    5. open_contacts eps (smallest outward safety margin passing exact mpmath.iv round-trip)

Stage A (Benchmark, ~10 min wall on 4 CPUs):
  Tests 5 weight profiles x 4 hot targets (689, 806, 977, 414) x 120s each.
  Logs exact trials, fit, promising, wins, and certified score gain per profile.

Stage B (Apply Winner, ~16 min wall):
  Selects the winning profile (by certified gain, tie-break by promising rate -> fit rate),
  runs 2 extra seeds x 240s on top 8 active targets (689, 806, 977, 976, 414, 637, 743, 853),
  keeps strict best-per-n, tightens open_contacts margin ONLY if exact mpmath.iv accepts it,
  and cascades L-lift / delete-1 / corner-box cuts.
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


PROFILES = {
    "baseline": {
        "mu": 1e-4, "alpha": 1.0, "floor": 0.0, "max_bar": 12,
        "room_p": 0.60, "eta_lo": 0.03, "eta_hi": 0.12,
        "rho_lo": 1.0, "rho_hi": 2.3, "max_cluster": 9, "pal_p": 0.25,
    },
    "mu0_sharp": {
        "mu": 0.0, "alpha": 1.5, "floor": 0.02, "max_bar": 12,
        "room_p": 0.65, "eta_lo": 0.04, "eta_hi": 0.16,
        "rho_lo": 1.2, "rho_hi": 2.6, "max_cluster": 12, "pal_p": 0.30,
    },
    "balanced_sqrt": {
        "mu": 1e-5, "alpha": 0.5, "floor": 0.10, "max_bar": 18,
        "room_p": 0.75, "eta_lo": 0.05, "eta_hi": 0.22,
        "rho_lo": 1.3, "rho_hi": 3.0, "max_cluster": 14, "pal_p": 0.30,
    },
    "unweld_wide": {
        "mu": 0.0, "alpha": 0.7, "floor": 0.05, "max_bar": 24,
        "room_p": 0.80, "eta_lo": 0.06, "eta_hi": 0.28,
        "rho_lo": 1.4, "rho_hi": 3.3, "max_cluster": 16, "pal_p": 0.30,
    },
    "uniform_loose": {
        "mu": 1e-4, "alpha": 0.1, "floor": 0.25, "max_bar": 16,
        "room_p": 0.70, "eta_lo": 0.04, "eta_hi": 0.18,
        "rho_lo": 1.2, "rho_hi": 2.8, "max_cluster": 12, "pal_p": 0.25,
    },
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


def tighten_open_contacts(P, base_S):
    """Find smallest outward margin passing exact mpmath.iv round-trip."""
    best_P, best_S = E.to_origin(E.open_contacts(P, target=3e-12)), base_S
    for tgt in (1e-12, 3e-13, 1e-13, 5e-14):
        try:
            cand = E.to_origin(E.open_contacts(P, target=tgt))
            ok, sc, _ = certify_arrays(cand)
            if ok and sc < best_S - 1e-14:
                best_P, best_S = cand, sc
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


def _worker(args):
    pname, n, seed, secs = args
    cfg = PROFILES[pname]
    S0 = SIDE[n]
    P0 = BY_N[n]
    try:
        H = make_weighted_hopper(P0, cfg, seed)
        stats = {"trials": 0, "fit": 0, "promising": 0, "wins": 0}
        Q_end = P0
        if H.applicable():
            Q_end, _ = H.run(secs)
            stats = dict(H.stats)
        Q_fc, S_fc = free_compact(Q_end, iters=320)
        Q_op = E.to_origin(E.open_contacts(Q_fc, target=3e-12))
        s_op = float(E.side(Q_op))
        return (pname, n, seed, S0, s_op, Q_op, stats, None)
    except Exception as ex:
        return (pname, n, seed, S0, None, None, {"trials": 0, "fit": 0, "promising": 0, "wins": 0}, str(ex))


def apply_closures(own_wins):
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
                    added.append({"n": n, "from": n + 1, "op": "delete", "L": sc, "gain": gain})
                    print(f"  [CASCADE DELETE] {n+1}->{n}: L={sc:.10f} (gain {gain:.3e})", flush=True)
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

    all_csvs = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    r10_path = Path([p for p in all_csvs if 'sis-phase4-cpu-r10' in p][0])
    df = pd.read_csv(r10_path, dtype=str, keep_default_na=False)
    BY_N, SIDE = {}, {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        n = int(n_val)
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = E.to_origin(g[['x', 'y', 'angle']].astype(np.float64).to_numpy())
        BY_N[n] = arr
        SIDE[n] = float(E.side(arr))
    start_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    print(f"Base r10 total (est): {start_total:.12f}", flush=True)

    # Stage A: Controlled weight ablation on 4 hot targets (120s each, fixed seed per n)
    bench_ns = [689, 806, 977, 414]
    a_jobs = [(pn, n, 15000 + n, 120) for pn in PROFILES for n in bench_ns]
    print(f"[Stage A] Benchmarking {len(PROFILES)} weight profiles x {len(bench_ns)} targets ({len(a_jobs)} jobs x 120s)...", flush=True)
    profile_agg = {
        pn: {"params": PROFILES[pn], "total_gain": 0.0, "wins": 0, "trials": 0, "fit": 0, "promising": 0, "inner_wins": 0, "runs": []}
        for pn in PROFILES
    }
    own_wins = {}
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for pname, n, seed, S0, s_est, Q, stats, err in pool.imap_unordered(_worker, a_jobs, chunksize=1):
            gain = 0.0
            won = False
            if Q is not None and s_est is not None and s_est < S0 - 1e-11:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < S0 - 1e-11:
                    gain = (S0 - s_cert) / math.sqrt(n)
                    won = True
                    if s_cert < SIDE[n] - 1e-11:
                        SIDE[n], BY_N[n] = s_cert, Q
                        own_wins[n] = (s_cert, Q, f"stageA:{pname}")
            ag = profile_agg[pname]
            ag["total_gain"] += gain
            ag["wins"] += int(won)
            ag["trials"] += int(stats["trials"])
            ag["fit"] += int(stats["fit"])
            ag["promising"] += int(stats["promising"])
            ag["inner_wins"] += int(stats["wins"])
            ag["runs"].append({"n": n, "S0": S0, "S_end": s_est, "gain": gain, "won": won, "stats": stats, "err": err})
            print(f"  [A:{pname}] n={n} trials={stats['trials']} fit={stats['fit']} prom={stats['promising']} inner={stats['wins']} gain={gain:.3e}{' ERR='+err[:40] if err else ''}", flush=True)

    # Select winning weight profile: highest certified total_gain, then promising rate, then fit rate
    ranked = sorted(
        profile_agg.items(),
        key=lambda kv: (
            kv[1]["total_gain"],
            kv[1]["inner_wins"],
            kv[1]["promising"] / max(1, kv[1]["trials"]),
            kv[1]["fit"] / max(1, kv[1]["trials"]),
        ),
        reverse=True,
    )
    winner_name = ranked[0][0]
    print(f"[Stage A DONE] Winning weight profile: {winner_name} (gain={ranked[0][1]['total_gain']:.3e}, inner_wins={ranked[0][1]['inner_wins']}, prom={ranked[0][1]['promising']}, fit={ranked[0][1]['fit']})", flush=True)

    # Stage B: Apply winning weight profile across top 8 active targets (2 seeds x 240s each)
    hot_ns = [689, 806, 977, 976, 414, 637, 743, 853]
    b_jobs = [(winner_name, n, 16000 + i * 10 + s, 240) for i, n in enumerate(hot_ns) for s in range(2)]
    print(f"[Stage B] Applying winner '{winner_name}' on {len(hot_ns)} targets x 2 seeds x 240s...", flush=True)
    stage_b_logs = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for pname, n, seed, S0, s_est, Q, stats, err in pool.imap_unordered(_worker, b_jobs, chunksize=1):
            gain = 0.0
            won = False
            if Q is not None and s_est is not None and s_est < SIDE[n] - 1e-11:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < SIDE[n] - 1e-11:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    SIDE[n], BY_N[n] = s_cert, Q
                    own_wins[n] = (s_cert, Q, f"stageB:{pname}_s{seed}")
                    won = True
                    print(f"  [B WIN!!] n={n} [{pname}] -> {s_cert:.10f} (gain {gain:.3e})", flush=True)
            stage_b_logs.append({"n": n, "seed": seed, "S0": S0, "S_end": s_est, "gain": gain, "won": won, "stats": stats, "err": err})
            print(f"  [B done] n={n} s={seed} trials={stats['trials']} fit={stats['fit']} prom={stats['promising']} {'WIN!' if won else ''}", flush=True)

    # Tighten open_contacts margin ONLY on modified winners (strict exact mpmath.iv verification)
    tightened = []
    for n in sorted(list(own_wins.keys())):
        old_S, arr, src = own_wins[n]
        t_arr, t_S = tighten_open_contacts(arr, old_S)
        if t_S < old_S - 1e-14:
            SIDE[n], BY_N[n] = t_S, t_arr
            own_wins[n] = (t_S, t_arr, src + "+tight_eps")
            tightened.append({"n": n, "old_L": old_S, "new_L": t_S, "gain": (old_S - t_S) / math.sqrt(n)})

    casc = apply_closures(own_wins)

    out_dir = Path('/kaggle/working')
    if own_wins:
        ix, iy, ia = df.columns.get_loc('x'), df.columns.get_loc('y'), df.columns.get_loc('angle')
        n_col = df['n'].astype(int).to_numpy()
        sid_col = df['square_id'].astype(int).to_numpy()
        for n, (s_cert, arr, src) in own_wins.items():
            idxs = np.flatnonzero(n_col == n)
            sids = sid_col[idxs]
            df.iloc[idxs, ix] = [repr(float(arr[s, 0])) for s in sids]
            df.iloc[idxs, iy] = [repr(float(arr[s, 1])) for s in sids]
            df.iloc[idxs, ia] = [repr(float(arr[s, 2])) for s in sids]
        df.to_csv(out_dir / 'submission.csv', index=False)
        print(f"Wrote submission.csv with {len(own_wins)} verified improvements", flush=True)

    new_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    report = {
        "runtime_sec": round(time.time() - t0, 1),
        "start_total_est": start_total,
        "new_total_est": new_total,
        "delta_total": start_total - new_total,
        "winner_profile": winner_name,
        "profile_ranking": [
            {
                "profile": pn,
                "params": d["params"],
                "total_gain": d["total_gain"],
                "wins": d["wins"],
                "inner_wins": d["inner_wins"],
                "trials": d["trials"],
                "fit": d["fit"],
                "promising": d["promising"],
                "fit_rate": round(d["fit"] / max(1, d["trials"]), 5),
                "prom_rate": round(d["promising"] / max(1, d["trials"]), 5),
                "runs": d["runs"],
            }
            for pn, d in ranked
        ],
        "stage_b_logs": stage_b_logs,
        "tightened_eps": tightened,
        "cascades": casc,
        "own_wins": [{"n": n, "L": v[0], "src": v[2]} for n, v in sorted(own_wins.items())],
    }
    (out_dir / 'phase4_cpu_r11_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 R11 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
