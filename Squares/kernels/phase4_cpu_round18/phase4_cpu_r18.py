"""Phase 4 Round 18: Fresh 2026-12-27 09:47 UTC frontier (22.04633) + SLP polish/convergence.

Credit / provenance:
- Non-monotonic dual-copy trust-region SLP (`contact_step`, `clear_contacts`,
  `damped_path`) adapted from Sargis Khachatryan (`avazaku`),
  https://www.kaggle.com/code/avazaku/977-squares-the-cost-of-fixing-overlaps.
- `sq_engine.py` (CC BY 4.0) by Ross Wade.
- Public datasets merged verbatim (exact mpmath.iv certified):
  goodpjw2008 (CC BY 4.0), alexchilton (Apache 2.0), jinusun (CC BY 4.0).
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
import warnings
from pathlib import Path

import mpmath
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

T_START = time.time()
MAX_WALL_SEC = 40 * 60
CKPT_EVERY_SEC = 10 * 60
OUT_DIR = Path("/kaggle/working")
CKPT_PATH = OUT_DIR / "r18_checkpoint.json"


def setup_sq_engine():
    try:
        import highspy  # noqa: F401
    except ImportError:
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        wheels = sorted(glob.glob(f"/kaggle/input/**/highspy-*{tag}-{tag}-*.whl", recursive=True))
        if wheels:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", wheels[0]],
                check=True,
            )
    hits = sorted(glob.glob("/kaggle/input/**/sq_engine.py", recursive=True))
    sys.path.insert(0, os.path.dirname(hits[0]))
    import sq_engine
    return sq_engine


# --- Exact mpmath.iv certification matching official_metric.py ---
L_DPS = 60
_ESCALATION = [50, 100, 200, 500]
_AABB_PAD = 1e-7


@contextlib.contextmanager
def working_dps(dps):
    oi, om = mpmath.iv.dps, mpmath.mp.dps
    try:
        mpmath.iv.dps = dps
        mpmath.mp.dps = dps
        yield
    finally:
        mpmath.iv.dps = oi
        mpmath.mp.dps = om


def iv_min(v):
    return mpmath.iv.mpf([min(x.a for x in v), min(x.b for x in v)])


def iv_max(v):
    return mpmath.iv.mpf([max(x.a for x in v), max(x.b for x in v)])


def iv_le(a, b):
    try:
        return a <= b
    except ValueError:
        return None


def certify_rows(rows, n):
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
            hd1x, hd1y = 0.5 * cf - 0.5 * sf, 0.5 * sf + 0.5 * cf
            hd2x, hd2y = -0.5 * cf - 0.5 * sf, -0.5 * sf + 0.5 * cf
            corners = [(dfx + hd1x, dfy + hd1y), (dfx + hd2x, dfy + hd2y), (dfx - hd1x, dfy - hd1y), (dfx - hd2x, dfy - hd2y)]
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
            min_ov = float("inf")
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
        for dps in _ESCALATION:
            with working_dps(dps):
                still = []
                for i, j in undecided:
                    _, _, _, _, xi, yi, tai = sq_f[i]
                    _, _, _, _, xj, yj, taj = sq_f[j]
                    cxi, cyi, aiv = mpmath.iv.mpf(xi), mpmath.iv.mpf(yi), mpmath.iv.mpf(tai)
                    cxj, cyj, ajv = mpmath.iv.mpf(xj), mpmath.iv.mpf(yj), mpmath.iv.mpf(taj)
                    h = mpmath.iv.mpf("0.5")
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
                        le = iv_le(ov, mpmath.iv.mpf("0"))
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
        return False, None, "undecided"
    return True, s_f, "ok"


def certify_arrays(P):
    return certify_rows([(repr(float(P[i, 0])), repr(float(P[i, 1])), repr(float(P[i, 2]))) for i in range(len(P))], len(P))


# --- Non-monotonic dual-copy trust-region SLP (adapted from avazaku) ---
def slp_side(p):
    half = (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))[:, None] / 2.0
    return float(np.ptp(np.stack(((p[:, :2] - half).min(0), (p[:, :2] + half).max(0))), axis=0).max())


def slp_gaps(p, i, j):
    angle = p[:, 2]
    c, s = np.cos(angle), np.sin(angle)
    ux = np.column_stack((c[i], -s[i], c[j], -s[j]))
    uy = np.column_stack((s[i], c[i], s[j], c[j]))
    d = p[j, :2] - p[i, :2]
    proj = ux * d[:, :1] + uy * d[:, 1:]
    delta = angle[j] - angle[i]
    support = (1.0 + np.abs(np.cos(delta)) + np.abs(np.sin(delta))) / 2.0
    return proj, support, delta, ux, uy, d


def clear_contacts(p, clearance=2e-14):
    q = p.copy()
    q[:, :2] -= q[:, :2].mean(axis=0)
    pairs = cKDTree(q[:, :2]).query_pairs(1.45, output_type="ndarray")
    if len(pairs) == 0:
        return q
    i, j = pairs.T
    proj, support, *_ = slp_gaps(q, i, j)
    denom = np.abs(proj).max(1)
    if np.any(denom <= 1e-12):
        return q
    stretch = float(np.max((support + clearance) / denom, initial=1.0))
    if not math.isfinite(stretch) or stretch > 10.0:
        return q
    q[:, :2] *= stretch
    return q


def contact_step(p, radius, rotation, time_limit=8.0):
    n = len(p)
    pairs = cKDTree(p[:, :2]).query_pairs(math.sqrt(2.0) + 3.0 * radius, output_type="ndarray")
    cols, vals, rhs = [], [], []
    if len(pairs) > 0:
        i, j = pairs.T
        proj, support, delta, ux, uy, d = slp_gaps(p, i, j)
        rows = np.arange(len(i))
        k = np.abs(proj).argmax(1)
        v = proj[rows, k]
        sign = np.where(v >= 0.0, 1.0, -1.0)
        vx, vy = ux[rows, k] * sign, uy[rows, k] * sign
        turn = -d[:, 0] * vy + d[:, 1] * vx
        r = (-np.sin(delta) * np.sign(np.cos(delta)) + np.cos(delta) * np.sign(np.sin(delta))) / 2.0
        pair_cols = np.column_stack((3 * i, 3 * i + 1, 3 * j, 3 * j + 1, 3 * i + 2, 3 * j + 2))
        pair_rhs = (np.abs(v) - support - 8e-15) / radius
        pair_values = np.column_stack((vx, vy, -vx, -vy, -r - turn * (k < 2), r - turn * (k >= 2)))
        cusp = np.abs(np.sin(2.0 * delta)) < 2.0 * radius
        second = pair_values[cusp].copy()
        second[:, -2] += 2.0 * r[cusp] - np.where(r[cusp] == 0.0, 0.5, 0.0)
        second[:, -1] -= 2.0 * r[cusp] - np.where(r[cusp] == 0.0, 0.5, 0.0)
        zero = cusp & (r == 0.0)
        third = pair_values[zero].copy()
        third[:, -2] += 0.5
        third[:, -1] -= 0.5
        cols = [pair_cols, pair_cols[cusp], pair_cols[zero]]
        vals = [pair_values, second, third]
        rhs = [pair_rhs, pair_rhs[cusp] + np.abs(np.sin(2.0 * delta[cusp])) / (2.0 * radius), pair_rhs[zero]]

    angle = p[:, 2]
    c, s = np.cos(angle), np.sin(angle)
    half = (np.abs(c) + np.abs(s)) / 2.0
    grad = (-s * np.sign(c) + c * np.sign(s)) / 2.0
    low = (p[:, :2] - half[:, None]).min(0)
    length = slp_side(p)
    ids = np.arange(n)
    near_cusp = np.abs(np.sin(2.0 * angle)) < 2.0 * radius
    for ax in (0, 1):
        for direction in (-1, 1):
            slack = p[:, ax] - half - low[ax] if direction == -1 else low[ax] + length - p[:, ax] - half
            for wall_grad in (
                grad,
                np.where(near_cusp, np.where(grad == 0.0, 0.5, -grad), grad),
                np.where(near_cusp, np.where(grad == 0.0, -0.5, -grad), grad),
            ):
                cols.append(np.column_stack((3 * ids + ax, 3 * ids + 2, np.full(n, 3 * n + ax), np.full(n, 3 * n + 2))))
                vals.append(np.column_stack((np.full(n, float(direction)), wall_grad, np.full(n, float(-direction)), np.full(n, -float(direction == 1)))))
                rhs.append((slack + np.where(wall_grad == grad, 0.0, np.abs(np.sin(2.0 * angle)) / 2.0)) / radius)

    offset, matrix_rows = 0, []
    for block in cols:
        if len(block) == 0:
            continue
        matrix_rows.append(np.repeat(np.arange(len(block)) + offset, block.shape[1]))
        offset += len(block)
    vals_nz = [v.ravel() for v in vals if len(v) > 0]
    cols_nz = [cc.ravel() for cc in cols if len(cc) > 0]
    matrix = coo_matrix((np.concatenate(vals_nz), (np.concatenate(matrix_rows), np.concatenate(cols_nz))), shape=(offset, 3 * n + 3)).tocsr()
    b = np.concatenate(rhs)
    mask = b < 7.0
    matrix = matrix[mask]
    objective = np.zeros(3 * n + 3)
    objective[-1] = 1.0
    limits = [bound for t in rotation for bound in ((-1.0, 1.0), (-1.0, 1.0), (-float(t), float(t)))]
    limits += [(-2.0, 2.0)] * 2 + [(-3.0, 3.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        fit = linprog(
            objective,
            A_ub=matrix,
            b_ub=b[mask],
            bounds=limits,
            method="highs-ds",
            options={"threads": 1, "time_limit": time_limit, "primal_feasibility_tolerance": 1e-9},
        )
    if not fit.success or fit.x is None:
        return p, False
    return p + radius * fit.x[: 3 * n].reshape(n, 3), True


def damped_path(P0, radius, fraction=1.0, steps=36, adaptive=True, angles="all", time_limit=8.0):
    p = P0.copy().astype(np.float64)
    p[:, :2] -= p[:, :2].mean(axis=0)
    p[:, 2] = (p[:, 2] + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0
    rotation = 0.45 * (np.abs(p[:, 2]) > 0.45 * radius)
    if angles == "fixed":
        rotation[:] = 0.0
    elif angles == "all":
        rotation[:] = 0.45
    best_arr = clear_contacts(p, 2e-14)
    best_cost = slp_side(best_arr)
    solved = 0
    radii = [radius] * steps + list(np.geomspace(max(radius, 1e-9), 1e-10, 7)[1:])
    r_cur = radius
    for i, r in enumerate(radii):
        if adaptive and i < steps:
            r = r_cur
        proposed, ok = contact_step(p, r, rotation, time_limit=time_limit)
        if ok:
            solved += 1
        if adaptive and not ok and i < steps:
            r_cur *= 0.5
            if r_cur < 1e-8:
                break
        if ok:
            p = p + fraction * (proposed - p) if i < steps else proposed
            clean = clear_contacts(p, 2e-14)
            cost = slp_side(clean)
            if cost < best_cost:
                best_cost = cost
                best_arr = clean
    return best_arr, best_cost, solved, len(radii)


def certify_with_clearance(E, Q, S_limit):
    for clr in (2e-14, 2e-12):
        C = E.to_origin(clear_contacts(Q, clr))
        if float(E.side(C)) < S_limit - 1e-11:
            ok, sc, _ = certify_arrays(C)
            if ok and sc < S_limit - 1e-11:
                return True, sc, C
    C = E.to_origin(E.open_contacts(Q, target=3e-12))
    if float(E.side(C)) < S_limit - 1e-11:
        ok, sc, _ = certify_arrays(C)
        if ok and sc < S_limit - 1e-11:
            return True, sc, C
    return False, None, None


E = None
BY_N = {}
SIDE = {}
SRC = {}
FORCE_CONV = {730, 852, 912, 976, 978, 759, 857}


def slp_worker(n):
    t0 = time.time()
    S0 = SIDE[n]
    P_best = BY_N[n]
    S_best = S0
    tag_best = None
    traces = []
    for rname, rad, steps, ang, tl in [
        ("a_r006_s24_ad", 0.006, 24, "all", 5.0),
        ("t_r002_s30", 0.002, 30, "tilted", 5.0),
    ]:
        try:
            Q, sc_est, solved, total_st = damped_path(P_best, rad, 1.0, steps, True, ang, tl)
            ok, sc, Q_cert = certify_with_clearance(E, Q, S_best)
            traces.append({"regime": rname, "solved": solved, "steps": total_st, "est_dS": round(S_best - sc_est, 12), "won": ok})
            if ok and sc < S_best - 1e-11:
                P_best, S_best, tag_best = Q_cert, sc, rname
        except Exception as ex:
            traces.append({"regime": rname, "err": str(ex)[:80]})
    if tag_best is not None or n in FORCE_CONV:
        r_sched = [0.0008, 0.0004, 0.0002]
        r_idx = 0
        for it in range(1, 9):
            if time.time() - t0 > 600.0:
                break
            rc = r_sched[r_idx]
            try:
                Q, sc_est, solved, total_st = damped_path(P_best, rc, 1.0, 48, True, "tilted", 8.0)
                ok, sc, Q_cert = certify_with_clearance(E, Q, S_best)
                traces.append({"regime": f"it{it}_r{rc}_tilt", "solved": solved, "steps": total_st, "est_dS": round(S_best - sc_est, 12), "won": ok})
                if ok and sc < S_best - 1e-11:
                    P_best, S_best, tag_best = Q_cert, sc, f"it{it}_r{rc}_tilt"
                    continue
                r_idx += 1
                if r_idx >= len(r_sched):
                    break
            except Exception as ex:
                traces.append({"regime": f"it{it}_r{rc}_tilt", "err": str(ex)[:80]})
                break
    gain = (S0 - S_best) / math.sqrt(n) if S_best < S0 - 1e-11 else 0.0
    return (
        {"n": n, "S0": S0, "S_end": S_best, "gain": gain, "won": gain > 0.0, "tag": tag_best, "sec": round(time.time() - t0, 1), "traces": traces},
        P_best if gain > 0.0 else None,
    )


def main():
    global E, BY_N, SIDE, SRC
    E = setup_sq_engine()

    all_csvs = sorted([p for p in glob.glob("/kaggle/input/**/*.csv", recursive=True) if "sample_submission" not in p and os.path.getsize(p) > 5_000_000])
    pub_csvs = [p for p in all_csvs if "sis-" not in p]
    own_csvs = [p for p in all_csvs if "sis-" in p]
    base_hits = [p for p in pub_csvs if "goodpjw2008" in p or "union-register" in p]
    base_path = Path(base_hits[0] if base_hits else pub_csvs[0])
    print("Base CSV:", base_path, flush=True)
    print("All pub CSVs:", pub_csvs, flush=True)
    print("Prior own CSVs:", own_csvs, flush=True)

    r17_side = {}
    if own_csvs:
        dfr = pd.read_csv(own_csvs[0], dtype=str, keep_default_na=False)
        for n_val, g in dfr.groupby(dfr["n"].astype(int), sort=True):
            n = int(n_val)
            arr = E.to_origin(g[["x", "y", "angle"]].astype(np.float64).to_numpy())
            r17_side[n] = float(E.side(arr))
    r17_total = sum(max(0.0, r17_side[n] / math.sqrt(n) - 1.0) for n in r17_side) if r17_side else 0.0

    df = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    assert len(df) == 500500, f"Unexpected base row count: {len(df)}"
    for n_val, g in df.groupby(df["n"].astype(int), sort=True):
        n = int(n_val)
        g = g.assign(_sid=g["square_id"].astype(int)).sort_values("_sid")
        arr = E.to_origin(g[["x", "y", "angle"]].astype(np.float64).to_numpy())
        BY_N[n] = arr
        SIDE[n] = float(E.side(arr))
        SRC[n] = f"pub:{base_path.parent.name}/{base_path.name}"
    start_pub_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))

    verbatim_merges = {}
    pub_merge_log = []
    own_merge_log = []

    def merge_pass(paths, is_own):
        for cp in paths:
            lbl = ("own:" if is_own else "pub:") + Path(cp).parent.name + "/" + Path(cp).name
            dfc = pd.read_csv(cp, dtype=str, keep_default_na=False)
            if not {"n", "square_id", "x", "y", "angle"}.issubset(dfc.columns):
                continue
            hits = 0
            for n_val, g in dfc.groupby(dfc["n"].astype(int), sort=True):
                n = int(n_val)
                if n not in SIDE:
                    continue
                g = g.assign(_sid=g["square_id"].astype(int)).sort_values("_sid")
                if len(g) != n or g["_sid"].iloc[0] != 0 or g["_sid"].iloc[-1] != n - 1:
                    continue
                arr = E.to_origin(g[["x", "y", "angle"]].astype(np.float64).to_numpy())
                if float(E.side(arr)) < SIDE[n] - 1e-12:
                    rows = list(zip(g["x"].tolist(), g["y"].tolist(), g["angle"].tolist()))
                    ok, sc, _ = certify_rows(rows, n)
                    if ok and sc < SIDE[n] - 1e-12:
                        gain = (SIDE[n] - sc) / math.sqrt(n)
                        SIDE[n], BY_N[n], SRC[n] = sc, arr, lbl
                        verbatim_merges[n] = (rows, lbl)
                        (own_merge_log if is_own else pub_merge_log).append({"n": n, "source": lbl, "L": sc, "gain": gain})
                        hits += 1
            print(f"  merge {lbl}: {hits} upgrades", flush=True)

    merge_pass([p for p in pub_csvs if p != str(base_path)], False)
    pub_post_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    merge_pass(own_csvs, True)
    post_merge_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    print(f"Totals: r17={r17_total:.10f} | base={start_pub_total:.10f} -> pub_union={pub_post_total:.10f} ({len(pub_merge_log)} merges) -> +prior_own={post_merge_total:.10f} ({len(own_merge_log)} merges)", flush=True)

    fresh_vs_r17 = []
    for n in range(1, 1001):
        if n in r17_side and SIDE[n] < r17_side[n] - 1e-12:
            fresh_vs_r17.append((n, (r17_side[n] - SIDE[n]) / math.sqrt(n)))
    fresh_vs_r17.sort(key=lambda x: -x[1])
    fresh_ns = [n for n, _ in fresh_vs_r17]
    print(f"Fresh upgrades vs r17: {len(fresh_ns)}, top20={[(n, round(g, 9)) for n, g in fresh_vs_r17[:20]]}", flush=True)

    targets = list(dict.fromkeys(fresh_ns + sorted(FORCE_CONV)))[:60]

    own_wins = {}
    cascades = []

    def run_cascades(label):
        added = 0
        changed = True
        while changed:
            changed = False
            for n in range(1, 1000):
                s = SIDE[n]
                f = int(math.floor(s + 1e-9))
                n2 = n + 2 * f + 1
                if n2 <= 1000 and s + 1.0 + 1e-9 < SIDE[n2] - 1e-9:
                    Q = E.to_origin(E.l_border(BY_N[n]))
                    if len(Q) == n2:
                        ok, sc, Q_cert = certify_with_clearance(E, Q, SIDE[n2])
                        if ok and sc < SIDE[n2] - 1e-9:
                            g = (SIDE[n2] - sc) / math.sqrt(n2)
                            SIDE[n2], BY_N[n2] = sc, Q_cert
                            own_wins[n2] = (sc, Q_cert, f"own:{label}_Llift({n})")
                            verbatim_merges.pop(n2, None)
                            cascades.append({"label": label, "n": n2, "from": n, "gain": g})
                            added += 1
                            changed = True
            for n in range(2, 1001):
                if SIDE[n] < SIDE[n - 1] - 1e-9:
                    P1 = E.to_origin(BY_N[n])
                    best_g = 0.0
                    best_pair = None
                    for di in (0, len(P1) - 1, int(np.argmax(np.hypot(P1[:, 0], P1[:, 1])))):
                        Q = np.delete(P1, di, axis=0)
                        if float(E.side(Q)) < SIDE[n - 1] - 1e-9:
                            ok, sc, Q_cert = certify_with_clearance(E, Q, SIDE[n - 1])
                            if ok and sc < SIDE[n - 1] - 1e-9:
                                g = (SIDE[n - 1] - sc) / math.sqrt(n - 1)
                                if g > best_g:
                                    best_g, best_pair = g, (sc, Q_cert)
                    if best_pair is not None:
                        sc, Q_cert = best_pair
                        SIDE[n - 1], BY_N[n - 1] = sc, Q_cert
                        own_wins[n - 1] = (sc, Q_cert, f"own:{label}_del1({n})")
                        verbatim_merges.pop(n - 1, None)
                        cascades.append({"label": label, "n": n - 1, "from": n, "gain": best_g})
                        added += 1
                        changed = True
        return added

    run_cascades("pre")

    logs = []
    last_ckpt = time.time()

    def save_ckpt():
        CKPT_PATH.write_text(json.dumps({
            "elapsed_sec": round(time.time() - T_START, 1),
            "done": len(logs),
            "own_wins": [{"n": k, "L": v[0], "src": v[2]} for k, v in sorted(own_wins.items())],
            "cascades": cascades,
        }, indent=2))

    print(f"[SLP] Running on {len(targets)} targets (fresh + convergence)", flush=True)
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for rec, Q in pool.imap_unordered(slp_worker, targets, chunksize=1):
            logs.append(rec)
            if rec["won"] and Q is not None and rec["S_end"] < SIDE[rec["n"]] - 1e-11:
                SIDE[rec["n"]], BY_N[rec["n"]] = rec["S_end"], Q
                own_wins[rec["n"]] = (rec["S_end"], Q, f"own:r18_{rec['tag']}")
                verbatim_merges.pop(rec["n"], None)
                print(f"  [WIN] n={rec['n']} [{rec['tag']}] L={rec['S_end']:.10f} gain={rec['gain']:.3e} ({rec['sec']}s)", flush=True)
            elif len(logs) % 10 == 0:
                print(f"  [progress] {len(logs)}/{len(targets)} elapsed={round(time.time()-T_START,1)}s", flush=True)
            if time.time() - last_ckpt > CKPT_EVERY_SEC:
                save_ckpt()
                last_ckpt = time.time()
            if time.time() - T_START > MAX_WALL_SEC:
                pool.terminate()
                break

    run_cascades("post")

    final_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))

    if verbatim_merges or own_wins:
        ix, iy, ia = df.columns.get_loc("x"), df.columns.get_loc("y"), df.columns.get_loc("angle")
        nc = df["n"].astype(int).to_numpy()
        sc_ = df["square_id"].astype(int).to_numpy()
        for n, (rows, _) in verbatim_merges.items():
            idxs = np.flatnonzero(nc == n)
            sids = sc_[idxs]
            df.iloc[idxs, ix] = [rows[s][0] for s in sids]
            df.iloc[idxs, iy] = [rows[s][1] for s in sids]
            df.iloc[idxs, ia] = [rows[s][2] for s in sids]
        for n, (_, arr, _) in own_wins.items():
            idxs = np.flatnonzero(nc == n)
            sids = sc_[idxs]
            df.iloc[idxs, ix] = [repr(float(arr[s, 0])) for s in sids]
            df.iloc[idxs, iy] = [repr(float(arr[s, 1])) for s in sids]
            df.iloc[idxs, ia] = [repr(float(arr[s, 2])) for s in sids]
    assert len(df) == 500500
    df.to_csv(OUT_DIR / "submission.csv", index=False)

    report = {
        "runtime_sec": round(time.time() - T_START, 1),
        "base_pub_source": f"{base_path.parent.name}/{base_path.name}",
        "r17_total": r17_total,
        "start_pub_total": start_pub_total,
        "pub_post_total": pub_post_total,
        "post_merge_total": post_merge_total,
        "final_total": final_total,
        "delta_vs_r17": r17_total - final_total,
        "public_merge_gain": start_pub_total - pub_post_total,
        "prior_own_merge_gain": pub_post_total - post_merge_total,
        "own_work_gain": post_merge_total - final_total,
        "pub_merges_count": len(pub_merge_log),
        "fresh_vs_r17_count": len(fresh_vs_r17),
        "fresh_vs_r17_top25": [{"n": n, "gain": g} for n, g in fresh_vs_r17[:25]],
        "own_merges_count": len(own_merge_log),
        "own_wins": [{"n": k, "L": v[0], "src": v[2]} for k, v in sorted(own_wins.items())],
        "cascades": cascades,
        "jobs": len(logs),
        "wins": sum(1 for r in logs if r["won"]),
        "logs": logs,
    }
    (OUT_DIR / "phase4_cpu_r18_report.json").write_text(json.dumps(report, indent=2))
    save_ckpt()
    print(f"DONE r18: {post_merge_total:.10f} -> {final_total:.10f} (own_gain={post_merge_total - final_total:.3e}, vs_r17={r17_total - final_total:.3e}, own_wins={len(own_wins)}, cascades={len(cascades)})", flush=True)


if __name__ == "__main__":
    main()
