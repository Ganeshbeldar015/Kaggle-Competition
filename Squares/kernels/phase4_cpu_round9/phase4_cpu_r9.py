"""Phase 4 Round 9 CPU Kernel: Merge goodpjw2008 v316 (22.0483335584, CC BY 4.0) +
r6/r7/r3 own wins -> Immediate Transplant Sweep + FreeComp(MU=0) + Hopper on EVERY Fresh Donor
-> Corner-Box / L-Lift / Delete-1 Cascade -> Exact Official Metric Certification.

Why this is huge:
  goodpjw2008 v316 jumped -0.00190 with 37+ fresh rows (including Krizso Gergely's massive jumps
  on n=341, 414, 977, 743, 637, 986 and jazivxt's 31 rows, plus seddiktrk's 999).
  Last time a fresh donor landed (Nevska's n=304), transplant(304, up) won -2.723e-4 own work in 30s!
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


E = None
BY_N = None
SIDE = None


def free_compact(P, iters=300):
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


def rot90(P, k=1):
    Q = P.copy()
    S = float(E.side(P))
    for _ in range(k % 4):
        x, y, a = Q[:, 0].copy(), Q[:, 1].copy(), Q[:, 2].copy()
        Q[:, 0] = S - y
        Q[:, 1] = x
        Q[:, 2] = a + math.pi / 2.0
    return E.to_origin(Q)


def _load_df_by_n(path: Path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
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
    n, up, rot_k, tol = args
    results = []
    try:
        P = rot90(BY_N[n], rot_k) if rot_k else BY_N[n]
        a = E.change_length(P, 1, up)
        if a is None:
            return results
        b = E.change_length(a[0], 0, up)
        if b is None or E.min_gap(b[0]) < -1e-9:
            return results
        Q1, S1, ov1 = E.Compactor(b[0], tol=tol).compact()
        if ov1 <= 2e-9:
            m1 = len(Q1)
            if 1 <= m1 <= 1000:
                gap1 = float(S1 - SIDE[m1])
                if gap1 < -1e-9:
                    Q1p, S1p = free_compact(Q1, iters=300)
                    results.append(("win", m1, float(S1p), f"T1({n},{'up' if up else 'dn'},r{rot_k},t{tol})", E.to_origin(E.open_contacts(Q1p))))
                elif gap1 < 0.015:
                    results.append(("near", m1, gap1, f"T1({n},{'up' if up else 'dn'},r{rot_k},t{tol})", E.to_origin(Q1)))
            # Try 2-step transplant too (only for rot_k==0, tol==1e-3 to keep fast)
            if rot_k == 0 and tol == 1e-3:
                out2 = E.transplant(Q1, up)
                if out2 is not None:
                    Q2, S2, _, _ = out2
                    m2 = len(Q2)
                    if 1 <= m2 <= 1000:
                        gap2 = float(S2 - SIDE[m2])
                        if gap2 < -1e-9:
                            Q2p, S2p = free_compact(Q2, iters=300)
                            results.append(("win", m2, float(S2p), f"T2({n},{'up' if up else 'dn'})", E.to_origin(E.open_contacts(Q2p))))
                        elif gap2 < 0.015:
                            results.append(("near", m2, gap2, f"T2({n},{'up' if up else 'dn'})", E.to_origin(Q2)))
    except Exception:
        pass
    return results


def _hop_worker(args):
    n, P_start, tag, seed, secs = args
    S0 = SIDE[n]
    try:
        Q, S = free_compact(P_start, iters=300)
        if S < S0 - 1e-10:
            Q_best, S_best = Q, S
        else:
            Q_best, S_best = Q, S
        H = E.Hopper(E.to_origin(Q_best), seed=seed, tol=1e-3)
        trials = 0
        if H.applicable():
            Q2, _ = H.run(secs)
            trials = int(H.stats['trials'])
            Q2, S2 = free_compact(Q2, iters=300)
            if S2 < S_best - 1e-10:
                Q_best, S_best = Q2, S2
        Q_best = E.to_origin(E.open_contacts(Q_best))
        return (n, tag, seed, S0, float(E.side(Q_best)), Q_best, trials)
    except Exception:
        return (n, tag, seed, S0, None, None, 0)


def apply_closures(own_wins, verbatim_wins):
    added = []
    changed = True
    while changed:
        changed = False
        # L-lift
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
        # Delete-1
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
        # 1-layer & 2-layer corner-box cut (all 4 corners)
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
                                print(f"  [CASCADE CBOX] {n}-L{layers}-> {m}: L={sc:.10f} (gain {gain:.3e})", flush=True)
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

    all_subs = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    print("Discovered submission CSVs:", all_subs, flush=True)
    r6_path = Path([p for p in all_subs if 'sis-phase4-cpu-r6' in p][0])
    df = pd.read_csv(r6_path, dtype=str, keep_default_na=False)
    BY_N, SIDE = {}, {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        n = int(n_val)
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = E.to_origin(g[['x', 'y', 'angle']].astype(np.float64).to_numpy())
        BY_N[n] = arr
        SIDE[n] = float(E.side(arr))
    start_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    print(f"Base r6 total (est): {start_total:.12f}", flush=True)

    # Merge r7, r3 (own wins), AND goodpjw2008 v316 (CC BY 4.0)
    verbatim_wins = {}
    own_wins = {}
    merged_log = []
    fresh_donors = set()

    for label, match, is_own in [
        ("sis-phase4-cpu-r7", "sis-phase4-cpu-r7", True),
        ("sis-phase4-cpu-r3", "sis-phase4-cpu-r3", True),
        ("goodpjw2008_v316", "union-register", False),
    ]:
        hits = [p for p in all_subs if match in p]
        if not hits:
            continue
        cp = Path(hits[0])
        print(f"[Merge] Scanning {label}: {cp}", flush=True)
        loaded = _load_df_by_n(cp)
        cnt = 0
        for n, (rows, arr, s_est) in sorted(loaded.items()):
            if s_est < SIDE[n] - 1e-12:
                ok, s_cert, why = certify_rows(rows, n)
                if ok and s_cert < SIDE[n] - 1e-12:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    print(f"  [MERGE {'OWN' if is_own else 'PUB'}] n={n}: {SIDE[n]:.10f} -> {s_cert:.10f} (gain {gain:.3e}) [{label}]", flush=True)
                    SIDE[n], BY_N[n] = s_cert, arr
                    if is_own:
                        own_wins[n] = (s_cert, arr, label)
                        verbatim_wins.pop(n, None)
                    else:
                        verbatim_wins[n] = (rows, label, gain, s_cert)
                        own_wins.pop(n, None)
                    merged_log.append({"n": n, "source": label, "is_own": is_own, "L": s_cert, "gain": gain})
                    if gain > 1e-9:
                        fresh_donors.add(n)
                    cnt += 1
        print(f"  merged {cnt} upgrades from {label}", flush=True)

    post_merge_total = sum(max(0.0, SIDE[n] / math.sqrt(n) - 1.0) for n in range(1, 1001))
    print(f"Post-merge total (est): {post_merge_total:.12f} (fresh_donors={sorted(fresh_donors)})", flush=True)

    # Phase A: Immediate L-lift / delete / corner-box cascade on newly merged rows
    casc_a = apply_closures(own_wins, verbatim_wins)
    for rec in casc_a:
        fresh_donors.add(rec["n"])

    # Phase B: Multi-wave transplant sweep ONLY on fresh donors (+ known big hitters 304, 341, 414, 637, 743, 977, 986)!
    priority_donors = sorted(fresh_donors | {304, 341, 414, 637, 743, 977, 986})
    near_by_m = {}
    t_wins = []
    wave = 0
    frontier = priority_donors
    while frontier and wave < 3:
        wave += 1
        jobs = [(n, up, rk, tol) for n in frontier for up in (True, False) for rk in (0, 1, 2, 3) for tol in (1e-3, 3e-4)]
        print(f"[Phase B wave {wave}] Transplant on {len(frontier)} donors ({len(jobs)} jobs): {frontier}", flush=True)
        next_frontier = set()
        with multiprocessing.get_context('fork').Pool(4) as pool:
            for lst in pool.imap_unordered(_trans_worker, jobs, chunksize=4):
                for item in lst:
                    if item[0] == "win":
                        _, m, s_est, tag, Q = item
                        if s_est < SIDE[m] - 1e-9:
                            ok, s_cert, _ = certify_arrays(Q)
                            if ok and s_cert < SIDE[m] - 1e-9:
                                gain = (SIDE[m] - s_cert) / math.sqrt(m)
                                print(f"  [OWN TRANSPLANT WIN!!] {tag} -> n={m}: {SIDE[m]:.10f} -> {s_cert:.10f} (gain {gain:.3e})", flush=True)
                                SIDE[m], BY_N[m] = s_cert, Q
                                own_wins[m] = (s_cert, Q, f"w{wave}:{tag}")
                                verbatim_wins.pop(m, None)
                                t_wins.append({"wave": wave, "n": m, "tag": tag, "L": s_cert, "gain": gain})
                                next_frontier.add(m)
                    else:
                        _, m, gap, tag, Q = item
                        if m not in near_by_m or gap < near_by_m[m][0]:
                            near_by_m[m] = (gap, m, tag, Q)
        # Cascade any new wins immediately before next wave!
        if next_frontier:
            casc_w = apply_closures(own_wins, verbatim_wins)
            casc_a.extend(casc_w)
            for rec in casc_w:
                next_frontier.add(rec["n"])
        frontier = sorted(next_frontier)

    # Phase C: FreeComp(MU=0) + Hopper on top fresh rows (341, 414, 977, 743, 637, 986 get 2 seeds x 180s!)
    # PLUS top 6 transplant near-misses (120s each) AND remaining fresh donors (90s each, cap 12)!
    big_fresh = [n for n in (414, 341, 977, 743, 637, 986) if n in BY_N]
    hop_jobs = []
    for i, n in enumerate(big_fresh):
        hop_jobs.append((n, BY_N[n], f"fresh_big_{n}", 13000 + i, 180))
        hop_jobs.append((n, BY_N[n], f"fresh_big_{n}_s2", 13100 + i, 180))
    # Add other newly merged donors ranked by gain
    other_fresh = [r["n"] for r in sorted(merged_log, key=lambda r: -r["gain"]) if not r["is_own"] and r["n"] not in big_fresh][:8]
    for i, n in enumerate(other_fresh):
        hop_jobs.append((n, BY_N[n], f"fresh_{n}", 13200 + i, 90))
    # Add top 6 closest transplant near-misses!
    near_list = sorted(near_by_m.values(), key=lambda r: r[0])[:6]
    for i, (gap, m, tag, Q) in enumerate(near_list):
        hop_jobs.append((m, Q, f"near:{tag}(g={gap:.5f})", 13300 + i, 150))

    print(f"[Phase C] Hopping {len(hop_jobs)} jobs (~{sum(j[4] for j in hop_jobs)/4/60:.1f} min wall)...", flush=True)
    hop_logs = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, tag, seed, S0, s_est, Q, trials in pool.imap_unordered(_hop_worker, hop_jobs, chunksize=1):
            won = False
            gain = 0.0
            if Q is not None and s_est is not None and s_est < SIDE[n] - 1e-10:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < SIDE[n] - 1e-10:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    print(f"  [OWN HOP WIN!!] n={n} [{tag}]: {SIDE[n]:.10f} -> {s_cert:.10f} (gain {gain:.3e})", flush=True)
                    SIDE[n], BY_N[n] = s_cert, Q
                    own_wins[n] = (s_cert, Q, f"hop:{tag}")
                    verbatim_wins.pop(n, None)
                    won = True
            hop_logs.append({"n": n, "tag": tag, "seed": seed, "S0": S0, "S_end": s_est, "trials": trials, "won": won, "gain": gain})
            print(f"  done n={n} [{tag}] S0={S0:.9f} -> {s_est} trials={trials} {'WIN!' if won else ''}", flush=True)

    # Final cascade + transplant pass on any Hopper wins!
    casc_final = apply_closures(own_wins, verbatim_wins)
    casc_a.extend(casc_final)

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
        "delta_from_r6": start_total - new_total,
        "own_delta_beyond_merge": post_merge_total - new_total,
        "merged_log": merged_log,
        "transplant_wins": t_wins,
        "top20_near_misses": [{"gap": round(g, 6), "n": m, "tag": tag} for g, m, tag, _ in sorted(near_by_m.values(), key=lambda r: r[0])[:20]],
        "hop_logs": hop_logs,
        "cascades": casc_a,
        "own_wins": [{"n": n, "L": v[0], "src": v[2]} for n, v in sorted(own_wins.items())],
    }
    (out_dir / 'phase4_cpu_r9_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 R9 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
