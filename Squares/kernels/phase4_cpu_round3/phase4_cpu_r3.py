"""Phase 4 Round 3 CPU Goldmine Kernel — building directly on our n=341 transplant(304, up) win!

1. Multi-seed deep Hopper + MU=0 FreeComp on n=341 (18.9367933578 -> target LB record 18.936436!)
2. Multi-step BAR TRANSPLANT CASCADE (depth 1-3, BOTH (up,up)/(dn,dn) AND asymmetric
   (up,none)/(none,up)/(dn,none)/(none,dn) AND (up,dn)/(dn,up)!) across ALL 563 non-grid sizes!
   Note: sq_engine.transplant only checked symmetric (up,up) & (dn,dn) with a single tol/gap!
   Checking asymmetric axis changes & multi-step chains can unlock HUNDREDS of brand-new wins!
3. Deep 360s Hopper on the 4 ultra-close delete-1 starts discovered in R2:
   - n=785 <- 786[1]   (gap +0.00717, on k^2+1 chain!)
   - n=602 <- 603[46]  (gap +0.00754)
   - n=295 <- 296[276] (gap +0.00906)
   - n=730 <- 731[241] (gap +0.00926, on k^2+1 chain!)
4. L-lift + delete closure to fixed point on all wins, exact official metric certification,
   and verbatim-preserving submission.csv splice!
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
            Q, S, ov = FreeComp(best_P, tol=tol).compact(best_P, max_iter=iters, patience=4)
            if ov < 2e-9 and S < best_S - 1e-11:
                best_P, best_S = Q, float(S)
        except Exception:
            pass
    return best_P, best_S


def _custom_transplant(P, op_y, op_x, tol=1e-3, gap=2e-4):
    """Extended transplant supporting ALL combinations:
      op in (-1, 0, +1) for y-axis and x-axis independently!
      (+1,+1) is standard grow; (-1,-1) shrink; (+1,-1)/(-1,+1) shear; (+1,0)/(0,+1) single-axis grow!
    Also tries rotating P by 90 deg implicitly via both axis orders!
    """
    Q = E.to_origin(P)
    try:
        if op_y != 0:
            res = E.change_length(Q, 1, op_y > 0, gap=gap)
            if res is None:
                return None
            Q = res[0]
        if op_x != 0:
            res = E.change_length(Q, 0, op_x > 0, gap=gap)
            if res is None:
                return None
            Q = res[0]
        if len(Q) < 1 or len(Q) > 1000:
            return None
        if E.min_gap(Q) < -1e-9:
            return None
        Qc, Sc, ov = E.Compactor(Q, tol=tol).compact(max_iter=200, patience=4)
        if ov > 2e-9:
            return None
        # Check with FreeComp polish too
        Qf, Sf = free_compact(Qc, iters=120)
        return (Qf, Sf) if Sf < Sc else (Qc, Sc)
    except Exception:
        return None


def _hop_n341_worker(args):
    seed, secs = args
    try:
        H = E.Hopper(E.to_origin(BY_N[341]), seed=seed, tol=1e-3)
        if not H.applicable():
            return (seed, None, None, 0)
        Q, S = H.run(secs)
        Q, S = free_compact(Q, iters=200)
        Q = E.to_origin(E.open_contacts(Q))
        return (seed, Q, float(E.side(Q)), int(H.stats['trials']))
    except Exception:
        return (seed, None, None, 0)


def _ext_transplant_worker(args):
    n, op_y, op_x, tol = args
    res = _custom_transplant(BY_N[n], op_y, op_x, tol=tol)
    if res is None:
        return None
    Q, S = res
    m = len(Q)
    if 1 <= m <= 1000 and S < SIDE[m] - 1e-9:
        # Polish immediately with open_contacts
        Q = E.to_origin(E.open_contacts(Q))
        return (n, op_y, op_x, tol, m, float(E.side(Q)), Q)
    return None


def _deep_del1_worker(args):
    n, rem, seed, secs = args
    try:
        P1 = E.to_origin(BY_N[n + 1])
        P = E.to_origin(np.delete(P1, rem, axis=0))
        body, _, _, size = E.find_bodies(P, 1e-3)
        core = size[body] <= 2
        free_ = core.copy()
        for u, v in E.neighbour_pairs(np.ascontiguousarray(P), 1.45):
            if core[u] and size[body[v]] <= 12:
                free_[v] = True
            if core[v] and size[body[u]] <= 12:
                free_[u] = True
        Q, S, ov = E.Compactor(P, 1e-3, singles=np.where(free_)[0]).compact(P, max_iter=80, patience=3)
        H = E.Hopper(E.to_origin(Q), seed=seed, tol=1e-3)
        if not H.applicable():
            return (n, rem, seed, None, None, 0)
        Q2, S2 = H.run(secs)
        Q2, S2 = free_compact(Q2, iters=180)
        Q2 = E.to_origin(E.open_contacts(Q2))
        return (n, rem, seed, Q2, float(E.side(Q2)), int(H.stats['trials']))
    except Exception:
        return (n, rem, seed, None, None, 0)


def apply_closures(wins, df):
    """Cascade L-lift and delete closure after every new verified win!"""
    added = []
    changed = True
    while changed:
        changed = False
        # L-lift ascending
        for n in range(1, 1000):
            s = SIDE[n]
            f = int(math.floor(s - 1e-9))
            n2 = n + 2 * f + 1
            if n2 <= 1000 and s + 1.0 + 1e-9 < SIDE[n2] - 1e-9:
                Q = E.l_border(BY_N[n])
                if len(Q) == n2:
                    Q = E.to_origin(E.open_contacts(Q))
                    ok, sc, _ = certify_arrays(Q)
                    if ok and sc < SIDE[n2] - 1e-9:
                        gain = (SIDE[n2] - sc) / math.sqrt(n2)
                        SIDE[n2], BY_N[n2] = sc, Q
                        wins[n2] = (sc, Q, f"L-lift({n})")
                        added.append({"n": n2, "from": n, "op": "L-lift", "L": sc, "gain": gain})
                        print(f"  [CASCADE L-LIFT] {n} -> {n2}: L={sc:.9f} (gain {gain:.3e})", flush=True)
                        changed = True
        # Delete closure descending
        for n in range(999, 0, -1):
            if SIDE[n + 1] < SIDE[n] - 1e-9:
                # Drop innermost square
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

    # Prefer our own R2 submission.csv (22.0499627641 with n=341=18.9367933578)!
    sub_hits = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    r2_hits = [p for p in sub_hits if 'sis-phase4-cpu-r2' in p]
    base_path = Path(r2_hits[0] if r2_hits else [p for p in sub_hits if 'union-register' in p][0])
    print(f"Base submission: {base_path}", flush=True)
    df = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    BY_N, SIDE = {}, {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = g[['x', 'y', 'angle']].astype(np.float64).to_numpy()
        BY_N[int(n_val)] = arr
        SIDE[int(n_val)] = float(E.side(arr))
    print(f"Loaded n=341 L={SIDE[341]:.10f}", flush=True)

    wins = {}
    report = {"base": str(base_path), "steps": {}}

    # --- Step 1: Deep Hopper polish on our brand-new n=341! (4 seeds x 180s = 3 min wall time!) ---
    t1 = time.time()
    print("[Step 1] Deep 4-seed Hopper on our new n=341 (180s each)...", flush=True)
    with multiprocessing.get_context('fork').Pool(4) as pool:
        res341 = pool.map(_hop_n341_worker, [(5000 + s, 180) for s in range(4)])
    s1_logs = []
    for seed, Q, sc, trials in res341:
        s1_logs.append({"seed": seed, "S": sc, "trials": trials})
        if Q is not None and sc < SIDE[341] - 1e-9:
            ok, s_cert, _ = certify_arrays(Q)
            if ok and s_cert < SIDE[341] - 1e-9:
                gain = (SIDE[341] - s_cert) / math.sqrt(341)
                print(f"  [n=341 HOP WIN] seed={seed}: {SIDE[341]:.10f} -> {s_cert:.10f} (gain {gain:.3e})", flush=True)
                SIDE[341], BY_N[341] = s_cert, Q
                wins[341] = (s_cert, Q, f"hop_n341(seed={seed})")
    report["steps"]["1_hop_n341"] = {"sec": round(time.time() - t1, 1), "runs": s1_logs}

    # --- Step 2: Extended asymmetric & multi-tol BAR TRANSPLANT SWEEP (ALL 563 non-grid sizes!) ---
    t2 = time.time()
    non_grid = [n for n in range(100, 1001) if SIDE[n] < math.ceil(math.sqrt(n)) - 1e-6]
    # Try symmetric (tol=1e-4, 5e-4) AND asymmetric single-axis / shear ops!
    ops = [
        (1, 1, 1e-3), (-1, -1, 1e-3),
        (1, 0, 1e-3), (0, 1, 1e-3),
        (-1, 0, 1e-3), (0, -1, 1e-3),
        (1, -1, 1e-3), (-1, 1, 1e-3),
        (1, 1, 3e-4), (-1, -1, 3e-4),
    ]
    # Prioritize n=341 and n=304 first, then all others!
    priority = [341, 304] + [n for n in non_grid if n not in (341, 304)]
    # Run multi-wave so newly improved packings immediately feed into the next wave!
    all_twins = []
    for wave in range(3):
        t_jobs = [(n, oy, ox, tol) for n in (priority if wave == 0 else sorted(set(wins.keys()))) for (oy, ox, tol) in ops]
        if not t_jobs:
            break
        print(f"[Step 2 wave {wave+1}] Extended transplant sweep: {len(t_jobs)} jobs...", flush=True)
        wave_wins = 0
        with multiprocessing.get_context('fork').Pool(4) as pool:
            for res in pool.imap_unordered(_ext_transplant_worker, t_jobs, chunksize=8):
                if res is None:
                    continue
                src_n, oy, ox, tol, m, sc, Q = res
                if sc < SIDE[m] - 1e-9:
                    ok, s_cert, _ = certify_arrays(Q)
                    if ok and s_cert < SIDE[m] - 1e-9:
                        gain = (SIDE[m] - s_cert) / math.sqrt(m)
                        print(f"  [EXT TRANSPLANT WIN] {src_n} ({oy:+d},{ox:+d},tol={tol}) -> {m}: {SIDE[m]:.9f} -> {s_cert:.9f} (gain {gain:.3e})", flush=True)
                        SIDE[m], BY_N[m] = s_cert, Q
                        wins[m] = (s_cert, Q, f"ext_transplant({src_n},{oy:+d},{ox:+d},tol={tol})")
                        all_twins.append({"wave": wave + 1, "src": src_n, "op": [oy, ox], "tol": tol, "n": m, "L": s_cert, "gain": gain})
                        wave_wins += 1
        # Cascade L-lift + delete immediately after every wave!
        casc = apply_closures(wins, df)
        all_twins.extend(casc)
        if wave_wins == 0 and not casc:
            break
    report["steps"]["2_ext_transplant"] = {"sec": round(time.time() - t2, 1), "wins": all_twins}

    # --- Step 3: Deep 360s Hopper on the 4 ultra-close delete-1 starts discovered in R2 ---
    t3 = time.time()
    del_jobs = [
        (785, 1, 6001, 360),
        (602, 46, 6002, 360),
        (295, 276, 6003, 360),
        (730, 241, 6004, 360),
    ]
    print("[Step 3] Deep 360s Hopper on 4 ultra-close delete-1 starts (785, 602, 295, 730)...", flush=True)
    s3_logs = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, rem, seed, Q, sc, trials in pool.imap_unordered(_deep_del1_worker, del_jobs, chunksize=1):
            S0 = SIDE[n]
            won = False
            gain = 0.0
            if Q is not None and sc < S0 - 1e-9:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < S0 - 1e-9:
                    gain = (S0 - s_cert) / math.sqrt(n)
                    print(f"  [DEEP DEL1 WIN] n={n} (rem={rem}): {S0:.9f} -> {s_cert:.9f} (gain {gain:.3e})", flush=True)
                    SIDE[n], BY_N[n] = s_cert, Q
                    wins[n] = (s_cert, Q, f"deep_del1({n+1},rem={rem})")
                    won = True
            s3_logs.append({"n": n, "rem": rem, "S0": S0, "S_end": sc, "trials": trials, "won": won, "gain": gain})
            print(f"  done del1 n={n} rem={rem}: S0={S0:.6f} -> {sc} trials={trials} {'WIN!' if won else ''}", flush=True)
    casc3 = apply_closures(wins, df)
    report["steps"]["3_deep_del1"] = {"sec": round(time.time() - t3, 1), "runs": s3_logs, "cascades": casc3}

    # --- Step 4: Write updated submission.csv preserving verbatim strings for untouched rows ---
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
    report["runtime_sec"] = round(time.time() - t0, 1)
    report["n_wins"] = len(wins)
    report["new_total_est"] = new_total
    report["wins"] = {str(n): {"L": v[0], "source": v[2]} for n, v in wins.items()}
    (out_dir / 'phase4_cpu_r3_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 R3 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
