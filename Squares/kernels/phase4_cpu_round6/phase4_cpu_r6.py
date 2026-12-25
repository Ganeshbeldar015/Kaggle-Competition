"""Phase 4 Round 6 CPU Kernel: Fresh Public Delta Merge + Auto-Transplant + Hopper on Fresh Rows.

1. Compares fresh public datasets (CC BY 4.0 / Apache 2.0):
   - goodpjw2008/squares-in-squares-union-register-packings (updated 2026-12-25 11:43 UTC, CC BY 4.0)
   - nevska/squares-in-squares-explorer-files (Apache 2.0 / CC BY 4.0)
   - jinusun/squares-in-squares-bank-merge-hopper (updated 2026-12-25 11:33 UTC, CC BY 4.0)
   against our verified base (sis-phase4-cpu-r2, 22.0499627641).
   Keeps verbatim decimal strings for untouched rows, certifies every upgrade with exact mpmath.iv,
   and records exact per-n provenance.
2. Immediately runs sq_engine.transplant(n, up/dn) across EVERY newly improved donor (plus all fresh
   high-value rows from goodpjw2008 v305-v312!).
3. Runs wider-move Hopper + FreeComp (MU=0) on fresh rows & top-value targets, then cascades L-lift/delete.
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


def free_compact(P, iters=250):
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


def _load_df_by_n(path: Path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    req = {'n', 'square_id', 'x', 'y', 'angle'}
    if not req.issubset(df.columns):
        return None
    out = {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        n = int(n_val)
        if not (1 <= n <= 1000) or len(g) != n:
            continue
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        if list(g['_sid']) != list(range(n)):
            continue
        rows = list(zip(g['x'].tolist(), g['y'].tolist(), g['angle'].tolist()))
        arr = g[['x', 'y', 'angle']].astype(np.float64).to_numpy()
        out[n] = (rows, arr, float(E.side(arr)))
    return out


def _hop_worker(args):
    n, secs, seed = args
    P0 = BY_N[n]
    S0 = SIDE[n]
    try:
        Q, S = free_compact(P0, iters=250)
        H = E.Hopper(E.to_origin(Q), seed=seed, tol=1e-3)
        trials = 0
        if H.applicable():
            Q, S = H.run(secs)
            trials = int(H.stats['trials'])
        Q, S = free_compact(Q, iters=250)
        Q = E.to_origin(E.open_contacts(Q))
        return (n, Q, float(E.side(Q)), trials, S0)
    except Exception as ex:
        return (n, None, None, 0, S0)


def _trans_worker(args):
    n, up = args
    try:
        out = E.transplant(BY_N[n], up)
        if out is None:
            return (n, up, None, None, None)
        Q, S, _, _ = out
        m = len(Q)
        if not (1 <= m <= 1000):
            return (n, up, None, None, None)
        if S < SIDE[m] - 1e-9:
            Q, S = free_compact(Q, iters=250)
            Q = E.to_origin(E.open_contacts(Q))
            return (n, up, m, Q, float(E.side(Q)))
        return (n, up, m, None, float(S))
    except Exception:
        return (n, up, None, None, None)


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
                        print(f"  [CASCADE L-LIFT] {n}->{n2}: L={sc:.9f} (gain {gain:.3e})", flush=True)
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
                    own_wins[n] = (sc, Q, f"delete({n+1})")
                    verbatim_wins.pop(n, None)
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

    all_csvs = sorted(glob.glob('/kaggle/input/**/*.csv', recursive=True))
    print("Discovered CSVs:", [p for p in all_csvs if os.path.getsize(p) > 5_000_000], flush=True)

    base_path = Path([p for p in all_csvs if 'sis-phase4-cpu-r2' in p and p.endswith('submission.csv')][0])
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
    print(f"Start total (est): {start_total:.12f}", flush=True)

    # Candidate public sources (CC BY 4.0 / Apache 2.0)
    cand_paths = []
    for p in all_csvs:
        if 'sis-phase4-cpu-r2' in p or 'sample_submission' in p:
            continue
        if p.endswith(('submission.csv', 'nevska_packings.csv', 'public_frontier_packings.csv')) and os.path.getsize(p) > 1_000_000:
            cand_paths.append(Path(p))
    # Also include any large jinusun CSV
    for p in all_csvs:
        if 'bank-merge-hopper' in p and os.path.getsize(p) > 1_000_000 and Path(p) not in cand_paths:
            cand_paths.append(Path(p))

    merged_log = []
    verbatim_wins = {}  # n -> (rows, source_tag, gain, s_cert)
    for cp in cand_paths:
        tag = f"{cp.parent.name}/{cp.name}"
        print(f"[Merge] Scanning {tag} ({os.path.getsize(cp)/1e6:.1f} MB)...", flush=True)
        loaded = _load_df_by_n(cp)
        if not loaded:
            print(f"  skipped (schema mismatch)", flush=True)
            continue
        n_cand = 0
        for n, (rows, arr, s_est) in sorted(loaded.items()):
            if s_est < SIDE[n] - 1e-11:
                n_cand += 1
                ok, s_cert, why = certify_rows(rows, n)
                if ok and s_cert < SIDE[n] - 1e-11:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    print(f"  [PUBLIC MERGE] n={n}: {SIDE[n]:.10f} -> {s_cert:.10f} (gain {gain:.3e}) from {tag}", flush=True)
                    SIDE[n] = s_cert
                    BY_N[n] = arr
                    verbatim_wins[n] = (rows, tag, gain, s_cert)
                    merged_log.append({"n": n, "source": tag, "L": s_cert, "gain": gain})
                else:
                    print(f"  [REJECTED] n={n} from {tag}: ok={ok} why={why}", flush=True)
        print(f"  checked {n_cand} lower candidates from {tag}", flush=True)

    # Phase B: Run transplant on ALL newly merged donors + all recent fresh rows!
    fresh_rows = sorted(set(list(verbatim_wins.keys()) + [
        304, 334, 341, 457, 489, 501, 502, 504, 590, 636, 638, 640, 642, 644, 648,
        688, 689, 690, 691, 704, 738, 743, 751, 755, 757, 759, 761, 794, 799, 800,
        816, 849, 852, 853, 855, 865, 868, 871, 903, 904, 911, 912, 913, 918, 921,
        929, 965, 976, 978, 986, 989, 992, 998, 999,
    ]))
    fresh_rows = [n for n in fresh_rows if 1 <= n <= 1000]
    own_wins = {}
    t_jobs = [(n, up) for n in fresh_rows for up in (True, False)]
    print(f"[Phase B] Running transplant(up/dn) on {len(fresh_rows)} fresh/merged rows...", flush=True)
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, up, m, Q, s_est in pool.imap_unordered(_trans_worker, t_jobs, chunksize=4):
            if Q is not None and m is not None and s_est < SIDE[m] - 1e-9:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < SIDE[m] - 1e-9:
                    gain = (SIDE[m] - s_cert) / math.sqrt(m)
                    print(f"  [OWN TRANSPLANT WIN] {n} ({'up' if up else 'dn'}) -> n={m}: {SIDE[m]:.10f} -> {s_cert:.10f} (gain {gain:.3e})", flush=True)
                    SIDE[m], BY_N[m] = s_cert, Q
                    own_wins[m] = (s_cert, Q, f"transplant({n},{'up' if up else 'dn'})")
                    verbatim_wins.pop(m, None)

    # Phase C: FreeComp + Hopper on newly merged rows + top fresh rows (90s each, cap 24 targets = 9 min)
    hop_targets = sorted(set(list(verbatim_wins.keys()) + list(own_wins.keys()) + [
        341, 304, 334, 457, 640, 743, 849, 871, 918, 986, 999, 978, 501, 644, 648, 755, 757, 992, 929
    ]))[:24]
    hop_jobs = [(n, 90, 9100 + i) for i, n in enumerate(hop_targets)]
    hop_logs = []
    print(f"[Phase C] Hopping {len(hop_jobs)} fresh/merged targets (90s each)...", flush=True)
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for n, Q, s_est, trials, S0 in pool.imap_unordered(_hop_worker, hop_jobs, chunksize=1):
            won = False
            gain = 0.0
            if Q is not None and s_est is not None and s_est < SIDE[n] - 1e-10:
                ok, s_cert, _ = certify_arrays(Q)
                if ok and s_cert < SIDE[n] - 1e-10:
                    gain = (SIDE[n] - s_cert) / math.sqrt(n)
                    SIDE[n], BY_N[n] = s_cert, Q
                    own_wins[n] = (s_cert, Q, "fresh_hopper")
                    verbatim_wins.pop(n, None)
                    won = True
            hop_logs.append({"n": n, "S0": S0, "S_end": s_est, "trials": trials, "won": won, "gain": gain})
            print(f"  done n={n}: {S0:.10f} -> {s_est} trials={trials} {'WIN! ' + f'{gain:.3e}' if won else ''}", flush=True)

    casc = apply_closures(own_wins, verbatim_wins)

    out_dir = Path('/kaggle/working')
    if verbatim_wins or own_wins:
        ix = df.columns.get_loc('x')
        iy = df.columns.get_loc('y')
        ia = df.columns.get_loc('angle')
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
        "new_total_est": new_total,
        "delta_total": start_total - new_total,
        "public_merges": merged_log,
        "own_wins": [{"n": n, "L": v[0], "src": v[2]} for n, v in sorted(own_wins.items())],
        "hop_logs": hop_logs,
        "cascades": casc,
    }
    (out_dir / 'phase4_cpu_r6_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 R6 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
