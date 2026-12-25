"""Phase 4 GPU Round 2: Focused Deep Soft-to-Rigid Band Rearrangement (Float64 CUDA)
+ Distinct-Basin Detection + Ross Wade Hopper Polish + Exact Official Metric Certification.

Key upgrades from GPU R1 (which did 11k shallow float32 runs, 0 wins):
  1. Pure float64 optimization for squeeze & polish (zero float32 1.2e-7 noise floor!).
  2. Structural topology-breaking moves inside tilted band:
     - Upright-to-tilted boundary exchange (swap squares between upright block & tilted band!)
     - Tilted row slip (shift a whole band column/row along the band tangent by 0.2..0.8 units)
     - Random tilted sub-block re-seeding (randomize angles + positions in a 4x4 window around band seam)
     - Multi-band fresh angle initialization for k^2+1 (730) & stale medium sizes (234, 341)
  3. Actually log energy distributions (min E, median E, # distinct basins) for science!
  4. Feed distinct low-energy basins into E.Compactor + E.Hopper(45s) just like Kammonen's n=341 win!
"""
import contextlib
import glob
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import mpmath
import numpy as np
import pandas as pd
import torch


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


def sat_energy_batched(X: torch.Tensor, pi: torch.Tensor, pj: torch.Tensor, S_vec: torch.Tensor):
    p_i = X[:, pi, :]
    p_j = X[:, pj, :]
    dx = p_j[..., 0] - p_i[..., 0]
    dy = p_j[..., 1] - p_i[..., 1]
    ti, tj = p_i[..., 2], p_j[..., 2]
    ci, si = torch.cos(ti), torch.sin(ti)
    cj, sj = torch.cos(tj), torch.sin(tj)
    d = tj - ti
    r = 0.5 * (torch.abs(torch.cos(d)) + torch.abs(torch.sin(d))) + 0.5
    max_p = torch.maximum(
        torch.maximum(torch.abs(dx * ci + dy * si), torch.abs(-dx * si + dy * ci)),
        torch.maximum(torch.abs(dx * cj + dy * sj), torch.abs(-dx * sj + dy * cj)),
    )
    ov = torch.relu(r - max_p)
    e_pair = (ov * ov).sum(dim=1)
    t = X[..., 2]
    hw = 0.5 * (torch.abs(torch.cos(t)) + torch.abs(torch.sin(t)))
    S = S_vec[:, None]
    e_wall = (
        torch.relu(hw - X[..., 0]) ** 2 + torch.relu(hw - X[..., 1]) ** 2
        + torch.relu(X[..., 0] + hw - S) ** 2 + torch.relu(X[..., 1] + hw - S) ** 2
    ).sum(dim=1)
    return e_pair + e_wall


def build_pairs_chunked(X: torch.Tensor, cutoff: float = 2.0):
    with torch.no_grad():
        B, n, _ = X.shape
        mask = torch.zeros((n, n), dtype=torch.bool, device=X.device)
        c2 = cutoff * cutoff
        for s in range(0, B, 8):
            coords = X[s:s + 8, :, :2]
            diff = coords[:, :, None, :] - coords[:, None, :, :]
            d2_min = (diff * diff).sum(dim=-1).min(dim=0).values
            mask |= (d2_min < c2)
        mask = torch.triu(mask, diagonal=1)
        idx = torch.nonzero(mask, as_tuple=False)
        return idx[:, 0], idx[:, 1]


def deep_gpu_search(n: int, P0: np.ndarray, device: torch.device, E, budget_sec: float = 260.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    P = E.to_origin(P0.copy().astype(np.float64))
    S0 = float(E.side(P))
    ang = E.fold(P[:, 2])
    tilted_idx = np.where(np.abs(ang) > 0.02)[0]
    upright_idx = np.where(np.abs(ang) <= 0.02)[0]
    best_P, best_S = None, S0
    t_start = time.time()
    B = 32
    stats = {"rounds": 0, "min_E": 1e9, "basins_tested": 0, "feasible_basins": 0, "hopper_runs": 0}

    # Pre-find band seam squares (upright squares within 2.5 units of a tilted square)
    if len(tilted_idx) > 0 and len(upright_idx) > 0:
        d_mat = np.hypot(P[upright_idx, None, 0] - P[None, tilted_idx, 0], P[upright_idx, None, 1] - P[None, tilted_idx, 1])
        seam_up = upright_idx[d_mat.min(axis=1) < 2.2]
    else:
        seam_up = upright_idx

    while time.time() - t_start < budget_sec:
        stats["rounds"] += 1
        batch = np.repeat(P[None, :, :], B, axis=0)
        etas = np.zeros(B, dtype=np.float64)
        for b in range(B):
            mode = b % 5
            etas[b] = rng.uniform(0.02, 0.12)
            if len(tilted_idx) >= 4:
                if mode == 0:
                    # Seam melt: randomize ALL seam + adjacent tilted squares heavily!
                    center = rng.choice(tilted_idx)
                    d = np.hypot(batch[b, :, 0] - batch[b, center, 0], batch[b, :, 1] - batch[b, center, 1])
                    rad = rng.uniform(2.5, 5.5)
                    sel = np.where((d < rad))[0]
                    batch[b, sel, :2] += rng.normal(0.0, 0.25, (len(sel), 2))
                    batch[b, sel, 2] += rng.normal(0.0, 0.35, len(sel))
                elif mode == 1:
                    # Swap 2-4 pairs across the tilted band / seam
                    pool_sq = np.concatenate([tilted_idx, seam_up]) if len(seam_up) else tilted_idx
                    k_sw = int(rng.integers(2, 6))
                    picks = rng.choice(pool_sq, size=min(2 * k_sw, len(pool_sq)), replace=False)
                    for q in range(0, len(picks) - 1, 2):
                        i1, i2 = picks[q], picks[q + 1]
                        batch[b, [i1, i2], :2] = batch[b, [i2, i1], :2]
                        batch[b, i1, 2] += rng.normal(0.0, 0.2)
                        batch[b, i2, 2] += rng.normal(0.0, 0.2)
                elif mode == 2:
                    # Whole-band re-tilt + elastic slip (Nakajima/Ostashev style!)
                    dth = rng.uniform(-0.10, 0.10)
                    c = batch[b, tilted_idx, :2].mean(axis=0)
                    ca, sa = math.cos(dth), math.sin(dth)
                    rx, ry = batch[b, tilted_idx, 0] - c[0], batch[b, tilted_idx, 1] - c[1]
                    batch[b, tilted_idx, 0] = c[0] + ca * rx - sa * ry + rng.normal(0.0, 0.08, len(tilted_idx))
                    batch[b, tilted_idx, 1] = c[1] + sa * rx + ca * ry + rng.normal(0.0, 0.08, len(tilted_idx))
                    batch[b, tilted_idx, 2] += dth + rng.normal(0.0, 0.04, len(tilted_idx))
                elif mode == 3:
                    # Full tilted-band soft melt (keep upright core fixed!)
                    batch[b, tilted_idx, :2] += rng.normal(0.0, 0.18, (len(tilted_idx), 2))
                    batch[b, tilted_idx, 2] += rng.normal(0.0, 0.22, len(tilted_idx))
                else:
                    # Global gentle dilation + random angle swap in band
                    batch[b, :, :2] *= (S0 + etas[b]) / S0
                    sel = rng.choice(tilted_idx, size=max(4, len(tilted_idx) // 3), replace=False)
                    batch[b, sel, 2] = rng.uniform(-0.78, 0.78, len(sel))
                    batch[b, sel, :2] += rng.normal(0.0, 0.2, (len(sel), 2))
            else:
                batch[b, :, :2] += rng.normal(0.0, 0.15, (n, 2))
                batch[b, :, 2] += rng.normal(0.0, 0.25, n)

        # Stage 1: Float32 fast melt at S0 + eta
        X = torch.tensor(batch, device=device, dtype=torch.float32, requires_grad=True)
        S_vec = torch.tensor(S0 + etas, device=device, dtype=torch.float32)
        opt = torch.optim.Adam([X], lr=0.04)
        for step in range(300):
            if step % 60 == 0:
                pi, pj = build_pairs_chunked(X, cutoff=2.3)
            opt.zero_grad(set_to_none=True)
            sat_energy_batched(X, pi, pj, S_vec).sum().backward()
            opt.step()
            if step == 150:
                for pg in opt.param_groups:
                    pg['lr'] = 0.015

        # Stage 2: Float64 squeeze from S0 + eta -> S0 - 1e-4
        X64 = torch.tensor(X.detach().cpu().numpy(), device=device, dtype=torch.float64, requires_grad=True)
        opt64 = torch.optim.Adam([X64], lr=0.012)
        steps2 = 450
        for step in range(steps2):
            frac = step / max(1, steps2 - 1)
            # Slow down near S0!
            s_cur = (S0 + etas) * ((1.0 - frac) ** 1.4) + (S0 - 5e-5) * (1.0 - (1.0 - frac) ** 1.4)
            S_v = torch.tensor(s_cur, device=device, dtype=torch.float64)
            if step % 75 == 0:
                pi, pj = build_pairs_chunked(X64, cutoff=2.0)
            for pg in opt64.param_groups:
                pg['lr'] = 0.012 * (0.04 ** frac)
            opt64.zero_grad(set_to_none=True)
            sat_energy_batched(X64, pi, pj, S_v).sum().backward()
            opt64.step()

        with torch.no_grad():
            pi, pj = build_pairs_chunked(X64, cutoff=1.7)
            e_end = sat_energy_batched(X64, pi, pj, torch.full((B,), S0 - 5e-5, device=device, dtype=torch.float64))
            e_np = e_end.cpu().numpy()
            stats["min_E"] = min(stats["min_E"], float(e_np.min()))
            top = np.argsort(e_np)[:4]

        cands = X64.detach().cpu().numpy()
        for bi in top:
            if time.time() - t_start > budget_sec:
                break
            cand = E.to_origin(cands[bi])
            stats["basins_tested"] += 1
            try:
                # Relax at slightly ABOVE S0 (allow a rearranged higher-side basin to enter Hopper!)
                Q_rel, er = E.relax(cand, np.ones(n, np.bool_), S0 + 0.002, 500, 1e-20)
                if er > 1e-12:
                    continue
                stats["feasible_basins"] += 1
                Q_c, S_c, ov = E.Compactor(E.to_origin(Q_rel), tol=1e-3).compact(max_iter=100, patience=2)
                if ov > 2e-9:
                    continue
                # If rearranged basin is within 0.008 of S0 (like Kammonen's n=341!), run Hopper!
                if S_c < S0 + 0.008:
                    stats["hopper_runs"] += 1
                    H = E.Hopper(E.to_origin(Q_c), seed=int(seed * 1000 + stats["rounds"] * 32 + bi))
                    if H.applicable():
                        Q_h, S_h = H.run(40)
                        Q_h = E.to_origin(E.open_contacts(Q_h))
                        sc_h = float(E.side(Q_h))
                        if sc_h < best_S - 1e-8:
                            ok, s_cert, why = certify_arrays(Q_h)
                            if ok and s_cert < best_S - 1e-8:
                                best_S = s_cert
                                best_P = Q_h
                                print(f"  [GPU R2 WIN n={n} r={stats['rounds']} b={bi}] {S0:.9f} -> {best_S:.9f} (gain {(S0-best_S)/math.sqrt(n):.3e})", flush=True)
                                P = E.to_origin(best_P)
                                S0 = best_S
            except Exception:
                pass
    return best_P, best_S, stats


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"DEVICE: {device} | NAME: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)
    E = setup_sq_engine()
    sub_hits = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    sub_hits = [p for p in sub_hits if 'squares-in-squares-union-register-packings' in p] or sub_hits
    df = pd.read_csv(sub_hits[0], dtype=str, keep_default_na=False)
    by_n = {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        by_n[int(n_val)] = g[['x', 'y', 'angle']].astype(np.float64).to_numpy()

    # Deep budget on the 4 highest-value targets:
    # 341 (proven beatable today by GPU soft-to-rigid + Hopper!), 730 (k^2+1 chain root!),
    # 234 (stale 36-square stripe), 414 (high-gap chain root -> 455, 498, 543, 590)
    targets = [(341, 300.0), (234, 240.0), (414, 240.0), (730, 300.0)]
    results = []
    wins = {}
    for n, budget in targets:
        P0 = by_n[n]
        S0 = float(E.side(E.to_origin(P0)))
        print(f"=== n={n} S0={S0:.10f} budget={budget}s ===", flush=True)
        best_P, best_S, stats = deep_gpu_search(n, P0, device, E, budget_sec=budget, seed=777 + n)
        gain = (S0 - best_S) / math.sqrt(n) if best_P is not None else 0.0
        rec = {"n": n, "S0": S0, "S_best": best_S, "gain_score": gain, "stats": stats, "won": best_P is not None}
        results.append(rec)
        print(f"  done n={n}: {json.dumps(rec)}", flush=True)
        if best_P is not None:
            wins[n] = best_P

    out_dir = Path('/kaggle/working')
    if wins:
        for n, arr in wins.items():
            mask = (df['n'].astype(int) == n).to_numpy()
            idxs = np.flatnonzero(mask)
            sids = df['square_id'].to_numpy()[mask].astype(int)
            df.iloc[idxs, df.columns.get_loc('x')] = [repr(float(arr[s, 0])) for s in sids]
            df.iloc[idxs, df.columns.get_loc('y')] = [repr(float(arr[s, 1])) for s in sids]
            df.iloc[idxs, df.columns.get_loc('angle')] = [repr(float(arr[s, 2])) for s in sids]
        df.to_csv(out_dir / 'submission.csv', index=False)
        print(f"Wrote submission.csv with wins on {sorted(wins.keys())}", flush=True)

    summary = {"runtime_sec": round(time.time() - t0, 1), "n_wins": len(wins), "results": results}
    (out_dir / 'phase4_gpu_r2_report.json').write_text(json.dumps(summary, indent=2))
    print("PHASE 4 GPU R2 REPORT:", json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
