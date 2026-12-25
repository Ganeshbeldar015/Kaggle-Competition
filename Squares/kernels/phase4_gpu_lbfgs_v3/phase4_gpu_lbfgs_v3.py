"""Phase 4 GPU L-BFGS v3: TRUE Expand-Kick-Relax-Shrink Basin Hopping (Float64 CUDA).

Fixes & upgrades from v2 (which ran 12 sizes in 334s, hit minE=1.5e-12 on n=341):
  1. BUGFIX: apply E.to_origin() to EVERY loaded BY_N[n] (fixes 457 minE=7.28 & 743 minE=17.89!).
  2. Escape the jammed basin! v2 stayed trapped in the exact same funnel across all 10 rounds
     (identical minE1=1.50e-12 on n=341!). v3 first EXPANDS to S_hot = S0 * (1 + slack),
     applies genuine topology-breaking moves (tilt<->upright swaps, big local melt, row/col slip
     by 0.5..1.2, multi-angle re-seed), relaxes to E~0 at S_hot, THEN gradually shrinks back
     below S0!
  3. Runs on Tesla T4 targeting n=341 (huge budget!), 457, 743, 640, 849, 871, 553, 602, 304, 334, 978, 999.
  4. Any distinct lower basin (E < 1e-13 at S0 - 5e-7) gets bisected down + FreeComp(MU=0) +
     exact mpmath.iv certification + L-lift/delete cascade!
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


def build_pairs_gpu(X, cut=2.35):
    pos = X[:, :, :2]
    d2 = torch.cdist(pos, pos).square()
    close = (d2 < (cut * cut)).any(dim=0)
    idx = torch.triu(close, diagonal=1).nonzero(as_tuple=False)
    return idx[:, 0].contiguous(), idx[:, 1].contiguous()


def sat_energy_grad(X, ii, jj, S_vec):
    B, N, _ = X.shape
    xi, yi, ti = X[:, ii, 0], X[:, ii, 1], X[:, ii, 2]
    xj, yj, tj = X[:, jj, 0], X[:, jj, 1], X[:, jj, 2]
    dx, dy = xj - xi, yj - yi
    dist_ok = (dx * dx + dy * dy) < 2.005

    ci, si = torch.cos(ti), torch.sin(ti)
    cj, sj = torch.cos(tj), torch.sin(tj)
    d = tj - ti
    cd, sd = torch.cos(d), torch.sin(d)
    r = 0.5 * (cd.abs() + sd.abs())

    prs = torch.stack([dx * ci + dy * si, -dx * si + dy * ci, dx * cj + dy * sj, -dx * sj + dy * cj], dim=-1)
    best_g, kb = (prs.abs() - 0.5 - r.unsqueeze(-1)).max(dim=-1)
    v = torch.where(dist_ok & (best_g < 0.0), -best_g, torch.zeros_like(best_g))
    E_pair = (v * v).sum(dim=1)

    kb1 = kb.unsqueeze(-1)
    ax = torch.stack([ci, -si, cj, -sj], dim=-1).gather(-1, kb1).squeeze(-1)
    ay = torch.stack([si, ci, sj, cj], dim=-1).gather(-1, kb1).squeeze(-1)
    apx = torch.stack([-si, -ci, -sj, -cj], dim=-1).gather(-1, kb1).squeeze(-1)
    apy = torch.stack([ci, -si, cj, -sj], dim=-1).gather(-1, kb1).squeeze(-1)
    pb = prs.gather(-1, kb1).squeeze(-1)
    sg = torch.where(pb >= 0.0, 1.0, -1.0)
    f = -2.0 * v

    drd = 0.5 * (-sd * torch.where(cd >= 0.0, 1.0, -1.0) + cd * torch.where(sd >= 0.0, 1.0, -1.0))
    gx_j, gy_j = f * sg * ax, f * sg * ay
    gth = sg * (dx * apx + dy * apy)
    is_i = (kb < 2).to(X.dtype)

    G = torch.zeros_like(X)
    G[:, :, 0].index_add_(1, jj, gx_j)
    G[:, :, 1].index_add_(1, jj, gy_j)
    G[:, :, 0].index_add_(1, ii, -gx_j)
    G[:, :, 1].index_add_(1, ii, -gy_j)
    G[:, :, 2].index_add_(1, ii, f * (gth * is_i + drd))
    G[:, :, 2].index_add_(1, jj, f * (gth * (1.0 - is_i) - drd))

    t = X[:, :, 2]
    c, s = torch.cos(t), torch.sin(t)
    w = 0.5 * (c.abs() + s.abs())
    dw = 0.5 * (-s * torch.where(c >= 0.0, 1.0, -1.0) + c * torch.where(s >= 0.0, 1.0, -1.0))
    S_col = S_vec.view(B, 1)
    vx_lo = torch.clamp(w - X[:, :, 0], min=0.0)
    vx_hi = torch.clamp(X[:, :, 0] + w - S_col, min=0.0)
    vy_lo = torch.clamp(w - X[:, :, 1], min=0.0)
    vy_hi = torch.clamp(X[:, :, 1] + w - S_col, min=0.0)
    E_wall = (vx_lo * vx_lo + vx_hi * vx_hi + vy_lo * vy_lo + vy_hi * vy_hi).sum(dim=1)
    G[:, :, 0] += 2.0 * (vx_hi - vx_lo)
    G[:, :, 1] += 2.0 * (vy_hi - vy_lo)
    G[:, :, 2] += 2.0 * (vx_lo + vx_hi + vy_lo + vy_hi) * dw
    return E_pair + E_wall, G


def batched_lbfgs(X0, S_vec, max_iter=300, m=12, etol=1e-18):
    B, N, _ = X0.shape
    D_dim = 3 * N
    device = X0.device
    xf = X0.clone().detach().reshape(B, D_dim)
    ii, jj = build_pairs_gpu(xf.reshape(B, N, 3), cut=2.35)
    E, G = sat_energy_grad(xf.reshape(B, N, 3), ii, jj, S_vec)
    gf = G.reshape(B, D_dim)

    Sh = torch.zeros((m, B, D_dim), dtype=torch.float64, device=device)
    Yh = torch.zeros((m, B, D_dim), dtype=torch.float64, device=device)
    rho = torch.zeros((m, B), dtype=torch.float64, device=device)
    al = torch.zeros((m, B), dtype=torch.float64, device=device)
    hist = torch.zeros(B, dtype=torch.long, device=device)
    head = 0
    done = E < etol

    for it in range(max_iter):
        if done.all():
            break
        if it > 0 and it % 45 == 0:
            ii, jj = build_pairs_gpu(xf.reshape(B, N, 3), cut=2.35)
            E, G = sat_energy_grad(xf.reshape(B, N, 3), ii, jj, S_vec)
            gf = G.reshape(B, D_dim)

        d = -gf.clone()
        n_hist = int(hist.max().item())
        for q in range(n_hist):
            idx = (head - 1 - q) % m
            valid = (q < hist).to(torch.float64)
            a = rho[idx] * (Sh[idx] * d).sum(dim=1) * valid
            al[idx] = a
            d -= a.unsqueeze(1) * Yh[idx]
        if n_hist > 0:
            idx = (head - 1) % m
            yy = (Yh[idx] * Yh[idx]).sum(dim=1)
            sy = (Sh[idx] * Yh[idx]).sum(dim=1)
            d *= torch.where((hist > 0) & (yy > 1e-30), sy / torch.clamp(yy, min=1e-30), torch.full_like(yy, 0.5)).unsqueeze(1)
        else:
            d *= 0.5
        for q in range(n_hist - 1, -1, -1):
            idx = (head - 1 - q) % m
            valid = (q < hist).to(torch.float64)
            b = rho[idx] * (Yh[idx] * d).sum(dim=1) * valid
            d += Sh[idx] * (al[idx] - b).unsqueeze(1)

        gd = (gf * d).sum(dim=1)
        bad_dir = gd >= 0.0
        if bad_dir.any():
            d[bad_dir] = -gf[bad_dir]
            gd[bad_dir] = -(gf[bad_dir] * gf[bad_dir]).sum(dim=1)
            hist[bad_dir] = 0

        dm = d.abs().max(dim=1).values
        step = torch.where(dm <= 0.25, torch.ones_like(dm), 0.25 / torch.clamp(dm, min=1e-30))
        accepted = done.clone()
        Xn_b, Gn_b, En_b = xf.clone(), gf.clone(), E.clone()
        for _ in range(18):
            if accepted.all():
                break
            cand = xf + step.unsqueeze(1) * d
            Ec, Gc = sat_energy_grad(cand.reshape(B, N, 3), ii, jj, S_vec)
            ok = (~accepted) & (Ec <= E + 1e-4 * step * gd)
            if ok.any():
                Xn_b[ok], Gn_b[ok], En_b[ok] = cand[ok], Gc.reshape(B, D_dim)[ok], Ec[ok]
                accepted |= ok
            step = torch.where(~accepted, step * 0.5, step)

        upd = accepted & (~done)
        if upd.any():
            s_d, y_d = Xn_b - xf, Gn_b - gf
            sy = (s_d * y_d).sum(dim=1)
            good = upd & (sy > 1e-30)
            Sh[head] = torch.where(good.unsqueeze(1), s_d, torch.zeros_like(s_d))
            Yh[head] = torch.where(good.unsqueeze(1), y_d, torch.zeros_like(y_d))
            rho[head] = torch.where(good, 1.0 / torch.clamp(sy, min=1e-30), torch.zeros_like(sy))
            hist = torch.where(good, torch.clamp(hist + 1, max=m), hist)
            head = (head + 1) % m
            xf = torch.where(upd.unsqueeze(1), Xn_b, xf)
            gf = torch.where(upd.unsqueeze(1), Gn_b, gf)
            E = torch.where(upd, En_b, E)
        done |= (~accepted) | (E < etol)
    return xf.reshape(B, N, 3), E


def make_hot_starts(P_base, B, rng, slack=0.008):
    """Expand coords + strong topology-breaking kicks to genuinely escape the jammed basin."""
    n = len(P_base)
    S0 = float(max(P_base[:, 0].max(), P_base[:, 1].max()))
    scale = 1.0 + slack
    starts = np.repeat(P_base[None, :, :], B, axis=0).astype(np.float64)
    starts[:, :, :2] *= scale
    tilted = np.abs(((P_base[:, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4) > 0.02
    t_idx = np.where(tilted)[0]
    u_idx = np.where(~tilted)[0]
    t_med = float(np.median(np.abs(((P_base[t_idx, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4))) if len(t_idx) else 0.4

    for b in range(B):
        mode = b % 5
        if mode == 0:
            # Big local melt in disk around seam (mixed tilted + upright!)
            c_idx = int(rng.choice(t_idx)) if (len(t_idx) and rng.random() < 0.7) else int(rng.integers(n))
            c = starts[b, c_idx, :2]
            rad = rng.uniform(2.5, 5.0)
            mask = np.hypot(starts[b, :, 0] - c[0], starts[b, :, 1] - c[1]) < rad
            starts[b, mask, :2] += rng.normal(0.0, rng.uniform(0.18, 0.48), (mask.sum(), 2))
            starts[b, mask, 2] = rng.uniform(-math.pi / 4, math.pi / 4, mask.sum())
        elif mode == 1:
            # Tilt <-> upright boundary swap (change WHICH squares are tilted!)
            if len(t_idx) >= 2 and len(u_idx) >= 2:
                k = int(rng.integers(1, min(6, len(t_idx), len(u_idx))))
                pt = rng.choice(t_idx, size=k, replace=False)
                # Pick upright squares near the selected tilted ones
                c = starts[b, pt[0], :2]
                du = np.hypot(starts[b, u_idx, 0] - c[0], starts[b, u_idx, 1] - c[1])
                pu = u_idx[np.argsort(du)[:k]]
                starts[b, pt, 2] = 0.0
                starts[b, pu, 2] = rng.choice((-1.0, 1.0), size=k) * t_med
                near = np.hypot(starts[b, :, 0] - c[0], starts[b, :, 1] - c[1]) < 3.5
                starts[b, near, :2] += rng.normal(0.0, 0.15, (near.sum(), 2))
        elif mode == 2:
            # Whole-half-plane slip along axis (by 0.4 .. 1.1 units!)
            axis = int(rng.integers(2))
            cut = rng.uniform(2.5, S0 * scale - 2.5)
            mask = starts[b, :, axis] > cut
            starts[b, mask, 1 - axis] += rng.choice((-1.0, 1.0)) * rng.uniform(0.35, 1.05)
            starts[b, :, :2] += rng.normal(0.0, 0.04, (n, 2))
            starts[b, :, 2] += rng.normal(0.0, 0.04, n)
        elif mode == 3:
            # Band-wide re-tilt + large global thermalization
            starts[b, :, :2] += rng.normal(0.0, rng.uniform(0.06, 0.18), (n, 2))
            starts[b, tilted, 2] += rng.uniform(-0.18, 0.18)
            starts[b, ~tilted, 2] += rng.normal(0.0, 0.08, (~tilted).sum())
        else:
            # Dual-patch melt (two distant regions simultaneously!)
            for _ in range(2):
                c = starts[b, int(rng.integers(n)), :2]
                mask = np.hypot(starts[b, :, 0] - c[0], starts[b, :, 1] - c[1]) < rng.uniform(2.0, 3.6)
                starts[b, mask, :2] += rng.normal(0.0, 0.28, (mask.sum(), 2))
                starts[b, mask, 2] += rng.normal(0.0, 0.45, mask.sum())
    return starts


def free_compact(E, P, iters=250):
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


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    E = setup_sq_engine()

    sub_hits = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    base_hits = [p for p in sub_hits if 'sis-phase4-cpu-r6' in p]
    base_path = Path(base_hits[0] if base_hits else [p for p in sub_hits if 'union-register' in p][0])
    print(f"Base: {base_path}", flush=True)
    df = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    BY_N, SIDE = {}, {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = E.to_origin(g[['x', 'y', 'angle']].astype(np.float64).to_numpy())  # BUGFIX!
        BY_N[int(n_val)] = arr
        SIDE[int(n_val)] = float(E.side(arr))

    targets = [
        (341, 20, 32),   # our star! ~4 min for 640 full expand-melt-shrink hops!
        (304, 10, 32),
        (334, 8, 32),
        (457, 10, 32),   # FIXED to_origin!
        (553, 8, 32),    # unlocks 602!
        (602, 8, 32),
        (640, 8, 24),
        (743, 8, 24),    # FIXED to_origin!
        (849, 6, 24),
        (871, 6, 24),
        (978, 5, 24),
        (999, 5, 24),
    ]
    rng = np.random.default_rng(20261227)
    wins = {}
    logs = []

    for n, n_rounds, B in targets:
        S0 = SIDE[n]
        best_S = S0
        t_n = time.time()
        min_E_final = float('inf')
        n_new_feas = 0
        print(f"\n[n={n}] S0={S0:.10f}, rounds={n_rounds} x B={B}", flush=True)
        for rd in range(n_rounds):
            slack = (0.004, 0.008, 0.015, 0.025)[rd % 4]
            starts = make_hot_starts(BY_N[n], B, rng, slack=slack)
            X = torch.tensor(starts, dtype=torch.float64, device=device)
            # Step 1: relax at expanded box S_hot
            S_hot = best_S * (1.0 + slack)
            X, E_hot = batched_lbfgs(X, torch.full((B,), S_hot, dtype=torch.float64, device=device), max_iter=200, m=10)
            # Step 2: anneal box back down in 3 smooth stages
            for frac in (0.35, 0.08, 0.0):
                S_mid = best_S * (1.0 + slack * frac)
                if frac == 0.0:
                    S_mid = best_S - 5e-7
                X, E_mid = batched_lbfgs(X, torch.full((B,), S_mid, dtype=torch.float64, device=device), max_iter=250, m=12)
            # Check for any trajectory that escaped into a LOWER basin!
            e_np = E_mid.detach().cpu().numpy()
            e_min = float(e_np.min())
            min_E_final = min(min_E_final, e_min)
            cands = np.where(e_np < 1e-13)[0]
            # Also try polishing the single lowest-energy trajectory if it's < 1e-10
            if len(cands) == 0 and e_min < 1e-11:
                cands = np.array([int(np.argmin(e_np))])
            for bi in cands[:3]:
                n_new_feas += 1
                Q = E.to_origin(X[int(bi)].detach().cpu().numpy())
                Q, S_c = free_compact(E, Q, iters=250)
                if S_c < best_S - 1e-10:
                    Q_op = E.to_origin(E.open_contacts(Q))
                    ok, s_cert, _ = certify_arrays(Q_op)
                    if ok and s_cert < best_S - 1e-10:
                        gain = (best_S - s_cert) / math.sqrt(n)
                        print(f"  [WIN!!] n={n} rd={rd} slack={slack:.3f}: {best_S:.10f} -> {s_cert:.10f} (gain {gain:.3e})", flush=True)
                        best_S = s_cert
                        SIDE[n], BY_N[n] = s_cert, Q_op
                        wins[n] = (s_cert, Q_op, f"gpu_lbfgs_v3_rd{rd}")
            if rd % 4 == 0 or e_min < 1e-11:
                print(f"  rd={rd} slack={slack:.3f}: hot={float(E_hot.min()):.2e} -> final_minE={e_min:.3e} (n<1e-13={int((e_np<1e-13).sum())})", flush=True)
        logs.append({"n": n, "S0": S0, "best_S": best_S, "min_E": min_E_final, "cands": n_new_feas, "sec": round(time.time() - t_n, 1)})

    # Cascade L-lift if any win
    casc = []
    if wins:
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
                            SIDE[n2], BY_N[n2] = sc, Q
                            wins[n2] = (sc, Q, f"L-lift({n})")
                            casc.append({"n": n2, "from": n, "op": "L-lift", "L": sc})
                            changed = True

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
        "n_wins": len(wins),
        "new_total_est": new_total,
        "logs": logs,
        "wins": [{"n": n, "L": v[0], "src": v[2]} for n, v in sorted(wins.items())],
        "cascades": casc,
    }
    (out_dir / 'phase4_gpu_lbfgs_v3_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 GPU L-BFGS V3 REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
