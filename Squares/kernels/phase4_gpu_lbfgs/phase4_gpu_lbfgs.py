"""Phase 4 GPU Experiment: Batched Float64 L-BFGS (Armijo Line Search) + Box-Shrink Continuation.

Why this replaces GPU Adam R1/R2:
  - GPU R1 (float32 Adam) and R2 (float64 Adam) both stalled at min_E = 2e-5..1.9e-4 on sharp SAT cusps.
  - sq_engine.relax() proves L-BFGS with Armijo backtracking reaches E < 1e-18 cleanly.
  - Here we vectorize B=32 independent float64 trajectories per target on Tesla T4 using batched
    two-loop L-BFGS (m=8) over the EXACT SAT squared-overlap energy + analytical gradients!
  - Targets: n=341 (our 18.936793, 0.000358 from WR), n=785 (from 786-1), n=730 (from 731-1),
    n=602 (from 603-1), n=295 (from 296-1).
  - Any feasible basin (E < 1e-15, S < S0 - 1e-9) goes through FreeComp(MU=0) + Hopper(45s) +
    exact mpmath.iv official metric certification!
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


def build_pairs_gpu(X, cut=2.15):
    """Build candidate pair list (B, M, 2) via union of close pairs across batch -> pad to max M."""
    pos = X[:, :, :2]
    d2 = torch.cdist(pos, pos).square()
    # Union across batch keeps index tensor fixed & compact for fast L-BFGS!
    close = (d2 < (cut * cut)).any(dim=0)
    triu = torch.triu(close, diagonal=1)
    idx = triu.nonzero(as_tuple=False)
    return idx[:, 0].contiguous(), idx[:, 1].contiguous()


def sat_energy_grad(X, ii, jj, S):
    """Exact squared SAT overlap energy (B,) and analytical gradient (B, N, 3) in float64."""
    B, N, _ = X.shape
    xi = X[:, ii, 0]
    yi = X[:, ii, 1]
    ti = X[:, ii, 2]
    xj = X[:, jj, 0]
    yj = X[:, jj, 1]
    tj = X[:, jj, 2]

    dx = xj - xi
    dy = yj - yi
    dist_ok = (dx * dx + dy * dy) < 2.005

    ci = torch.cos(ti)
    si = torch.sin(ti)
    cj = torch.cos(tj)
    sj = torch.sin(tj)
    d = tj - ti
    cd = torch.cos(d)
    sd = torch.sin(d)
    r = 0.5 * (cd.abs() + sd.abs())

    # 4 separating axes: (ci,si), (-si,ci), (cj,sj), (-sj,cj)
    pr0 = dx * ci + dy * si
    pr1 = -dx * si + dy * ci
    pr2 = dx * cj + dy * sj
    pr3 = -dx * sj + dy * cj
    prs = torch.stack([pr0, pr1, pr2, pr3], dim=-1)  # (B, M, 4)
    gaps = prs.abs() - 0.5 - r.unsqueeze(-1)
    best_g, kb = gaps.max(dim=-1)  # (B, M)

    active = dist_ok & (best_g < 0.0)
    v = torch.where(active, -best_g, torch.zeros_like(best_g))
    E_pair = (v * v).sum(dim=1)

    # Gather winning axis & perpendicular
    axs = torch.stack([ci, -si, cj, -sj], dim=-1)
    ays = torch.stack([si, ci, sj, cj], dim=-1)
    apxs = torch.stack([-si, -ci, -sj, -cj], dim=-1)
    apys = torch.stack([ci, -si, cj, -sj], dim=-1)
    kb1 = kb.unsqueeze(-1)
    ax = axs.gather(-1, kb1).squeeze(-1)
    ay = ays.gather(-1, kb1).squeeze(-1)
    apx = apxs.gather(-1, kb1).squeeze(-1)
    apy = apys.gather(-1, kb1).squeeze(-1)
    pb = prs.gather(-1, kb1).squeeze(-1)
    sg = torch.where(pb >= 0.0, 1.0, -1.0)
    f = -2.0 * v

    drd = 0.5 * (-sd * torch.where(cd >= 0.0, 1.0, -1.0) + cd * torch.where(sd >= 0.0, 1.0, -1.0))
    gx_j = f * sg * ax
    gy_j = f * sg * ay
    gth = sg * (dx * apx + dy * apy)
    is_i_axis = (kb < 2).to(X.dtype)
    gt_i = f * (gth * is_i_axis + drd)
    gt_j = f * (gth * (1.0 - is_i_axis) - drd)

    G = torch.zeros_like(X)
    G[:, :, 0].index_add_(1, jj, gx_j)
    G[:, :, 1].index_add_(1, jj, gy_j)
    G[:, :, 0].index_add_(1, ii, -gx_j)
    G[:, :, 1].index_add_(1, ii, -gy_j)
    G[:, :, 2].index_add_(1, ii, gt_i)
    G[:, :, 2].index_add_(1, jj, gt_j)

    # Walls [0, S] x [0, S]
    t = X[:, :, 2]
    c = torch.cos(t)
    s = torch.sin(t)
    w = 0.5 * (c.abs() + s.abs())
    dw = 0.5 * (-s * torch.where(c >= 0.0, 1.0, -1.0) + c * torch.where(s >= 0.0, 1.0, -1.0))
    S_col = S.view(B, 1)

    vx_lo = torch.clamp(w - X[:, :, 0], min=0.0)
    vx_hi = torch.clamp(X[:, :, 0] + w - S_col, min=0.0)
    vy_lo = torch.clamp(w - X[:, :, 1], min=0.0)
    vy_hi = torch.clamp(X[:, :, 1] + w - S_col, min=0.0)
    E_wall = (vx_lo * vx_lo + vx_hi * vx_hi + vy_lo * vy_lo + vy_hi * vy_hi).sum(dim=1)
    G[:, :, 0] += 2.0 * (vx_hi - vx_lo)
    G[:, :, 1] += 2.0 * (vy_hi - vy_lo)
    G[:, :, 2] += 2.0 * (vx_lo + vx_hi + vy_lo + vy_hi) * dw

    return E_pair + E_wall, G


def batched_lbfgs(X0, S_vec, max_iter=300, m=8, etol=1e-17):
    """Pure batched float64 L-BFGS with per-instance Armijo backtracking on GPU."""
    B, N, _ = X0.shape
    D_dim = 3 * N
    device = X0.device
    X = X0.clone().detach()
    ii, jj = build_pairs_gpu(X, cut=2.35)
    E, G = sat_energy_grad(X, ii, jj, S_vec)
    xf = X.reshape(B, D_dim)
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
        if it > 0 and it % 60 == 0:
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
            gamma = torch.where((hist > 0) & (yy > 1e-30), sy / torch.clamp(yy, min=1e-30), torch.full_like(yy, 0.5))
            d *= gamma.unsqueeze(1)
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
        step = torch.where(dm <= 0.2, torch.ones_like(dm), 0.2 / torch.clamp(dm, min=1e-30))
        accepted = done.clone()
        Xn_best = xf.clone()
        Gn_best = gf.clone()
        En_best = E.clone()

        for ls in range(18):
            if accepted.all():
                break
            act = ~accepted
            cand = xf + step.unsqueeze(1) * d
            Ec, Gc = sat_energy_grad(cand.reshape(B, N, 3), ii, jj, S_vec)
            ok = act & (Ec <= E + 1e-4 * step * gd)
            if ok.any():
                Xn_best[ok] = cand[ok]
                Gn_best[ok] = Gc.reshape(B, D_dim)[ok]
                En_best[ok] = Ec[ok]
                accepted |= ok
            step = torch.where(~accepted, step * 0.5, step)

        upd = accepted & (~done)
        if upd.any():
            s_diff = Xn_best - xf
            y_diff = Gn_best - gf
            sy = (s_diff * y_diff).sum(dim=1)
            good_curv = upd & (sy > 1e-30)
            Sh[head] = torch.where(good_curv.unsqueeze(1), s_diff, torch.zeros_like(s_diff))
            Yh[head] = torch.where(good_curv.unsqueeze(1), y_diff, torch.zeros_like(y_diff))
            rho[head] = torch.where(good_curv, 1.0 / torch.clamp(sy, min=1e-30), torch.zeros_like(sy))
            hist = torch.where(good_curv, torch.clamp(hist + 1, max=m), hist)
            head = (head + 1) % m

            xf = torch.where(upd.unsqueeze(1), Xn_best, xf)
            gf = torch.where(upd.unsqueeze(1), Gn_best, gf)
            E = torch.where(upd, En_best, E)
        done |= (~accepted) | (E < etol)

    return xf.reshape(B, N, 3), E


def make_batch_starts(P_base, n_batch, rng, mode='kick'):
    n = len(P_base)
    starts = np.repeat(P_base[None, :, :], n_batch, axis=0).astype(np.float64)
    for b in range(n_batch):
        if b == 0:
            continue
        r = b % 4
        if r == 1:
            # Global mild kick
            sig = rng.choice((0.005, 0.015, 0.035))
            starts[b, :, :2] += rng.normal(0.0, sig, (n, 2))
            starts[b, :, 2] += rng.normal(0.0, sig * 0.8, n)
        elif r == 2:
            # Local cluster re-seed (random angles inside radius 2.5..4.5)
            c = starts[b, rng.integers(n), :2]
            rad = rng.uniform(2.2, 4.5)
            mask = np.hypot(starts[b, :, 0] - c[0], starts[b, :, 1] - c[1]) < rad
            starts[b, mask, :2] += rng.normal(0.0, rng.uniform(0.05, 0.25), (mask.sum(), 2))
            starts[b, mask, 2] += rng.normal(0.0, rng.uniform(0.05, 0.35), mask.sum())
        elif r == 3:
            # Tilted-band row/col slip
            axis = int(rng.integers(2))
            cut = rng.uniform(2.0, float(starts[b, :, axis].max()) - 2.0)
            shift = rng.uniform(-0.4, 0.4)
            mask = starts[b, :, axis] > cut
            starts[b, mask, 1 - axis] += shift
            starts[b, :, 2] += rng.normal(0.0, 0.01, n)
        else:
            # Larger angle jitter on tilted squares
            tilted = np.abs(((starts[b, :, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4) > 0.02
            starts[b, tilted, 2] += rng.normal(0.0, rng.uniform(0.01, 0.08), tilted.sum())
            starts[b, :, :2] += rng.normal(0.0, 0.01, (n, 2))
    return starts


def free_compact(E, P, iters=220):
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
    r2_hits = [p for p in sub_hits if 'sis-phase4-cpu-r2' in p]
    base_path = Path(r2_hits[0] if r2_hits else [p for p in sub_hits if 'union-register' in p][0])
    print(f"Base: {base_path}", flush=True)
    df = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    BY_N, SIDE = {}, {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        arr = g[['x', 'y', 'angle']].astype(np.float64).to_numpy()
        BY_N[int(n_val)] = arr
        SIDE[int(n_val)] = float(E.side(arr))

    # Build delete-1 start helper
    def del1_best(n):
        P1 = BY_N[n + 1]
        hw = 0.5 * (np.abs(np.cos(P1[:, 2])) + np.abs(np.sin(P1[:, 2])))
        lx, hx = (P1[:, 0] - hw).min(), (P1[:, 0] + hw).max()
        ly, hy = (P1[:, 1] - hw).min(), (P1[:, 1] + hw).max()
        edge = np.minimum.reduce([P1[:, 0] - hw - lx, hx - P1[:, 0] - hw, P1[:, 1] - hw - ly, hy - P1[:, 1] - hw])
        return E.to_origin(np.delete(P1, int(np.argmax(edge)), axis=0))

    targets = [
        (341, BY_N[341], "own341", 6),
        (785, del1_best(785), "del786", 5),
        (730, del1_best(730), "del731", 5),
        (602, del1_best(602), "del603", 5),
        (295, del1_best(295), "del296", 5),
    ]
    rng = np.random.default_rng(20261225)
    B = 32
    wins = {}
    logs = []

    for n, P_start, tag, n_rounds in targets:
        S0 = SIDE[n]
        S_target = S0 - 1e-5
        best_E_all = float('inf')
        n_feas = 0
        best_S_local = S0
        t_n = time.time()
        print(f"\n[Target n={n} ({tag})] S0={S0:.10f}, S_start={float(E.side(P_start)):.10f}, rounds={n_rounds} x B={B}", flush=True)

        for rd in range(n_rounds):
            starts = make_batch_starts(P_start, B, rng)
            X0 = torch.tensor(starts, dtype=torch.float64, device=device)
            # First relax at S0 + small slack if del1, else S0 - 1e-4
            S_relax = float(E.side(P_start)) * 1.0002 if tag.startswith('del') else S0 - 2e-5
            if rd >= 2 and tag.startswith('del'):
                S_relax = S0 - 1e-5
            S_vec = torch.full((B,), S_relax, dtype=torch.float64, device=device)
            X1, E1 = batched_lbfgs(X0, S_vec, max_iter=300, m=8, etol=1e-18)

            # Second stage: squeeze directly toward S0 - 1e-4!
            S_sq = torch.full((B,), S0 - 1e-4, dtype=torch.float64, device=device)
            X2, E2 = batched_lbfgs(X1, S_sq, max_iter=400, m=8, etol=1e-18)

            e_np = E2.detach().cpu().numpy()
            e1_np = E1.detach().cpu().numpy()
            best_E_all = min(best_E_all, float(e_np.min()))
            feas = np.where(e_np < 1e-14)[0]
            feas1 = np.where(e1_np < 1e-14)[0]
            n_feas += len(feas)
            print(f"  rd={rd}: S_relax={S_relax:.6f} minE1={e1_np.min():.3e} (feas1={len(feas1)}) | S_sq={S0-1e-4:.6f} minE2={e_np.min():.3e} (feas2={len(feas)})", flush=True)

            # Try polishing top 3 lowest-energy trajectories from X2 (or feasible from X1!)
            cand_idxs = list(np.argsort(e_np)[:2])
            if len(feas) > 0:
                cand_idxs = list(feas[:3])
            elif len(feas1) > 0 and tag.startswith('del'):
                cand_idxs = list(feas1[:2])

            for bi in cand_idxs:
                src_X = X2[bi] if (len(feas) > 0 or bi in np.argsort(e_np)[:2]) else X1[bi]
                Q = E.to_origin(src_X.detach().cpu().numpy())
                if float(e_np[bi]) < 1e-12 or (tag.startswith('del') and float(e1_np[bi]) < 1e-14):
                    if float(e_np[bi]) >= 1e-12:
                        Q = E.to_origin(X1[bi].detach().cpu().numpy())
                    Q, S_c = free_compact(E, Q, iters=220)
                    if S_c < S0 - 1e-9:
                        Q = E.to_origin(E.open_contacts(Q))
                        ok, s_cert, _ = certify_arrays(Q)
                        if ok and s_cert < best_S_local - 1e-9:
                            best_S_local = s_cert
                            SIDE[n], BY_N[n] = s_cert, Q
                            wins[n] = (s_cert, Q, f"gpu_lbfgs_{tag}_rd{rd}")
                            print(f"  [WIN!!] n={n} S={s_cert:.10f} (gain {(S0-s_cert)/math.sqrt(n):.3e})", flush=True)
                    elif S_c < S0 + 0.005:
                        # Short Hopper kick if close!
                        try:
                            H = E.Hopper(Q, seed=8000 + rd * 100 + int(bi), tol=1e-3)
                            if H.applicable():
                                Q2, S2 = H.run(45)
                                Q2, S2 = free_compact(E, Q2, iters=180)
                                if S2 < best_S_local - 1e-9:
                                    Q2 = E.to_origin(E.open_contacts(Q2))
                                    ok, s_cert, _ = certify_arrays(Q2)
                                    if ok and s_cert < best_S_local - 1e-9:
                                        best_S_local = s_cert
                                        SIDE[n], BY_N[n] = s_cert, Q2
                                        wins[n] = (s_cert, Q2, f"gpu_lbfgs_hop_{tag}_rd{rd}")
                                        print(f"  [WIN+HOP!!] n={n} S={s_cert:.10f}", flush=True)
                        except Exception:
                            pass

        logs.append({
            "n": n, "tag": tag, "S0": S0, "best_S": best_S_local,
            "min_E": best_E_all, "n_feas": n_feas,
            "elapsed_sec": round(time.time() - t_n, 1),
        })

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
    }
    (out_dir / 'phase4_gpu_lbfgs_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 4 GPU L-BFGS REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
