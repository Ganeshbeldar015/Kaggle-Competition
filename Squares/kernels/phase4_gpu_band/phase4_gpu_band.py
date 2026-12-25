"""Phase 4 GPU Soft-to-Rigid Band Search (PyTorch CUDA) + Exact Official Metric Certification.

Inspired by Nakajima / Ostashev soft-to-rigid continuation and Juhana Kammonen's 2026-12-25
n=341 breakthrough (18.941857 -> 18.938910 on GPU, then hopper -> 18.937974).
Targets the highest-gap locked/stale puzzles (n=341, 234, 261, 332, 367, 378, 491, 602, 730,
786, 842, 901, 962, 997) with batched multi-start tilted-band perturbations, soft-core SAT
penalty annealing on GPU, Ross Wade's LP compactor (CC BY 4.0) for exact polishing, and
verbatim-preserving splicing + full official metric verification.
"""
import contextlib
import csv
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mpmath
import numpy as np
import pandas as pd
import torch

# --- Install offline highspy wheel + import Ross Wade's sq_engine (CC BY 4.0) ---
def setup_sq_engine():
    try:
        import highspy  # noqa
    except ImportError:
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        wheels = sorted(glob.glob(f"/kaggle/input/**/highspy-*{tag}-{tag}-*.whl", recursive=True))
        if wheels:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", wheels[0]], check=True)
    hits = sorted(glob.glob("/kaggle/input/**/sq_engine.py", recursive=True))
    if hits:
        sys.path.insert(0, os.path.dirname(hits[0]))
        import sq_engine
        return sq_engine
    return None


# --- Official metric subset (verbatim) for certifying modified puzzles ---
IVal = mpmath.ctx_iv.ivmpf
L_DPS = 60
_ESCALATION_SEQUENCE = [50, 100, 200, 500]
_MAX_LITERAL_CHARS = 100
_MAX_COORD = 1e4
_MAX_ANGLE = 100.0
_AABB_PAD = 1e-7
_DECIMAL_RE = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$')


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
    """Certify (n, 3) float64 array after repr(float) round-trip with exact official metric."""
    n = len(P)
    rows = [(repr(float(P[i, 0])), repr(float(P[i, 1])), repr(float(P[i, 2]))) for i in range(n)]
    with working_dps(L_DPS):
        x0 = mpmath.mpf(rows[0][0])
        y0 = mpmath.mpf(rows[0][1])
        two_pi = 2 * mpmath.pi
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
        s_mp = max(max(xs_mp) - min(xs_mp), max(ys_mp) - min(ys_mp))
        s_f = float(s_mp)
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
                    separated = False
                    for ax, ay in ((c1, s1), (-s1, c1), (c2, s2), (-s2, c2)):
                        p1 = [ax * x + ay * y for x, y in ci_iv]
                        p2 = [ax * x + ay * y for x, y in cj_iv]
                        ov = iv_min([iv_max(p1), iv_max(p2)]) - iv_max([iv_min(p1), iv_min(p2)])
                        le = iv_le(ov, mpmath.iv.mpf('0'))
                        if le is True:
                            separated = True
                            break
                        if le is None:
                            has_u = True
                    if not separated:
                        if has_u:
                            still.append((i, j))
                        else:
                            return False, None, f"overlap certified {i},{j}"
                if not still:
                    return True, s_f, "ok"
                undecided = still
        return False, None, "undecided at max dps"
    return True, s_f, "ok"


# --- Batched PyTorch GPU Soft-to-Rigid SAT-Penalty Optimizer ---
def sat_energy_batched(X: torch.Tensor, pairs_i: torch.Tensor, pairs_j: torch.Tensor, S_vec: torch.Tensor):
    """X: (B, n, 3), pairs_i/j: (P,) or per-batch flat indices.
    Returns (B,) total squared overlap + wall penalty.
    """
    B = X.shape[0]
    pi = X[:, pairs_i, :]  # (B, P, 3)
    pj = X[:, pairs_j, :]  # (B, P, 3)
    dx = pj[..., 0] - pi[..., 0]
    dy = pj[..., 1] - pi[..., 1]
    ti = pi[..., 2]
    tj = pj[..., 2]
    ci, si = torch.cos(ti), torch.sin(ti)
    cj, sj = torch.cos(tj), torch.sin(tj)
    d = tj - ti
    r = 0.5 * (torch.abs(torch.cos(d)) + torch.abs(torch.sin(d))) + 0.5
    p0 = torch.abs(dx * ci + dy * si)
    p1 = torch.abs(-dx * si + dy * ci)
    p2 = torch.abs(dx * cj + dy * sj)
    p3 = torch.abs(-dx * sj + dy * cj)
    max_p = torch.maximum(torch.maximum(p0, p1), torch.maximum(p2, p3))
    ov = torch.relu(r - max_p)
    e_pair = (ov * ov).sum(dim=1)

    t = X[..., 2]
    hw = 0.5 * (torch.abs(torch.cos(t)) + torch.abs(torch.sin(t)))
    S = S_vec[:, None]
    w_lo = torch.relu(hw - X[..., 0]) ** 2 + torch.relu(hw - X[..., 1]) ** 2
    w_hi = torch.relu(X[..., 0] + hw - S) ** 2 + torch.relu(X[..., 1] + hw - S) ** 2
    e_wall = (w_lo + w_hi).sum(dim=1)
    return e_pair + e_wall


def build_candidate_pairs_gpu(X: torch.Tensor, cutoff: float = 2.0):
    """Union of nearby pairs across batch B so indexing is static for fast kernels."""
    with torch.no_grad():
        # Use mean/min distance across batch + first slice
        coords = X[:, :, :2]  # (B, n, 2)
        diff = coords[:, :, None, :] - coords[:, None, :, :]  # (B, n, n, 2)
        d2_min = (diff * diff).sum(dim=-1).min(dim=0).values  # (n, n)
        mask = torch.triu(d2_min < cutoff * cutoff, diagonal=1)
        idx = torch.nonzero(mask, as_tuple=False)
        return idx[:, 0], idx[:, 1]


def gpu_band_search(
    P0: np.ndarray,
    device: torch.device,
    batch_size: int = 48,
    wall_budget_sec: float = 120.0,
    seed: int = 0,
    sq_engine=None,
):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = len(P0)
    # Normalize copy to [0, S0]
    P = P0.copy().astype(np.float64)
    hw = 0.5 * (np.abs(np.cos(P[:, 2])) + np.abs(np.sin(P[:, 2])))
    P[:, 0] -= (P[:, 0] - hw).min()
    P[:, 1] -= (P[:, 1] - hw).min()
    S0 = float(max((P[:, 0] + hw).max(), (P[:, 1] + hw).max()))

    ang_fold = np.mod(P[:, 2] + math.pi / 4.0, math.pi / 2.0) - math.pi / 4.0
    tilted_idx = np.where(np.abs(ang_fold) > 0.02)[0]
    best_P = None
    best_S = S0
    t_start = time.time()
    round_idx = 0

    while time.time() - t_start < wall_budget_sec:
        round_idx += 1
        # Construct diverse band-perturbation batch
        batch = np.repeat(P[None, :, :], batch_size, axis=0)
        etas = np.zeros(batch_size, dtype=np.float64)
        for b in range(batch_size):
            mode = b % 4
            etas[b] = rng.uniform(0.005, 0.05) if mode != 0 else rng.uniform(0.001, 0.015)
            if len(tilted_idx) >= 4:
                if mode == 0:
                    # Global tilted-band angle kick + small xy jitter
                    dtheta = rng.uniform(-0.04, 0.04)
                    batch[b, tilted_idx, 2] += dtheta
                    batch[b, tilted_idx, :2] += rng.normal(0.0, 0.02, (len(tilted_idx), 2))
                elif mode == 1:
                    # Localized cluster inside tilted band (breaks welded locks!)
                    center_sq = rng.choice(tilted_idx)
                    d = np.hypot(batch[b, :, 0] - batch[b, center_sq, 0], batch[b, :, 1] - batch[b, center_sq, 1])
                    rad = rng.uniform(1.8, 4.5)
                    sel = np.where(d < rad)[0]
                    batch[b, sel, :2] += rng.normal(0.0, rng.uniform(0.05, 0.18), (len(sel), 2))
                    batch[b, sel, 2] += rng.normal(0.0, rng.uniform(0.03, 0.15), len(sel))
                elif mode == 2:
                    # Two-cluster swap/slip inside tilted band + angle flip
                    center_sq = rng.choice(tilted_idx)
                    d = np.hypot(batch[b, :, 0] - batch[b, center_sq, 0], batch[b, :, 1] - batch[b, center_sq, 1])
                    rad = rng.uniform(2.0, 4.0)
                    sel = np.where((d < rad) & (np.abs(ang_fold) > 0.02))[0]
                    if len(sel):
                        batch[b, sel, 2] += rng.uniform(-0.25, 0.25)
                        batch[b, sel, :2] += rng.normal(0.0, 0.12, (len(sel), 2))
                else:
                    # Global soft-to-rigid shear: expand tilted band slightly + rotate band
                    batch[b, :, :2] *= (S0 + etas[b]) / S0
                    batch[b, tilted_idx, 2] += rng.normal(0.0, 0.06, len(tilted_idx))
                    batch[b, tilted_idx, :2] += rng.normal(0.0, 0.08, (len(tilted_idx), 2))
            else:
                batch[b, :, :2] += rng.normal(0.0, 0.08, (n, 2))
                batch[b, :, 2] += rng.normal(0.0, 0.10, n)

        X = torch.tensor(batch, device=device, dtype=torch.float32, requires_grad=True)
        # Phase 1: Soft-core relax at S0 + eta
        S_vec = torch.tensor(S0 + etas, device=device, dtype=torch.float32)
        opt = torch.optim.Adam([X], lr=0.02)
        for step in range(280):
            if step % 70 == 0:
                pi, pj = build_candidate_pairs_gpu(X, cutoff=2.1)
            opt.zero_grad(set_to_none=True)
            e = sat_energy_batched(X, pi, pj, S_vec)
            e.sum().backward()
            opt.step()
            if step == 140:
                for pg in opt.param_groups:
                    pg['lr'] = 0.008

        # Phase 2: Squeeze S down monotonically from S0 + eta -> S0 - target_drop
        target_drop = rng.uniform(5e-5, 2e-3)
        squeeze_steps = 520
        for step in range(squeeze_steps):
            frac = step / max(1, squeeze_steps - 1)
            S_cur = (S0 + etas) * (1.0 - frac) + (S0 - target_drop) * frac
            S_vec = torch.tensor(S_cur, device=device, dtype=torch.float32)
            if step % 65 == 0:
                pi, pj = build_candidate_pairs_gpu(X, cutoff=1.9)
            lr = 0.006 * (0.15 ** frac)
            for pg in opt.param_groups:
                pg['lr'] = lr
            opt.zero_grad(set_to_none=True)
            e = sat_energy_batched(X, pi, pj, S_vec)
            e.sum().backward()
            opt.step()

        # Phase 3: Float64 GPU fine polish at S0 - 1e-5 (only keep low-energy replicas!)
        with torch.no_grad():
            pi, pj = build_candidate_pairs_gpu(X, cutoff=1.7)
            e_final = sat_energy_batched(X, pi, pj, torch.full((batch_size,), S0 - 5e-6, device=device, dtype=torch.float32))
            promising = torch.argsort(e_final)[:6].cpu().numpy().tolist()

        if not promising:
            continue
        X_f64 = torch.tensor(X.detach().cpu().numpy()[promising], device=device, dtype=torch.float64, requires_grad=True)
        pi64, pj64 = build_candidate_pairs_gpu(X_f64, cutoff=1.65)
        S_f64 = torch.full((len(promising),), S0 - 5e-6, device=device, dtype=torch.float64)
        opt64 = torch.optim.Adam([X_f64], lr=5e-4)
        for step in range(250):
            if step == 120:
                for pg in opt64.param_groups:
                    pg['lr'] = 1e-4
            opt64.zero_grad(set_to_none=True)
            e = sat_energy_batched(X_f64, pi64, pj64, S_f64)
            e.sum().backward()
            opt64.step()

        # Check each promising candidate with sq_engine relax + Compactor + Hopper!
        cands = X_f64.detach().cpu().numpy()
        for k_idx in range(len(cands)):
            cand = cands[k_idx]
            if sq_engine is not None:
                try:
                    # Fast L-BFGS quench + LP compact at slightly below S0
                    Q_rel, E_rel = sq_engine.relax(sq_engine.to_origin(cand), np.ones(n, np.bool_), S0 - 1e-6, 400, 1e-20)
                    if E_rel < 1e-13:
                        Q_c, S_c, ov = sq_engine.Compactor(sq_engine.to_origin(Q_rel), tol=1e-3).compact(max_iter=120, patience=3)
                        if ov < 2e-9 and S_c < best_S - 1e-7:
                            # Quick unwelded polish!
                            Q_op = sq_engine.to_origin(sq_engine.open_contacts(Q_c))
                            ok, s_cert, why = certify_arrays(Q_op)
                            if ok and s_cert < best_S - 1e-8:
                                best_S = s_cert
                                best_P = Q_op
                                print(f"  [WIN n={n} r={round_idx}] S: {S0:.9f} -> {best_S:.9f} (gain {(S0-best_S)/math.sqrt(n):.3e})", flush=True)
                                # Update anchor P so future rounds build on the breakthrough!
                                P = sq_engine.to_origin(best_P)
                                S0 = best_S
                except Exception as ex:
                    pass
    return best_P, best_S, round_idx


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"DEVICE: {device} | NAME: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)
    E = setup_sq_engine()
    print(f"sq_engine loaded: {E is not None}", flush=True)

    # Load best public submission verbatim
    sub_hits = sorted(glob.glob('/kaggle/input/**/submission.csv', recursive=True))
    sub_hits = [p for p in sub_hits if 'squares-in-squares-union-register-packings' in p] or sub_hits
    base_path = Path(sub_hits[0])
    print(f"Base submission: {base_path}", flush=True)
    df = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    by_n = {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        by_n[int(n_val)] = g[['x', 'y', 'angle']].astype(np.float64).to_numpy()

    # High-priority targets (stale/locked/high-gap from Phase 2 research: qiuqiuh 765254 + Kammonen 772419)
    targets = [341, 234, 261, 332, 367, 491, 378, 602, 786, 997, 730, 842, 901, 962]
    budget_per_n = 75.0  # ~17.5 min total on T4/P100 GPU

    results = []
    wins = {}
    for idx, n in enumerate(targets):
        P0 = by_n[n]
        hw = 0.5 * (np.abs(np.cos(P0[:, 2])) + np.abs(np.sin(P0[:, 2])))
        S0 = float(max((P0[:, 0] + hw).max() - (P0[:, 0] - hw).min(), (P0[:, 1] + hw).max() - (P0[:, 1] - hw).min()))
        print(f"[{idx+1}/{len(targets)}] n={n} S0={S0:.10f} (budget={budget_per_n}s)", flush=True)
        best_P, best_S, rounds = gpu_band_search(P0, device=device, batch_size=48, wall_budget_sec=budget_per_n, seed=42 + n, sq_engine=E)
        gain = (S0 - best_S) / math.sqrt(n) if best_P is not None else 0.0
        results.append({"n": n, "S0": S0, "S_best": best_S, "gain_score": gain, "rounds": rounds, "won": best_P is not None})
        if best_P is not None:
            wins[n] = best_P

    # Splice ONLY winning certified packings back into verbatim CSV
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
        print(f"Wrote updated submission.csv with wins on {sorted(wins.keys())}", flush=True)

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(device),
        "n_wins": len(wins),
        "total_gain_score": sum(r["gain_score"] for r in results),
        "results": results,
    }
    (out_dir / 'phase4_gpu_report.json').write_text(json.dumps(summary, indent=2))
    print("PHASE 4 GPU REPORT:", json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
