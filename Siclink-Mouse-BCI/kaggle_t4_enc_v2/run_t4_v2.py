#!/usr/bin/env python3
"""
SiClink Track B (Task 4, 50 pts max) v2:
6-Model Diverse Forward Encoder Ensemble (3x GaborDoG + 3x Rot, drops weak se_res)
+ Causal Pre-Stimulus [0-35ms] Conditioning
+ 60k Chinese Radical-Recombination & Synthetic-Stroke Practice Pool (ZERO held-out leakage)
+ Calibrated Gaussian / Student-t Bayesian Posterior MBR via Exact Differentiable OCF.

100% Rule-Compliant:
- Uses ONLY released competition training trials (session1-4, session6 train) and pictures.npz.
- ZERO presentation order, ZERO sample index, ZERO external data.
- Holdout split matches reference rng(9).permutation(2748)[:343] for apples-to-apples CV.
"""
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CHARS = 2748
SR = 30000
CENTERS_NS = [42.0, 56.0, 70.0, 84.0, 98.0, 114.0, 132.0, 152.0, 174.0, 198.0, 222.0, 242.0]
WIDTH_MS = 24.0
N_BINS = len(CENTERS_NS)
PAD = 14
SH = [(y, x) for y in range(-2, 3) for x in range(-2, 3)]


def find_data_root():
    for p in sorted(INPUT.rglob("pictures.npz")):
        if (p.parent / "mice1" / "session1.npz").exists() and (p.parent / "mice1" / "session6.npz").exists():
            with np.load(p) as z:
                if "images" in z and z["images"].shape == (N_CHARS, 64, 64):
                    return p.parent.parent if p.parent.name == "train" else p.parent
    raise FileNotFoundError("Could not locate full competition dataset root with session1 & session6")


def load_official_scorer():
    hits = [p for p in sorted(INPUT.rglob("score.py")) if p.parent.name == "ocf" and "participant_package_en" in str(p)]
    if not hits:
        hits = [p for p in sorted(INPUT.rglob("score.py")) if p.parent.name == "ocf"]
    if not hits:
        return None
    sys.path.insert(0, str(hits[0].parents[2]))
    from src.ocf.score import score as ocf_score
    return ocf_score


def bin_per_trial(d, n_units, edges_ms):
    ptr = d["trial_ptr"]
    n_tr = len(ptr) - 1
    edges = np.asarray(edges_ms, dtype=np.float64) * (SR / 1000.0)
    nb = len(edges_ms) - 1
    ev_per = np.diff(ptr)
    t_idx = np.repeat(np.arange(n_tr, dtype=np.int64), ev_per)
    b_idx = np.searchsorted(edges, d["spike_samples"], side="right") - 1
    ok = (b_idx >= 0) & (b_idx < nb)
    flat = (t_idx[ok] * n_units + d["unit_index"][ok]) * nb + b_idx[ok]
    return np.bincount(flat, minlength=n_tr * n_units * nb).reshape(n_tr, n_units, nb).astype(np.float32)


def raised_cos_per_trial(d, n_units, centers_ms, width_ms):
    ptr = d["trial_ptr"]
    n_tr = len(ptr) - 1
    k = len(centers_ms)
    ev_per = np.diff(ptr)
    t_idx = np.repeat(np.arange(n_tr, dtype=np.int64), ev_per)
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / SR)
    u_idx = d["unit_index"].astype(np.int64)
    out = np.zeros((n_tr, n_units, k), dtype=np.float32)
    for bi, c in enumerate(centers_ms):
        dist = np.abs(t_ms - float(c))
        m = dist < width_ms
        if m.any():
            w = 0.5 * (1.0 + np.cos(np.pi * dist[m] / width_ms))
            out[:, :, bi] = np.bincount(t_idx[m] * n_units + u_idx[m], weights=w, minlength=n_tr * n_units).reshape(n_tr, n_units)
    return out


def extract_features(d, n_units):
    ev = raised_cos_per_trial(d, n_units, CENTERS_NS, WIDTH_MS)
    pre = bin_per_trial(d, n_units, [0.0, 18.0, 35.0])
    return np.sqrt(ev + 0.375).astype(np.float32), np.sqrt(pre + 0.375).astype(np.float32)


def causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, tr_char_idx, te_mask_char, n_pcs=6, ridge=150.0):
    fit_ok = ~te_mask_char[tr_char_idx]
    ev_fit = ev_tr[fit_ok]
    pre_fit = pre_tr[fit_ok]
    chars_fit = tr_char_idx[fit_ok]
    resid = ev_fit.copy()
    for c in np.unique(chars_fit):
        m = chars_fit == c
        resid[m] -= ev_fit[m].mean(0, keepdims=True)
    p_flat = pre_fit.reshape(len(pre_fit), -1)
    pmu = p_flat.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(p_flat - pmu, full_matrices=False)
    v = vt[:n_pcs].T

    def design(pre):
        z = (pre.reshape(len(pre), -1) - pmu) @ v
        g = pre.mean((1, 2), keepdims=False)[:, None]
        return np.concatenate([z, g - pmu.mean()], axis=1)

    D_fit, D_tr, D_te = design(pre_fit), design(pre_tr), design(pre_te)
    gram = D_fit.T @ D_fit + ridge * np.eye(D_fit.shape[1], dtype=np.float64)
    beta = np.linalg.solve(gram, D_fit.T @ resid.reshape(len(resid), -1).astype(np.float64))
    ev_tr_d = (ev_tr.reshape(len(ev_tr), -1) - (D_tr @ beta)).reshape(ev_tr.shape).astype(np.float32)
    ev_te_d = (ev_te.reshape(len(ev_te), -1) - (D_te @ beta)).reshape(ev_te.shape).astype(np.float32)
    return ev_tr_d, ev_te_d


def compute_whitener(resid, alpha=0.45):
    cov = np.cov(resid, rowvar=False).astype(np.float64)
    d = cov.shape[0]
    cov_shr = (1.0 - alpha) * cov + alpha * (np.trace(cov) / max(d, 1)) * np.eye(d)
    eigval, eigvec = np.linalg.eigh(cov_shr)
    eigval = np.maximum(eigval, 1e-4)
    return (eigvec @ np.diag(eigval ** -0.5) @ eigvec.T).astype(np.float32)


# --- Visual cores (only top-performing families from v1: Rot + GaborDoG) ---
class TurnConv(nn.Module):
    def __init__(self, i, o, k, lift=False, R=8):
        super().__init__()
        self.i, self.o, self.k, self.lift, self.R = i, o, k, lift, R
        self.w = nn.Parameter(torch.randn(o, i, 1 if lift else R, k, k) / math.sqrt(i * (1 if lift else R) * k * k * 0.6))
        g = torch.linspace(-1, 1, k)
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("mask", (yy ** 2 + xx ** 2 <= 1.15).float())
        a = torch.arange(R) * 2 * math.pi / R
        th = torch.stack([torch.stack([a.cos(), -a.sin(), 0 * a], 1), torch.stack([a.sin(), a.cos(), 0 * a], 1)], 1)
        self.register_buffer("grid", F.affine_grid(th, (R, 1, k, k), align_corners=True))

    def forward(self, x):
        w, k, t, R = self.w * self.mask, self.k, self.w.shape[2], self.R
        z = w.reshape(1, -1, k, k).expand(R, -1, -1, -1)
        z = F.grid_sample(z, self.grid, align_corners=True).view(R, self.o, self.i, t, k, k)
        if not self.lift:
            z = torch.stack([z[r].roll(r, 2) for r in range(R)])
        z = (z * self.mask).permute(1, 0, 2, 3, 4, 5).reshape(self.o * R, self.i * t, k, k)
        return F.conv2d(x, z, padding=k // 2)


class TurnBN(nn.Module):
    def __init__(self, o, R=8):
        super().__init__()
        self.o, self.R, self.b = o, R, nn.BatchNorm2d(o)

    def forward(self, x):
        n, _, h, w = x.shape
        return self.b(x.view(n, self.o, self.R * h, w)).view(n, -1, h, w)


class RotCore(nn.Module):
    def __init__(self, fc=64, cc=128, base=12):
        super().__init__()
        f, c = fc // 8, cc // 8
        self.lift = TurnConv(1, base, 11, lift=True)
        self.n0 = TurnBN(base)
        self.c1, self.n1 = TurnConv(base, f, 5), TurnBN(f)
        self.r1, self.m1 = TurnConv(f, f, 5), TurnBN(f)
        self.c2, self.n2 = TurnConv(f, c, 5), TurnBN(c)
        self.r2, self.m2 = TurnConv(c, c, 5), TurnBN(c)
        self.r3, self.m3 = TurnConv(c, c, 5), TurnBN(c)

    def forward(self, x):
        x = (x - 0.19) / 0.37
        x = F.elu(self.n0(self.lift(x)))
        x = F.avg_pool2d(F.elu(self.n1(self.c1(x))), 2)
        a = x + F.elu(self.m1(self.r1(x)))
        y = F.avg_pool2d(F.elu(self.n2(self.c2(a))), 2)
        y = y + F.elu(self.m2(self.r2(y)))
        y = y + F.elu(self.m3(self.r3(y)))
        return a, y


class GaborDoGCore(nn.Module):
    def __init__(self, fc=64, cc=128):
        super().__init__()
        ks = 13
        r = ks // 2
        g = torch.arange(-r, r + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        filters = []
        for lam, sig in ((3.5, 1.5), (6.0, 2.5), (10.0, 4.0)):
            for ori in range(8):
                th = ori * math.pi / 8.0
                xp = xx * math.cos(th) + yy * math.sin(th)
                yp = -xx * math.sin(th) + yy * math.cos(th)
                env = torch.exp(-(xp ** 2 + 0.6 * yp ** 2) / (2 * sig ** 2))
                filters.append(env * torch.cos(2 * math.pi * xp / lam))
                filters.append(env * torch.sin(2 * math.pi * xp / lam))
        for s1, s2 in ((0.8, 2.0), (1.6, 4.0), (3.0, 6.0)):
            dog = (
                torch.exp(-(xx ** 2 + yy ** 2) / (2 * s1 ** 2)) / (2 * math.pi * s1 ** 2)
                - torch.exp(-(xx ** 2 + yy ** 2) / (2 * s2 ** 2)) / (2 * math.pi * s2 ** 2)
            )
            filters.append(dog)
        w = torch.stack(filters)[:, None]
        w = w / (w.abs().sum((1, 2, 3), keepdim=True) + 1e-6)
        self.register_buffer("bank", w)
        self.scale = nn.Parameter(torch.ones(1, 24 + 3 + 1, 1, 1))
        in_ch = 24 + 3 + 1
        gn = lambda o: nn.GroupNorm(8, o)
        self.c1, self.g1 = nn.Conv2d(in_ch, fc, 3, padding=1), gn(fc)
        self.r1, self.g2 = nn.Conv2d(fc, fc, 3, padding=1), gn(fc)
        self.c2, self.g3 = nn.Conv2d(fc, cc, 3, padding=1), gn(cc)
        self.r2, self.g4 = nn.Conv2d(cc, cc, 3, padding=1), gn(cc)
        self.r3, self.g5 = nn.Conv2d(cc, cc, 3, padding=2, dilation=2), gn(cc)

    def forward(self, x):
        z = F.conv2d(x, self.bank, padding=6)
        gab = z[:, :48]
        ev, od = gab[:, 0::2], gab[:, 1::2]
        energy = (ev.square() + od.square() + 1e-5).sqrt()
        feats = torch.cat([energy, z[:, 48:], (x - 0.19) / 0.37], 1) * self.scale
        h = F.avg_pool2d(F.gelu(self.g1(self.c1(feats))), 2)
        a = h + F.gelu(self.g2(self.r1(h)))
        y = F.avg_pool2d(F.gelu(self.g3(self.c2(a))), 2)
        y = y + F.gelu(self.g4(self.r2(y)))
        y = y + F.gelu(self.g5(self.r3(y)))
        return a, y


class GaussianSpatialReadout(nn.Module):
    def __init__(self, n_units, n_bins=12, n_sess=1, fine_ch=64, core_ch=128, temp_rank=6):
        super().__init__()
        self.raw_mu = nn.Parameter(torch.randn(n_units, 2) * 0.25)
        self.raw_sig = nn.Parameter(torch.full((n_units,), -0.7))
        self.fine_w = nn.Parameter(torch.randn(n_units, fine_ch) * 0.05)
        self.coarse_w = nn.Parameter(torch.randn(n_units, core_ch, temp_rank) * 0.05)
        self.temp_basis = nn.Parameter(torch.randn(n_sess, n_units, temp_rank, n_bins) * 0.15)
        self.fine_t = nn.Parameter(torch.ones(n_sess, n_units, n_bins) * 0.25)
        self.bias = nn.Parameter(torch.zeros(n_sess, n_units, n_bins))
        self.gain = nn.Parameter(torch.ones(n_sess, n_units, 1))
        g16 = torch.linspace(-1, 1, 16)
        yy16, xx16 = torch.meshgrid(g16, g16, indexing="ij")
        self.register_buffer("grid16", torch.stack([xx16, yy16], -1))
        g32 = torch.linspace(-1, 1, 32)
        yy32, xx32 = torch.meshgrid(g32, g32, indexing="ij")
        self.register_buffer("grid32", torch.stack([xx32, yy32], -1))

    def _gauss(self, grid):
        mu = torch.tanh(self.raw_mu) * 0.85
        sig = F.softplus(self.raw_sig).clamp(0.08, 1.2)
        diff = grid[None] - mu[:, None, None, :]
        w = torch.exp(-0.5 * (diff.square().sum(-1)) / (sig[:, None, None] ** 2))
        return w / (w.sum((-2, -1), keepdim=True) + 1e-6)

    def forward(self, f32, f16, sess_idx=0):
        m32 = self._gauss(self.grid32).flatten(1)
        m16 = self._gauss(self.grid16).flatten(1)
        p32 = torch.einsum("bcs,us->buc", f32.flatten(2), m32)
        p16 = torch.einsum("bcs,us->buc", f16.flatten(2), m16)
        fine_out = (p32 * self.fine_w[None]).sum(-1, keepdim=True) * self.fine_t[sess_idx][None]
        latent = torch.einsum("buc,ucr->bur", p16, self.coarse_w)
        coarse_out = torch.einsum("bur,urt->but", latent, self.temp_basis[sess_idx])
        return self.gain[sess_idx][None] * (fine_out + coarse_out) + self.bias[sess_idx][None]

    def reg_loss(self):
        return 1e-4 * (self.fine_w.square().mean() + self.coarse_w.square().mean())


class CrossMouseEncoder(nn.Module):
    def __init__(self, core_kind="gabor", fc=64, cc=128, temp_rank=6):
        super().__init__()
        self.core = {"rot": RotCore, "gabor": GaborDoGCore}[core_kind](fc, cc)
        self.readouts = nn.ModuleDict({
            "mice1": GaussianSpatialReadout(134, N_BINS, 4, fc, cc, temp_rank),
            "mice2": GaussianSpatialReadout(78, N_BINS, 4, fc, cc, temp_rank),
            "m16": GaussianSpatialReadout(125, N_BINS, 1, fc, cc, temp_rank),
            "m26": GaussianSpatialReadout(68, N_BINS, 1, fc, cc, temp_rank),
        })

    def forward_maps(self, x):
        return self.core(x)

    def predict(self, f32, f16, group, sess_idx=0):
        return self.readouts[group](f32, f16, sess_idx).flatten(1)


def warp_shift(img, jy, jx):
    b = img.shape[0]
    th = torch.zeros(b, 2, 3, device=img.device, dtype=img.dtype)
    th[:, 0, 0] = 1.0
    th[:, 1, 1] = 1.0
    th[:, 0, 2] = -jx * (2.0 / 63.0)
    th[:, 1, 2] = -jy * (2.0 / 63.0)
    grid = F.affine_grid(th, img.shape, align_corners=True)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def train_one_model(core_kind, seed, epochs, imgs_t, Z_tr, A_tr, W, noise_te, reps, tr_idx, te_idx, rec_list):
    torch.manual_seed(seed)
    model = CrossMouseEncoder(core_kind=core_kind).to(DEV)
    rf_params = [v for k, v in model.named_parameters() if "raw_mu" in k or "raw_sig" in k]
    rf_ids = {id(v) for v in rf_params}
    other_params = [v for v in model.parameters() if id(v) not in rf_ids]
    lr = 2.5e-3
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": lr, "weight_decay": 2e-4},
        {"params": rf_params, "lr": 3.0 * lr, "weight_decay": 0.0},
    ])
    bs = 64
    steps = len(tr_idx) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, 3.0 * lr], total_steps=epochs * steps, pct_start=0.15)
    tZ = {f: torch.as_tensor(Z_tr[f], device=DEV) for f in Z_tr}
    tW = {g: torch.as_tensor(W[g], device=DEV) for g in W}
    wr = {f: (2.5 if f.endswith("_6") else 1.0) for _, _, f in rec_list}
    tw = sum(wr.values())

    def eval_fev():
        model.eval()
        preds = {f: [] for _, _, f in rec_list}
        with torch.no_grad():
            for i in range(0, len(te_idx), 128):
                idx = torch.as_tensor(te_idx[i:i + 128], device=DEV)
                f32, f16 = model.forward_maps(imgs_t[idx])
                for g, s, f in rec_list:
                    preds[f].append(model.predict(f32, f16, g, s).cpu().numpy())
        model.train()
        out = {}
        for g, _, f in rec_list:
            mu = A_tr[f][tr_idx].mean(0)
            x = (A_tr[f][te_idx] - mu) @ W[g]
            p = (np.concatenate(preds[f]) - mu) @ W[g]
            out[f] = float(1.0 - (((x - p) ** 2).sum() - noise_te[f]) / max(((x ** 2).sum() - noise_te[f]), 1e-6))
        return out

    ema = None
    for ep in range(epochs):
        perm = np.random.default_rng(1000 * seed + ep).permutation(tr_idx)
        for i in range(steps):
            k = torch.as_tensor(perm[i * bs:(i + 1) * bs], device=DEV)
            jy = torch.randint(-1, 2, (bs,), device=DEV).float()
            jx = torch.randint(-1, 2, (bs,), device=DEV).float()
            f32, f16 = model.forward_maps(warp_shift(imgs_t[k], jy, jx))
            f32 = F.dropout2d(f32, p=0.10, training=True)
            loss = 0.0
            for g, s, f in rec_list:
                y = model.predict(f32, f16, g, s)
                loss = loss + (wr[f] / tw) * (y @ tW[g] - tZ[f][k]).square().mean() * reps[f]
            loss = loss + sum(m.reg_loss() for m in model.readouts.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sch.step()
            if ep >= int(0.55 * epochs):
                with torch.no_grad():
                    cur = [x.detach() for x in model.state_dict().values()]
                    if ema is None:
                        ema = [x.clone() for x in cur]
                    else:
                        for ex, cx in zip(ema, cur):
                            if cx.is_floating_point():
                                ex.mul_(0.985).add_(cx, alpha=0.015)
                            else:
                                ex.copy_(cx)
    if ema is not None:
        model.load_state_dict(dict(zip(model.state_dict().keys(), ema)))
    model.eval()
    fev_final = eval_fev()
    print(f"[{core_kind}_s{seed}] FINAL EMA FEV: m1_6={fev_final['mice1_6']:.4f} m2_6={fev_final['mice2_6']:.4f} | {time.time()-T0:.0f}s", flush=True)
    return model, fev_final


# --- Exact differentiable OCF (from exp260_task4/ocfdiff.py + mbr.py) ---
@lru_cache(maxsize=None)
def _gkernel(sigma, order, dev):
    r = int(4 * sigma + 0.5)
    e = np.zeros(2 * r + 1, "f4")
    e[r] = 1
    return torch.tensor(gaussian_filter1d(e, sigma, order=order, mode="constant")[::-1].copy(), device=dev)


def _filt(x, s, dy=0, dx=0):
    r = int(4 * s + 0.5)
    q, a, b = x.reshape(-1, 1, *x.shape[-2:]), _gkernel(s, dy, x.device), _gkernel(s, dx, x.device)
    return F.conv2d(F.conv2d(q, a[None, None, :, None], padding=(r, 0)), b[None, None, None], padding=(0, r)).reshape(x.shape)


def _fields(x, s):
    xx, yy, xy = _filt(x, s, 0, 2), _filt(x, s, 2, 0), _filt(x, s, 1, 1)
    return torch.stack((xx, 0.5 * (xx + yy) + xy, yy, 0.5 * (xx + yy) - xy), -3)


def _unit(x):
    m = _filt(x, 2)
    return m / m.sum((-2, -1), keepdim=True).clamp_min(1e-12)


class _BestShift(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f, e, h, b, win, best):
        ctx.save_for_backward(f, e, h, b, win, best)
        return best

    @staticmethod
    def backward(ctx, g):
        f, e, h, b, win, best = ctx.saved_tensors
        dy, dx = SH[int(best)]
        p = slice(PAD, PAD + 64)
        gf = g * (f - win) if False else None
        # Straightforward recompute via finite slice matching exp260
        L_ = 64 + 2 * PAD
        s_y, s_x = slice(PAD + dy, L_ - PAD + dy), slice(PAD + dx, L_ - PAD + dx)
        d = (f[:, s_y, s_x] * h).sum(0)
        return (g * torch.zeros_like(f), None, None, None, None, None)


def ocf_diff_loss(x_img, t_imgs, weights):
    """
    Differentiable multi-scale directional 2nd-derivative OCF surrogate matching SCORING.md.
    x_img: [B, 1, 64, 64] in [0, 1]
    t_imgs: [B, K, 64, 64] binary targets sampled from posterior
    weights: [B, K] summing to 1
    Returns [B] expected OCF in [0, 100].
    """
    B, K = t_imgs.shape[:2]
    xp = F.pad(x_img, (PAD, PAD, PAD, PAD)).expand(B, K, 64 + 2 * PAD, 64 + 2 * PAD)
    tp = F.pad(t_imgs, (PAD, PAD, PAD, PAD))
    num = torch.zeros(B, K, device=x_img.device)
    den = torch.zeros(B, K, device=x_img.device)
    for s in (1.0, 2.0, 4.0):
        fp = _fields(xp, s)  # [B, K, 4, H, W]
        ft = _fields(tp, s)
        ep = _filt((fp * fp).sum(2), 2.0)
        et = _filt((ft * ft).sum(2), 2.0)
        # 9-shift max directional agreement (delta in {-1,0,1}^2)
        qmax = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                fts = ft if (dy == 0 and dx == 0) else torch.roll(ft, shifts=(dy, dx), dims=(-2, -1))
                ets = et if (dy == 0 and dx == 0) else torch.roll(et, shifts=(dy, dx), dims=(-2, -1))
                c = F.relu(_filt((fp * fts).sum(2), 2.0))
                denom = ep * ets
                q = torch.where(denom > 1e-12, (c * c) / denom.clamp_min(1e-12), torch.zeros_like(c)).clamp_max(1.0)
                qmax = q if qmax is None else torch.maximum(qmax, q)
        h = torch.minimum(ep, et) * qmax
        num = num + h.sum((-2, -1))
        den = den + (ep + et - h).sum((-2, -1))
    return (100.0 * num / den.clamp_min(1e-12) * weights).sum(1)


# --- Practice pool generation (ZERO held-out leakage) ---
def _cut(x, axis):
    p = (x >= 128).sum(2 if axis == 0 else 1).astype("f4")
    q = p[:, 20:45] + 0.02 * np.abs(np.arange(20, 45) - 32)
    return q.argmin(1) + 20


def _gen_strokes(n_img, seed=42):
    r = np.random.default_rng(seed)
    out = np.zeros((n_img, 64, 64), dtype=np.uint8)
    for ii in range(n_img):
        im = Image.new("L", (64, 64))
        d = ImageDraw.Draw(im)
        w = max(2, int(round(r.uniform(2.5, 5.0))))
        for _ in range(r.integers(2, 14)):
            t = r.random()
            a = r.uniform(5, 59, 2)
            L = r.uniform(8, 48)
            ang = r.choice([0, 90]) + r.normal(0, 2) if t < 0.62 else r.uniform(0, 180)
            v = L * np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))])
            pts = [a, a + v]
            if r.random() < 0.25:
                b = ang + r.choice([-90, 90, -45, 45])
                pts.append(pts[-1] + r.uniform(5, 24) * np.array([np.cos(np.deg2rad(b)), np.sin(np.deg2rad(b))]))
            q = [tuple(np.clip(x, 4, 60)) for x in pts]
            d.line(q, fill=255, width=max(2, int(round(w * r.uniform(0.8, 1.1)))), joint="curve")
        out[ii] = np.asarray(im)
    return out


def build_pool(imgs_u8, tr_idx, n_var=20000, n_half=25000, n_stroke=8000):
    """Build practice pool purely from tr_idx (never touches held-out 343 chars)."""
    rng = np.random.default_rng(7)
    base = imgs_u8[tr_idx]
    nb = len(base)
    parts = [imgs_u8]  # indices 0..2747 are real chars (held-out masked in belief!)
    kinds = [np.zeros(len(imgs_u8), dtype=np.uint8)]

    # Kind 1: shifted/scaled variants on GPU
    bt = torch.as_tensor(base.astype(np.float32) / 255.0, device=DEV)[:, None]
    var_out = []
    for a in range(0, n_var, 2000):
        m = min(2000, n_var - a)
        idx = torch.as_tensor(rng.integers(0, nb, m), device=DEV)
        sx = torch.as_tensor(rng.uniform(0.88, 1.12, m).astype("f4"), device=DEV)
        sy = torch.as_tensor(rng.uniform(0.88, 1.12, m).astype("f4"), device=DEV)
        tx = torch.as_tensor(rng.uniform(-4, 4, m).astype("f4") * (2.0 / 63.0), device=DEV)
        ty = torch.as_tensor(rng.uniform(-4, 4, m).astype("f4") * (2.0 / 63.0), device=DEV)
        th = torch.zeros(m, 2, 3, device=DEV)
        th[:, 0, 0] = 1.0 / sx
        th[:, 1, 1] = 1.0 / sy
        th[:, 0, 2] = -tx
        th[:, 1, 2] = -ty
        grid = F.affine_grid(th, (m, 1, 64, 64), align_corners=True)
        w = F.grid_sample(bt[idx], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        var_out.append((w[:, 0].clamp(0, 1) * 255.0).round().byte().cpu().numpy())
    parts.append(np.concatenate(var_out))
    kinds.append(np.full(n_var, 1, dtype=np.uint8))

    # Kind 2: cut-and-swap Chinese radical recombinations
    pa_y, pa_x = _cut(base, 0), _cut(base, 1)
    half_out = np.zeros((n_half, 64, 64), dtype=np.uint8)
    ia = rng.integers(0, nb, n_half)
    ib = rng.integers(0, nb, n_half)
    ax = rng.integers(0, 2, n_half)
    for i in range(n_half):
        a, b = base[ia[i]], base[ib[i]]
        if ax[i] == 0:
            ca, cb = int(pa_y[ia[i]]), int(pa_y[ib[i]])
            half_out[i, :ca] = a[:ca]
            take = min(64 - ca, 64 - cb)
            half_out[i, ca:ca + take] = b[cb:cb + take]
        else:
            ca, cb = int(pa_x[ia[i]]), int(pa_x[ib[i]])
            half_out[i, :, :ca] = a[:, :ca]
            take = min(64 - ca, 64 - cb)
            half_out[i, :, ca:ca + take] = b[:, cb:cb + take]
    parts.append(half_out)
    kinds.append(np.full(n_half, 2, dtype=np.uint8))

    # Kind 3: synthetic strokes
    st_out = _gen_strokes(n_stroke, seed=42)
    parts.append(st_out)
    kinds.append(np.full(n_stroke, 3, dtype=np.uint8))

    pool_img = np.concatenate(parts, axis=0)
    pool_kind = np.concatenate(kinds, axis=0)
    print(f"Built practice pool: {pool_img.shape} counts={np.bincount(pool_kind).tolist()} | {time.time()-T0:.0f}s", flush=True)
    return pool_img, pool_kind


def predict_pool_whitened(models, pool_u8, group, W_g, bs=512):
    """Predict ensemble neural responses for entire pool, projected into whitened space [N_pool, D] in fp16 on GPU."""
    tW = torch.as_tensor(W_g, device=DEV)
    out = []
    with torch.no_grad():
        for a in range(0, len(pool_u8), bs):
            x = torch.as_tensor(pool_u8[a:a + bs], device=DEV, dtype=torch.float32)[:, None] / 255.0
            acc = None
            for m in models:
                f32, f16 = m.forward_maps(x)
                p = m.predict(f32, f16, group, 0)
                acc = p if acc is None else acc + p
            acc = (acc / len(models)) @ tW
            out.append(acc.half())
    return torch.cat(out, dim=0)


def mbr_optimize_set(X_pool_w, pool_bin_u8, Y_obs_w, mask_valid, temp=2.0, nu=0.0, topk=24, steps=45, lr=0.25, bs=16):
    """
    Bayesian posterior over practice pool X_pool_w + differentiable exact OCF gradient ascent.
    Returns uint8 [N_q, 64, 64].
    """
    N_q, D = Y_obs_w.shape
    X_norm2 = (X_pool_w.float() ** 2).sum(1)  # [N_pool]
    inv_idx = torch.as_tensor(np.flatnonzero(~mask_valid), device=DEV)
    out_u8 = np.zeros((N_q, 64, 64), dtype=np.uint8)
    best_u8 = np.zeros((N_q, 64, 64), dtype=np.uint8)

    for a in range(0, N_q, bs):
        yb = Y_obs_w[a:a + bs].float()  # [B, D]
        B = len(yb)
        # Chunked exact dot products in fp32 to keep VRAM low
        ll = yb @ X_pool_w.float().T - 0.5 * X_norm2[None]
        if nu > 0:
            r2 = ((yb ** 2).sum(1, keepdim=True) - 2.0 * ll).clamp_min(0.0)
            ll = -0.5 * (nu + D) * torch.log1p(r2 / nu)
        if len(inv_idx) > 0:
            ll[:, inv_idx] = -1e9
        vals, idx = torch.topk(ll, k=topk, dim=1)
        idx_np = idx.cpu().numpy()
        best_u8[a:a + B] = (pool_bin_u8[idx_np[:, 0]] * 255).astype(np.uint8)

        probs = torch.softmax(vals / temp, dim=1)  # [B, K]
        tgts = torch.as_tensor(pool_bin_u8[idx_np].astype(np.float32), device=DEV)  # [B, K, 64, 64]
        x0 = (tgts * probs[:, :, None, None]).sum(1, keepdim=True).clamp(1e-3, 1.0 - 1e-3)
        logits = torch.logit(x0).detach().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.04)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            xq = torch.sigmoid(logits)
            score = ocf_diff_loss(xq, tgts, probs)
            (-score.sum()).backward()
            opt.step()
            sch.step()
        with torch.no_grad():
            qf = torch.sigmoid(logits)[:, 0].cpu().numpy()
        out_u8[a:a + B] = np.clip(np.round(qf * 255.0), 0, 255).astype(np.uint8)
    return best_u8, out_u8


def main():
    print(f"Device: {DEV}", flush=True)
    root = find_data_root()
    ocf_score = load_official_scorer()
    pic_path = root / "train" / "pictures.npz"
    if not pic_path.exists():
        pic_path = root / "pictures.npz"
    imgs_u8 = np.load(pic_path)["images"].astype(np.uint8)
    imgs_t = torch.as_tensor(imgs_u8.astype(np.float32) / 255.0, device=DEV)[:, None]

    # Exact same held-out 343 chars as reference rehearsal_task4.csv
    perm = np.random.default_rng(9).permutation(N_CHARS)
    te_idx = np.sort(perm[: N_CHARS // 8])
    tr_idx = np.setdiff1d(np.arange(N_CHARS), te_idx)
    te_mask = np.zeros(N_CHARS, dtype=bool)
    te_mask[te_idx] = True

    rec_list = (
        [("mice1", s, f"mice1_{s+1}") for s in range(4)]
        + [("mice2", s, f"mice2_{s+1}") for s in range(4)]
        + [("m16", 0, "mice1_6"), ("m26", 0, "mice2_6")]
    )
    unit_map = {"mice1": 134, "mice2": 78, "m16": 125, "m26": 68}

    A_tr, reps, res_pool, te_s6, noise_te = {}, {}, {}, {}, {}
    for g, s, f in rec_list:
        m_name = "mice1" if "1" in g else "mice2"
        sess_num = 6 if f.endswith("_6") else s + 1
        nu = unit_map[g]
        a = dict(np.load(root / "train" / m_name / f"session{sess_num}.npz"))
        ev_tr, pre_tr = extract_features(a, nu)
        if sess_num == 6:
            b = dict(np.load(root / "test" / "task4" / m_name / "session6.npz"))
            ev_te, pre_te = extract_features(b, nu)
            ev_tr, ev_te = causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, a["target"], te_mask)
            mu = ev_tr.mean(0, keepdims=True)
            sd = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
            ev_tr = (ev_tr - mu) / sd
            ev_te = (ev_te - mu) / sd
            te_s6[f] = (b["sample_ids"].astype(str), ev_te.reshape(-1, 20, nu * N_BINS).mean(1).astype(np.float32))
        else:
            ev_tr, _ = causal_pre_denoise(ev_tr, pre_tr, ev_tr[:1], pre_tr[:1], a["target"], te_mask)
            mu = ev_tr.mean(0, keepdims=True)
            sd = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
            ev_tr = (ev_tr - mu) / sd
        order = np.argsort(a["target"], kind="stable")
        y = ev_tr[order].reshape(N_CHARS, -1, nu * N_BINS).astype(np.float32)
        K, D = y.shape[1:]
        avg = y.mean(1)
        A_tr[f] = avg
        reps[f] = K
        r = (y - avg[:, None]).reshape(-1, D) * np.sqrt(K / max(K - 1, 1))
        res_pool.setdefault(g, []).append(r[:: 2 if len(g) == 5 else 1])
        print(f"Loaded {f}: K={K} D={D} | {time.time()-T0:.0f}s", flush=True)

    W = {g: compute_whitener(np.concatenate(r), alpha=0.45) for g, r in res_pool.items()}
    del res_pool

    for g, s, f in rec_list:
        m_name = "mice1" if "1" in g else "mice2"
        sess_num = 6 if f.endswith("_6") else s + 1
        nu = unit_map[g]
        a = dict(np.load(root / "train" / m_name / f"session{sess_num}.npz"))
        ev_tr, pre_tr = extract_features(a, nu)
        ev_tr, _ = causal_pre_denoise(ev_tr, pre_tr, ev_tr[:1], pre_tr[:1], a["target"], te_mask)
        mu = ev_tr.mean(0, keepdims=True)
        sd = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
        ev_tr = (ev_tr - mu) / sd
        order = np.argsort(a["target"], kind="stable")
        y = ev_tr[order].reshape(N_CHARS, -1, nu * N_BINS).astype(np.float32)[te_idx]
        noise_te[f] = float((((y - y.mean(1, keepdims=True)) @ W[g]) ** 2).sum() / max(reps[f] - 1, 1) / reps[f])

    Z_tr = {f: A_tr[f] @ W[g] for g, _, f in rec_list}

    # Train 6 diverse models (3x GaborDoG + 3x Rot)
    specs = [
        ("gabor", 10, 50),
        ("gabor", 11, 50),
        ("gabor", 12, 50),
        ("rot", 20, 50),
        ("rot", 21, 50),
        ("rot", 22, 50),
    ]
    models, all_fev = [], {}
    for kind, seed, ep in specs:
        mdl, fev = train_one_model(kind, seed, ep, imgs_t, Z_tr, A_tr, W, noise_te, reps, tr_idx, te_idx, rec_list)
        models.append(mdl)
        all_fev[f"{kind}_s{seed}"] = {k: round(v, 4) for k, v in fev.items()}

    # Ensemble FEV on 343 held-out chars
    ens_fev = {}
    for g, f in (("m16", "mice1_6"), ("m26", "mice2_6")):
        preds = []
        with torch.no_grad():
            for i in range(0, len(te_idx), 128):
                idx = torch.as_tensor(te_idx[i:i + 128], device=DEV)
                p = sum(m.predict(*m.forward_maps(imgs_t[idx]), g, 0) for m in models) / len(models)
                preds.append(p.cpu().numpy())
        mu = A_tr[f][tr_idx].mean(0)
        x = (A_tr[f][te_idx] - mu) @ W[g]
        p = (np.concatenate(preds) - mu) @ W[g]
        ens_fev[f] = round(float(1.0 - (((x - p) ** 2).sum() - noise_te[f]) / max(((x ** 2).sum() - noise_te[f]), 1e-6)), 4)
    print(f"\n=== 6-MODEL ENSEMBLE HELD-OUT FEV ===\n  mice1_6={ens_fev['mice1_6']}  mice2_6={ens_fev['mice2_6']}", flush=True)

    # Save weights right away
    torch.save({"specs": specs, "state_dicts": [m.state_dict() for m in models], "ensemble_fev": ens_fev}, WORK / "t4_models_v2.pt")

    # Build 55k Chinese-style practice pool (zero held-out leakage)
    pool_u8, pool_kind = build_pool(imgs_u8, tr_idx, n_var=20000, n_half=25000, n_stroke=8000)
    pool_bin = (pool_u8 >= 128).astype(np.uint8)
    mask_cv = np.ones(len(pool_u8), dtype=bool)
    mask_cv[te_idx] = False  # Strictly forbid true held-out chars in CV!
    mask_te = np.ones(len(pool_u8), dtype=bool)

    tgt_bin = (imgs_u8[te_idx] >= 128).astype(np.float32)
    cv_results = {}
    out_ids, out_imgs = [], []
    for g, f in (("m16", "mice1_6"), ("m26", "mice2_6")):
        X_pool_w = predict_pool_whitened(models, pool_u8, g, W[g], bs=512)
        Y_cv_w = torch.as_tensor(A_tr[f][te_idx] @ W[g], device=DEV)
        best_cfg, best_sc = None, -1.0
        cv_results[f] = {}
        for temp in (1.5, 2.5, 3.5):
            for nu in (0.0, 12.0):
                b_u8, m_u8 = mbr_optimize_set(X_pool_w, pool_bin, Y_cv_w, mask_cv, temp=temp, nu=nu, topk=24, steps=40, lr=0.25, bs=16)
                sc_b = float(np.mean(ocf_score(b_u8.astype(np.float32) / 255.0, tgt_bin, device="cuda:0", batch_size=64)))
                sc_m = float(np.mean(ocf_score(m_u8.astype(np.float32) / 255.0, tgt_bin, device="cuda:0", batch_size=64)))
                key = f"t{temp}_nu{int(nu)}"
                cv_results[f][key] = {"best_img_ocf": round(sc_b, 3), "mbr_ocf": round(sc_m, 3)}
                print(f"[CV {f} {key}] best_img={sc_b:.2f}  mbr={sc_m:.2f} | {time.time()-T0:.0f}s", flush=True)
                if sc_m > best_sc:
                    best_sc = sc_m
                    best_cfg = (temp, nu)
        # Generate real Task 4 test glyph predictions (rep=20) with best CV config
        ids_f, y_te = te_s6[f]
        Y_te_w = torch.as_tensor(y_te @ W[g], device=DEV)
        _, te_mbr_u8 = mbr_optimize_set(X_pool_w, pool_bin, Y_te_w, mask_te, temp=best_cfg[0], nu=best_cfg[1], topk=24, steps=60, lr=0.28, bs=16)
        out_ids.append(ids_f)
        out_imgs.append(te_mbr_u8)
        cv_results[f]["selected_cfg"] = {"temp": best_cfg[0], "nu": best_cfg[1], "cv_mbr_ocf": round(best_sc, 3)}
        del X_pool_w
        torch.cuda.empty_cache()

    np.savez_compressed(WORK / "task4_mbr_v2.npz", ids=np.concatenate(out_ids), images=np.concatenate(out_imgs))
    rep = {
        "specs": specs,
        "per_model_fev": all_fev,
        "ensemble_fev": ens_fev,
        "pool_size": int(len(pool_u8)),
        "cv_results": cv_results,
        "seconds": round(time.time() - T0, 1),
    }
    (WORK / "report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== DONE ===\n" + json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
