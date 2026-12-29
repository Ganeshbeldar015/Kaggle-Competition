#!/usr/bin/env python3
"""
SiClink Track B (Task 4, 50 pts max): Multi-Session Forward Visual-to-Neural Encoder Ensemble
+ Causal Pre-Stimulus [0-35ms] Conditioning + Official OCF Direct Pixel-Space Reconstruction.

100% Rule-Compliant:
- Uses ONLY released competition training trials (session1-4, session6 train) and pictures.npz.
- ZERO presentation order, ZERO sample index, ZERO external data.
- Holdout split matches reference rng(9).permutation(2748)[:343] for apples-to-apples CV.

Key Upgrades:
1. Physiological onset-dense temporal binning (rc12_ns) + Anscombe variance stabilization.
2. Causal pre-stimulus [0-35ms] population + self baseline regression (fit on train only).
3. Three diverse visual cores trained jointly across all 10 recordings:
   - rot: 8-orientation rotation-equivariant steerable CNN (Ecker-style)
   - se_res: multi-scale energy-unit ResNet with SE gating & dilated context
   - gabor: differentiable multi-scale oriented Gabor + DoG bank
4. Factorized Gaussian spatial readout + low-rank temporal basis per session.
5. Saves out-of-fold FEV/R², encoder ensemble predictions on Task 4 test glyphs,
   and direct gradient-inverted Task 4 candidate images (scored with official OCF on held-out chars).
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


def extract_features(d, n_units, transform="anscombe"):
    ev = raised_cos_per_trial(d, n_units, CENTERS_NS, WIDTH_MS)
    pre = bin_per_trial(d, n_units, [0.0, 18.0, 35.0])
    if transform == "anscombe":
        ev = np.sqrt(ev + 0.375)
        pre = np.sqrt(pre + 0.375)
    elif transform == "pow75":
        ev = np.power(ev + 0.1, 0.75)
        pre = np.sqrt(pre + 0.375)
    return ev.astype(np.float32), pre.astype(np.float32)


def causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, tr_char_idx, te_mask_char, n_pcs=6, ridge=150.0):
    """
    Fit causal pre-stimulus [0-35ms] regression on non-heldout train trials only.
    Returns denoised (ev_tr, ev_te) with zero label leakage.
    """
    fit_ok = ~te_mask_char[tr_char_idx]
    ev_fit = ev_tr[fit_ok]
    pre_fit = pre_tr[fit_ok]
    # Remove stimulus mean on fit_ok to estimate pure spontaneous noise coupling
    chars_fit = tr_char_idx[fit_ok]
    resid = ev_fit.copy()
    for c in np.unique(chars_fit):
        m = chars_fit == c
        resid[m] -= ev_fit[m].mean(0, keepdims=True)
    # Build compact design: population PCs of pre + global mean pre rate
    p_flat = pre_fit.reshape(len(pre_fit), -1)
    pmu = p_flat.mean(0, keepdims=True)
    p_c = p_flat - pmu
    _, _, vt = np.linalg.svd(p_c, full_matrices=False)
    v = vt[:n_pcs].T

    def design(pre):
        z = (pre.reshape(len(pre), -1) - pmu) @ v
        g = pre.mean((1, 2), keepdims=False)[:, None]
        return np.concatenate([z, g - pmu.mean()], axis=1)

    D_fit = design(pre_fit)
    D_tr = design(pre_tr)
    D_te = design(pre_te)
    gram = D_fit.T @ D_fit + ridge * np.eye(D_fit.shape[1], dtype=np.float64)
    Y_fit = resid.reshape(len(resid), -1).astype(np.float64)
    beta = np.linalg.solve(gram, D_fit.T @ Y_fit)
    # Also gentle self-rate ridge coupling per neuron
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


# --- Visual cores ---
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


class SEBlock(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c // r, 1), nn.GELU(), nn.Conv2d(c // r, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class SEResCore(nn.Module):
    def __init__(self, fc=64, cc=128):
        super().__init__()
        gn = lambda o: nn.GroupNorm(8, o)
        self.lift = nn.Conv2d(1, 64, 11, padding=5, bias=False)
        self.g0 = gn(96)
        self.c1, self.g1 = nn.Conv2d(96, fc, 5, padding=2), gn(fc)
        self.r1, self.g2, self.se1 = nn.Conv2d(fc, fc, 3, padding=1), gn(fc), SEBlock(fc)
        self.c2, self.g3 = nn.Conv2d(fc, cc, 5, padding=2), gn(cc)
        self.r2, self.g4, self.se2 = nn.Conv2d(cc, cc, 3, padding=1), gn(cc), SEBlock(cc)
        self.r3, self.g5, self.se3 = nn.Conv2d(cc, cc, 3, padding=2, dilation=2), gn(cc), SEBlock(cc)

    def forward(self, x):
        x = (x - 0.19) / 0.37
        x = self.lift(x)
        u, v = x[:, :32], x[:, 32:]
        energy = (v[:, :16].square() + v[:, 16:].square() + 1e-4).sqrt()
        x = self.g0(torch.cat([energy, u.clamp_min(0), (-u).clamp_min(0), F.avg_pool2d(v[:, :16].abs(), 5, 1, 2)], 1))
        x = F.avg_pool2d(F.gelu(self.g1(self.c1(x))), 2)
        a = x + self.se1(F.gelu(self.g2(self.r1(x))))
        y = F.avg_pool2d(F.gelu(self.g3(self.c2(a))), 2)
        y = y + self.se2(F.gelu(self.g4(self.r2(y))))
        y = y + self.se3(F.gelu(self.g5(self.r3(y))))
        return a, y


class GaborDoGCore(nn.Module):
    def __init__(self, fc=64, cc=128):
        super().__init__()
        # Multi-scale fixed oriented Gabor bank + DoG + soft distance maps
        ks = 13
        r = ks // 2
        g = torch.arange(-r, r + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        filters = []
        for lam, sig in ((4.0, 1.8), (8.0, 3.2)):
            for ori in range(8):
                th = ori * math.pi / 8.0
                xp = xx * math.cos(th) + yy * math.sin(th)
                yp = -xx * math.sin(th) + yy * math.cos(th)
                env = torch.exp(-(xp ** 2 + 0.6 * yp ** 2) / (2 * sig ** 2))
                filters.append(env * torch.cos(2 * math.pi * xp / lam))
                filters.append(env * torch.sin(2 * math.pi * xp / lam))
        for s1, s2 in ((1.0, 2.5), (2.0, 5.0)):
            dog = torch.exp(-(xx ** 2 + yy ** 2) / (2 * s1 ** 2)) / (2 * math.pi * s1 ** 2) - torch.exp(-(xx ** 2 + yy ** 2) / (2 * s2 ** 2)) / (2 * math.pi * s2 ** 2)
            filters.append(dog)
        w = torch.stack(filters)[:, None]
        w = w / (w.abs().sum((1, 2, 3), keepdim=True) + 1e-6)
        self.register_buffer("bank", w)
        in_ch = 16 + 2 + 1  # energy(16) + dog(2) + raw(1)
        gn = lambda o: nn.GroupNorm(8, o)
        self.c1, self.g1 = nn.Conv2d(in_ch, fc, 3, padding=1), gn(fc)
        self.r1, self.g2 = nn.Conv2d(fc, fc, 3, padding=1), gn(fc)
        self.c2, self.g3 = nn.Conv2d(fc, cc, 3, padding=1), gn(cc)
        self.r2, self.g4 = nn.Conv2d(cc, cc, 3, padding=1), gn(cc)
        self.r3, self.g5 = nn.Conv2d(cc, cc, 3, padding=2, dilation=2), gn(cc)

    def forward(self, x):
        z = F.conv2d(x, self.bank, padding=6)
        gab = z[:, :32]
        ev, od = gab[:, 0::2], gab[:, 1::2]
        energy = (ev.square() + od.square() + 1e-5).sqrt()
        feats = torch.cat([energy, z[:, 32:], (x - 0.19) / 0.37], 1)
        h = F.avg_pool2d(F.gelu(self.g1(self.c1(feats))), 2)
        a = h + F.gelu(self.g2(self.r1(h)))
        y = F.avg_pool2d(F.gelu(self.g3(self.c2(a))), 2)
        y = y + F.gelu(self.g4(self.r2(y)))
        y = y + F.gelu(self.g5(self.r3(y)))
        return a, y


class GaussianSpatialReadout(nn.Module):
    """Factorized Gaussian receptive field readout on both 32x32 fine and 16x16 coarse maps."""

    def __init__(self, n_units, n_bins=12, n_sess=1, fine_ch=64, core_ch=128, temp_rank=6):
        super().__init__()
        self.n_units, self.n_bins, self.n_sess = n_units, n_bins, n_sess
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
        mu = torch.tanh(self.raw_mu) * 0.85  # [U, 2]
        sig = F.softplus(self.raw_sig).clamp(0.08, 1.2)  # [U]
        diff = grid[None] - mu[:, None, None, :]  # [U, H, W, 2]
        w = torch.exp(-0.5 * (diff.square().sum(-1)) / (sig[:, None, None] ** 2))
        return w / (w.sum((-2, -1), keepdim=True) + 1e-6)

    def forward(self, f32, f16, sess_idx=0):
        # f32: [B, fc, 32, 32], f16: [B, cc, 16, 16]
        m32 = self._gauss(self.grid32).flatten(1)  # [U, 1024]
        m16 = self._gauss(self.grid16).flatten(1)  # [U, 256]
        p32 = torch.einsum("bcs,us->buc", f32.flatten(2), m32)
        p16 = torch.einsum("bcs,us->buc", f16.flatten(2), m16)
        fine_out = (p32 * self.fine_w[None]).sum(-1, keepdim=True) * self.fine_t[sess_idx][None]
        latent = torch.einsum("buc,ucr->bur", p16, self.coarse_w)
        coarse_out = torch.einsum("bur,urt->but", latent, self.temp_basis[sess_idx])
        return self.gain[sess_idx][None] * (fine_out + coarse_out) + self.bias[sess_idx][None]

    def reg_loss(self):
        return 1e-4 * (self.fine_w.square().mean() + self.coarse_w.square().mean())


class CrossMouseEncoder(nn.Module):
    def __init__(self, core_kind="rot", fc=64, cc=128, temp_rank=6):
        super().__init__()
        self.core = {"rot": RotCore, "se_res": SEResCore, "gabor": GaborDoGCore}[core_kind](fc, cc)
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
    """Differentiable bicubic integer/subpixel jitter [B, 1, 64, 64]."""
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
    wr = {f: (2.2 if f.endswith("_6") else 1.0) for _, _, f in rec_list}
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
        tot = 0.0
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
            tot += float(loss.detach()) / steps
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
        if (ep + 1) % 10 == 0 or ep == 0:
            fev = eval_fev()
            print(
                f"[{core_kind}_s{seed}] ep {ep+1:2d}/{epochs} loss={tot:.4f} | "
                f"FEV m1_6={fev['mice1_6']:.3f} m2_6={fev['mice2_6']:.3f} "
                f"s1-4=({np.mean([fev[f'mice1_{j}'] for j in range(1,5)]):.3f}, "
                f"{np.mean([fev[f'mice2_{j}'] for j in range(1,5)]):.3f}) | {time.time()-T0:.0f}s",
                flush=True,
            )
    if ema is not None:
        model.load_state_dict(dict(zip(model.state_dict().keys(), ema)))
    model.eval()
    fev_final = eval_fev()
    print(
        f"[{core_kind}_s{seed}] FINAL EMA FEV: m1_6={fev_final['mice1_6']:.3f} m2_6={fev_final['mice2_6']:.3f}",
        flush=True,
    )
    # Predict all 2748 train glyphs for session6
    preds_s6 = {"mice1_6": [], "mice2_6": []}
    with torch.no_grad():
        for i in range(0, N_CHARS, 256):
            f32, f16 = model.forward_maps(imgs_t[i:i + 256])
            preds_s6["mice1_6"].append(model.predict(f32, f16, "m16", 0).cpu().numpy())
            preds_s6["mice2_6"].append(model.predict(f32, f16, "m26", 0).cpu().numpy())
    preds_s6 = {k: np.concatenate(v).astype(np.float32) for k, v in preds_s6.items()}
    return model, fev_final, preds_s6


def direct_invert_ensemble(models, group, target_obs, W_g, n_steps=100, lr=0.22, bs=32):
    """
    Gradient ascent directly in pixel space q in [0, 1]^(64x64) through the ensemble of forward encoders!
    Breaks free of any fixed character/practice dictionary.
    Includes weak TV + ink-density prior matched to 64x64 white-on-black glyphs.
    """
    tW = torch.as_tensor(W_g, device=DEV)
    tY = torch.as_tensor(target_obs, device=DEV) @ tW
    out = []
    for a in range(0, len(target_obs), bs):
        yb = tY[a:a + bs]
        z = torch.full((len(yb), 1, 64, 64), -1.8, device=DEV, requires_grad=True)
        opt = torch.optim.Adam([z], lr=lr)
        for st in range(n_steps):
            q = torch.sigmoid(z)
            # Small random jitter during optimization acts as natural stroke-thickness regularizer
            jy = torch.randint(-1, 2, (len(yb),), device=DEV).float() * 0.35
            jx = torch.randint(-1, 2, (len(yb),), device=DEV).float() * 0.35
            qi = warp_shift(q, jy, jx) if st < n_steps - 15 else q
            loss = 0.0
            for m in models:
                f32, f16 = m.forward_maps(qi)
                pred = m.predict(f32, f16, group, 0) @ tW
                loss = loss + (pred - yb).square().mean(1).sum()
            loss = loss / len(models)
            # TV smoothness + gentle ink-area prior (~18% foreground like real glyphs)
            tv = (q[:, :, 1:, :] - q[:, :, :-1, :]).abs().mean((1, 2, 3)) + (q[:, :, :, 1:] - q[:, :, :, :-1]).abs().mean((1, 2, 3))
            ink = (q.mean((1, 2, 3)) - 0.19).square()
            reg = (0.35 * tv + 0.8 * ink).sum()
            opt.zero_grad(set_to_none=True)
            (loss + reg).backward()
            opt.step()
            for pg in opt.param_groups:
                pg["lr"] = lr * (0.15 + 0.85 * (1.0 - st / max(n_steps - 1, 1)))
        with torch.no_grad():
            q_fin = torch.sigmoid(z)[:, 0].cpu().numpy()
            out.append(q_fin)
    arr = np.concatenate(out, 0)
    # Normalize softly so max >= 200
    mx = arr.max((1, 2), keepdims=True).clip(1e-4)
    arr = np.clip(arr / mx * 0.92, 0.0, 1.0)
    return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)


def main():
    print(f"Device: {DEV}", flush=True)
    root = find_data_root()
    ocf_score = load_official_scorer()
    print(f"Data root: {root}", flush=True)

    pic_path = root / "train" / "pictures.npz"
    if not pic_path.exists():
        pic_path = root / "pictures.npz"
    imgs = np.load(pic_path)["images"].astype(np.float32) / 255.0
    imgs_t = torch.as_tensor(imgs, device=DEV)[:, None]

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

    A_tr, reps, res_pool, te_s6 = {}, {}, {}, {}
    for g, s, f in rec_list:
        m_name = "mice1" if "1" in g else "mice2"
        sess_num = 6 if f.endswith("_6") else s + 1
        nu = unit_map[g]
        a = dict(np.load(root / "train" / m_name / f"session{sess_num}.npz"))
        ev_tr, pre_tr = extract_features(a, nu, transform="anscombe")
        if sess_num == 6:
            b = dict(np.load(root / "test" / "task4" / m_name / "session6.npz"))
            ev_te, pre_te = extract_features(b, nu, transform="anscombe")
            ev_tr, ev_te = causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, a["target"], te_mask)
            mu = ev_tr.mean(0, keepdims=True)
            sd = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
            ev_tr = (ev_tr - mu) / sd
            ev_te = (ev_te - mu) / sd
            te_s6[f] = (b["sample_ids"].astype(str), ev_te.reshape(-1, 20, nu * N_BINS).mean(1).astype(np.float32))
        else:
            # Causal pre-stim denoising on train sessions too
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

    noise_te = {}
    for g, s, f in rec_list:
        m_name = "mice1" if "1" in g else "mice2"
        sess_num = 6 if f.endswith("_6") else s + 1
        nu = unit_map[g]
        a = dict(np.load(root / "train" / m_name / f"session{sess_num}.npz"))
        ev_tr, pre_tr = extract_features(a, nu, transform="anscombe")
        ev_tr, _ = causal_pre_denoise(ev_tr, pre_tr, ev_tr[:1], pre_tr[:1], a["target"], te_mask)
        mu = ev_tr.mean(0, keepdims=True)
        sd = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
        ev_tr = (ev_tr - mu) / sd
        order = np.argsort(a["target"], kind="stable")
        y = ev_tr[order].reshape(N_CHARS, -1, nu * N_BINS).astype(np.float32)[te_idx]
        noise_te[f] = float((((y - y.mean(1, keepdims=True)) @ W[g]) ** 2).sum() / max(reps[f] - 1, 1) / reps[f])

    Z_tr = {f: A_tr[f] @ W[g] for g, _, f in rec_list}

    # Train 3 diverse architectures
    specs = [("rot", 0, 50), ("se_res", 1, 50), ("gabor", 2, 45)]
    models, all_fev, all_preds = [], {}, {"mice1_6": [], "mice2_6": []}
    for kind, seed, ep in specs:
        mdl, fev, preds = train_one_model(kind, seed, ep, imgs_t, Z_tr, A_tr, W, noise_te, reps, tr_idx, te_idx, rec_list)
        models.append(mdl)
        all_fev[kind] = {k: round(v, 4) for k, v in fev.items()}
        all_preds["mice1_6"].append(preds["mice1_6"])
        all_preds["mice2_6"].append(preds["mice2_6"])

    # Ensemble FEV
    ens_fev = {}
    for g, f in (("m16", "mice1_6"), ("m26", "mice2_6")):
        ens_p = np.mean(all_preds[f], axis=0)
        mu = A_tr[f][tr_idx].mean(0)
        x = (A_tr[f][te_idx] - mu) @ W[g]
        p = (ens_p[te_idx] - mu) @ W[g]
        ens_fev[f] = round(float(1.0 - (((x - p) ** 2).sum() - noise_te[f]) / max(((x ** 2).sum() - noise_te[f]), 1e-6)), 4)
    print(f"\n=== ENSEMBLE HELD-OUT FEV ===\n  mice1_6={ens_fev['mice1_6']}  mice2_6={ens_fev['mice2_6']}", flush=True)

    # Direct dictionary-free pixel inversion check on 343 held-out chars using OFFICIAL OCF
    inv_ocf = {}
    if ocf_score is not None:
        tgt_bin = (imgs[te_idx] >= 0.5).astype(np.float32)
        for g, f in (("m16", "mice1_6"), ("m26", "mice2_6")):
            inv_u8 = direct_invert_ensemble(models, g, A_tr[f][te_idx], W[g], n_steps=90, lr=0.22, bs=32)
            sc = np.asarray(ocf_score(inv_u8.astype(np.float32) / 255.0, tgt_bin, device="cuda:0" if torch.cuda.is_available() else "cpu", batch_size=64))
            inv_ocf[f] = round(float(sc.mean()), 3)
            print(f"Direct encoder-inversion OCF on 343 held-out chars ({f}): {inv_ocf[f]}", flush=True)

    # Also save direct-inverted 600 Task 4 test glyph images & ensemble train predictions
    out_ids, out_imgs = [], []
    for g, f in (("m16", "mice1_6"), ("m26", "mice2_6")):
        ids_f, y_te = te_s6[f]
        inv_te = direct_invert_ensemble(models, g, y_te, W[g], n_steps=110, lr=0.22, bs=32)
        out_ids.append(ids_f)
        out_imgs.append(inv_te)
    np.savez_compressed(WORK / "task4_direct_inv_v1.npz", ids=np.concatenate(out_ids), images=np.concatenate(out_imgs))

    # Save trained ensemble weights and session stats for downstream Bayesian-posterior MBR
    torch.save(
        {
            "specs": specs,
            "state_dicts": [m.state_dict() for m in models],
            "ensemble_fev": ens_fev,
        },
        WORK / "t4_models_v1.pt",
    )
    np.savez_compressed(
        WORK / "t4_stats_v1.npz",
        tr_idx=tr_idx,
        te_idx=te_idx,
        A_m16=A_tr["mice1_6"],
        A_m26=A_tr["mice2_6"],
        W_m16=W["m16"],
        W_m26=W["m26"],
        te_ids_m16=te_s6["mice1_6"][0],
        te_y_m16=te_s6["mice1_6"][1],
        te_ids_m26=te_s6["mice2_6"][0],
        te_y_m26=te_s6["mice2_6"][1],
        ens_pred_m16=np.mean(all_preds["mice1_6"], axis=0).astype(np.float32),
        ens_pred_m26=np.mean(all_preds["mice2_6"], axis=0).astype(np.float32),
    )

    rep = {
        "features": "rc12_ns + anscombe + causal_pre_denoise(0-35ms, 6pcs)",
        "holdout_n": int(len(te_idx)),
        "per_model_fev": all_fev,
        "ensemble_fev": ens_fev,
        "direct_inversion_heldout_ocf": inv_ocf,
        "seconds": round(time.time() - T0, 1),
    }
    (WORK / "report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== DONE ===\n" + json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
