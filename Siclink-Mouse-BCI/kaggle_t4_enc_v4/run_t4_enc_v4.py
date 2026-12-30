#!/usr/bin/env python3
"""
SiClink Track B (Task 4, 50 pts max) & Track A (Task 3) v4:
6-Model Diverse Forward Encoder Ensemble (3x ConvNeXtOri + 3x ResNetDoG)
- Anisotropic 2-scale Gaussian Spatial Readout (learnable sig_x, sig_y per neuron)
- Biologically faithful geometric jitter (subpixel shift, tiny rot, tiny scale)
- Exact same feature pipeline, causal pre-stimulus denoising, whitener, and
  rng(9)[:343] holdout split as t4_models_v2.pt for apples-to-apples FEV and
  seamless 12-model ensemble fusion (4 diverse visual core families!).

100% Rule-Compliant:
- Uses ONLY released competition training trials (session1-4, session6 train) and pictures.npz.
- ZERO presentation order, ZERO sample index, ZERO external data.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    raise FileNotFoundError("Could not locate full competition dataset root")


def find_file(name):
    hits = sorted(INPUT.rglob(name))
    return hits[0] if hits else None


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
            out[:, :, bi] = np.bincount(
                t_idx[m] * n_units + u_idx[m], weights=w, minlength=n_tr * n_units
            ).reshape(n_tr, n_units)
    return out


def extract_features(d, n_units):
    ev = raised_cos_per_trial(d, n_units, CENTERS_NS, WIDTH_MS)
    pre = bin_per_trial(d, n_units, [0.0, 18.0, 35.0])
    return np.sqrt(ev + 0.375).astype(np.float32), np.sqrt(pre + 0.375).astype(np.float32)


def causal_pre_denoise(ev_tr, pre_tr, tr_char_idx, te_mask_char, n_pcs=6, ridge=150.0):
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

    D_fit, D_tr = design(pre_fit), design(pre_tr)
    gram = D_fit.T @ D_fit + ridge * np.eye(D_fit.shape[1], dtype=np.float64)
    beta = np.linalg.solve(gram, D_fit.T @ resid.reshape(len(resid), -1).astype(np.float64))
    return (ev_tr.reshape(len(ev_tr), -1) - (D_tr @ beta)).reshape(ev_tr.shape).astype(np.float32)


def compute_whitener(resid, alpha=0.45):
    cov = np.cov(resid, rowvar=False).astype(np.float64)
    d = cov.shape[0]
    cov_shr = (1.0 - alpha) * cov + alpha * (np.trace(cov) / max(d, 1)) * np.eye(d)
    eigval, eigvec = np.linalg.eigh(cov_shr)
    eigval = np.maximum(eigval, 1e-4)
    return (eigvec @ np.diag(eigval ** -0.5) @ eigvec.T).astype(np.float32)


# --- Orientation / DoG bank helper ---
def build_gabor_dog_bank():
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
    return w / (w.abs().sum((1, 2, 3), keepdim=True) + 1e-6)


class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        mid = max(ch // r, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ConvNeXtBlock2d(nn.Module):
    def __init__(self, dim, k=7, expand=2, drop=0.0):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim)
        self.norm = nn.GroupNorm(8, dim)
        self.pw1 = nn.Conv2d(dim, dim * expand, 1)
        self.pw2 = nn.Conv2d(dim * expand, dim, 1)
        self.se = SEBlock(dim)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 0.2))
        self.drop = drop

    def forward(self, x):
        h = self.dw(x)
        h = self.norm(h)
        h = self.pw2(F.gelu(self.pw1(h)))
        h = self.se(h)
        if self.drop > 0 and self.training:
            h = F.dropout2d(h, p=self.drop, training=True)
        return x + self.gamma * h


class ConvNeXtOriCore(nn.Module):
    """Long-range depthwise 7x7 ConvNeXt blocks with fixed Gabor+DoG energy stem + raw image."""
    def __init__(self, fc=64, cc=128):
        super().__init__()
        self.register_buffer("bank", build_gabor_dog_bank())
        in_ch = 24 + 3 + 1
        self.stem_scale = nn.Parameter(torch.ones(1, in_ch, 1, 1))
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, fc, 3, padding=1),
            nn.GroupNorm(8, fc),
            nn.GELU(),
        )
        self.s1 = nn.Sequential(
            ConvNeXtBlock2d(fc, k=7, expand=2, drop=0.05),
            ConvNeXtBlock2d(fc, k=5, expand=2, drop=0.05),
        )
        self.down = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(fc, cc, 3, padding=1),
            nn.GroupNorm(8, cc),
            nn.GELU(),
        )
        self.s2 = nn.Sequential(
            ConvNeXtBlock2d(cc, k=7, expand=2, drop=0.08),
            ConvNeXtBlock2d(cc, k=7, expand=2, drop=0.08),
            ConvNeXtBlock2d(cc, k=5, expand=2, drop=0.08),
        )

    def forward(self, x):
        z = F.conv2d(x, self.bank, padding=6)
        gab = z[:, :48]
        ev, od = gab[:, 0::2], gab[:, 1::2]
        energy = (ev.square() + od.square() + 1e-5).sqrt()
        feats = torch.cat([energy, z[:, 48:], (x - 0.19) / 0.37], 1) * self.stem_scale
        h = F.avg_pool2d(self.stem(feats), 2)
        a = self.s1(h)
        y = self.s2(self.down(a))
        return a, y


class ResSEBlock(nn.Module):
    def __init__(self, ch, dil=1):
        super().__init__()
        self.b = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )
        self.se = SEBlock(ch)

    def forward(self, x):
        return x + self.se(self.b(x))


class ResNetDoGCore(nn.Module):
    """Multi-scale dilated Pre-Act ResNet with SE and learnable polarity-sensitive Gabor+DoG stem."""
    def __init__(self, fc=64, cc=128):
        super().__init__()
        self.register_buffer("bank", build_gabor_dog_bank())
        self.learn_stem = nn.Conv2d(1, 16, 7, padding=3)
        in_ch = 24 + 3 + 16 + 1  # energy + DoG + learned simple-cell + raw
        self.stem_scale = nn.Parameter(torch.ones(1, in_ch, 1, 1))
        self.c1 = nn.Conv2d(in_ch, fc, 3, padding=1)
        self.s1 = nn.Sequential(ResSEBlock(fc, dil=1), ResSEBlock(fc, dil=2))
        self.c2 = nn.Sequential(nn.GroupNorm(8, fc), nn.GELU(), nn.Conv2d(fc, cc, 3, padding=1))
        self.s2 = nn.Sequential(ResSEBlock(cc, dil=1), ResSEBlock(cc, dil=2), ResSEBlock(cc, dil=3))

    def forward(self, x):
        z = F.conv2d(x, self.bank, padding=6)
        gab = z[:, :48]
        ev, od = gab[:, 0::2], gab[:, 1::2]
        energy = (ev.square() + od.square() + 1e-5).sqrt()
        simp = F.gelu(self.learn_stem((x - 0.19) / 0.37))
        feats = torch.cat([energy, z[:, 48:], simp, (x - 0.19) / 0.37], 1) * self.stem_scale
        a = self.s1(F.avg_pool2d(self.c1(feats), 2))
        y = self.s2(F.avg_pool2d(self.c2(a), 2))
        return a, y


class AnisoGaussianReadout(nn.Module):
    """Per-unit anisotropic Gaussian RF (sig_x, sig_y) at both fine (32x32) and coarse (16x16) scales."""
    def __init__(self, n_units, n_bins=12, n_sess=1, fine_ch=64, core_ch=128, temp_rank=6):
        super().__init__()
        self.raw_mu = nn.Parameter(torch.randn(n_units, 2) * 0.25)
        self.raw_sig = nn.Parameter(torch.full((n_units, 2), -0.7))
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
        sig = F.softplus(self.raw_sig).clamp(0.08, 1.2)  # [U, 2]
        diff = grid[None] - mu[:, None, None, :]
        q = (diff.square() / (sig[:, None, None, :] ** 2)).sum(-1)
        w = torch.exp(-0.5 * q)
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


class CrossMouseEncoderV4(nn.Module):
    def __init__(self, core_kind="convnext", fc=64, cc=128, temp_rank=6):
        super().__init__()
        self.core = {"convnext": ConvNeXtOriCore, "resnet_dog": ResNetDoGCore}[core_kind](fc, cc)
        self.readouts = nn.ModuleDict({
            "mice1": AnisoGaussianReadout(134, N_BINS, 4, fc, cc, temp_rank),
            "mice2": AnisoGaussianReadout(78, N_BINS, 4, fc, cc, temp_rank),
            "m16": AnisoGaussianReadout(125, N_BINS, 1, fc, cc, temp_rank),
            "m26": AnisoGaussianReadout(68, N_BINS, 1, fc, cc, temp_rank),
        })

    def forward_maps(self, x):
        return self.core(x)

    def predict(self, f32, f16, group, sess_idx=0):
        return self.readouts[group](f32, f16, sess_idx).flatten(1)


# --- v2 compatible classes for combined 12-model FEV check ---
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
        self.register_buffer("bank", build_gabor_dog_bank())
        in_ch = 24 + 3 + 1
        self.scale = nn.Parameter(torch.ones(1, in_ch, 1, 1))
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


class CrossMouseEncoderV2(nn.Module):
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


def augment_images(img):
    """Subpixel shift +-1.4px, tiny rot +-3.5 deg, tiny scale [0.96, 1.04]."""
    b = img.shape[0]
    ang = (torch.rand(b, device=img.device) * 2.0 - 1.0) * (3.5 * math.pi / 180.0)
    sc = 1.0 + (torch.rand(b, device=img.device) * 2.0 - 1.0) * 0.04
    jy = (torch.rand(b, device=img.device) * 2.0 - 1.0) * 1.4
    jx = (torch.rand(b, device=img.device) * 2.0 - 1.0) * 1.4
    ca, sa = torch.cos(ang) / sc, torch.sin(ang) / sc
    th = torch.zeros(b, 2, 3, device=img.device, dtype=img.dtype)
    th[:, 0, 0] = ca
    th[:, 0, 1] = -sa
    th[:, 1, 0] = sa
    th[:, 1, 1] = ca
    th[:, 0, 2] = -jx * (2.0 / 63.0)
    th[:, 1, 2] = -jy * (2.0 / 63.0)
    grid = F.affine_grid(th, img.shape, align_corners=True)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def eval_ensemble_fev(models, imgs_t, A_tr, W, noise_te, tr_idx, te_idx, rec_list):
    preds = {f: [] for _, _, f in rec_list}
    with torch.no_grad():
        for i in range(0, len(te_idx), 128):
            idx = torch.as_tensor(te_idx[i:i + 128], device=DEV)
            maps = [m.forward_maps(imgs_t[idx]) for m in models]
            for g, s, f in rec_list:
                p = sum(m.predict(f32, f16, g, s) for m, (f32, f16) in zip(models, maps)) / len(models)
                preds[f].append(p.cpu().numpy())
    out = {}
    for g, _, f in rec_list:
        mu = A_tr[f][tr_idx].mean(0)
        x = (A_tr[f][te_idx] - mu) @ W[g]
        p = (np.concatenate(preds[f]) - mu) @ W[g]
        out[f] = round(float(1.0 - (((x - p) ** 2).sum() - noise_te[f]) / max(((x ** 2).sum() - noise_te[f]), 1e-6)), 4)
    return out


def train_one_model(core_kind, seed, epochs, imgs_t, Z_tr, A_tr, W, noise_te, reps, tr_idx, te_idx, rec_list):
    torch.manual_seed(seed)
    model = CrossMouseEncoderV4(core_kind=core_kind).to(DEV)
    rf_params = [v for k, v in model.named_parameters() if "raw_mu" in k or "raw_sig" in k]
    rf_ids = {id(v) for v in rf_params}
    other_params = [v for v in model.parameters() if id(v) not in rf_ids]
    lr = 2.2e-3
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": lr, "weight_decay": 3e-4},
        {"params": rf_params, "lr": 3.0 * lr, "weight_decay": 0.0},
    ])
    bs = 64
    steps = len(tr_idx) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, 3.0 * lr], total_steps=epochs * steps, pct_start=0.15)
    tZ = {f: torch.as_tensor(Z_tr[f], device=DEV) for f in Z_tr}
    tW = {g: torch.as_tensor(W[g], device=DEV) for g in W}
    wr = {f: (2.5 if f.endswith("_6") else 1.0) for _, _, f in rec_list}
    tw = sum(wr.values())

    ema = None
    for ep in range(epochs):
        perm = np.random.default_rng(2000 * seed + ep).permutation(tr_idx)
        for i in range(steps):
            k = torch.as_tensor(perm[i * bs:(i + 1) * bs], device=DEV)
            x_aug = augment_images(imgs_t[k])
            f32, f16 = model.forward_maps(x_aug)
            f32 = F.dropout2d(f32, p=0.10, training=True)
            loss = 0.0
            for g, s, f in rec_list:
                y = model.predict(f32, f16, g, s)
                yw = y @ tW[g]
                zt = tZ[f][k]
                mse = (yw - zt).square().mean()
                loss = loss + (wr[f] / tw) * mse * reps[f]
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
    fev = eval_ensemble_fev([model], imgs_t, A_tr, W, noise_te, tr_idx, te_idx, rec_list)
    print(f"[{core_kind}_s{seed}] FINAL EMA FEV: m1_6={fev['mice1_6']:.4f} m2_6={fev['mice2_6']:.4f} | {time.time()-T0:.0f}s", flush=True)
    return model, fev


def main():
    root = find_data_root()
    pic_path = root / "train" / "pictures.npz"
    if not pic_path.exists():
        pic_path = root / "pictures.npz"
    imgs = np.load(pic_path)["images"].astype(np.float32) / 255.0
    imgs_t = torch.as_tensor(imgs, device=DEV)[:, None]

    perm = np.random.default_rng(9).permutation(N_CHARS)
    te_idx = np.sort(perm[: N_CHARS // 8])
    tr_idx = np.sort(perm[N_CHARS // 8:])
    te_mask = np.zeros(N_CHARS, dtype=bool)
    te_mask[te_idx] = True

    rec_list = [
        ("mice1", 0, "mice1_1"), ("mice1", 1, "mice1_2"), ("mice1", 2, "mice1_3"), ("mice1", 3, "mice1_4"),
        ("mice2", 0, "mice2_1"), ("mice2", 1, "mice2_2"), ("mice2", 2, "mice2_3"), ("mice2", 3, "mice2_4"),
        ("m16", 0, "mice1_6"), ("m26", 0, "mice2_6"),
    ]
    n_units = {"mice1": 134, "mice2": 78, "m16": 125, "m26": 68}
    A_tr, resids, reps = {}, {}, {}
    for g, s, f in rec_list:
        m_name, sess = f.split("_")
        a = dict(np.load(root / "train" / m_name / f"session{sess}.npz"))
        ev_tr, pre_tr = extract_features(a, n_units[g])
        ev_tr = causal_pre_denoise(ev_tr, pre_tr, a["target"], te_mask)
        mu = ev_tr.mean(0, keepdims=True)
        sd = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
        ev_tr = (ev_tr - mu) / sd
        order = np.argsort(a["target"], kind="stable")
        y = ev_tr[order].reshape(N_CHARS, -1, n_units[g] * N_BINS).astype(np.float32)
        n_rep = y.shape[1]
        avg = y.mean(1)
        A_tr[f] = avg
        reps[f] = n_rep
        r = (y[tr_idx] - avg[tr_idx, None]).reshape(-1, n_units[g] * N_BINS) * np.sqrt(n_rep / (n_rep - 1))
        resids.setdefault(g, []).append(r[::2])

    W = {g: compute_whitener(np.concatenate(resids[g], 0), alpha=0.45) for g in n_units}
    Z_tr, noise_te = {}, {}
    for g, _, f in rec_list:
        mu = A_tr[f][tr_idx].mean(0)
        Z_tr[f] = ((A_tr[f] - mu) @ W[g]).astype(np.float32)
        m_name, sess = f.split("_")
        a = dict(np.load(root / "train" / m_name / f"session{sess}.npz"))
        ev_tr, pre_tr = extract_features(a, n_units[g])
        ev_tr = causal_pre_denoise(ev_tr, pre_tr, a["target"], te_mask)
        mu0 = ev_tr.mean(0, keepdims=True)
        sd0 = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
        ev_tr = (ev_tr - mu0) / sd0
        order = np.argsort(a["target"], kind="stable")
        y = ev_tr[order].reshape(N_CHARS, -1, n_units[g] * N_BINS).astype(np.float32)
        n_rep = y.shape[1]
        r_te = (y[te_idx] - y[te_idx].mean(1, keepdims=True)) @ W[g]
        noise_te[f] = float((r_te ** 2).sum() / (n_rep - 1))

    specs = [
        ("convnext", 30, 55),
        ("convnext", 31, 55),
        ("convnext", 32, 55),
        ("resnet_dog", 40, 55),
        ("resnet_dog", 41, 55),
        ("resnet_dog", 42, 55),
    ]
    models_v4, per_model_fev = [], {}
    for kind, seed, ep in specs:
        mdl, fev = train_one_model(kind, seed, ep, imgs_t, Z_tr, A_tr, W, noise_te, reps, tr_idx, te_idx, rec_list)
        models_v4.append(mdl)
        per_model_fev[f"{kind}_s{seed}"] = fev

    ens_v4_fev = eval_ensemble_fev(models_v4, imgs_t, A_tr, W, noise_te, tr_idx, te_idx, rec_list)
    print(f"\n[V4 6-MODEL ENS] m1_6={ens_v4_fev['mice1_6']:.4f} m2_6={ens_v4_fev['mice2_6']:.4f}", flush=True)

    torch.save(
        {
            "specs": specs,
            "state_dicts": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models_v4],
            "ens_fev": ens_v4_fev,
        },
        WORK / "t4_models_v4.pt",
    )

    rep = {
        "specs": specs,
        "per_model_fev": per_model_fev,
        "ens_v4_fev": ens_v4_fev,
    }

    v2_path = find_file("t4_models_v2.pt")
    if v2_path is not None:
        ck2 = torch.load(v2_path, map_location=DEV, weights_only=False)
        models_v2 = []
        for (kind, seed, ep), sd in zip(ck2["specs"], ck2["state_dicts"]):
            m = CrossMouseEncoderV2(core_kind=kind).to(DEV)
            m.load_state_dict(sd)
            m.eval()
            models_v2.append(m)
        ens_12_fev = eval_ensemble_fev(models_v2 + models_v4, imgs_t, A_tr, W, noise_te, tr_idx, te_idx, rec_list)
        rep["ens_v2_plus_v4_12model_fev"] = ens_12_fev
        print(f"[V2+V4 12-MODEL ENS] m1_6={ens_12_fev['mice1_6']:.4f} m2_6={ens_12_fev['mice2_6']:.4f}", flush=True)

    rep["seconds"] = round(time.time() - T0, 1)
    (WORK / "report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== DONE ===\n" + json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
