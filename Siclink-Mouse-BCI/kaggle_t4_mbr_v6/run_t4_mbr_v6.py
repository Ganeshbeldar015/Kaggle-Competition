#!/usr/bin/env python3
"""
SiClink Track B (Task 4, 50 pts max) v6 — 12-Model (v2+v4) Pool Bayesian MBR + Honest Shift-Dedup CV:
- Loads all 12 diverse trained encoder models across 4 distinct architectures:
    * v2 (6 models): 3x GaborDoGCore + 3x RotCore (t4_models_v2.pt)
    * v4 (6 models): 3x ConvNeXtOriCore + 3x ResNetDoGCore (t4_models_v4.pt)
- Logs side-by-side exact held-out session6 FEV under ONE shared W_tr:
    v2 (6) vs v4 (6) vs v2+v4 (12) — strictly apples-to-apples!
- Uses 108k+ rich CJK font + unseen_5357 + radical cut-and-swap + affine pool
- Uses SHIFT-AWARE cosine deduplication (dy, dx in {-2..2}, thresh=0.88) against
  the 343 held-out chars so CV is honest (fixes v3's unshifted 3/25357 leak!).
- Fits honest encoder-error + trial-noise Cholesky whitening (rep=5 CV, rep=20 test).
- Runs multi-start exact differentiable OCF Bayesian posterior MBR (top-32).
- Saves 600 real Task 4 predictions -> task4_mbr_v6.npz (matched strictly by sample_id).

100% Rule-Compliant: ZERO presentation order, ZERO sample index.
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
from PIL import Image, ImageDraw, ImageFont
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
            out[:, :, bi] = np.bincount(
                t_idx[m] * n_units + u_idx[m], weights=w, minlength=n_tr * n_units
            ).reshape(n_tr, n_units)
    return out


def extract_features(d, n_units):
    ev = raised_cos_per_trial(d, n_units, CENTERS_NS, WIDTH_MS)
    pre = bin_per_trial(d, n_units, [0.0, 18.0, 35.0])
    return np.sqrt(ev + 0.375).astype(np.float32), np.sqrt(pre + 0.375).astype(np.float32)


def causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, tr_char_idx, te_mask_char, n_pcs=6, ridge=150.0):
    fit_ok = ~te_mask_char[tr_char_idx]
    ev_fit, pre_fit, chars_fit = ev_tr[fit_ok], pre_tr[fit_ok], tr_char_idx[fit_ok]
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


def exact_fev(P_ho, A_te, mu_tr, r_te_w, W_tr):
    x_w = (A_te - mu_tr) @ W_tr
    p_w = (P_ho - mu_tr) @ W_tr
    noise_fev = float((r_te_w ** 2).sum() / (5.0 * 4.0))
    return float(1.0 - (((x_w - p_w) ** 2).sum() - noise_fev) / max(((x_w ** 2).sum() - noise_fev), 1e-6))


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


# --- v2 architectures ---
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


# --- v4 architectures ---
class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        mid = max(ch // r, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, mid, 1), nn.GELU(), nn.Conv2d(mid, ch, 1), nn.Sigmoid(),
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
        h = self.se(self.pw2(F.gelu(self.pw1(self.norm(self.dw(x))))))
        return x + self.gamma * h


class ConvNeXtOriCore(nn.Module):
    def __init__(self, fc=64, cc=128):
        super().__init__()
        self.register_buffer("bank", build_gabor_dog_bank())
        in_ch = 24 + 3 + 1
        self.stem_scale = nn.Parameter(torch.ones(1, in_ch, 1, 1))
        self.stem = nn.Sequential(nn.Conv2d(in_ch, fc, 3, padding=1), nn.GroupNorm(8, fc), nn.GELU())
        self.s1 = nn.Sequential(ConvNeXtBlock2d(fc, k=7), ConvNeXtBlock2d(fc, k=5))
        self.down = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(fc, cc, 3, padding=1), nn.GroupNorm(8, cc), nn.GELU())
        self.s2 = nn.Sequential(ConvNeXtBlock2d(cc, k=7), ConvNeXtBlock2d(cc, k=7), ConvNeXtBlock2d(cc, k=5))

    def forward(self, x):
        z = F.conv2d(x, self.bank, padding=6)
        gab = z[:, :48]
        ev, od = gab[:, 0::2], gab[:, 1::2]
        energy = (ev.square() + od.square() + 1e-5).sqrt()
        feats = torch.cat([energy, z[:, 48:], (x - 0.19) / 0.37], 1) * self.stem_scale
        a = self.s1(F.avg_pool2d(self.stem(feats), 2))
        y = self.s2(self.down(a))
        return a, y


class ResSEBlock(nn.Module):
    def __init__(self, ch, dil=1):
        super().__init__()
        self.b = nn.Sequential(
            nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil),
            nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1),
        )
        self.se = SEBlock(ch)

    def forward(self, x):
        return x + self.se(self.b(x))


class ResNetDoGCore(nn.Module):
    def __init__(self, fc=64, cc=128):
        super().__init__()
        self.register_buffer("bank", build_gabor_dog_bank())
        self.learn_stem = nn.Conv2d(1, 16, 7, padding=3)
        in_ch = 24 + 3 + 16 + 1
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
        sig = F.softplus(self.raw_sig).clamp(0.08, 1.2)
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


# --- Exact differentiable OCF ---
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


def ocf_diff_loss(x_img, t_imgs, weights):
    B, K = t_imgs.shape[:2]
    xp = F.pad(x_img, (PAD, PAD, PAD, PAD)).expand(B, K, 64 + 2 * PAD, 64 + 2 * PAD)
    tp = F.pad(t_imgs, (PAD, PAD, PAD, PAD))
    num = torch.zeros(B, K, device=x_img.device)
    den = torch.zeros(B, K, device=x_img.device)
    for s in (1.0, 2.0, 4.0):
        fp, ft = _fields(xp, s), _fields(tp, s)
        ep, et = _filt((fp * fp).sum(2), 2.0), _filt((ft * ft).sum(2), 2.0)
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


# --- Rich CJK glyph + radical pool builder ---
def render_noto_cjk(font_path, max_chars=20000):
    font = ImageFont.truetype(str(font_path), 54)
    out = []
    for cp in range(0x4E00, 0x9FFF + 1):
        if len(out) >= max_chars:
            break
        im = Image.new("L", (64, 64), 0)
        d = ImageDraw.Draw(im)
        ch = chr(cp)
        bbox = d.textbbox((0, 0), ch, font=font)
        if bbox is None:
            continue
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w < 12 or h < 12 or w > 64 or h > 64:
            continue
        ox = (64 - w) // 2 - bbox[0]
        oy = (64 - h) // 2 - bbox[1]
        d.text((ox, oy), ch, fill=255, font=font)
        arr = np.asarray(im, dtype=np.uint8)
        ink = (arr >= 128).mean()
        if 0.05 <= ink <= 0.55:
            out.append(arr)
    return np.stack(out) if out else np.zeros((0, 64, 64), dtype=np.uint8)


def dedup_shift_aware(cands_u8, held_u8, thresh=0.88, max_shift=2):
    """Shift-aware cosine deduplication against all 343 held-out chars."""
    if len(cands_u8) == 0:
        return np.zeros((0,), dtype=bool)
    H_base = torch.as_tensor((held_u8 >= 128).astype(np.float32), device=DEV)
    shifts = []
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            sh = torch.roll(H_base, shifts=(dy, dx), dims=(1, 2)).reshape(len(held_u8), -1)
            sh = sh / sh.norm(dim=1, keepdim=True).clamp_min(1e-6)
            shifts.append(sh)
    keep = np.ones(len(cands_u8), dtype=bool)
    for a in range(0, len(cands_u8), 2048):
        C = torch.as_tensor((cands_u8[a:a + 2048] >= 128).astype(np.float32), device=DEV).reshape(-1, 4096)
        C = C / C.norm(dim=1, keepdim=True).clamp_min(1e-6)
        mx = torch.zeros(len(C), device=DEV)
        for sh in shifts:
            mx = torch.maximum(mx, (C @ sh.T).max(dim=1).values)
        keep[a:a + len(mx)] = (mx.cpu().numpy() < thresh)
    return keep


def _cut(x, axis):
    p = (x >= 128).sum(2 if axis == 0 else 1).astype("f4")
    q = p[:, 20:45] + 0.02 * np.abs(np.arange(20, 45) - 32)
    return q.argmin(1) + 20


def build_rich_pool(imgs_u8, tr_idx, te_idx, n_var=30000, n_half=50000):
    rng = np.random.default_rng(13)
    parts = [imgs_u8]
    kinds = [np.zeros(len(imgs_u8), dtype=np.uint8)]
    held_u8 = imgs_u8[te_idx]

    u5 = find_file("unseen_5357_bin.npy")
    if u5 is not None:
        arr = np.load(u5)
        if arr.dtype != np.uint8:
            mx = float(arr.max())
            arr = ((arr / (mx if mx > 0 else 1.0)) * 255.0).clip(0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[1:] == (64, 64):
            parts.append(arr)
            kinds.append(np.full(len(arr), 1, dtype=np.uint8))
            print(f"Loaded unseen_5357_bin.npy: {arr.shape}", flush=True)

    sc = find_file("SimplifiedChinese.ttf")
    if sc is not None:
        sc_arr = render_noto_cjk(sc, max_chars=20000)
        parts.append(sc_arr)
        kinds.append(np.full(len(sc_arr), 2, dtype=np.uint8))
        print(f"Rendered SimplifiedChinese.ttf: {sc_arr.shape} | {time.time()-T0:.0f}s", flush=True)

    base = imgs_u8[tr_idx]
    nb = len(base)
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
    kinds.append(np.full(n_var, 3, dtype=np.uint8))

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
    kinds.append(np.full(n_half, 4, dtype=np.uint8))

    pool_img = np.concatenate(parts, axis=0)
    pool_kind = np.concatenate(kinds, axis=0)

    # Honest shift-aware CV mask against all 343 held-out chars
    mask_cv = np.ones(len(pool_img), dtype=bool)
    mask_cv[te_idx] = False
    ext_idx = np.flatnonzero((pool_kind == 1) | (pool_kind == 2))
    removed = 0
    if len(ext_idx) > 0:
        ext_ok = dedup_shift_aware(pool_img[ext_idx], held_u8, thresh=0.88, max_shift=2)
        mask_cv[ext_idx[~ext_ok]] = False
        removed = int((~ext_ok).sum())
        print(f"Shift-aware dedup external font pool: removed {removed}/{len(ext_idx)} | {time.time()-T0:.0f}s", flush=True)

    print(f"Pool ready: {pool_img.shape} counts={np.bincount(pool_kind).tolist()} | {time.time()-T0:.0f}s", flush=True)
    return pool_img, pool_kind, mask_cv, removed


def predict_pool_split(models_v2, models_v4, pool_u8, group, bs=512):
    out_v2, out_v4 = [], []
    with torch.no_grad():
        for a in range(0, len(pool_u8), bs):
            x = torch.as_tensor(pool_u8[a:a + bs], device=DEV, dtype=torch.float32)[:, None] / 255.0
            p2 = sum(m.predict(*m.forward_maps(x), group, 0) for m in models_v2) / len(models_v2)
            p4 = sum(m.predict(*m.forward_maps(x), group, 0) for m in models_v4) / len(models_v4)
            out_v2.append(p2.cpu().numpy().astype(np.float16))
            out_v4.append(p4.cpu().numpy().astype(np.float16))
    return np.concatenate(out_v2, axis=0), np.concatenate(out_v4, axis=0)


def fit_honest_whitener(P_te, A_te, noise_var_per_dim, rep=5, alpha_err=0.55):
    err = (A_te - P_te).astype(np.float64)
    cov = np.cov(err, rowvar=False)
    cov_shr = (1.0 - alpha_err) * cov + alpha_err * np.diag(np.diag(cov))
    noise_diag = np.maximum(noise_var_per_dim.astype(np.float64), 1e-4)
    eigval, eigvec = np.linalg.eigh(cov_shr)
    eigval_model = np.maximum(eigval - noise_diag.mean() / 5.0, 0.01)
    cov_model = (eigvec * eigval_model) @ eigvec.T
    sigma_rep = cov_model + np.diag(noise_diag / float(rep))
    inv_sig = np.linalg.inv(sigma_rep)
    return np.linalg.cholesky(inv_sig).astype(np.float32)


def mbr_optimize_set(X_pool_w, pool_bin_u8, Y_obs_w, mask_valid, temp=2.0, topk=32, steps=50, lr=0.28, bs=16, return_meta=False, meta_k=64):
    N_q = len(Y_obs_w)
    X_norm2 = (X_pool_w.float() ** 2).sum(1)
    inv_idx = torch.as_tensor(np.flatnonzero(~mask_valid), device=DEV)
    out_u8 = np.zeros((N_q, 64, 64), dtype=np.uint8)
    best_u8 = np.zeros((N_q, 64, 64), dtype=np.uint8)
    meta_idx = np.zeros((N_q, meta_k), dtype=np.int32) if return_meta else None
    meta_ll = np.zeros((N_q, meta_k), dtype=np.float32) if return_meta else None
    k_fetch = max(topk, meta_k) if return_meta else topk

    for a in range(0, N_q, bs):
        yb = Y_obs_w[a:a + bs].float()
        B = len(yb)
        ll = yb @ X_pool_w.float().T - 0.5 * X_norm2[None]
        if len(inv_idx) > 0:
            ll[:, inv_idx] = -1e9
        vals_all, idx_all = torch.topk(ll, k=k_fetch, dim=1)
        if return_meta:
            meta_idx[a:a + B] = idx_all[:, :meta_k].cpu().numpy().astype(np.int32)
            meta_ll[a:a + B] = vals_all[:, :meta_k].cpu().numpy().astype(np.float32)
        vals = vals_all[:, :topk]
        idx = idx_all[:, :topk]
        idx_np = idx.cpu().numpy()
        x_best = torch.as_tensor(pool_bin_u8[idx_np[:, 0]].astype(np.float32), device=DEV)[:, None]
        best_u8[a:a + B] = (pool_bin_u8[idx_np[:, 0]] * 255).astype(np.uint8)

        probs = torch.softmax(vals / temp, dim=1)
        tgts = torch.as_tensor(pool_bin_u8[idx_np].astype(np.float32), device=DEV)
        x_mix = (tgts * probs[:, :, None, None]).sum(1, keepdim=True).clamp(1e-3, 1.0 - 1e-3)
        with torch.no_grad():
            e_best = ocf_diff_loss(x_best, tgts, probs)
            e_mix = ocf_diff_loss(x_mix, tgts, probs)
        x0 = torch.where((e_mix > e_best).view(B, 1, 1, 1), x_mix, x_best.clamp(1e-3, 1.0 - 1e-3))

        logits = torch.logit(x0).detach().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.04)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            xq = torch.sigmoid(logits)
            (-ocf_diff_loss(xq, tgts, probs).sum()).backward()
            opt.step()
            sch.step()
        with torch.no_grad():
            qf = torch.sigmoid(logits)[:, 0].cpu().numpy()
        out_u8[a:a + B] = np.clip(np.round(qf * 255.0), 0, 255).astype(np.uint8)
    if return_meta:
        return best_u8, out_u8, meta_idx, meta_ll
    return best_u8, out_u8


def main():
    print(f"Device: {DEV}", flush=True)
    root = find_data_root()
    ocf_score = load_official_scorer()

    v2_path = find_file("t4_models_v2.pt")
    v4_path = find_file("t4_models_v4.pt")
    assert v2_path is not None and v4_path is not None, f"Missing checkpoints: v2={v2_path}, v4={v4_path}"

    models_v2, models_v4 = [], []
    ck2 = torch.load(v2_path, map_location=DEV, weights_only=False)
    for (kind, seed, ep), sd in zip(ck2["specs"], ck2["state_dicts"]):
        m = CrossMouseEncoderV2(core_kind=kind).to(DEV)
        m.load_state_dict(sd)
        m.eval()
        models_v2.append(m)
    ck4 = torch.load(v4_path, map_location=DEV, weights_only=False)
    for (kind, seed, ep), sd in zip(ck4["specs"], ck4["state_dicts"]):
        m = CrossMouseEncoderV4(core_kind=kind).to(DEV)
        m.load_state_dict(sd)
        m.eval()
        models_v4.append(m)
    print(f"Loaded v2={len(models_v2)} + v4={len(models_v4)} models ({len(models_v2)+len(models_v4)} total)", flush=True)

    pic_path = root / "train" / "pictures.npz"
    if not pic_path.exists():
        pic_path = root / "pictures.npz"
    imgs_u8 = np.load(pic_path)["images"].astype(np.uint8)

    perm = np.random.default_rng(9).permutation(N_CHARS)
    te_idx = np.sort(perm[: N_CHARS // 8])
    tr_idx = np.setdiff1d(np.arange(N_CHARS), te_idx)
    te_mask = np.zeros(N_CHARS, dtype=bool)
    te_mask[te_idx] = True

    pool_u8, pool_kind, mask_cv, dedup_removed = build_rich_pool(imgs_u8, tr_idx, te_idx, n_var=30000, n_half=50000)
    pool_bin = (pool_u8 >= 128).astype(np.uint8)
    mask_te = np.ones(len(pool_u8), dtype=bool)

    tgt_bin = (imgs_u8[te_idx] >= 128).astype(np.float32)
    cv_results = {}
    out_ids, out_imgs, out_best = [], [], []
    out_meta = {}

    for g, m_name, nu in (("m16", "mice1", 125), ("m26", "mice2", 68)):
        f = f"{m_name}_6"
        a = dict(np.load(root / "train" / m_name / "session6.npz"))
        b = dict(np.load(root / "test" / "task4" / m_name / "session6.npz"))
        ev_tr, pre_tr = extract_features(a, nu)
        ev_te, pre_te = extract_features(b, nu)
        ev_tr, ev_te = causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, a["target"], te_mask)
        mu = ev_tr.mean(0, keepdims=True)
        sd = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
        ev_tr = (ev_tr - mu) / sd
        ev_te = (ev_te - mu) / sd
        order = np.argsort(a["target"], kind="stable")
        y_all = ev_tr[order].reshape(N_CHARS, -1, nu * N_BINS).astype(np.float32)
        A_tr = y_all.mean(1)
        y_tr = y_all[tr_idx]
        noise_var = ((y_tr - y_tr.mean(1, keepdims=True)) ** 2).mean((0, 1)) * (5.0 / 4.0)
        te_ids = b["sample_ids"].astype(str)
        y_te = ev_te.reshape(-1, 20, nu * N_BINS).mean(1).astype(np.float32)

        # Raw ensemble predictions on full pool (split v2 vs v4 for apples-to-apples FEV!)
        P_v2, P_v4 = predict_pool_split(models_v2, models_v4, pool_u8, g, bs=512)
        P_raw = (0.5 * P_v2.astype(np.float32) + 0.5 * P_v4.astype(np.float32)).astype(np.float32)

        # Side-by-side exact held-out FEV under ONE shared W_tr
        W_tr = compute_whitener(
            (y_tr - y_tr.mean(1, keepdims=True)).reshape(-1, nu * N_BINS) * np.sqrt(5.0 / 4.0), alpha=0.45
        )
        mu_tr = A_tr[tr_idx].mean(0)
        r_te_w = (y_all[te_idx] - y_all[te_idx].mean(1, keepdims=True)) @ W_tr
        fev_v2 = exact_fev(P_v2[te_idx].astype(np.float32), A_tr[te_idx], mu_tr, r_te_w, W_tr)
        fev_v4 = exact_fev(P_v4[te_idx].astype(np.float32), A_tr[te_idx], mu_tr, r_te_w, W_tr)
        fev_12 = exact_fev(P_raw[te_idx], A_tr[te_idx], mu_tr, r_te_w, W_tr)
        print(f"[{f}] SHARED-W_tr HELDOUT FEV: v2={fev_v2:.4f}  v4={fev_v4:.4f}  v2+v4(12)={fev_12:.4f}", flush=True)
        del P_v2, P_v4

        # Fit honest Cholesky whiteners for rep=5 (CV) and rep=20 (test)
        P_te_cv = P_raw[te_idx]
        L_5 = fit_honest_whitener(P_te_cv, A_tr[te_idx], noise_var, rep=5, alpha_err=0.55)
        L_20 = fit_honest_whitener(P_te_cv, A_tr[te_idx], noise_var, rep=20, alpha_err=0.55)

        X_w5 = torch.as_tensor((P_raw @ L_5), device=DEV, dtype=torch.float16)
        Y_w5 = torch.as_tensor((A_tr[te_idx] @ L_5), device=DEV, dtype=torch.float32)

        cv_results[f] = {
            "fev_v2": round(fev_v2, 4),
            "fev_v4": round(fev_v4, 4),
            "fev_12": round(fev_12, 4),
        }
        best_t, best_sc = 3.0, -1.0
        for temp in (1.0, 2.0, 3.0, 4.5, 6.0, 8.0):
            b_u8, m_u8 = mbr_optimize_set(X_w5, pool_bin, Y_w5, mask_cv, temp=temp, topk=32, steps=45, lr=0.28, bs=16)
            sc_b = float(np.mean(ocf_score(b_u8.astype(np.float32) / 255.0, tgt_bin, device="cuda:0", batch_size=64)))
            sc_m = float(np.mean(ocf_score(m_u8.astype(np.float32) / 255.0, tgt_bin, device="cuda:0", batch_size=64)))
            cv_results[f][f"t{temp}"] = {
                "best_img_ocf": round(sc_b, 3),
                "mbr_ocf": round(sc_m, 3),
                "mbr_ink": round(float(m_u8.mean() / 255.0), 4),
            }
            print(f"[HONEST CV {f} t={temp}] best_img={sc_b:.2f}  mbr={sc_m:.2f}  ink={m_u8.mean()/255.0:.4f} | {time.time()-T0:.0f}s", flush=True)
            if sc_m > best_sc:
                best_sc, best_t = sc_m, temp
        del X_w5
        torch.cuda.empty_cache()

        # Real Task 4 test glyphs (rep=20)
        X_w20 = torch.as_tensor((P_raw @ L_20), device=DEV, dtype=torch.float16)
        Y_w20 = torch.as_tensor((y_te @ L_20), device=DEV, dtype=torch.float32)
        te_best_u8, te_mbr_u8, meta_idx, meta_ll = mbr_optimize_set(
            X_w20, pool_bin, Y_w20, mask_te, temp=best_t, topk=32, steps=80, lr=0.30, bs=16, return_meta=True, meta_k=64
        )
        out_ids.append(te_ids)
        out_imgs.append(te_mbr_u8)
        out_best.append(te_best_u8)
        out_meta[f"{f}_meta_idx"] = meta_idx
        out_meta[f"{f}_meta_ll"] = meta_ll
        cv_results[f]["selected"] = {
            "temp": best_t,
            "cv_mbr_ocf": round(best_sc, 3),
            "test_mean_ink": round(float(te_mbr_u8.mean() / 255.0), 4),
            "test_p99": round(float(np.percentile(te_mbr_u8 / 255.0, 99)), 4),
        }
        del X_w20, P_raw
        torch.cuda.empty_cache()

    np.savez_compressed(WORK / "task4_mbr_v6.npz", ids=np.concatenate(out_ids), images=np.concatenate(out_imgs))
    np.savez_compressed(
        WORK / "task4_mbr_v6_meta.npz",
        ids=np.concatenate(out_ids),
        best_images=np.concatenate(out_best),
        **out_meta,
    )
    rep = {
        "n_models": len(models_v2) + len(models_v4),
        "pool_size": int(len(pool_u8)),
        "pool_counts": np.bincount(pool_kind).tolist(),
        "dedup_removed": dedup_removed,
        "cv_results": cv_results,
        "seconds": round(time.time() - T0, 1),
    }
    (WORK / "report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== DONE ===\n" + json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
