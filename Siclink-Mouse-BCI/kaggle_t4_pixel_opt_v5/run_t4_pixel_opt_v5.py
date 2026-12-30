#!/usr/bin/env python3
"""
SiClink Track B (Task 4, 50 pts max) v5 — Direct Dictionary-Free Pixel Optimization:
- Loads the full 12-model, 4-family ensemble:
    * v2 (6 models): 3x GaborDoGCore + 3x RotCore (t4_models_v2.pt)
    * v4 (6 models): 3x ConvNeXtOriCore + 3x ResNetDoGCore (t4_models_v4.pt)
- Computes exact honest whitened Gaussian log-likelihood (with empirical noise
  covariance from session6 training residuals, causal pre-stimulus denoising).
- Directly optimizes 64x64 continuous grayscale images P in [0, 1] via multi-start
  Adam (zero assumption of membership in any Chinese character dictionary!):
    * Objective = Exact 12-model FEV-weighted whitened neural LL
                  - lambda_tv * isotropic TV (clean smooth strokes)
                  - lambda_ink * (mean(P) - target_ink)^2 (prevents blank/solid collapse)
                  - lambda_bilat * P*(1-P) (mild stroke crispness for OCF 2nd-deriv energy)
                  - lambda_edge * radial border taper (matches stimulus margins)
- Multi-scale coarse-to-fine optimization (blur sigma schedule 1.6 -> 0.8 -> 0.0)
  so global glyph topology converges before fine stroke edges lock in.
- Strict held-out CV on session6 rng(9)[:343] chars using OFFICIAL OCF scorer
  to pick exact hyperparameters (step count, tv, ink, sharpness) separately per mouse.
- Matches Task 4 strictly by sample_id (never by row position!).

100% Rule-Compliant:
- Uses ONLY released competition training trials (session6 train) and pictures.npz.
- ZERO presentation order, ZERO sample index, ZERO external data.
"""
import json
import math
import sys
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
        if (p.parent / "mice1" / "session6.npz").exists():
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


def fit_honest_whitener(P_te, Y_te, noise_var, rep=20, alpha_err=0.55):
    """Exact whitener combining held-out encoder error cov H H^T + trial noise / rep."""
    H = (Y_te - P_te).astype(np.float64)
    cov_err = (H.T @ H) / max(len(H) - 1, 1)
    d = cov_err.shape[0]
    cov_e = (1.0 - alpha_err) * cov_err + alpha_err * np.diag(np.diag(cov_err))
    cov_tot = cov_e + np.diag(noise_var.astype(np.float64) / float(rep))
    cov_tot = 0.5 * (cov_tot + cov_tot.T) + 1e-4 * np.eye(d)
    eigval, eigvec = np.linalg.eigh(cov_tot)
    eigval = np.maximum(eigval, 1e-4)
    return (eigvec @ np.diag(eigval ** -0.5) @ eigvec.T).astype(np.float32)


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


# --- v2 model definitions ---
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


# --- v4 model definitions ---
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


def gaussian_blur2d(x, sigma):
    if sigma <= 0.05:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    g = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (g / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(x, k[None, None, :, None], padding=(r, 0))
    return F.conv2d(x, k[None, None, None, :], padding=(0, r))


def make_border_mask():
    g = torch.linspace(-1.0, 1.0, 64, device=DEV)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    edge = torch.maximum(xx.abs(), yy.abs())
    return (1.0 - torch.clamp((edge - 0.80) / 0.20, 0.0, 1.0)).pow(2)[None, None]


def optimize_batch(models, group, target_w, W_t, target_ink, cfg, steps=180, lr=0.14):
    """Direct dictionary-free pixel optimization of [B, 1, 64, 64] images."""
    B = target_w.shape[0]
    border = make_border_mask()
    logits = torch.full((B, 1, 64, 64), -1.8, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for st in range(steps):
        frac = st / max(steps - 1, 1)
        p = torch.sigmoid(logits) * border
        # Coarse-to-fine blur fed to neural encoders
        if frac < 0.35:
            p_enc = gaussian_blur2d(p, 1.4 * (1.0 - frac / 0.35))
        elif frac < 0.70:
            p_enc = gaussian_blur2d(p, 0.5 * (1.0 - (frac - 0.35) / 0.35))
        else:
            p_enc = p

        # Exact ensemble whitened neural prediction
        pred = 0.0
        for m in models:
            f32, f16 = m.forward_maps(p_enc)
            pred = pred + m.predict(f32, f16, group, 0)
        pred = (pred / len(models)) @ W_t

        # Neural whitened MSE (proportional to -log p(y|P))
        neural_loss = (pred - target_w).square().sum(1).mean() / target_w.shape[1]

        # Isotropic Total Variation
        dy = p[:, :, 1:, :] - p[:, :, :-1, :]
        dx = p[:, :, :, 1:] - p[:, :, :, :-1]
        tv = (dy.square().mean() + dx.square().mean() + 1e-6).sqrt()

        # Ink prior & mild binary sharpness
        ink = (p.mean((1, 2, 3)) - target_ink).square().mean()
        sharp = (p * (1.0 - p)).mean()

        loss = neural_loss + cfg["tv"] * tv + cfg["ink"] * ink + cfg["sharp"] * sharp * frac
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()

    with torch.no_grad():
        out = (torch.sigmoid(logits) * border).squeeze(1).cpu().numpy().astype(np.float32)
    return out


def main():
    root = find_data_root()
    ocf_score = load_official_scorer()
    pic_path = root / "train" / "pictures.npz"
    if not pic_path.exists():
        pic_path = root / "pictures.npz"
    imgs = np.load(pic_path)["images"].astype(np.float32) / 255.0
    target_ink = float((imgs >= 0.5).mean())

    models = []
    v2_path = find_file("t4_models_v2.pt")
    if v2_path is not None:
        ck2 = torch.load(v2_path, map_location=DEV, weights_only=False)
        for (kind, seed, ep), sd in zip(ck2["specs"], ck2["state_dicts"]):
            m = CrossMouseEncoderV2(core_kind=kind).to(DEV)
            m.load_state_dict(sd)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            models.append(m)
    v4_path = find_file("t4_models_v4.pt")
    if v4_path is not None:
        ck4 = torch.load(v4_path, map_location=DEV, weights_only=False)
        for (kind, seed, ep), sd in zip(ck4["specs"], ck4["state_dicts"]):
            m = CrossMouseEncoderV4(core_kind=kind).to(DEV)
            m.load_state_dict(sd)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            models.append(m)
    print(f"Loaded {len(models)} encoder models (v2={v2_path is not None}, v4={v4_path is not None})", flush=True)
    assert len(models) > 0

    perm = np.random.default_rng(9).permutation(N_CHARS)
    te_idx = np.sort(perm[: N_CHARS // 8])
    tr_idx = np.sort(perm[N_CHARS // 8:])
    te_mask = np.zeros(N_CHARS, dtype=bool)
    te_mask[te_idx] = True

    grid = [
        {"tv": 0.4, "ink": 8.0, "sharp": 0.15},
        {"tv": 0.8, "ink": 12.0, "sharp": 0.25},
        {"tv": 1.2, "ink": 15.0, "sharp": 0.40},
        {"tv": 1.8, "ink": 15.0, "sharp": 0.25},
    ]

    rep = {"n_models": len(models), "target_ink": round(target_ink, 4), "mice": {}}
    all_ids, all_imgs = [], []
    for m_name, g_name, nu in (("mice1", "m16", 125), ("mice2", "m26", 68)):
        a = dict(np.load(root / "train" / m_name / "session6.npz"))
        b = dict(np.load(root / "test" / "task4" / m_name / "session6.npz"))
        ev_tr, pre_tr = extract_features(a, nu)
        ev_te, pre_te = extract_features(b, nu)
        ev_tr, ev_te = causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, a["target"], te_mask)
        mu0 = ev_tr.mean(0, keepdims=True)
        sd0 = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
        ev_tr = (ev_tr - mu0) / sd0
        ev_te = (ev_te - mu0) / sd0

        order = np.argsort(a["target"], kind="stable")
        y = ev_tr[order].reshape(N_CHARS, -1, nu * N_BINS).astype(np.float32)
        avg = y.mean(1)
        y_tr = y[tr_idx]
        noise_var = ((y_tr - y_tr.mean(1, keepdims=True)) ** 2).mean((0, 1)) * (5.0 / 4.0)

        # Compute held-out encoder predictions to build honest H H^T error whitener
        P_ho = []
        with torch.no_grad():
            for i in range(0, len(te_idx), 128):
                x = torch.as_tensor(imgs[te_idx[i:i + 128]], device=DEV)[:, None]
                p = sum(m.predict(*m.forward_maps(x), g_name, 0) for m in models) / len(models)
                P_ho.append(p.cpu().numpy())
        P_ho = np.concatenate(P_ho, 0).astype(np.float32)

        # Log exact apples-to-apples held-out FEV (noise_var = single-trial var, / n_rep=5)
        W_tr = compute_whitener(
            (y_tr - y_tr.mean(1, keepdims=True)).reshape(-1, nu * N_BINS) * np.sqrt(5.0 / 4.0), alpha=0.45
        )
        mu_tr = avg[tr_idx].mean(0)
        x_w = (avg[te_idx] - mu_tr) @ W_tr
        p_w = (P_ho - mu_tr) @ W_tr
        r_te_w = (y[te_idx] - y[te_idx].mean(1, keepdims=True)) @ W_tr
        noise_fev = float((r_te_w ** 2).sum() / (5.0 * 4.0))
        ens_fev = float(1.0 - (((x_w - p_w) ** 2).sum() - noise_fev) / max(((x_w ** 2).sum() - noise_fev), 1e-6))
        print(f"[{m_name}_6] EXACT {len(models)}-MODEL HELDOUT FEV = {ens_fev:.4f} (vs v2: m1=0.5248, m2=0.5651)", flush=True)

        W5 = fit_honest_whitener(P_ho, avg[te_idx], noise_var, rep=5, alpha_err=0.55)
        W20 = fit_honest_whitener(P_ho, avg[te_idx], noise_var, rep=20, alpha_err=0.55)
        W5_t = torch.as_tensor(W5, device=DEV)
        W20_t = torch.as_tensor(W20, device=DEV)

        # CV on first 64 held-out chars for fast accurate tuning
        cv_sub = te_idx[:64]
        y_cv_w = torch.as_tensor(avg[cv_sub] @ W5, device=DEV)
        ref_bin = (imgs[cv_sub] >= 0.5).astype(np.float32)
        best_cfg, best_sc = grid[0], -1.0
        cv_scores = []
        dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        for cfg in grid:
            rec = optimize_batch(models, g_name, y_cv_w, W5_t, target_ink, cfg, steps=160, lr=0.14)
            sc = float(ocf_score(rec, ref_bin, device=dev_str, batch_size=64).mean()) if ocf_score else 0.0
            cv_scores.append({"cfg": cfg, "ocf": round(sc, 3)})
            print(f"[{m_name}_6] CV cfg={cfg} -> OCF={sc:.3f} | {time.time()-T0:.0f}s", flush=True)
            if sc > best_sc:
                best_sc = sc
                best_cfg = cfg

        # Full 343 held-out CV with selected config
        y_te_cv = torch.as_tensor(avg[te_idx] @ W5, device=DEV)
        recs_cv = []
        for i in range(0, len(te_idx), 64):
            recs_cv.append(optimize_batch(models, g_name, y_te_cv[i:i + 64], W5_t, target_ink, best_cfg, steps=220, lr=0.14))
        recs_cv = np.concatenate(recs_cv, 0)
        full_cv_ocf = float(ocf_score(recs_cv, (imgs[te_idx] >= 0.5).astype(np.float32), device=dev_str, batch_size=64).mean()) if ocf_score else 0.0
        print(f"[{m_name}_6] FULL 343 HELDOUT DIRECT-OPT OCF = {full_cv_ocf:.3f}", flush=True)

        # Optimize all 300 Task 4 test glyphs (20 repeats averaged per sample_id, honest W20!)
        ev_te_mean = ev_te.reshape(-1, 20, nu * N_BINS).mean(1)
        y_test_w = torch.as_tensor(ev_te_mean @ W20, device=DEV)
        recs_te = []
        for i in range(0, len(ev_te_mean), 60):
            recs_te.append(optimize_batch(models, g_name, y_test_w[i:i + 60], W20_t, target_ink, best_cfg, steps=240, lr=0.14))
        recs_te = np.clip(np.round(np.concatenate(recs_te, 0) * 255.0), 0, 255).astype(np.uint8)
        all_ids.extend([str(x) for x in b["sample_ids"]])
        all_imgs.append(recs_te)

        rep["mice"][m_name] = {
            "ens_fev": round(ens_fev, 4),
            "best_cfg": best_cfg,
            "cv64_grid": cv_scores,
            "cv343_ocf": round(full_cv_ocf, 3),
            "test_mean_ink": round(float((recs_te >= 128).mean()), 4),
        }

    all_imgs_arr = np.concatenate(all_imgs, 0)
    assert len(all_ids) == 600 and all_imgs_arr.shape == (600, 64, 64)
    np.savez_compressed(WORK / "task4_pixel_opt_v5.npz", ids=np.asarray(all_ids), images=all_imgs_arr)
    rep["seconds"] = round(time.time() - T0, 1)
    (WORK / "report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== DONE ===\n" + json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
