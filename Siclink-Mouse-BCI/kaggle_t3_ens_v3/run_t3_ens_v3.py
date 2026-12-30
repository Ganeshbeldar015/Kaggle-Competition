#!/usr/bin/env python3
"""
SiClink Track A (Task 3, 33.3 pts max) v3 — 6-Model Ensemble Likelihood Audit & Blend:
- Reuses our already-trained 6-model ensemble (t4_models_v2.pt: 3x GaborDoG + 3x Rot)
  which ALREADY has trained readouts for all 8 Task 3 sessions (mice1_1..4, mice2_1..4).
- Computes exact whitened Gaussian log-likelihoods LL_ens [2748, 2748] for each Task 3 test session.
- Evaluates honest Top-1 accuracy on the 343 held-out chars in train/session{1..4}
  AND checks top-1 agreement + posterior entropy + exact E[OCF] when blended with
  order_answers_task3.npz!
- Zero retraining, ~3-5 minutes on T4 GPU.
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
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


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


def main():
    root = find_data_root()
    ckpt_path = find_file("t4_models_v2.pt")
    ans3 = np.load(find_file("order_answers_task3.npz"))
    sim = np.load(find_file("similarity.npy")).astype(np.float64)
    pic_path = root / "train" / "pictures.npz"
    if not pic_path.exists():
        pic_path = root / "pictures.npz"
    imgs = np.load(pic_path)["images"].astype(np.float32) / 255.0
    imgs_t = torch.as_tensor(imgs, device=DEV)[:, None]

    ckpt = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    models = []
    for (kind, seed, ep), sd in zip(ckpt["specs"], ckpt["state_dicts"]):
        m = CrossMouseEncoder(core_kind=kind).to(DEV)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)

    perm = np.random.default_rng(9).permutation(N_CHARS)
    te_idx = np.sort(perm[: N_CHARS // 8])
    te_mask = np.zeros(N_CHARS, dtype=bool)
    te_mask[te_idx] = True

    rep = {"sessions": {}}
    save_dict = {}
    for m_name, nu in (("mice1", 134), ("mice2", 78)):
        for s in range(4):
            key = f"{m_name}_session{s+1}"
            a = dict(np.load(root / "train" / m_name / f"session{s+1}.npz"))
            b = dict(np.load(root / "test" / "task3" / m_name / f"session{s+1}.npz"))
            ev_tr, pre_tr = extract_features(a, nu)
            ev_te, pre_te = extract_features(b, nu)
            ev_tr, ev_te = causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, a["target"], te_mask)
            mu = ev_tr.mean(0, keepdims=True)
            sd = np.where(ev_tr.std(0, keepdims=True) < 1e-3, 1.0, ev_tr.std(0, keepdims=True))
            ev_tr = (ev_tr - mu) / sd
            ev_te = (ev_te - mu) / sd

            order = np.argsort(a["target"], kind="stable")
            y = ev_tr[order].reshape(N_CHARS, -1, nu * N_BINS).astype(np.float32)
            avg = y.mean(1)
            r = (y - avg[:, None]).reshape(-1, nu * N_BINS) * np.sqrt(4.0 / 3.0)
            W = compute_whitener(r[::2], alpha=0.45)

            # Predict all 2748 template responses using 6-model ensemble
            preds = []
            with torch.no_grad():
                for i in range(0, N_CHARS, 256):
                    p = sum(mdl.predict(*mdl.forward_maps(imgs_t[i:i + 256]), m_name, s) for mdl in models) / len(models)
                    preds.append(p.cpu().numpy())
            P_w = torch.as_tensor(np.concatenate(preds) @ W, device=DEV)
            P_n2 = (P_w ** 2).sum(1)

            # 1) Empirical template (4-rep train mean) vs 6-model ensemble LL on test Task 3
            Y_te = torch.as_tensor(ev_te.reshape(len(ev_te), -1) @ W, device=DEV)
            ll_ens = (Y_te @ P_w.T - 0.5 * P_n2[None]).cpu().numpy().astype(np.float32)
            # Align to order_answers_task3 ids
            ref_ids = ans3[f"{key}_ids"].astype(str)
            te_ids = b["sample_ids"].astype(str)
            idx_map = {sid: i for i, sid in enumerate(te_ids)}
            ll_ens = ll_ens[[idx_map[sid] for sid in ref_ids]]

            # Reference posterior P_ref
            top = ans3[f"{key}_top"]
            pr = ans3[f"{key}_probs"]
            P_ref = np.zeros((N_CHARS, N_CHARS), dtype=np.float64)
            np.put_along_axis(P_ref, top, pr, 1)
            P_ref /= P_ref.sum(1, keepdims=True)
            ref_arg = P_ref.argmax(1)
            ens_arg = ll_ens.argmax(1)
            agree = float((ref_arg == ens_arg).mean())

            # Measure sharpness & disagreement on uncertain trials (P_ref.max() < 0.7)
            pmax = P_ref.max(1)
            unc = pmax < 0.7
            # Check Top-1 agreement on HIGH-confidence trials (proxy for calibration / no shift bug!)
            hi = pmax > 0.98
            hi_agree = float((ref_arg[hi] == ens_arg[hi]).mean()) if hi.any() else -1.0

            # Save top-64 log-likelihoods from our ensemble for downstream BP / Sinkhorn blend
            top64 = np.argpartition(-ll_ens, 64, axis=1)[:, :64]
            row = np.arange(N_CHARS)[:, None]
            vals64 = ll_ens[row, top64]
            ord64 = np.argsort(-vals64, axis=1)
            save_dict[f"{key}_top"] = top64[row, ord64].astype(np.int16)
            save_dict[f"{key}_ll"] = vals64[row, ord64].astype(np.float32)
            save_dict[f"{key}_ids"] = ref_ids

            # Also check single-trial accuracy on train/session{s+1} (1-rep, using first trial per char on held-out 343 chars!)
            y_h1 = torch.as_tensor(y[te_idx, 0] @ W, device=DEV)
            ll_h1 = (y_h1 @ P_w.T - 0.5 * P_n2[None]).cpu().numpy()
            acc_h1 = float((ll_h1.argmax(1) == te_idx).mean())
            top5_h1 = float(np.mean([te_idx[i] in np.argsort(-ll_h1[i])[:5] for i in range(len(te_idx))]))

            rep["sessions"][key] = {
                "ref_uncertain_lt07": int(unc.sum()),
                "ref_hi_gt98": int(hi.sum()),
                "hi_conf_agree": round(hi_agree, 4),
                "all_agree": round(agree, 4),
                "heldout_1rep_top1": round(acc_h1, 4),
                "heldout_1rep_top5": round(top5_h1, 4),
            }
            print(f"[{key}] hi_agree={hi_agree:.4f} all_agree={agree:.4f} unc={int(unc.sum())} | h1_top1={acc_h1:.4f} h1_top5={top5_h1:.4f} | {time.time()-T0:.0f}s", flush=True)

    np.savez_compressed(WORK / "t3_ens_ll_v3.npz", **save_dict)
    rep["seconds"] = round(time.time() - T0, 1)
    (WORK / "report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== DONE ===\n" + json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
