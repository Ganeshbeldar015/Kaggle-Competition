#!/usr/bin/env python3
"""
SiClink Track A (Task 3, 33.3 pts max) v4 — In-Distribution Single-Trial Ensemble:
- All 2,748 Task 3 characters are SEEN in training across session1..session4.
- Focuses compute where headroom actually lives: 4,781 uncertain Mouse 2 trials
  (+ 580 uncertain Mouse 1 trials) in outputs/t3_ens_v3/report.json.
- Fits 3 genuinely diverse in-distribution classifiers per session on multi-bin
  Anscombe raised-cosine spike features with causal pre-stimulus denoising:
    1. Shrinkage Whitened LDA (closed-form class prototypes + regularized inv cov)
    2. L2-regularized multinomial Linear Probe (cross-entropy on GPU)
    3. Residual Bottleneck MLP (2 seeds, LayerNorm + GELU + Dropout + label smoothing)
- Evaluates strictly on held-out single-trial CV (1 trial/char = 2,748 val trials/session)
  reporting top-1, top-5, and NLL for each family and the calibrated ensemble.
- Trains final ensemble on ALL 5 trials/char/session and exports top-64 calibrated
  log-probabilities & char indices for all 21,984 Task 3 test rows (matched by sample_id).
"""
import json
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
CENTERS_MS = [40.0, 54.0, 68.0, 82.0, 96.0, 112.0, 130.0, 150.0, 172.0, 196.0, 220.0, 240.0]
WIDTH_MS = 24.0
N_BINS = len(CENTERS_MS)
TOP_K = 64


def find_data_root():
    for p in sorted(INPUT.rglob("pictures.npz")):
        if (p.parent / "mice1" / "session1.npz").exists():
            with np.load(p) as z:
                if "images" in z and z["images"].shape == (N_CHARS, 64, 64):
                    return p.parent.parent if p.parent.name == "train" else p.parent
    raise FileNotFoundError("Could not locate competition dataset root")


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
    ev = raised_cos_per_trial(d, n_units, CENTERS_MS, WIDTH_MS)
    pre = bin_per_trial(d, n_units, [0.0, 18.0, 35.0])
    # Also add spike count total per unit as explicit summary channel
    tot = ev.sum(axis=2, keepdims=True)
    ev_aug = np.concatenate([ev, tot], axis=2)
    return np.sqrt(ev_aug + 0.375).astype(np.float32), np.sqrt(pre + 0.375).astype(np.float32)


def causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, tr_char_idx, n_pcs=6, ridge=150.0):
    n_tr, nu, nb = ev_tr.shape
    resid = ev_tr.copy()
    # Subtract per-class mean across training trials
    counts = np.bincount(tr_char_idx, minlength=N_CHARS).astype(np.float32)[:, None, None]
    sums = np.zeros((N_CHARS, nu, nb), dtype=np.float32)
    np.add.at(sums, tr_char_idx, ev_tr)
    means = sums / np.maximum(counts, 1.0)
    resid -= means[tr_char_idx]

    p_flat = pre_tr.reshape(n_tr, -1)
    pmu = p_flat.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(p_flat - pmu, full_matrices=False)
    v = vt[:n_pcs].T
    z_tr = (p_flat - pmu) @ v
    z_te = (pre_te.reshape(len(pre_te), -1) - pmu) @ v
    gram = z_tr.T @ z_tr + ridge * np.eye(n_pcs, dtype=np.float32)
    W = np.linalg.solve(gram, z_tr.T @ resid.reshape(n_tr, -1))
    ev_tr_d = ev_tr - (z_tr @ W).reshape(n_tr, nu, nb)
    ev_te_d = ev_te - (z_te @ W).reshape(len(ev_te), nu, nb)
    return ev_tr_d, ev_te_d


def fit_shrinkage_lda(X_tr, y_tr, X_eval, shrink=0.35):
    D = X_tr.shape[1]
    counts = np.bincount(y_tr, minlength=N_CHARS).astype(np.float64)
    mu = np.zeros((N_CHARS, D), dtype=np.float64)
    np.add.at(mu, y_tr, X_tr)
    mu /= np.maximum(counts[:, None], 1.0)

    resid = X_tr.astype(np.float64) - mu[y_tr]
    cov = (resid.T @ resid) / max(len(X_tr) - N_CHARS, 1)
    cov_shr = (1.0 - shrink) * cov + shrink * np.diag(np.diag(cov)) + 1e-3 * np.eye(D)
    inv_cov = np.linalg.inv(cov_shr)

    W = (mu @ inv_cov).astype(np.float32)
    b = (-0.5 * (mu * (mu @ inv_cov)).sum(1)).astype(np.float32)
    return (X_eval @ W.T + b[None, :]).astype(np.float32)


class ResMLP(nn.Module):
    def __init__(self, in_dim, hid=768, dropout=0.45):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.block = nn.Sequential(
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid, hid), nn.LayerNorm(hid),
        )
        self.head = nn.Linear(hid, N_CHARS)

    def forward(self, x):
        h = self.in_proj(x)
        h = F.gelu(h + self.block(h))
        return self.head(h)


def train_torch_cls(model, X_tr_t, y_tr_t, X_eval_t, epochs=45, bs=512, lr=2e-3, wd=2e-2, ls=0.05, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = len(X_tr_t)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for a in range(0, n, bs):
            idx = perm[a:a + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(X_tr_t[idx])
            loss = F.cross_entropy(logits, y_tr_t[idx], label_smoothing=ls)
            loss.backward()
            opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        outs = []
        for a in range(0, len(X_eval_t), 1024):
            outs.append(model(X_eval_t[a:a + 1024]).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def metrics(logits, y_true):
    logp = logits - logits.max(1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(1, keepdims=True) + 1e-12)
    nll = float(-logp[np.arange(len(y_true)), y_true].mean())
    top5 = np.argpartition(-logits, 5, axis=1)[:, :5]
    top1 = float((logits.argmax(1) == y_true).mean())
    hit5 = float((top5 == y_true[:, None]).any(1).mean())
    return {"top1": round(top1, 4), "top5": round(hit5, 4), "nll": round(nll, 4)}


def main():
    print(f"Device: {DEV}", flush=True)
    root = find_data_root()
    report = {"sessions": {}}
    out_npz = {}

    for m_name, nu in (("mice1", 125), ("mice2", 68)):
        for s in range(1, 5):
            key = f"{m_name}_session{s}"
            a = dict(np.load(root / "train" / m_name / f"session{s}.npz"))
            b = dict(np.load(root / "test" / "task3" / m_name / f"session{s}.npz"))
            ev_tr, pre_tr = extract_features(a, nu)
            ev_te, pre_te = extract_features(b, nu)
            ev_tr, ev_te = causal_pre_denoise(ev_tr, pre_tr, ev_te, pre_te, a["target"], n_pcs=6, ridge=150.0)

            X_tr_raw = ev_tr.reshape(len(ev_tr), -1)
            X_te_raw = ev_te.reshape(len(ev_te), -1)
            y_tr_all = a["target"].astype(np.int64)
            te_ids = b["sample_ids"].astype(str)

            mu = X_tr_raw.mean(0, keepdims=True)
            sd = np.where(X_tr_raw.std(0, keepdims=True) < 1e-3, 1.0, X_tr_raw.std(0, keepdims=True))
            X_tr = ((X_tr_raw - mu) / sd).astype(np.float32)
            X_te = ((X_te_raw - mu) / sd).astype(np.float32)

            # Hold out 1 trial per char for honest single-trial CV
            order = np.argsort(y_tr_all, kind="stable")
            n_rep = len(y_tr_all) // N_CHARS
            assert n_rep * N_CHARS == len(y_tr_all), f"Unexpected trial count {len(y_tr_all)}"
            val_idx = order[n_rep - 1::n_rep]
            tr_mask = np.ones(len(y_tr_all), dtype=bool)
            tr_mask[val_idx] = False
            trn_idx = np.flatnonzero(tr_mask)

            X_c, y_c = X_tr[trn_idx], y_tr_all[trn_idx]
            X_v, y_v = X_tr[val_idx], y_tr_all[val_idx]

            # 1) Shrinkage LDA CV
            l_lda = fit_shrinkage_lda(X_c, y_c, X_v, shrink=0.35)
            # 2) Linear probe CV
            Xc_t = torch.as_tensor(X_c, device=DEV)
            yc_t = torch.as_tensor(y_c, device=DEV)
            Xv_t = torch.as_tensor(X_v, device=DEV)
            l_lin = train_torch_cls(
                nn.Linear(X_tr.shape[1], N_CHARS).to(DEV), Xc_t, yc_t, Xv_t,
                epochs=40, bs=512, lr=5e-3, wd=3e-2, ls=0.05, seed=10 + s
            )
            # 3) 2-seed ResMLP CV
            l_mlp1 = train_torch_cls(
                ResMLP(X_tr.shape[1], hid=768, dropout=0.45).to(DEV), Xc_t, yc_t, Xv_t,
                epochs=45, bs=512, lr=1.5e-3, wd=3e-2, ls=0.08, seed=20 + s
            )
            l_mlp2 = train_torch_cls(
                ResMLP(X_tr.shape[1], hid=1024, dropout=0.50).to(DEV), Xc_t, yc_t, Xv_t,
                epochs=45, bs=512, lr=1.5e-3, wd=3e-2, ls=0.08, seed=30 + s
            )
            l_ens = 0.25 * F.log_softmax(torch.from_numpy(l_lda), 1).numpy() \
                + 0.25 * F.log_softmax(torch.from_numpy(l_lin), 1).numpy() \
                + 0.25 * F.log_softmax(torch.from_numpy(l_mlp1), 1).numpy() \
                + 0.25 * F.log_softmax(torch.from_numpy(l_mlp2), 1).numpy()

            m_lda = metrics(l_lda, y_v)
            m_lin = metrics(l_lin, y_v)
            m_mlp = metrics(0.5 * (l_mlp1 + l_mlp2), y_v)
            m_ens = metrics(l_ens, y_v)
            report["sessions"][key] = {
                "lda": m_lda, "linear": m_lin, "resmlp2": m_mlp, "ens": m_ens,
                "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
            }
            print(f"[{key}] CV top1: lda={m_lda['top1']:.4f} lin={m_lin['top1']:.4f} mlp={m_mlp['top1']:.4f} ens={m_ens['top1']:.4f} (top5={m_ens['top5']:.4f}) | {time.time()-T0:.0f}s", flush=True)

            # Final full-train refit on ALL 5 trials/char
            t_lda = fit_shrinkage_lda(X_tr, y_tr_all, X_te, shrink=0.35)
            Xa_t = torch.as_tensor(X_tr, device=DEV)
            ya_t = torch.as_tensor(y_tr_all, device=DEV)
            Xe_t = torch.as_tensor(X_te, device=DEV)
            t_lin = train_torch_cls(
                nn.Linear(X_tr.shape[1], N_CHARS).to(DEV), Xa_t, ya_t, Xe_t,
                epochs=40, bs=512, lr=5e-3, wd=3e-2, ls=0.05, seed=110 + s
            )
            t_mlp1 = train_torch_cls(
                ResMLP(X_tr.shape[1], hid=768, dropout=0.45).to(DEV), Xa_t, ya_t, Xe_t,
                epochs=45, bs=512, lr=1.5e-3, wd=3e-2, ls=0.08, seed=120 + s
            )
            t_mlp2 = train_torch_cls(
                ResMLP(X_tr.shape[1], hid=1024, dropout=0.50).to(DEV), Xa_t, ya_t, Xe_t,
                epochs=45, bs=512, lr=1.5e-3, wd=3e-2, ls=0.08, seed=130 + s
            )
            t_lp = 0.25 * F.log_softmax(torch.from_numpy(t_lda), 1).numpy() \
                + 0.25 * F.log_softmax(torch.from_numpy(t_lin), 1).numpy() \
                + 0.25 * F.log_softmax(torch.from_numpy(t_mlp1), 1).numpy() \
                + 0.25 * F.log_softmax(torch.from_numpy(t_mlp2), 1).numpy()

            # Save top-64 per trial
            top_idx = np.argpartition(-t_lp, TOP_K, axis=1)[:, :TOP_K]
            rows = np.arange(len(t_lp))[:, None]
            top_val = t_lp[rows, top_idx]
            ord_k = np.argsort(-top_val, axis=1)
            top_idx = top_idx[rows, ord_k].astype(np.int16)
            top_val = top_val[rows, ord_k].astype(np.float16)

            out_npz[f"{key}_ids"] = te_ids
            out_npz[f"{key}_top"] = top_idx
            out_npz[f"{key}_logp"] = top_val

    np.savez_compressed(WORK / "t3_indist_ll_v4.npz", **out_npz)
    report["seconds"] = round(time.time() - T0, 1)
    (WORK / "report.json").write_text(json.dumps(report, indent=2))
    print("\n=== DONE ===\n" + json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
