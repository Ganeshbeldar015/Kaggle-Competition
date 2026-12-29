#!/usr/bin/env python3
"""
SiClink Track A: Continuous Grayscale Differentiable OCF-MBR for Uncertain Task 2 & Task 3 Trials.

Why:
- Official OCF keeps continuous grayscale predictions in [0, 1], while targets are binarized >= 128.
- Baseline 110.87 outputs hard binary glyphs even when Mouse 2 p_max is 0.15-0.55.
- This script:
  1) Benchmarks binary similarity-argmax vs weighted average vs continuous grayscale OCF-MBR
     using the EXACT official OCF scorer (src.ocf.score.score on CUDA) over calibrated posterior draws.
  2) Only applies continuous OCF-MBR to trials whose p_max bucket shows a STRICT official-OCF gain.
  3) Outputs task2_mbr_override.npz, task3_mbr_override.npz, report.json, and a full verified submission.csv.
"""
import base64
import csv
import hashlib
import io
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from torch.nn import functional as F

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CHARS = 2748
MICE = ("mice1", "mice2")
RECORDINGS = [(m, s) for m in MICE for s in range(1, 5)]
PAD = 14
SH = [(y, x) for y in range(-2, 3) for x in range(-2, 3)]
L_ = 64 + 2 * PAD


def find(name, ok=lambda p: True):
    hits = [p for p in sorted(INPUT.rglob(name)) if not p.name.startswith("._") and ok(p)]
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def full_set(p):
    if not (p.parent / "mice1" / "session1.npz").exists():
        return False
    with np.load(p) as z:
        return "images" in z and z["images"].shape == (N_CHARS, 64, 64)


def load_official_scorer():
    hits = [p for p in sorted(INPUT.rglob("score.py")) if p.parent.name == "ocf" and "participant_package_en" in str(p)]
    if not hits:
        hits = [p for p in sorted(INPUT.rglob("score.py")) if p.parent.name == "ocf"]
    if not hits:
        print("WARN: official src.ocf.score not found; using differentiable fallback", flush=True)
        return None
    pkg_root = hits[0].parents[2]
    sys.path.insert(0, str(pkg_root))
    from src.ocf.score import score as ocf_score
    print(f"Loaded official OCF scorer from {pkg_root}", flush=True)
    return ocf_score


@lru_cache(maxsize=None)
def g_kernel(sigma, order, dev_str):
    r = int(4 * sigma + 0.5)
    e = np.zeros(2 * r + 1, "f4")
    e[r] = 1.0
    k = gaussian_filter1d(e, sigma, order=order, mode="constant")[::-1].copy()
    return torch.tensor(k, device=torch.device(dev_str))


def filt(x, s, dy=0, dx=0):
    r = int(4 * s + 0.5)
    d = str(x.device)
    q = x.reshape(-1, 1, *x.shape[-2:])
    a, b = g_kernel(s, dy, d), g_kernel(s, dx, d)
    out = F.conv2d(F.conv2d(q, a[None, None, :, None], padding=(r, 0)), b[None, None, None], padding=(0, r))
    return out.reshape(x.shape)


def fields(x, s):
    xx, yy, xy = filt(x, s, 0, 2), filt(x, s, 2, 0), filt(x, s, 1, 1)
    return torch.stack((xx, 0.5 * (xx + yy) + xy, yy, 0.5 * (xx + yy) - xy), -3)


def unit(x):
    m = filt(x, 2)
    return m / m.sum((-2, -1), keepdim=True).clamp_min(1e-12)


class BestShift(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f, e, h, b, win, best):
        ctx.save_for_backward(f, e, h, b, win, best)
        return best

    @staticmethod
    def backward(ctx, g):
        f, e, h, b, win, best = ctx.saved_tensors
        g = torch.where(best > 1.0, torch.zeros_like(g), g)
        gf = torch.zeros_like(f)
        for w in range(9):
            yy, x = divmod(w, 3)
            bw = b[..., yy:yy + L_, x:x + L_]
            d = (e * bw).clamp_min(1e-12)
            m = (win == w) * g * 2.0 * (best * d).clamp_min(1e-12).sqrt() / d
            gf += torch.einsum("qkyx,qkcyx->qcyx", filt(m, 2), h[..., yy:yy + L_, x:x + L_])
        ge = -(g * best / e).sum(1, keepdim=True)
        return gf, ge, None, None, None, None


def prepare_targets(q, y_bin):
    """
    q: [B, 64, 64] current canvas
    y_bin: [B, K, 64, 64] float binary targets
    Returns list over scales (1, 2, 4) of (h [B, K, 4, L_+2, L_+2], b [B, K, L_+2, L_+2]).
    """
    with torch.no_grad():
        bsz, ksz = y_bin.shape[:2]
        z = F.pad(y_bin.reshape(-1, 64, 64), (PAD + 3,) * 4)
        u = unit(F.pad(q, (PAD,) * 4))
        v = unit(z[:, 1:-1, 1:-1]).view(bsz, ksz, L_ + 4, L_ + 4)
        diffs = [(u[:, None] - v[..., 2 - yy:2 - yy + L_, 2 - x:2 - x + L_]).abs().sum((-2, -1)) for yy, x in SH]
        k = torch.stack(diffs, -1).view(bsz * ksz, -1).argmin(1)
        o = torch.tensor(SH, device=q.device)[k]
        r = torch.arange(L_ + 2, device=q.device)[None] + 2
        z = z[torch.arange(len(z), device=q.device)[:, None, None], (r - o[:, :1])[:, :, None], (r - o[:, 1:])[:, None]]
        out = []
        for s in (1, 2, 4):
            h = fields(z, s).view(bsz, ksz, 4, L_ + 2, L_ + 2)
            out.append((h, filt(h.square().sum(2), 2).clamp_min(0)))
    return out


def diff_ocf_weighted(q, tg, w):
    """
    q: [B, 64, 64] in [0, 1]
    tg: prepared targets for [B, K, 64, 64]
    w: [B, K] normalized nonnegative weights summing to 1
    Returns [B] expected differentiable OCF in [0, 100].
    """
    a1 = F.pad(q, (PAD,) * 4)
    num = 0.0
    den = 0.0
    for s, (h, b) in zip((1, 2, 4), tg):
        f = fields(a1, s)
        e = filt(f.square().sum(1), 2).clamp_min(1e-12)[:, None]
        with torch.no_grad():
            top = None
            win = None
            for w_idx in range(9):
                yy, x = divmod(w_idx, 3)
                c = filt(torch.einsum("qcyx,qkcyx->qkyx", f.detach(), h[..., yy:yy + L_, x:x + L_]), 2).clamp_min(0)
                g_ = c.square() / (e.detach() * b[..., yy:yy + L_, x:x + L_]).clamp_min(1e-12)
                if top is None:
                    top = g_
                    win = torch.zeros_like(g_, dtype=torch.int8)
                else:
                    t = g_ > top
                    top = torch.where(t, g_, top)
                    win = torch.where(t, torch.tensor(w_idx, device=q.device, dtype=torch.int8), win)
        ag = BestShift.apply(f, e, h, b, win, top)
        bb = b[..., 1:-1, 1:-1]
        sh = torch.minimum(e.expand_as(bb), bb) * ag.clamp_max(1.0)
        num = num + sh.sum((-2, -1))
        den = den + (e + bb - sh).sum((-2, -1))
    sc = 100.0 * num / den.clamp_min(1e-12)
    return (sc * w).sum(1)


def optimize_mbr_batch(init_img, cand_imgs, cand_w, steps=45, lr=0.28):
    """
    init_img: [B, 64, 64] float in [0, 1]
    cand_imgs: [B, K, 64, 64] float binary
    cand_w: [B, K] float weights summing to 1
    """
    z = torch.logit(init_img.clamp(0.02, 0.98)).clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    best_q = init_img.detach().clone()
    best_sc = torch.full((len(init_img),), -1e9, device=init_img.device)
    for i in range(steps):
        q_det = torch.sigmoid(z.detach())
        if i % 15 == 0:
            tg = prepare_targets(q_det, cand_imgs)
        q = torch.sigmoid(z)
        sc = diff_ocf_weighted(q, tg, cand_w)
        with torch.no_grad():
            better = sc > best_sc
            best_sc = torch.where(better, sc, best_sc)
            best_q = torch.where(better[:, None, None], q.detach(), best_q)
        opt.zero_grad(set_to_none=True)
        (-sc.sum()).backward()
        opt.step()
        cur_lr = lr * (0.15 + 0.85 * (1.0 - i / max(steps - 1, 1)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
    return best_q, best_sc


def exact_ocf_expected(ocf_score, pred_imgs, top_idx, top_p, glyph_bin_np, n_draws=32, seed=42):
    """
    Evaluate exact official OCF expectation over n_draws categorical draws per trial.
    pred_imgs: uint8 [N, 64, 64]
    """
    rng = np.random.default_rng(seed)
    n = len(pred_imgs)
    # Sample target indices [N, n_draws]
    chosen = np.empty((n, n_draws), dtype=np.int32)
    for i in range(n):
        p = top_p[i].astype(np.float64)
        p = p / p.sum()
        chosen[i] = rng.choice(top_idx[i], size=n_draws, replace=True, p=p)
    scores = np.zeros(n, dtype=np.float64)
    # Vectorized chunked calls to official scorer
    flat_pred = np.repeat(pred_imgs.astype(np.float32) / 255.0, n_draws, axis=0)
    flat_tgt = glyph_bin_np[chosen.reshape(-1)].astype(np.float32)
    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    out = []
    for i in range(0, len(flat_pred), 2048):
        s = ocf_score(flat_pred[i:i + 2048], flat_tgt[i:i + 2048], device=dev_str, batch_size=64)
        out.append(np.asarray(s, dtype=np.float64))
    all_s = np.concatenate(out).reshape(n, n_draws)
    return all_s.mean(1)


def main():
    print(f"Device: {DEV}", flush=True)
    pictures = find("pictures.npz", full_set)
    ours = find("order_answers_task3.npz").parent
    glyph_gray = np.load(pictures)["images"].astype(np.uint8)
    glyph_bin_u8 = np.uint8(glyph_gray >= 128) * 255
    glyph_bin_01 = (glyph_gray >= 128).astype(np.float32)
    glyph_t = torch.as_tensor(glyph_bin_01, device=DEV)
    score_mat = np.load(ours / "similarity.npy").astype(np.float64)
    ocf_score = load_official_scorer()

    def load_block(z, key):
        ids = z[key + "_ids"].astype(str)
        top_idx = z[key + "_top"].astype(np.int32)
        top_p = z[key + "_p"].astype(np.float64)
        top_p = top_p / top_p.sum(1, keepdims=True).clip(1e-12)
        return ids, top_idx, top_p

    def baseline_choice(top_idx, top_p):
        c = top_idx[:, 0].copy()
        unsure = np.flatnonzero(top_p.max(1) <= 0.5)
        for i in range(0, len(unsure), 512):
            k = unsure[i:i + 512]
            P = np.zeros((len(k), N_CHARS), dtype=np.float64)
            np.put_along_axis(P, top_idx[k], top_p[k], 1)
            c[k] = (P @ score_mat.T).argmax(1)
        return c

    # Collect Task 2 & Task 3 blocks
    t2_blocks = {}
    with np.load(ours / "order_answers_task2.npz") as z:
        for m in MICE:
            t2_blocks[m] = load_block(z, m)

    t3_blocks = {}
    with np.load(ours / "order_answers_task3.npz") as z:
        for m, s in RECORDINGS:
            t3_blocks[f"{m}_session{s}"] = load_block(z, f"{m}_session{s}")

    # Concatenate Task 3 for bucket analysis
    all_t3_ids = np.concatenate([v[0] for v in t3_blocks.values()])
    all_t3_idx = np.concatenate([v[1] for v in t3_blocks.values()], 0)
    all_t3_p = np.concatenate([v[2] for v in t3_blocks.values()], 0)
    all_t3_c = baseline_choice(all_t3_idx, all_t3_p)
    pmax_t3 = all_t3_p.max(1)

    buckets = [
        ("0.00_0.25", 0.00, 0.25),
        ("0.25_0.40", 0.25, 0.40),
        ("0.40_0.55", 0.40, 0.55),
        ("0.55_0.75", 0.55, 0.75),
        ("0.75_0.90", 0.75, 0.90),
        ("0.90_1.01", 0.90, 1.01),
    ]
    print("\n=== TASK 3 CONFIDENCE BUCKET COUNTS ===", flush=True)
    for name, lo, hi in buckets:
        cnt = int(((pmax_t3 >= lo) & (pmax_t3 < hi)).sum())
        print(f"  {name}: {cnt:5d} trials ({100.0 * cnt / len(pmax_t3):5.1f}%)", flush=True)

    # Benchmark on 64 sampled trials per bucket (using top-24 chars)
    K_OPT = 24
    rng = np.random.default_rng(123)
    bench = {}
    use_buckets = []
    print("\n=== BENCHMARK: BINARY vs WEIGHTED_AVG vs CONTINUOUS OCF-MBR (OFFICIAL OCF) ===", flush=True)
    for name, lo, hi in buckets:
        if lo >= 0.90:
            continue
        pool = np.flatnonzero((pmax_t3 >= lo) & (pmax_t3 < hi))
        if len(pool) == 0:
            continue
        samp = rng.choice(pool, size=min(48, len(pool)), replace=False)
        t_idx = all_t3_idx[samp, :K_OPT]
        t_p = all_t3_p[samp, :K_OPT].copy()
        t_p = t_p / t_p.sum(1, keepdims=True)

        base_imgs = glyph_bin_u8[all_t3_c[samp]]
        # Weighted avg grayscale
        wavg = np.einsum("bk,bkhw->bhw", t_p.astype(np.float32), glyph_bin_01[t_idx])
        wavg_u8 = np.clip(np.round(wavg * 255.0), 0, 255).astype(np.uint8)
        # Differentiable OCF-MBR (2 starts: baseline binary & wavg; keep best expected diff-OCF)
        c_imgs_t = glyph_t[torch.as_tensor(t_idx, device=DEV)]
        c_w_t = torch.as_tensor(t_p.astype(np.float32), device=DEV)
        init_base_t = torch.as_tensor(base_imgs.astype(np.float32) / 255.0, device=DEV)
        init_wavg_t = torch.as_tensor(wavg, device=DEV)

        q1, s1 = optimize_mbr_batch(init_base_t, c_imgs_t, c_w_t, steps=45, lr=0.28)
        q2, s2 = optimize_mbr_batch(init_wavg_t, c_imgs_t, c_w_t, steps=45, lr=0.28)
        best_q = torch.where((s2 > s1)[:, None, None], q2, q1)
        mbr_u8 = np.clip(np.round(best_q.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        # Guarantee max >= 128
        for ii in range(len(mbr_u8)):
            if mbr_u8[ii].max() < 128:
                mbr_u8[ii] = base_imgs[ii]

        # Official OCF against 32 categorical draws from full top-64
        sc_base = exact_ocf_expected(ocf_score, base_imgs, all_t3_idx[samp], all_t3_p[samp], glyph_bin_01, n_draws=32, seed=42)
        sc_wavg = exact_ocf_expected(ocf_score, wavg_u8, all_t3_idx[samp], all_t3_p[samp], glyph_bin_01, n_draws=32, seed=42)
        sc_mbr = exact_ocf_expected(ocf_score, mbr_u8, all_t3_idx[samp], all_t3_p[samp], glyph_bin_01, n_draws=32, seed=42)

        d_wavg = float((sc_wavg - sc_base).mean())
        d_mbr = float((sc_mbr - sc_base).mean())
        # Also test sharpening wavg / blending
        cnt_bucket = int(len(pool))
        proj_lb = (d_mbr * cnt_bucket / len(pmax_t3)) / 3.0
        bench[name] = {
            "bucket_n": cnt_bucket,
            "sample_n": len(samp),
            "base_ocf": round(float(sc_base.mean()), 3),
            "wavg_ocf": round(float(sc_wavg.mean()), 3),
            "mbr_ocf": round(float(sc_mbr.mean()), 3),
            "delta_wavg": round(d_wavg, 3),
            "delta_mbr": round(d_mbr, 3),
            "projected_lb_gain": round(proj_lb, 4),
            "win_rate_mbr": round(float((sc_mbr > sc_base).mean()), 3),
        }
        print(
            f"  [{name}] n={cnt_bucket:5d} | base={sc_base.mean():.2f} wavg={sc_wavg.mean():.2f} ({d_wavg:+.2f}) "
            f"mbr={sc_mbr.mean():.2f} ({d_mbr:+.2f}) win={bench[name]['win_rate_mbr']:.2f} "
            f"proj_LB={proj_lb:+.4f}",
            flush=True,
        )
        if d_mbr > 0.25:
            use_buckets.append((name, lo, hi))

    print(f"\nQualifying buckets (delta_mbr > +0.25 OCF): {[b[0] for b in use_buckets]}", flush=True)
    total_proj_lb = sum(bench[b[0]]["projected_lb_gain"] for b in use_buckets)
    print(f"Estimated total Task 3 LB gain: {total_proj_lb:+.4f} pts | elapsed={time.time()-T0:.0f}s", flush=True)

    # Run full optimization on qualifying Task 3 trials (and Task 2 trials in same buckets)
    def run_mbr_on_set(ids, top_idx, top_p, base_c, tag):
        pmax = top_p.max(1)
        mask = np.zeros(len(ids), dtype=bool)
        for _, lo, hi in use_buckets:
            mask |= (pmax >= lo) & (pmax < hi)
        sel = np.flatnonzero(mask)
        print(f"\nRunning MBR on {tag}: {len(sel)} / {len(ids)} trials", flush=True)
        out_imgs = glyph_bin_u8[base_c].copy()
        bsz = 24
        for start in range(0, len(sel), bsz):
            k = sel[start:start + bsz]
            t_idx = top_idx[k, :K_OPT]
            t_p = top_p[k, :K_OPT].copy()
            t_p = t_p / t_p.sum(1, keepdims=True)
            base_b = out_imgs[k]
            wavg = np.einsum("bk,bkhw->bhw", t_p.astype(np.float32), glyph_bin_01[t_idx])
            c_imgs_t = glyph_t[torch.as_tensor(t_idx, device=DEV)]
            c_w_t = torch.as_tensor(t_p.astype(np.float32), device=DEV)
            init_base_t = torch.as_tensor(base_b.astype(np.float32) / 255.0, device=DEV)
            init_wavg_t = torch.as_tensor(wavg, device=DEV)
            q1, s1 = optimize_mbr_batch(init_base_t, c_imgs_t, c_w_t, steps=45, lr=0.28)
            q2, s2 = optimize_mbr_batch(init_wavg_t, c_imgs_t, c_w_t, steps=45, lr=0.28)
            best_q = torch.where((s2 > s1)[:, None, None], q2, q1)
            mbr_b = np.clip(np.round(best_q.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            # Safety fallback
            for ii in range(len(mbr_b)):
                if mbr_b[ii].max() < 128:
                    mbr_b[ii] = base_b[ii]
            out_imgs[k] = mbr_b
            if (start // bsz) % 20 == 0 or start + bsz >= len(sel):
                print(f"  {tag} progress: {min(start + bsz, len(sel))}/{len(sel)} | {time.time()-T0:.0f}s", flush=True)
        np.savez_compressed(WORK / f"{tag}_mbr_override.npz", ids=ids[sel], images=out_imgs[sel])
        return dict(zip(ids.tolist(), out_imgs))

    # Build full 30,800-row submission dict
    images = {}
    with np.load(ours / "answers_task1.npz") as z:
        gallery = z["images"]
        for m in MICE:
            for s in range(1, 5):
                ids = z[f"{m}_session{s}_ids"].astype(str)
                choice = z[f"{m}_session{s}_choice"].astype(int)
                images.update(zip(ids, gallery[choice]))

    # Task 2
    all_t2_ids = np.concatenate([v[0] for v in t2_blocks.values()])
    all_t2_idx = np.concatenate([v[1] for v in t2_blocks.values()], 0)
    all_t2_p = np.concatenate([v[2] for v in t2_blocks.values()], 0)
    all_t2_c = baseline_choice(all_t2_idx, all_t2_p)
    if use_buckets:
        t2_map = run_mbr_on_set(all_t2_ids, all_t2_idx, all_t2_p, all_t2_c, "task2")
        t3_map = run_mbr_on_set(all_t3_ids, all_t3_idx, all_t3_p, all_t3_c, "task3")
    else:
        t2_map = dict(zip(all_t2_ids.tolist(), glyph_bin_u8[all_t2_c]))
        t3_map = dict(zip(all_t3_ids.tolist(), glyph_bin_u8[all_t3_c]))
    images.update(t2_map)
    images.update(t3_map)

    with np.load(ours / "answers_task4.npz") as z:
        images.update(zip(z["ids"].astype(str).tolist(), z["images"]))

    order = [f"test_{t}_pic{i}" for t, n in (("task1", 2720), ("task2", 5496), ("task3", 21984), ("task4", 600)) for i in range(n)]
    assert set(order) == set(images) and len(order) == 30800

    def encode(x):
        b = io.BytesIO()
        Image.fromarray(x, mode="L").save(b, format="PNG")
        return base64.b64encode(b.getvalue()).decode("ascii")

    out_csv = WORK / "submission.csv"
    sha = hashlib.sha256()
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "prediction"])
        for sid in order:
            arr = images[sid]
            assert arr.dtype == np.uint8 and arr.shape == (64, 64) and arr.max() >= 128
            sha.update(arr.tobytes())
            w.writerow([sid, encode(arr)])

    rep = {
        "qualifying_buckets": [b[0] for b in use_buckets],
        "projected_t3_lb_gain": round(total_proj_lb, 4),
        "bench": bench,
        "pixel_sha256": sha.hexdigest(),
        "seconds": round(time.time() - T0, 1),
    }
    (WORK / "report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== DONE ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
