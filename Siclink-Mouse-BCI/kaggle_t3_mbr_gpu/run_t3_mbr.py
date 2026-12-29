#!/usr/bin/env python3
"""
SiClink Task 2 & Task 3 Exact Pixel-Level OCF MBR Optimizer (Tesla T4 GPU).
Directly optimizes continuous grayscale [0, 1] 64x64 predictions to maximize
  E[OCF(x, T)] = sum_{k} p_{i,k} * OCF_diff(x, T_{c_{i,k}})
using the EXACT SCORING.md multi-scale directional 2nd-derivative contour formula
(sigma={1,2,4}, phi={0,45,90,135}, delta in {-1,0,1}^2).
Strictly keeps the optimized grayscale image only if it improves exact E[OCF]
over the best single binary glyph for that trial!
"""
import base64, csv, hashlib, io, json, math, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N = 2748
MICE = ("mice1", "mice2")
RECORDINGS = [(m, s) for m in MICE for s in range(1, 5)]


def find(name, ok=lambda p: True):
    hits = [p for p in sorted(INPUT.rglob(name)) if not p.name.startswith("._") and ok(p)]
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def full_set(p):
    if not (p.parent / "mice1" / "session1.npz").exists():
        return False
    with np.load(p) as z:
        return "images" in z and z["images"].shape == (N, 64, 64)


# ---------------------------------------------------------------------------
# Exact SCORING.md differentiable OCF (without registration — aligned glyphs)
# ---------------------------------------------------------------------------
def gaussian_kernel_1d(sigma: float, ksize: int, device):
    x = torch.arange(ksize, dtype=torch.float32, device=device) - (ksize - 1) / 2.0
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    return g / g.sum()


def d2_gaussian_kernels(sigma: float, ksize: int, device):
    """Exact separable 2nd-derivative Gaussian filters for (dxx, dxy, dyy)."""
    x = torch.arange(ksize, dtype=torch.float32, device=device) - (ksize - 1) / 2.0
    g0 = torch.exp(-0.5 * (x / sigma) ** 2)
    g0 = g0 / g0.sum()
    g1 = -(x / (sigma ** 2)) * g0
    g2 = ((x ** 2 - sigma ** 2) / (sigma ** 4)) * g0
    kxx = g0[:, None] * g2[None, :]
    kxy = g1[:, None] * g1[None, :]
    kyy = g2[:, None] * g0[None, :]
    return torch.stack([kxx, kxy, kyy], dim=0).unsqueeze(1)  # (3, 1, K, K)


def dir_kernels_4(sigma: float, ksize: int, device):
    """4 directional 2nd-derivative kernels: phi in {0, 45, 90, 135} deg."""
    base = d2_gaussian_kernels(sigma, ksize, device).squeeze(1)  # (3, K, K)
    kxx, kxy, kyy = base[0], base[1], base[2]
    outs = []
    for deg in (0, 45, 90, 135):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        outs.append((c * c) * kxx + (2.0 * s * c) * kxy + (s * s) * kyy)
    return torch.stack(outs, dim=0).unsqueeze(1)  # (4, 1, K, K)


class ExactOCF(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        # SCORING.md: sigma in {1, 2, 4}, ksizes {9, 17, 33}, pad=12 (smaller than 24 is exact for interior)
        # Keep pad=16 so 33x33 kernel captures full boundary energy cleanly
        self.pad = 16
        self.scales = [(1.0, 9), (2.0, 17), (4.0, 33)]
        self.k_dirs = []
        for s, k in self.scales:
            self.register_buffer(f"kd_{k}", dir_kernels_4(s, k, device))
            self.k_dirs.append(getattr(self, f"kd_{k}"))
        g2 = gaussian_kernel_1d(2.0, 17, device)
        self.register_buffer("pool_2d", (g2[:, None] * g2[None, :]).unsqueeze(0).unsqueeze(0))
        self.offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

    def pool(self, x):
        return F.conv2d(x, self.pool_2d, padding=8)

    def features(self, img):
        """img: (B, 1, 64, 64) in [0, 1] -> list of (D_s, E_s) per scale."""
        xp = F.pad(img, (self.pad, self.pad, self.pad, self.pad))
        out = []
        for (s, k), kd in zip(self.scales, self.k_dirs):
            d = F.conv2d(xp, kd, padding=k // 2)  # (B, 4, H, W)
            e = self.pool((d * d).sum(dim=1, keepdim=True))  # (B, 1, H, W)
            out.append((d, e))
        return out

    def score_precomp(self, pred_feats, tgt_feats_s, eps=1e-12):
        """
        pred_feats: list of (D_p (B,4,H,W), E_p (B,1,H,W))
        tgt_feats_s: list of (D_t (K,4,H,W), E_t (K,1,H,W)) for ONE trial? No, paired (N, ...).
        Returns (N,) OCF score in [0, 100].
        """
        num = 0.0
        den = 0.0
        for (dp, ep), (dt, et) in zip(pred_feats, tgt_feats_s):
            # Best directional agreement over 9 shifts delta in {-1, 0, 1}^2
            q_max = None
            for dy, dx in self.offsets:
                if dy == 0 and dx == 0:
                    dt_s = dt
                    et_s = et
                else:
                    dt_s = torch.roll(dt, shifts=(dy, dx), dims=(-2, -1))
                    et_s = torch.roll(et, shifts=(dy, dx), dims=(-2, -1))
                c = self.pool((dp * dt_s).sum(dim=1, keepdim=True))
                c_pos = F.relu(c)
                denom = ep * et_s
                q = torch.where(denom > eps, (c_pos * c_pos) / denom.clamp_min(eps), torch.zeros_like(c_pos))
                q = q.clamp_max(1.0)
                q_max = q if q_max is None else torch.maximum(q_max, q)
            h = torch.minimum(ep, et) * q_max
            num = num + h.sum(dim=(-3, -2, -1))
            den = den + (ep + et - h).sum(dim=(-3, -2, -1))
        return 100.0 * num / den.clamp_min(eps)

    def expected_ocf_batch(self, pred_imgs, tgt_feats_batch, probs_batch, eps=1e-12):
        """
        pred_imgs: (B, 1, 64, 64)
        tgt_feats_batch: list over 3 scales of (D_t (B, K, 4, H, W), E_t (B, K, 1, H, W))
        probs_batch: (B, K) summing to 1
        Returns: (B,) expected OCF in [0, 100]
        """
        B, K = probs_batch.shape
        pf = self.features(pred_imgs)
        num = torch.zeros(B, K, device=pred_imgs.device)
        den = torch.zeros(B, K, device=pred_imgs.device)
        for (dp, ep), (dt, et) in zip(pf, tgt_feats_batch):
            H, W = dp.shape[-2], dp.shape[-1]
            dp_e = dp.unsqueeze(1)  # (B,1,4,H,W)
            ep_e = ep.unsqueeze(1)  # (B,1,1,H,W)
            # Flatten (B*K) for fast conv2d
            q_max = None
            for dy, dx in self.offsets:
                if dy == 0 and dx == 0:
                    dt_s, et_s = dt, et
                else:
                    dt_s = torch.roll(dt, shifts=(dy, dx), dims=(-2, -1))
                    et_s = torch.roll(et, shifts=(dy, dx), dims=(-2, -1))
                prod = (dp_e * dt_s).sum(dim=2, keepdim=False).reshape(B * K, 1, H, W)
                c = self.pool(prod).view(B, K, H, W)
                c_pos = F.relu(c)
                denom = ep_e.squeeze(2) * et_s.squeeze(2)
                q = torch.where(denom > eps, (c_pos * c_pos) / denom.clamp_min(eps), torch.zeros_like(c_pos))
                q = q.clamp_max(1.0)
                q_max = q if q_max is None else torch.maximum(q_max, q)
            ep_s = ep_e.squeeze(2)
            et_s0 = et.squeeze(2)
            h = torch.minimum(ep_s, et_s0) * q_max
            num = num + h.sum(dim=(-2, -1))
            den = den + (ep_s + et_s0 - h).sum(dim=(-2, -1))
        ocf = 100.0 * num / den.clamp_min(eps)
        return (ocf * probs_batch).sum(dim=1)


def main():
    print(f"=== SiClink Task 2 & 3 Pixel-Level OCF MBR (device={DEV}) ===", flush=True)
    pictures = find("pictures.npz", full_set)
    ours = find("order_answers_task3.npz").parent
    glyph_gray = np.load(pictures)["images"].astype("u1")
    glyph = np.uint8(glyph_gray >= 128) * 255
    glyph_f = torch.from_numpy((glyph_gray >= 128).astype(np.float32)).to(DEV).unsqueeze(1)  # (N,1,64,64)

    ocf_mod = ExactOCF(DEV)
    # Self-test: identical images score 100.0
    with torch.no_grad():
        f_test = ocf_mod.features(glyph_f[:4])
        self_s = ocf_mod.score_precomp(f_test, f_test)
        print(f"[SELFTEST] identity OCF={self_s.tolist()}", flush=True)
        assert float(self_s.min()) > 99.99

    # Precompute features for all 2,748 glyphs on GPU (fp16 for memory efficiency!)
    print("[PRECOMP] Computing exact multi-scale directional features for 2,748 glyphs...", flush=True)
    all_d, all_e = [], []
    with torch.no_grad():
        d_lists = [[], [], []]
        e_lists = [[], [], []]
        for i in range(0, N, 256):
            fs = ocf_mod.features(glyph_f[i:i + 256])
            for si, (ds, es) in enumerate(fs):
                d_lists[si].append(ds.half())
                e_lists[si].append(es.half())
        for si in range(3):
            all_d.append(torch.cat(d_lists[si], dim=0))  # (N, 4, H, W) fp16
            all_e.append(torch.cat(e_lists[si], dim=0))  # (N, 1, H, W) fp16
    print(f"[PRECOMP] Done in {time.time()-T0:.1f}s, shapes={[x.shape for x in all_e]}", flush=True)

    # Load Task 1 & Task 4 unchanged
    images = {}
    with np.load(ours / "answers_task1.npz") as z:
        gallery = z["images"]
        for m in MICE:
            for s in range(1, 5):
                ids = z[f"{m}_session{s}_ids"].astype(str)
                choice = z[f"{m}_session{s}_choice"].astype(int)
                images.update(zip(ids, gallery[choice]))

    with np.load(ours / "answers_task4.npz") as z:
        ids4, drawn = z["ids"].astype(str), z["images"]
    images.update(zip(ids4, drawn))

    score_mat = np.load(ours / "similarity.npy").astype("f8")

    # Optimize Task 2 & Task 3 uncertain trials
    K_OPT = 16       # Top-16 covers >98% of uncertain mass while keeping T4 super fast
    STEPS = 60
    BATCH = 16
    THRESH = 0.72    # Only optimize trials where P.max() < 0.72 (high hedging upside!)
    stats = {}

    def optimize_block(name, ids, top, probs_raw):
        P = np.zeros((len(top), N), dtype=np.float64)
        np.put_along_axis(P, top, probs_raw, 1)
        P /= P.sum(1, keepdims=True)
        # Baseline binary glyph choice (exact MBR over similarity.npy)
        best_bin = (P @ score_mat.T).argmax(1)
        for i, sid in enumerate(ids):
            images[sid] = glyph[best_bin[i]]

        # Pick uncertain trials to optimize
        pmax = P.max(1)
        cand_idx = np.flatnonzero(pmax < THRESH)
        # Sort by uncertainty (most uncertain first)
        cand_idx = cand_idx[np.argsort(pmax[cand_idx])]
        # Re-normalize top-K_OPT for optimization
        top_k = top[:, :K_OPT]
        pk = probs_raw[:, :K_OPT].astype(np.float32)
        pk = pk / np.maximum(pk.sum(1, keepdims=True), 1e-12)

        gains = []
        accepted = 0
        t_b = time.time()
        for start in range(0, len(cand_idx), BATCH):
            b_idx = cand_idx[start:start + BATCH]
            B = len(b_idx)
            c_ids = torch.from_numpy(top_k[b_idx]).long().to(DEV)       # (B, K)
            p_t = torch.from_numpy(pk[b_idx]).float().to(DEV)           # (B, K)
            bin_ids = torch.from_numpy(best_bin[b_idx]).long().to(DEV)  # (B,)

            # Gather precomputed target features (fp32 for optimization stability)
            tgt_feats = []
            for si in range(3):
                dt = all_d[si][c_ids].float()  # (B, K, 4, H, W)
                et = all_e[si][c_ids].float()  # (B, K, 1, H, W)
                tgt_feats.append((dt, et))

            # Score baseline binary glyph under EXACT same top-K objective
            with torch.no_grad():
                x_bin = glyph_f[bin_ids]
                e_bin = ocf_mod.expected_ocf_batch(x_bin, tgt_feats, p_t)

                # Initialize from weighted average of top-K binary glyphs (strong warm start!)
                x_mix = (glyph_f[c_ids] * p_t.view(B, K_OPT, 1, 1, 1)).sum(dim=1).clamp(1e-4, 1.0 - 1e-4)
                e_mix = ocf_mod.expected_ocf_batch(x_mix, tgt_feats, p_t)

            # Start from whichever of (x_bin, x_mix) has higher exact E[OCF]
            use_mix = (e_mix > e_bin).view(B, 1, 1, 1)
            x0 = torch.where(use_mix, x_mix, x_bin.clamp(1e-4, 1.0 - 1e-4))
            logits = torch.logit(x0.clamp(1e-3, 1.0 - 1e-3)).detach().requires_grad_(True)
            opt = torch.optim.Adam([logits], lr=0.22)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=0.03)

            best_e = torch.maximum(e_bin, e_mix).clone()
            best_x = x0.clone()

            for step in range(STEPS):
                opt.zero_grad()
                x = torch.sigmoid(logits)
                e = ocf_mod.expected_ocf_batch(x, tgt_feats, p_t)
                loss = -e.sum()
                loss.backward()
                opt.step()
                sched.step()
                if (step + 1) % 10 == 0 or step == STEPS - 1:
                    with torch.no_grad():
                        xq = torch.round(torch.sigmoid(logits) * 255.0) / 255.0
                        eq = ocf_mod.expected_ocf_batch(xq, tgt_feats, p_t)
                        imp = eq > best_e
                        if imp.any():
                            best_e = torch.where(imp, eq, best_e)
                            best_x = torch.where(imp.view(B, 1, 1, 1), xq, best_x)

            # Final uint8 quantization check
            with torch.no_grad():
                u8 = (best_x * 255.0).round().clamp(0, 255).byte()
                e_final = ocf_mod.expected_ocf_batch(u8.float() / 255.0, tgt_feats, p_t)
                imp = (e_final > e_bin + 0.05) & (u8.amax(dim=(1, 2, 3)) >= 128)
                e_bin_np = e_bin.cpu().numpy()
                e_fin_np = e_final.cpu().numpy()
                u8_np = u8.squeeze(1).cpu().numpy()
                imp_np = imp.cpu().numpy()
                for j, ti in enumerate(b_idx):
                    if imp_np[j]:
                        images[ids[ti]] = u8_np[j]
                        gains.append(float(e_fin_np[j] - e_bin_np[j]))
                        accepted += 1

        sum_gain = float(sum(gains))
        mean_block_gain = sum_gain / len(ids)
        mean_acc_gain = (sum_gain / accepted) if accepted else 0.0
        stats[name] = {
            "n_total": len(ids),
            "n_uncertain": int(len(cand_idx)),
            "n_accepted": int(accepted),
            "mean_gain_on_accepted": round(mean_acc_gain, 3),
            "mean_gain_on_session": round(mean_block_gain, 4),
            "sec": round(time.time() - t_b, 1),
        }
        print(f"[{name}] total={len(ids)} unc={len(cand_idx)} acc={accepted} "
              f"gain_acc={mean_acc_gain:+.2f} gain_sess={mean_block_gain:+.4f} OCF ({time.time()-t_b:.1f}s)", flush=True)

    with np.load(ours / "order_answers_task2.npz") as z:
        for m in MICE:
            optimize_block(f"t2_{m}", z[f"{m}_ids"].astype(str), z[f"{m}_top"].astype(int), z[f"{m}_p"].astype("f8"))

    with np.load(ours / "order_answers_task3.npz") as z:
        for m, s in RECORDINGS:
            k = f"{m}_session{s}"
            optimize_block(f"t3_{k}", z[f"{k}_ids"].astype(str), z[f"{k}_top"].astype(int), z[f"{k}_p"].astype("f8"))

    # Summary of expected T3 gain -> LB delta
    t3_gains = [v["mean_gain_on_session"] for k, v in stats.items() if k.startswith("t3_")]
    t2_gains = [v["mean_gain_on_session"] for k, v in stats.items() if k.startswith("t2_")]
    est_lb_delta = (float(np.mean(t2_gains)) + float(np.mean(t3_gains))) / 3.0
    print(f"=== ESTIMATED GAIN: T2={np.mean(t2_gains):+.4f} T3={np.mean(t3_gains):+.4f} => LB {est_lb_delta:+.4f} pts ===", flush=True)

    order = [f"test_{t}_pic{i}" for t, n in (("task1", 2720), ("task2", 5496), ("task3", 21984), ("task4", 600)) for i in range(n)]
    assert set(order) == set(images) and len(order) == 30800

    def encode(x):
        b = io.BytesIO()
        Image.fromarray(x).save(b, format="PNG")
        return base64.b64encode(b.getvalue()).decode("ascii")

    out_csv = WORK / "submission.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "prediction"])
        for i in order:
            w.writerow([i, encode(images[i])])

    sha = hashlib.sha256()
    seen = 0
    with open(out_csv, newline="") as f:
        for r, i in zip(csv.DictReader(f), order):
            x = Image.open(io.BytesIO(base64.b64decode(r["prediction"])))
            assert r["sample_id"] == i and x.format == "PNG" and x.mode == "L" and x.size == (64, 64)
            arr = np.asarray(x)
            assert (arr == images[i]).all() and arr.max() >= 128
            sha.update(arr.tobytes())
            seen += 1
    assert seen == 30800

    rep = {
        "rows": seen,
        "est_t2_gain": round(float(np.mean(t2_gains)), 4),
        "est_t3_gain": round(float(np.mean(t3_gains)), 4),
        "est_lb_delta": round(est_lb_delta, 4),
        "blocks": stats,
        "pixel_sha256": sha.hexdigest(),
        "seconds": round(time.time() - T0, 1),
    }
    (WORK / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
