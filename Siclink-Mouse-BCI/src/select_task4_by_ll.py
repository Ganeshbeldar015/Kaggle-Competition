#!/usr/bin/env python3
"""
Likelihood-gated per-glyph Task 4 selector (no edge-smearing pixel averaging).

Compares two Task 4 npz files (ids, images uint8) and selects per sample_id
using either:
  1. Direct per-glyph log-likelihood arrays (--base-ll, --cand-ll) with margin
  2. Explicit override list / fallback (--prefer base|cand when no LL provided)

Always writes a clean uint8 (600, 64, 64) npz matched strictly by sample_id.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_t4_map(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as z:
        ids = [str(x) for x in z["ids"]]
        imgs = z["images"]
        if imgs.dtype != np.uint8 or imgs.shape != (len(ids), 64, 64):
            raise ValueError(f"{path}: expected uint8 (N,64,64), got {imgs.dtype} {imgs.shape}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{path}: duplicate sample_ids")
        return ids, {sid: img for sid, img in zip(ids, imgs)}


def load_ll_map(path: Path) -> dict[str, float]:
    with np.load(path, allow_pickle=False) as z:
        ids = [str(x) for x in z["ids"]]
        ll = z["ll"].astype(np.float64)
        if ll.shape != (len(ids),):
            raise ValueError(f"{path}: expected ll shape ({len(ids)},), got {ll.shape}")
        return {sid: float(v) for sid, v in zip(ids, ll)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True, help="Baseline Task 4 npz (e.g. answers_task4.npz)")
    p.add_argument("--cand", type=Path, required=True, help="Candidate Task 4 npz (e.g. task4_mbr_v6.npz)")
    p.add_argument("--base-ll", type=Path, help="Optional npz with ids, ll for base glyphs")
    p.add_argument("--cand-ll", type=Path, help="Optional npz with ids, ll for candidate glyphs")
    p.add_argument("--margin", type=float, default=0.0, help="Require cand_ll > base_ll + margin to switch")
    p.add_argument("--out", type=Path, required=True, help="Output Task 4 npz")
    p.add_argument("--report", type=Path, help="Optional JSON report")
    args = p.parse_args()

    ids, base_map = load_t4_map(args.base)
    cand_ids, cand_map = load_t4_map(args.cand)
    if set(ids) != set(cand_ids):
        raise ValueError(f"sample_id mismatch between {args.base} and {args.cand}")
    ids = sorted(ids, key=lambda s: int(s.split("pic")[1]))

    use_ll = args.base_ll is not None and args.cand_ll is not None
    base_ll = load_ll_map(args.base_ll) if use_ll else {}
    cand_ll = load_ll_map(args.cand_ll) if use_ll else {}

    out_imgs = np.zeros((len(ids), 64, 64), dtype=np.uint8)
    picked_cand = 0
    cos_vals = []
    for i, sid in enumerate(ids):
        b = base_map[sid]
        c = cand_map[sid]
        bf = b.astype(np.float32).ravel() / 255.0
        cf = c.astype(np.float32).ravel() / 255.0
        cos = float(np.dot(bf, cf) / (np.linalg.norm(bf) * np.linalg.norm(cf) + 1e-8))
        cos_vals.append(cos)
        if use_ll:
            if cand_ll[sid] > base_ll[sid] + args.margin:
                out_imgs[i] = c
                picked_cand += 1
            else:
                out_imgs[i] = b
        else:
            out_imgs[i] = c
            picked_cand += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, ids=np.asarray(ids), images=out_imgs)

    rep = {
        "mode": "ll_gated" if use_ll else "pure_cand",
        "margin": args.margin,
        "n_total": len(ids),
        "picked_cand": picked_cand,
        "picked_base": len(ids) - picked_cand,
        "mean_cos_base_vs_cand": round(float(np.mean(cos_vals)), 4),
        "out_mean_ink": round(float(out_imgs.mean() / 255.0), 4),
        "out_p99": round(float(np.percentile(out_imgs / 255.0, 99)), 4),
    }
    print(json.dumps(rep, indent=2))
    if args.report:
        args.report.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
