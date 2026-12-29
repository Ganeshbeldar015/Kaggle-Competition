#!/usr/bin/env python3
"""
SiClink Baseline v1: reproduces & verifies the 110.87 four-task submission (30,800 rows)
using moranzavdi/siclink-four-tasks-data + competition pictures.npz.
All 30,800 PNGs are independently verified for mode=L, size=64x64, non-empty max>=128.
"""
import base64, csv, hashlib, io, json, time
from pathlib import Path
import numpy as np
from PIL import Image

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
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


def main():
    pictures = find("pictures.npz", full_set)
    ours = find("order_answers_task3.npz").parent
    glyph_gray = np.load(pictures)["images"].astype("u1")
    glyph = np.uint8(glyph_gray >= 128) * 255
    print(f"pictures={pictures} ours={ours}", flush=True)

    images = {}
    with np.load(ours / "answers_task1.npz") as z:
        gallery = z["images"]
        for m in MICE:
            for s in range(1, 5):
                ids = z[f"{m}_session{s}_ids"].astype(str)
                choice = z[f"{m}_session{s}_choice"].astype(int)
                images.update(zip(ids, gallery[choice]))
    print(f"Task 1 loaded: {len(images)}", flush=True)

    def load_answers(z, key):
        P = np.zeros((len(z[key + "_ids"]), N))
        np.put_along_axis(P, z[key + "_top"].astype(int), z[key + "_p"].astype("f8"), 1)
        return z[key + "_ids"].astype(str), P / P.sum(1, keepdims=True)

    score_mat = np.load(ours / "similarity.npy").astype("f8")

    def choose(P):
        c, unsure = P.argmax(1), np.flatnonzero(P.max(1) <= 0.5)
        for i in range(0, len(unsure), 512):
            k = unsure[i:i + 512]
            c[k] = (P[k] @ score_mat.T).argmax(1)
        return c

    blocks = []
    with np.load(ours / "order_answers_task2.npz") as z:
        blocks += [(f"t2_{m}", *load_answers(z, m)) for m in MICE]
    with np.load(ours / "order_answers_task3.npz") as z:
        blocks += [(f"t3_{m}_s{s}", *load_answers(z, f"{m}_session{s}")) for m, s in RECORDINGS]
    for name, ids, P in blocks:
        c = choose(P)
        images.update(zip(ids, glyph[c]))
        print(f"{name}: n={len(ids)} mean_conf={P.max(1).mean():.3f}", flush=True)

    with np.load(ours / "answers_task4.npz") as z:
        ids4, drawn = z["ids"].astype(str), z["images"]
    assert drawn.shape == (600, 64, 64) and drawn.dtype == np.uint8 and len(set(ids4)) == 600
    images.update(zip(ids4, drawn))
    print(f"Task 4 loaded: {len(ids4)} total={len(images)}", flush=True)

    order = [f"test_{t}_pic{i}" for t, n in (("task1", 2720), ("task2", 5496), ("task3", 21984), ("task4", 600)) for i in range(n)]
    assert set(order) == set(images) and len(order) == 30800

    with np.load(ours / "reference.npz") as z:
        ref_char = z["character"]
    same = np.mean([(images[i] == (gallery if k < 2720 else glyph)[c]).all() for k, (i, c) in enumerate(zip(order, ref_char))])
    print(f"ref match (T1-T3): {same:.4%}", flush=True)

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
    rep = {"rows": seen, "ref_match": float(same), "pixel_sha256": sha.hexdigest(), "seconds": round(time.time() - T0, 1)}
    (WORK / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
