#!/usr/bin/env python3
"""
Safe submission merger & verifier for SiClink Mouse Visual Reconstruction BCI Challenge.
Always matches rows strictly by sample_id (never row position).

Examples:
  python src/merge_and_verify.py --verify submissions/submission_baseline_v1.zip
  python src/merge_and_verify.py --base submissions/submission_baseline_v1.zip \
      --override-npz outputs/task4_v2/answers_task4.npz \
      --out submissions/submission_t4_v2.zip
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

EXPECTED_COUNTS = (
    ("task1", 2720),
    ("task2", 5496),
    ("task3", 21984),
    ("task4", 600),
)
EXPECTED_IDS = [f"test_{t}_pic{i}" for t, n in EXPECTED_COUNTS for i in range(n)]
TOTAL_ROWS = len(EXPECTED_IDS)


def encode_png_b64(arr: np.ndarray) -> str:
    if arr.dtype != np.uint8 or arr.shape != (64, 64):
        raise ValueError(f"Expected uint8 (64, 64), got {arr.dtype} {arr.shape}")
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_png_b64(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw))
    if img.format != "PNG" or img.mode != "L" or img.size != (64, 64):
        raise ValueError(f"Invalid PNG: format={img.format} mode={img.mode} size={img.size}")
    return np.asarray(img, dtype=np.uint8)


def load_submission_rows(path: Path) -> dict[str, str]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
            if len(csv_names) != 1:
                raise ValueError(f"Expected exactly 1 CSV in {path}, found {csv_names}")
            with zf.open(csv_names[0], "r") as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                reader = csv.DictReader(text)
                rows = {r["sample_id"]: r["prediction"] for r in reader}
    else:
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = {r["sample_id"]: r["prediction"] for r in reader}
    return rows


def verify_rows(rows: dict[str, str], label: str = "submission") -> dict:
    if len(rows) != TOTAL_ROWS:
        raise ValueError(f"{label}: expected {TOTAL_ROWS} unique sample_ids, got {len(rows)}")
    missing = set(EXPECTED_IDS) - set(rows)
    if missing:
        raise ValueError(f"{label}: missing {len(missing)} sample_ids (e.g. {sorted(missing)[:3]})")

    sha = hashlib.sha256()
    stats = {}
    empty_count = 0
    for task, n in EXPECTED_COUNTS:
        means, stds, maxs = [], [], []
        task_sha = hashlib.sha256()
        for i in range(n):
            sid = f"test_{task}_pic{i}"
            arr = decode_png_b64(rows[sid])
            m = int(arr.max())
            if m < 128:
                empty_count += 1
            means.append(float(arr.mean()))
            stds.append(float(arr.std()))
            maxs.append(m)
            b = arr.tobytes()
            sha.update(b)
            task_sha.update(b)
        stats[task] = {
            "n": n,
            "mean_px": round(float(np.mean(means)), 2),
            "std_px": round(float(np.mean(stds)), 2),
            "min_max_px": int(np.min(maxs)),
            "sha256_12": task_sha.hexdigest()[:12],
        }
    rep = {
        "label": label,
        "rows": TOTAL_ROWS,
        "below_128_max": empty_count,
        "pixel_sha256": sha.hexdigest(),
        "tasks": stats,
    }
    return rep


def load_override_npz(npz_path: Path) -> dict[str, str]:
    overrides: dict[str, str] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        ids = z["ids"].astype(str)
        imgs = z["images"]
        if imgs.dtype != np.uint8:
            raise ValueError(f"{npz_path}: images dtype must be uint8, got {imgs.dtype}")
        if imgs.shape != (len(ids), 64, 64):
            raise ValueError(f"{npz_path}: shape mismatch {imgs.shape} vs {len(ids)}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{npz_path}: duplicate ids detected")
        for sid, arr in zip(ids, imgs):
            overrides[sid] = encode_png_b64(arr)
    return overrides


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--verify", type=Path, help="Verify an existing submission CSV or ZIP")
    p.add_argument("--base", type=Path, help="Base submission CSV or ZIP")
    p.add_argument("--override-npz", type=Path, action="append", default=[], help="NPZ with ids and uint8 (N,64,64) images")
    p.add_argument("--override-csv", type=Path, action="append", default=[], help="Partial submission CSV/ZIP to merge by sample_id")
    p.add_argument("--out", type=Path, help="Output ZIP path (contains single submission.csv)")
    p.add_argument("--report", type=Path, help="Optional JSON report path")
    args = p.parse_args()

    if args.verify:
        rows = load_submission_rows(args.verify)
        rep = verify_rows(rows, label=str(args.verify))
        print(json.dumps(rep, indent=2))
        if args.report:
            args.report.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return

    if not args.base or not args.out:
        p.error("Provide --verify OR both --base and --out")

    rows = load_submission_rows(args.base)
    if len(rows) != TOTAL_ROWS:
        raise ValueError(f"Base submission has {len(rows)} rows, expected {TOTAL_ROWS}")

    changed = 0
    for npz_path in args.override_npz:
        ov = load_override_npz(npz_path)
        for sid, b64 in ov.items():
            if sid not in rows:
                raise ValueError(f"Unknown sample_id {sid} in {npz_path}")
            if rows[sid] != b64:
                changed += 1
            rows[sid] = b64
        print(f"Merged {len(ov)} rows from {npz_path}")

    for csv_path in args.override_csv:
        ov = load_submission_rows(csv_path)
        for sid, b64 in ov.items():
            if sid not in rows:
                raise ValueError(f"Unknown sample_id {sid} in {csv_path}")
            if rows[sid] != b64:
                changed += 1
            rows[sid] = b64
        print(f"Merged {len(ov)} rows from {csv_path}")

    rep = verify_rows(rows, label=str(args.out))
    rep["changed_rows"] = changed

    args.out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["sample_id", "prediction"])
    for sid in EXPECTED_IDS:
        w.writerow([sid, rows[sid]])
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("submission.csv", buf.getvalue().encode("utf-8"))

    print(json.dumps(rep, indent=2))
    if args.report:
        args.report.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
