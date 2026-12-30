#!/usr/bin/env python3
"""Merge a Task 4 npz (ids, images uint8) with the current best submission zip by sample_id."""
import base64
import csv
import io
import sys
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image


def png_b64(arr_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def b64_to_arr(s: str) -> np.ndarray:
    raw = base64.b64decode(s)
    return np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.uint8)


def main():
    base_zip = Path(sys.argv[1])
    t4_npz = Path(sys.argv[2])
    out_zip = Path(sys.argv[3])
    alpha_new = float(sys.argv[4])  # 0.5 = 50/50 blend, 1.0 = pure new

    z = np.load(t4_npz)
    new_map = {str(k): v.astype(np.uint8) for k, v in zip(z["ids"], z["images"])}
    assert len(new_map) == 600, f"Expected 600 Task 4 ids, got {len(new_map)}"

    tmp_csv = out_zip.with_suffix(".tmp.csv")
    replaced = 0
    with zipfile.ZipFile(base_zip, "r") as zin:
        with zin.open("submission.csv") as fin, tmp_csv.open("w", newline="", encoding="utf-8") as fout:
            reader = csv.reader(io.TextIOWrapper(fin, encoding="utf-8"))
            writer = csv.writer(fout)
            header = next(reader)
            writer.writerow(header)
            for sid, pred in reader:
                if sid in new_map:
                    if alpha_new >= 0.999:
                        arr = new_map[sid]
                    else:
                        base_arr = b64_to_arr(pred).astype(np.float32)
                        new_arr = new_map[sid].astype(np.float32)
                        arr = np.clip(np.round((1.0 - alpha_new) * base_arr + alpha_new * new_arr), 0, 255).astype(np.uint8)
                    pred = png_b64(arr)
                    replaced += 1
                writer.writerow([sid, pred])
    assert replaced == 600, f"Expected 600 Task 4 replacements, got {replaced}"

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zout:
        zout.write(tmp_csv, "submission.csv")
    tmp_csv.unlink()
    print(f"Wrote {out_zip} ({out_zip.stat().st_size:,} bytes), replaced {replaced} Task 4 rows (alpha_new={alpha_new})")


if __name__ == "__main__":
    main()
