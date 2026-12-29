"""Losslessly package and validate 64x64 grayscale PNG submissions for Kaggle (Tasks 1-4, 30,800 rows).

Supported workflows:
1. Full 4-task conversion (PNG ZIP or directory containing task1/..task4/):
       python convert_to_kaggle.py submission.zip kaggle_submission.zip
2. Reuse previous Tasks 1-3 Kaggle submission and merge new Task 4 predictions:
       python convert_to_kaggle.py --merge-prev prev_kaggle_submission.zip \
           --task4 task4_predictions/ kaggle_submission_v2.zip
3. Validate a Kaggle submission (.zip or .csv):
       python convert_to_kaggle.py --check kaggle_submission.zip
"""

import argparse
import base64
import csv
import io
from pathlib import Path
import sys
import zipfile
import zlib

from PIL import Image

COUNTS = {
    "task1": 2720,
    "task2": 5496,
    "task3": 21984,
    "task4": 600,
}
TASK123_TASKS = ("task1", "task2", "task3")
ALL_TASKS = ("task1", "task2", "task3", "task4")
HEADER = ["sample_id", "prediction"]
IHDR_GRAY64 = b"\x00\x00\x00@\x00\x00\x00@\x08\x00"
MAX_PNG_BYTES = 65536


def expected_rows(tasks=ALL_TASKS):
    return [(task, f"test_{task}_pic{i}") for task in tasks for i in range(COUNTS[task])]


def expected_ids(tasks=ALL_TASKS):
    return {sid for _, sid in expected_rows(tasks)}


def clean_and_validate_png(raw: bytes, name: str, strip_metadata: bool = True) -> bytes:
    """Validate a single-frame 64x64 8-bit grayscale PNG (mode L, no transparency)."""
    if len(raw) > MAX_PNG_BYTES:
        raise ValueError(f"{name}: PNG exceeds {MAX_PNG_BYTES} bytes.")
    try:
        if len(raw) < 26 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[16:26] != IHDR_GRAY64:
            raise ValueError("invalid IHDR")
        with Image.open(io.BytesIO(raw), formats=("PNG",)) as image:
            if (
                image.format != "PNG"
                or image.mode != "L"
                or image.size != (64, 64)
                or getattr(image, "n_frames", 1) != 1
                or "transparency" in image.info
            ):
                raise ValueError("invalid image properties")
            image.verify()
        with Image.open(io.BytesIO(raw), formats=("PNG",)) as image:
            image.load()
            if not strip_metadata:
                return raw
            clean = Image.frombytes("L", image.size, image.tobytes())
            buf = io.BytesIO()
            clean.save(buf, format="PNG")
            cleaned = buf.getvalue()
            if cleaned[16:26] != IHDR_GRAY64:
                raise ValueError("re-encoded IHDR mismatch")
            return cleaned
    except (ValueError, OSError, SyntaxError, EOFError, zlib.error) as exc:
        raise ValueError(
            f"{name}: expected a single-frame, opaque, 64x64 8-bit grayscale PNG (mode L)."
        ) from exc


def _compare_ids(found: set[str], expected: set[str], label: str) -> None:
    if found != expected:
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        raise ValueError(
            f"{label}: ID mismatch (missing {len(missing)}, e.g. {missing[:3]}; "
            f"extra {len(extra)}, e.g. {extra[:3]})."
        )


def _read_csv_predictions(source_path: Path, allowed_id_sets: list[set[str]]) -> dict[str, str]:
    """Read a submission.csv (directly or from a .zip containing only submission.csv)."""
    if source_path.suffix.lower() == ".csv":
        raw = source_path.read_bytes()
    else:
        with zipfile.ZipFile(source_path) as archive:
            names = archive.namelist()
            if names != ["submission.csv"]:
                raise ValueError(
                    f"{source_path}: expected a ZIP containing only submission.csv at its root, got {names[:5]}."
                )
            raw = archive.read("submission.csv")

    csv.field_size_limit(min(sys.maxsize, 2**24))
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, None)
    if header != HEADER:
        raise ValueError(f"{source_path}: CSV header must be {','.join(HEADER)}.")

    predictions: dict[str, str] = {}
    for row in reader:
        if len(row) != 2:
            raise ValueError(f"{source_path}: row {reader.line_num} must have exactly 2 columns.")
        sid, encoded = row
        if sid in predictions:
            raise ValueError(f"{source_path}: duplicate sample_id {sid} at row {reader.line_num}.")
        try:
            png_bytes = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise ValueError(f"{source_path}: invalid Base64 at row {reader.line_num} ({sid}).") from exc
        clean_and_validate_png(png_bytes, sid, strip_metadata=False)
        predictions[sid] = encoded

    found = set(predictions.keys())
    if not any(found == expected for expected in allowed_id_sets):
        sizes = ", ".join(str(len(s)) for s in allowed_id_sets)
        raise ValueError(
            f"{source_path}: expected sample IDs matching one of [{sizes}] rows, found {len(found)}."
        )
    return predictions


def _load_task4_predictions(task4_source: Path) -> dict[str, str]:
    """Load 600 Task 4 predictions from a PNG directory, PNG ZIP, or 600-row CSV/ZIP."""
    t4_ids = expected_ids(("task4",))
    if task4_source.is_dir():
        png_dir = task4_source / "task4" if (task4_source / "task4").is_dir() else task4_source
        files = [p for p in png_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
        found = {p.stem for p in files}
        _compare_ids(found, t4_ids, f"Task 4 directory {png_dir}")
        out: dict[str, str] = {}
        for _, sid in expected_rows(("task4",)):
            raw = (png_dir / f"{sid}.png").read_bytes()
            cleaned = clean_and_validate_png(raw, sid, strip_metadata=True)
            out[sid] = base64.b64encode(cleaned).decode("ascii")
        return out

    if task4_source.suffix.lower() == ".csv":
        return _read_csv_predictions(task4_source, [t4_ids])

    with zipfile.ZipFile(task4_source) as archive:
        entries = [item for item in archive.infolist() if not item.is_dir()]
        names = [item.filename for item in entries]
        if names == ["submission.csv"]:
            return _read_csv_predictions(task4_source, [t4_ids])
        if any(item.file_size > MAX_PNG_BYTES or (item.flag_bits & 1) for item in entries):
            raise ValueError(f"{task4_source}: oversized or encrypted ZIP entry.")
        if len(names) != len(set(names)):
            raise ValueError(f"{task4_source}: duplicate ZIP entries.")
        flat_expected = {f"{sid}.png" for sid in t4_ids}
        nested_expected = {f"task4/{sid}.png" for sid in t4_ids}
        name_set = set(names)
        if name_set == flat_expected:
            prefix = ""
        elif name_set == nested_expected:
            prefix = "task4/"
        else:
            raise ValueError(
                f"{task4_source}: expected 600 PNG files named test_task4_pic0.png..test_task4_pic599.png "
                "(at ZIP root or under task4/) or a 600-row submission.csv."
            )
        out = {}
        for _, sid in expected_rows(("task4",)):
            raw = archive.read(f"{prefix}{sid}.png")
            cleaned = clean_and_validate_png(raw, sid, strip_metadata=True)
            out[sid] = base64.b64encode(cleaned).decode("ascii")
        return out


def _write_kaggle_zip(output_path: Path, predictions: dict[str, str], force: bool = False) -> int:
    if output_path.suffix.lower() != ".zip":
        raise ValueError("Output file name must end with .zip.")
    rows = expected_rows(ALL_TASKS)
    _compare_ids(set(predictions.keys()), {sid for _, sid in rows}, "Final 4-task submission")
    mode = "w" if force else "x"
    with zipfile.ZipFile(output_path, mode, compression=zipfile.ZIP_DEFLATED) as target:
        with target.open("submission.csv", "w") as raw, io.TextIOWrapper(
            raw, encoding="utf-8", newline=""
        ) as dest:
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(HEADER)
            for _, sid in rows:
                writer.writerow([sid, predictions[sid]])
    return len(rows)


def convert_full(source_path: Path, output_path: Path, force: bool = False) -> int:
    """Convert a 4-task PNG archive or directory (30,800 PNGs) into a Kaggle submission ZIP."""
    rows = expected_rows(ALL_TASKS)
    expected = {f"{task}/{sid}.png" for task, sid in rows}
    predictions: dict[str, str] = {}

    if source_path.is_dir():
        found = set()
        for task in ALL_TASKS:
            tdir = source_path / task
            if not tdir.is_dir():
                raise ValueError(f"Missing required directory: {tdir}")
            for p in tdir.iterdir():
                if p.is_file():
                    found.add(f"{task}/{p.name}")
        _compare_ids(found, expected, f"4-task directory {source_path}")
        for task, sid in rows:
            raw = (source_path / task / f"{sid}.png").read_bytes()
            cleaned = clean_and_validate_png(raw, sid, strip_metadata=True)
            predictions[sid] = base64.b64encode(cleaned).decode("ascii")
    else:
        with zipfile.ZipFile(source_path) as source:
            entries = [item for item in source.infolist() if not item.is_dir()]
            names = [item.filename for item in entries]
            if len(names) != len(set(names)) or set(names) != expected:
                raise ValueError(
                    "Expected exactly 30,800 PNG files under task1/, task2/, task3/, and task4/."
                )
            if any(item.file_size > MAX_PNG_BYTES or (item.flag_bits & 1) for item in entries):
                raise ValueError("Oversized or encrypted image in source ZIP.")
            for task, sid in rows:
                raw = source.read(f"{task}/{sid}.png")
                cleaned = clean_and_validate_png(raw, sid, strip_metadata=True)
                predictions[sid] = base64.b64encode(cleaned).decode("ascii")

    return _write_kaggle_zip(output_path, predictions, force=force)


def merge_with_previous(
    prev_path: Path, task4_path: Path, output_path: Path, force: bool = False
) -> int:
    """Combine verified Tasks 1-3 predictions from a previous Kaggle submission with Task 4 predictions."""
    ids_123 = expected_ids(TASK123_TASKS)
    ids_all = expected_ids(ALL_TASKS)
    prev_preds = _read_csv_predictions(prev_path, [ids_123, ids_all])
    task4_preds = _load_task4_predictions(task4_path)

    merged = {sid: prev_preds[sid] for _, sid in expected_rows(TASK123_TASKS)}
    merged.update(task4_preds)
    return _write_kaggle_zip(output_path, merged, force=force)


def check_submission(source_path: Path, allow_legacy: bool = False) -> int:
    """Validate a Kaggle submission (.zip or .csv) against the 4-task (30,800-row) schema."""
    allowed = [expected_ids(ALL_TASKS)]
    if allow_legacy:
        allowed.append(expected_ids(TASK123_TASKS))
    preds = _read_csv_predictions(source_path, allowed)
    return len(preds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        type=Path,
        metavar="SUBMISSION",
        help="Validate an existing Kaggle submission (.zip or .csv) without writing output.",
    )
    parser.add_argument(
        "--allow-legacy-30200",
        action="store_true",
        help="With --check, also accept legacy 30,200-row Tasks 1-3 submissions.",
    )
    parser.add_argument(
        "--merge-prev",
        type=Path,
        metavar="PREV_KAGGLE_SUB",
        help="Previous Kaggle submission (.zip or .csv with 30,200 or 30,800 rows) providing Tasks 1-3.",
    )
    parser.add_argument(
        "--task4",
        type=Path,
        metavar="TASK4_SOURCE",
        help="Task 4 predictions (PNG folder, PNG ZIP, or 600-row CSV/ZIP) used with --merge-prev.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output ZIP if it already exists.",
    )
    parser.add_argument(
        "positional",
        nargs="*",
        type=Path,
        help="For full 4-task conversion: PNG_SOURCE OUTPUT_ZIP. For --merge-prev: OUTPUT_ZIP.",
    )
    args = parser.parse_args()

    try:
        if args.check is not None:
            count = check_submission(args.check, allow_legacy=args.allow_legacy_30200)
            print(f"Validation passed: {args.check} contains {count:,} valid 64x64 grayscale PNGs.")
            return

        if args.merge_prev is not None:
            if args.task4 is None or len(args.positional) != 1:
                parser.error("--merge-prev requires --task4 TASK4_SOURCE and one OUTPUT_ZIP argument.")
            out_path = args.positional[0]
            count = merge_with_previous(args.merge_prev, args.task4, out_path, force=args.force)
            check_submission(out_path)
            print(f"Merged and verified {count:,} unchanged predictions into {out_path}")
            return

        if len(args.positional) != 2:
            parser.error(
                "Provide PNG_SOURCE OUTPUT_ZIP for full 4-task conversion, "
                "or use --merge-prev / --check."
            )
        src_path, out_path = args.positional
        count = convert_full(src_path, out_path, force=args.force)
        check_submission(out_path)
        print(f"Packaged and verified {count:,} unchanged images into {out_path}")
    except (ValueError, OSError, KeyError, csv.Error, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
