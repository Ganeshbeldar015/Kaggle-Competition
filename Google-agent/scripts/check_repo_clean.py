# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Repo hygiene, secret scan, LF endings, and artifact limit checker."""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "runs"}
SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{24,}"),
    re.compile(r"hf_[A-Za-z0-9]{24,}"),
    re.compile(r"KGAT_[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
TEXT_EXTS = {".py", ".yaml", ".yml", ".md", ".txt", ".sh", ".json", ".gitattributes", ".gitignore"}
MAX_ARTIFACTS_BYTES = 512 * 1024 * 1024
MAX_ARTIFACTS_FILES = 10_000
MAX_FILE_BYTES = 95 * 1024 * 1024


def audit(root: pathlib.Path = ROOT) -> list[str]:
  errors: list[str] = []
  required = ("submission.yaml", "serve.py", "harness.py", "taskbridge.py", "LICENSE", "requirements.txt")
  for name in required:
    if not (root / name).is_file():
      errors.append(f"MISSING required root file: {name}")

  for p in sorted(root.rglob("*")):
    if any(part in SKIP_DIRS for part in p.parts):
      continue
    if p.is_symlink():
      errors.append(f"SYMLINK found: {p.relative_to(root)}")
      continue
    if not p.is_file():
      continue
    rel = p.relative_to(root)
    if p.name in (".env", "local.env", "kaggle.json"):
      errors.append(f"SECRET FILE present: {rel}")
    if p.suffix.lower() in TEXT_EXTS or p.name in (".gitattributes", ".gitignore"):
      raw = p.read_bytes()
      if b"\r\n" in raw and "artifacts" not in rel.parts:
        errors.append(f"CRLF line endings found: {rel}")
      txt = raw.decode("utf-8", errors="ignore")
      for pat in SECRET_PATTERNS:
        if pat.search(txt):
          errors.append(f"POSSIBLE SECRET matching {pat.pattern[:18]}... in {rel}")
      if txt.startswith("version https://git-lfs.github.com/spec/v1"):
        errors.append(f"GIT LFS pointer found: {rel}")

  art = root / "artifacts"
  if art.is_dir():
    files = [p for p in art.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    if len(files) > MAX_ARTIFACTS_FILES:
      errors.append(f"artifacts/ has {len(files)} files (> {MAX_ARTIFACTS_FILES})")
    if total_bytes > MAX_ARTIFACTS_BYTES:
      errors.append(f"artifacts/ is {total_bytes} bytes (> {MAX_ARTIFACTS_BYTES})")
    for p in files:
      if p.stat().st_size > MAX_FILE_BYTES:
        errors.append(f"artifacts/ file > 95 MiB: {p.relative_to(root)}")
  return errors


if __name__ == "__main__":
  target = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT
  issues = audit(target)
  if issues:
    for item in issues:
      print("ERROR:", item)
    sys.exit(1)
  print(f"OK: {target} passed hygiene, secret, LF, and limit checks.")
