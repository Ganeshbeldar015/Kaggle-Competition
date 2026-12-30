#!/usr/bin/env python3
"""
Quick Kaggle leaderboard, submissions, and kernel status monitor for SiClink BCI.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

COMP = "siclink-mouse-visual-reconstruction-bci-challenge"
KAGGLE_FALLBACK = r"C:\Users\HP\AppData\Local\Python\pythoncore-3.14-64\Scripts\kaggle.exe"
DEFAULT_KERNELS = ["ganeshbeldar/siclink-t3-ens-gpu-v3"]


def kaggle_bin() -> str:
    return shutil.which("kaggle") or KAGGLE_FALLBACK


def run(args: list[str]) -> str:
    cmd = [kaggle_bin(), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = res.stdout.strip()
    if res.returncode != 0:
        out += f"\n[STDERR]\n{res.stderr.strip()}"
    return out


def main() -> None:
    kernels = sys.argv[1:] or DEFAULT_KERNELS
    print("=== SUBMISSIONS ===")
    print(run(["competitions", "submissions", "-c", COMP]))
    print("\n=== LEADERBOARD TOP 15 ===")
    lb = run(["competitions", "leaderboard", "-c", COMP, "-s"]).splitlines()
    print("\n".join(lb[:20]))
    for k in kernels:
        print(f"\n=== KERNEL: {k} ===")
        print(run(["kernels", "status", k]))


if __name__ == "__main__":
    main()
