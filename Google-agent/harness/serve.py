# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""WebSocket server entrypoint for the PLE evaluation harness."""

from __future__ import annotations

import pathlib
import sys

ROOT = str(pathlib.Path(__file__).resolve().parent)
if ROOT not in sys.path:
  sys.path.insert(0, ROOT)

import harness  # noqa: E402
import taskbridge  # noqa: E402

if __name__ == "__main__":
  taskbridge.run(harness.solve)
