# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Analyzes eval/run.py outputs and artifacts/manifest.json into failure stats."""

from __future__ import annotations

import collections
import csv
import json
import pathlib
import sys
from typing import Any


def classify_task(tid: str, reward: float, ended: str, files: dict[str, Any], notes: str) -> str:
  if reward >= 0.80:
    return "pass_high"
  if ended not in ("ok", "", None) and "timeout" in str(ended).lower():
    return "timeout_early_stop"
  if not files:
    return "missing_deliverable"
  if reward == 0.0:
    return "zero_score_crash_or_format"
  low = (notes or "").lower()
  if "unit" in low:
    return "unit_conversion_error"
  if "code" in low or "clause" in low or "edition" in low:
    return "wrong_code_clause"
  if "callout" in low or "drawing" in low or "sheet" in low:
    return "drawing_callout_misread"
  if "mcp" in low or "tool" in low:
    return "mcp_or_tool_error"
  if reward <= 0.40:
    return "hard_gate_G0_cliff"
  return "partial_objective_gap"


def analyze_manifest(manifest_path: pathlib.Path, out_dir: pathlib.Path) -> dict[str, Any]:
  data = json.loads(manifest_path.read_text(encoding="utf-8"))
  tasks = data.get("tasks") or {}
  rows: list[dict[str, Any]] = []
  buckets: collections.Counter[str] = collections.Counter()
  rewards: list[float] = []

  for tid, info in sorted(tasks.items()):
    r = info.get("reward")
    reward = float(r) if isinstance(r, (int, float)) else 0.0
    rewards.append(reward)
    ended = str(info.get("ended") or "unknown")
    files = info.get("files") or {}
    cat = classify_task(tid, reward, ended, files, str(info.get("notes") or ""))
    buckets[cat] += 1
    rows.append({
        "task_id": tid,
        "reward": round(reward, 6),
        "ended": ended,
        "num_files": len(files),
        "category": cat,
    })

  out_dir.mkdir(parents=True, exist_ok=True)
  csv_path = out_dir / "dev_task_breakdown.csv"
  with csv_path.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["task_id", "reward", "ended", "num_files", "category"])
    w.writeheader()
    w.writerows(rows)

  summary = {
      "n_tasks": len(rows),
      "mean_reward": round(sum(rewards) / len(rewards), 4) if rewards else None,
      "zeros": sum(1 for x in rewards if x == 0.0),
      "le_0_40": sum(1 for x in rewards if x <= 0.40),
      "ge_0_80": sum(1 for x in rewards if x >= 0.80),
      "categories": dict(buckets),
      "model_api": (data.get("harness") or {}).get("model_api"),
      "harness_tree": (data.get("harness") or {}).get("tree"),
  }
  (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
  return summary


if __name__ == "__main__":
  if len(sys.argv) < 2:
    print("Usage: python scripts/analyze_runs.py <path/to/manifest.json> [out_dir]")
    sys.exit(2)
  mp = pathlib.Path(sys.argv[1])
  od = pathlib.Path(sys.argv[2]) if len(sys.argv) >= 3 else mp.parent.parent / "experiments"
  print(json.dumps(analyze_manifest(mp, od), indent=2))
