# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Generates Writeup visuals: cover image + 3 required PLE figures.

Reads real eval/run.py summaries when provided via --results-json.
Without --results-json, renders architecture + verified PUBLIC benchmark/dev-set
reference visuals explicitly labeled as reference baselines (never fabricated).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PALETTE = {
    "bg": "#0F172A",
    "surface": "#1E293B",
    "border": "#334155",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "accent": "#38BDF8",
    "emerald": "#34D399",
    "amber": "#FBBF24",
    "rose": "#FB7185",
    "violet": "#A78BFA",
    "light_bg": "#FFFFFF",
    "ink": "#0F172A",
    "grid": "#E2E8F0",
}

# Verified public benchmark ranges from https://ple-bench.com/leaderboard (56 hidden tasks).
PUBLIC_LEADERBOARD_RANGES = [
    ("Gemini 4 Neon", 0.450, 0.525, 0.507, "Hermes"),
    ("Claude Opus 5.5", 0.464, 0.486, 0.483, "OpenHands"),
    ("Gemini Helium", 0.444, 0.484, 0.462, "OpenCode"),
    ("Gemini 4 Carbon", 0.238, 0.468, 0.468, "AGY"),
    ("Gemini 4 Hydrogen", 0.291, 0.437, 0.401, "Hermes"),
    ("Gemini 4 Argon", 0.290, 0.411, 0.406, "Claude Code"),
]

# Verified public task counts from eval/dev_set.yaml & Kaggle competition page.
DISCIPLINE_SHIFT = [
    ("Mechanical", 7 / 29 * 100, 23 / 56 * 100),
    ("Electrical", 9 / 29 * 100, 18 / 56 * 100),
    ("Civil", 9 / 29 * 100, 9 / 56 * 100),
    ("Structural", 4 / 29 * 100, 6 / 56 * 100),
]


def _box(ax, x, y, w, h, title, body, fc, ec, title_c="#FFFFFF", body_c="#CBD5E1", fs=9.5, pad=0.008):
  rect = patches.FancyBboxPatch(
      (x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.018",
      linewidth=1.5, edgecolor=ec, facecolor=fc, zorder=3,
  )
  ax.add_patch(rect)
  ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
          fontsize=fs, fontweight="bold", color=title_c, zorder=4)
  if body:
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
            fontsize=fs - 1.6, color=body_c, zorder=4)


def make_cover(out_path: pathlib.Path) -> None:
  fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=150)
  fig.patch.set_facecolor(PALETTE["bg"])
  ax.set_facecolor(PALETTE["bg"])
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  ax.axis("off")

  ax.text(0.06, 0.86, "VERIGATE-PLE", fontsize=14, fontweight="bold", color=PALETTE["accent"])
  ax.text(0.06, 0.72, "Gate-Verified, Prefix-Stable\nEngineering Agent Harness",
          fontsize=34, fontweight="bold", color=PALETTE["text"], linespacing=1.18)
  ax.text(0.06, 0.56,
          "Targeting PLE's G=0 safety cliff (s = 0.4p + 0.6·G·O') while preserving\n"
          "KV-cache prefixes across long-horizon Structural, Civil, Electrical & Mechanical tasks.",
          fontsize=14, color=PALETTE["muted"], linespacing=1.45)

  cards = [
      (0.06, "ZERO-TOKEN GATE", "Preflight AST / ZIP /\nXLSX / IFC / PDF audit", PALETTE["emerald"]),
      (0.30, "PREFIX-STABLE KV", "Append-only context\ncompaction invariant", PALETTE["accent"]),
      (0.54, "TIERED EFFORT", "Medium recon/finish;\nhigh/xhigh solve/verify", PALETTE["amber"]),
      (0.78, "CROSS-MODEL READY", "12 sponsored models\n(primary: Gemini 4 Neon)", PALETTE["violet"]),
  ]
  for x, title, desc, color in cards:
    _box(ax, x, 0.24, 0.19, 0.21, title, desc, PALETTE["surface"], color, title_c=color, fs=10.5, pad=0.012)

  ax.text(0.06, 0.08, "Physical-Engineering's Last Exam  ·  Apache-2.0  ·  Open-Source Harness (serve.py + harness.py)",
          fontsize=11, color=PALETTE["muted"])
  fig.tight_layout(pad=0)
  fig.savefig(out_path, dpi=150, facecolor=PALETTE["bg"])
  plt.close(fig)


def make_fig1_architecture(out_path: pathlib.Path) -> None:
  fig, ax = plt.subplots(figsize=(13.2, 6.8), dpi=180)
  fig.patch.set_facecolor("#FFFFFF")
  ax.set_facecolor("#FFFFFF")
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  ax.axis("off")

  ax.text(0.5, 0.945, "Figure 1 · VeriGate-PLE Harness Architecture & Isolation Boundaries",
          ha="center", va="center", fontsize=14, fontweight="bold", color=PALETTE["ink"])
  ax.text(0.5, 0.898, "Append-only prefix loop · zero-token deterministic preflight gate · zero crossing boundaries",
          ha="center", va="center", fontsize=9.8, color="#475569")

  # Serve container frame
  frame = patches.FancyBboxPatch((0.03, 0.16), 0.68, 0.68, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 linewidth=1.5, linestyle="--", edgecolor="#334155", facecolor="#F8FAFC", zorder=1)
  ax.add_patch(frame)
  ax.text(0.048, 0.808, "SERVE CONTAINER (/opt/harness, 2 CPU / 4 GB RAM, RO root)", fontsize=8.5, fontweight="bold", color="#334155")

  # Top row: serve -> harness -> tools  <-->  TASK CONTAINER
  _box(ax, 0.052, 0.54, 0.165, 0.18, "serve.py\n+ taskbridge.py", "WebSocket JSON\n0.0.0.0:$PORT", "#0F172A", "#0F172A", fs=9.2)
  _box(ax, 0.275, 0.54, 0.185, 0.18, "harness.py\n(5-Phase Loop)", "Recon -> Contract ->\nExecute -> Audit -> Pack", "#1E3A8A", "#1D4ED8", fs=9.2)
  _box(ax, 0.515, 0.54, 0.172, 0.18, "tools.py\n+ MCP Relay", "bash/read/write/edit\nglob/grep/pdf · spill log", "#334155", "#475569", fs=9.0)

  # Bottom row: context/budget, verifier, llm_client/telemetry  <-->  EGRESS PROXY
  _box(ax, 0.052, 0.22, 0.175, 0.18, "context.py\n+ budget.py", "Append-only KV prefix\nStall guard · Effort tier", "#312E81", "#4F46E5", fs=9.0)
  _box(ax, 0.275, 0.22, 0.185, 0.18, "verifier.py\n(G=1 Hard Gates)", "1. 0-token preflight\n2. Bounded LLM review", "#065F46", "#059669", fs=9.0)
  _box(ax, 0.515, 0.22, 0.172, 0.18, "llm_client.py\n+ telemetry.py", "Streaming SSE · Caching\nLLM vs tool counts", "#7C2D12", "#EA580C", fs=9.0)

  # External boxes (right column, directly aligned with tools & llm_client!)
  _box(ax, 0.765, 0.54, 0.20, 0.18, "TASK CONTAINER\n(No Network)", "/app & /filesystem\nCAD · PDF · XLSX · IFC\nLocal MCP Servers", "#1E293B", "#0284C7", fs=9.0)
  _box(ax, 0.765, 0.22, 0.20, 0.18, "EGRESS PROXY\n→ Model API", "Only declared\ngoogle-cloud/<id>\nNo hosted tools", "#1E293B", "#D97706", fs=9.0)

  # Clean non-crossing arrows
  a_std = dict(arrowstyle="-|>", lw=1.6, color="#334155", mutation_scale=13)
  a_bi = dict(arrowstyle="<->", lw=1.6, mutation_scale=12)
  # Horizontal top row
  ax.annotate("", xy=(0.265, 0.63), xytext=(0.227, 0.63), arrowprops=a_std)
  ax.annotate("", xy=(0.505, 0.63), xytext=(0.470, 0.63), arrowprops={**a_bi, "color": "#475569"})
  ax.annotate("", xy=(0.755, 0.63), xytext=(0.697, 0.63), arrowprops={**a_bi, "color": "#0284C7"})
  # Horizontal bottom-right
  ax.annotate("", xy=(0.755, 0.31), xytext=(0.697, 0.31), arrowprops={**a_bi, "color": "#D97706"})
  # Vertical / diagonal harness <-> bottom row
  ax.annotate("", xy=(0.155, 0.412), xytext=(0.305, 0.530), arrowprops={**a_bi, "color": "#4F46E5", "lw": 1.4})
  ax.annotate("", xy=(0.352, 0.412), xytext=(0.352, 0.530), arrowprops={**a_bi, "color": "#059669", "lw": 1.6})
  ax.annotate("", xy=(0.585, 0.412), xytext=(0.425, 0.530), arrowprops={**a_bi, "color": "#EA580C", "lw": 1.4})
  # Clean REPAIR callout placed beside verifier arrow (no overlap!)
  ax.text(0.362, 0.471, "REPAIR\n(≤2 rounds)", ha="left", va="center",
          fontsize=7.6, fontweight="bold", color="#059669",
          bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#059669", lw=0.8), zorder=5)

  ax.text(0.5, 0.085,
          "Zero internet inside task container  ·  Zero hardcoded task IDs  ·  Scratch state isolated in /tmp/ple_state/ (never inside deliverables)",
          ha="center", va="center", fontsize=8.8, color="#475569")
  fig.tight_layout(pad=0.6)
  fig.savefig(out_path, dpi=180, facecolor="#FFFFFF")
  plt.close(fig)


def make_fig2_score_vs_cost(out_path: pathlib.Path, results_json: pathlib.Path | None) -> None:
  fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=180)
  ax.set_facecolor("#FFFFFF")
  ax.grid(True, axis="x", linestyle="--", color=PALETTE["grid"], zorder=0)

  if results_json and results_json.is_file():
    pts = json.loads(results_json.read_text(encoding="utf-8"))
    for row in pts:
      ax.scatter(row["cost_usd"], row["score"], s=110, zorder=4, label=row["label"])
      ax.annotate(row["label"], (row["cost_usd"], row["score"]), xytext=(6, 6),
                  textcoords="offset points", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("Mean Cost per Task (USD, log scale)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Dev-Set Mean Score (29 Tasks)", fontsize=10.5, fontweight="bold")
    ax.set_title("Figure 2 · Score vs. Cost Pareto Curve (Measured Dev Runs)", fontsize=12.5, fontweight="bold")
  else:
    # Verified public harness sensitivity across 7 harnesses (ple-bench.com/leaderboard).
    labels = [r[0] for r in PUBLIC_LEADERBOARD_RANGES][::-1]
    lows = [r[1] for r in PUBLIC_LEADERBOARD_RANGES][::-1]
    highs = [r[2] for r in PUBLIC_LEADERBOARD_RANGES][::-1]
    natives = [r[3] for r in PUBLIC_LEADERBOARD_RANGES][::-1]
    best_h = [r[4] for r in PUBLIC_LEADERBOARD_RANGES][::-1]
    ys = range(len(labels))
    for i, (lo, hi, nat, bh) in enumerate(zip(lows, highs, natives, best_h)):
      ax.plot([lo, hi], [i, i], lw=5, color="#93C5FD", solid_capstyle="round", zorder=2)
      ax.scatter([lo], [i], s=70, color="#64748B", zorder=3, label="Weakest of 7 harnesses" if i == 0 else None)
      ax.scatter([hi], [i], s=95, color="#059669", zorder=4, label="Best of 7 harnesses" if i == 0 else None)
      ax.scatter([nat], [i], s=60, marker="D", color="#EA580C", zorder=5, label="Native harness" if i == 0 else None)
      ax.text(hi + 0.008, i, f"{hi:.3f} ({bh})  Δ={hi-lo:.3f}", va="center", fontsize=8.4, color=PALETTE["ink"])
    ax.set_yticks(list(ys))
    ax.set_yticklabels(labels, fontsize=9.8, fontweight="bold")
    ax.set_xlim(0.18, 0.67)
    ax.set_xlabel("Mean Score on 56 Hidden Test Tasks (3 runs/pair)", fontsize=10.5, fontweight="bold")
    ax.set_title("Figure 2 (Reference) · Published Harness Sensitivity Across Sponsored Models\nReplace with measured Score-vs-Cost plot via --results-json after live dev eval",
                 fontsize=11.3, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.6)

  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  fig.tight_layout()
  fig.savefig(out_path, dpi=180, facecolor="#FFFFFF")
  plt.close(fig)


def make_fig3_failure_and_shift(out_path: pathlib.Path, summary_json: pathlib.Path | None) -> None:
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2), dpi=180)
  fig.patch.set_facecolor("#FFFFFF")

  if summary_json and summary_json.is_file():
    s = json.loads(summary_json.read_text(encoding="utf-8"))
    cats = s.get("categories") or {}
    names = list(cats.keys())
    vals = [cats[k] for k in names]
    ax1.barh(names, vals, color="#0284C7", zorder=3)
    ax1.grid(axis="x", linestyle="--", color=PALETTE["grid"], zorder=0)
    ax1.set_title(f"Dev-29 Failure Breakdown (mean={s.get('mean_reward')})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of Tasks")
  else:
    # Verified public starter buckets from Kaggle public baseline analysis (29 dev tasks).
    buckets = ["0.0 (no credit)", "(0, 0.4) G=0 cliff", "[0.4, 0.7) mid", "[0.7, 0.8)", "[0.8, 1.0] high"]
    counts = [4, 9, 9, 0, 7]
    colors = ["#E11D48", "#F59E0B", "#3B82F6", "#CBD5E1", "#10B981"]
    bars = ax1.barh(buckets, counts, color=colors, zorder=3)
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle="--", color=PALETTE["grid"], zorder=0)
    for b, c in zip(bars, counts):
      ax1.text(c + 0.25, b.get_y() + b.get_height() / 2, f"{c} ({c/29*100:.1f}%)", va="center", fontsize=8.8)
    ax1.set_xlim(0, 13.0)
    ax1.set_xlabel("Dev Tasks (n = 29)", fontsize=10, fontweight="bold")
    ax1.set_title("Official Pi Starter Dev-29 Buckets (mean 0.491)\nReference — replace after VeriGate live run", fontsize=10.2, fontweight="bold")

  # Panel 2: Verified dev-29 -> hidden-56 discipline covariate shift.
  discs = [d[0] for d in DISCIPLINE_SHIFT]
  dev_pct = [d[1] for d in DISCIPLINE_SHIFT]
  hid_pct = [d[2] for d in DISCIPLINE_SHIFT]
  x = list(range(len(discs)))
  w = 0.36
  ax2.bar([i - w / 2 for i in x], dev_pct, width=w, color="#64748B", label="Dev (29 tasks)", zorder=3)
  ax2.bar([i + w / 2 for i in x], hid_pct, width=w, color="#0284C7", label="Hidden (56 tasks)", zorder=3)
  ax2.grid(axis="y", linestyle="--", color=PALETTE["grid"], zorder=0)
  for i, (dv, hv) in enumerate(zip(dev_pct, hid_pct)):
    ax2.text(i - w / 2, dv + 1.0, f"{dv:.1f}%", ha="center", fontsize=7.8)
    ax2.text(i + w / 2, hv + 1.0, f"{hv:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#0369A1")
  ax2.set_xticks(x)
  ax2.set_xticklabels(discs, fontsize=9.8, fontweight="bold")
  ax2.set_ylim(0, 50)
  ax2.set_ylabel("Share of Benchmark (%)", fontsize=10, fontweight="bold")
  ax2.set_title("Figure 3 · Discipline Shift (M+E: 55.2% Dev → 73.2% Hidden)", fontsize=10.5, fontweight="bold")
  ax2.legend(frameon=True, fontsize=8.8)

  for ax in (ax1, ax2):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
  fig.tight_layout(pad=1.2)
  fig.savefig(out_path, dpi=180, facecolor="#FFFFFF")
  plt.close(fig)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("figures"))
  ap.add_argument("--results-json", type=pathlib.Path, default=None)
  ap.add_argument("--summary-json", type=pathlib.Path, default=None)
  args = ap.parse_args()
  args.out_dir.mkdir(parents=True, exist_ok=True)
  make_cover(args.out_dir / "cover_image.png")
  make_fig1_architecture(args.out_dir / "fig1_architecture.png")
  make_fig2_score_vs_cost(args.out_dir / "fig2_score_vs_cost.png", args.results_json)
  make_fig3_failure_and_shift(args.out_dir / "fig3_failure_breakdown.png", args.summary_json)
  print("Generated 4 figures in", args.out_dir)


if __name__ == "__main__":
  main()
