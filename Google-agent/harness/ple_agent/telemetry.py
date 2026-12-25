# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Separate LLM-call vs tool-call telemetry, KV-cache tracking, and cost est."""

from __future__ import annotations

import dataclasses
import time
from typing import Any

# Indicative USD per 1M tokens for offline planning estimates ONLY.
# Marked explicitly as estimate_only in exported telemetry; never authoritative.
EST_PRICE_PER_1M: dict[str, tuple[float, float, float]] = {
    # (input_usd, cached_input_usd, output_usd)
    "claude-opus-5-5": (5.0, 0.5, 25.0),
    "gemini-4-neon": (2.5, 0.25, 15.0),
    "gemini-4-carbon": (2.0, 0.20, 12.0),
    "gemini-4-hydrogen": (1.0, 0.10, 6.0),
    "gemini-4-argon": (1.25, 0.125, 8.0),
    "gemini-helium": (2.0, 0.20, 12.0),
    "gemini-3.8-flash": (0.30, 0.03, 1.50),
    "gemini-3.1-pro-preview": (1.25, 0.125, 10.0),
    "gpt-oss-120b": (0.15, 0.075, 0.60),
    "glm-5.2": (0.50, 0.10, 2.00),
    "gemma-4-26b": (0.10, 0.05, 0.30),
    "llama-4-maverick": (0.20, 0.10, 0.60),
}


def estimate_cost_usd(
    model: str, prompt_tokens: int, cached_tokens: int, completion_tokens: int
) -> float | None:
  low = model.lower()
  prices = None
  for key, val in EST_PRICE_PER_1M.items():
    if key in low:
      prices = val
      break
  if prices is None:
    return None
  p_in, p_cache, p_out = prices
  uncached = max(0, prompt_tokens - cached_tokens)
  return (
      uncached * p_in + cached_tokens * p_cache + completion_tokens * p_out
  ) / 1_000_000.0


@dataclasses.dataclass
class Telemetry:
  """Tracks LLM calls separately from tool RPCs (fixes Harbor blind spot)."""

  model: str
  started_at: float = dataclasses.field(default_factory=time.monotonic)
  llm_calls: int = 0
  tool_calls: int = 0
  prompt_tokens: int = 0
  cached_tokens: int = 0
  completion_tokens: int = 0
  compactions: int = 0
  preflight_runs: int = 0
  preflight_blocks: int = 0
  verifier_runs: int = 0
  repair_rounds: int = 0
  stall_pivots: int = 0
  effort_counts: dict[str, int] = dataclasses.field(default_factory=dict)
  phase_calls: dict[str, int] = dataclasses.field(default_factory=dict)
  phase_tokens: dict[str, int] = dataclasses.field(default_factory=dict)

  @property
  def total_tokens(self) -> int:
    return self.prompt_tokens + self.completion_tokens

  @property
  def cache_hit_rate(self) -> float:
    return (
        self.cached_tokens / self.prompt_tokens
        if self.prompt_tokens > 0
        else 0.0
    )

  def record_llm(
      self,
      phase: str,
      effort: str,
      prompt: int,
      completion: int,
      cached: int,
  ) -> None:
    self.llm_calls += 1
    self.prompt_tokens += max(0, int(prompt))
    self.cached_tokens += max(0, int(cached))
    self.completion_tokens += max(0, int(completion))
    if effort:
      self.effort_counts[effort] = self.effort_counts.get(effort, 0) + 1
    self.phase_calls[phase] = self.phase_calls.get(phase, 0) + 1
    self.phase_tokens[phase] = (
        self.phase_tokens.get(phase, 0) + max(0, prompt) + max(0, completion)
    )

  def record_tool(self) -> None:
    self.tool_calls += 1

  def snapshot(self) -> dict[str, Any]:
    est = estimate_cost_usd(
        self.model, self.prompt_tokens, self.cached_tokens, self.completion_tokens
    )
    return {
        "model": self.model,
        "runtime_sec": round(time.monotonic() - self.started_at, 2),
        "llm_calls": self.llm_calls,
        "tool_calls": self.tool_calls,
        "prompt_tokens": self.prompt_tokens,
        "cached_tokens": self.cached_tokens,
        "cache_hit_rate": round(self.cache_hit_rate, 4),
        "completion_tokens": self.completion_tokens,
        "total_tokens": self.total_tokens,
        "estimated_cost_usd": round(est, 4) if est is not None else None,
        "cost_is_estimate_only": True,
        "compactions": self.compactions,
        "preflight_runs": self.preflight_runs,
        "preflight_blocks": self.preflight_blocks,
        "verifier_runs": self.verifier_runs,
        "repair_rounds": self.repair_rounds,
        "stall_pivots": self.stall_pivots,
        "effort_counts": dict(self.effort_counts),
        "phase_calls": dict(self.phase_calls),
        "phase_tokens": dict(self.phase_tokens),
    }
