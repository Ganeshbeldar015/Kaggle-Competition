# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Runtime configuration and ablation feature flags loaded from env."""

from __future__ import annotations

import dataclasses
import os


def _flag(name: str, default: bool = True) -> bool:
  raw = os.environ.get(name)
  if raw is None or raw == "":
    return default
  return raw.strip().lower() not in {"0", "false", "no", "off"}


def _int(name: str, default: int, minimum: int = 0) -> int:
  raw = os.environ.get(name)
  if raw is None or raw == "":
    return default
  try:
    return max(minimum, int(raw.strip()))
  except ValueError:
    return default


@dataclasses.dataclass(frozen=True)
class Config:
  """All harness knobs, enabling clean single-flag A/B ablations."""

  model: str
  base_url: str | None
  api_key: str
  enable_structured_phases: bool
  enable_smart_tools: bool
  enable_hard_gate_audit: bool
  enable_llm_verifier: bool
  enable_pareto_controls: bool
  reasoning_effort: str
  effort_policy: str  # "tiered" | "fixed"
  compact_strategy: str  # "append_only" | "in_place_prune"
  compact_at_tokens: int
  max_output_tokens: int
  tool_result_chars: int
  keep_recent_results: int
  max_repair_rounds: int
  max_llm_calls: int
  max_total_tokens: int
  finish_margin_sec: int
  verify_reserve_sec: int
  direct_mcp_chars: int = 40_000
  max_tools: int = 128
  unread_keep: int = 600
  context_margin: int = 1024
  min_output: int = 1024
  request_timeout_sec: int = 900
  state_dir: str = "/tmp/ple_state"

  @classmethod
  def from_env(cls) -> Config:
    model = os.environ.get("MODEL_NAME", "")
    low = model.lower()
    default_effort = (
        "max"
        if any(m in low for m in ("claude", "glm", "gpt-6", "deepseek-v4"))
        else "high"
    )
    effort_policy = os.environ.get("EFFORT_POLICY", "tiered").strip().lower()
    if effort_policy not in ("tiered", "fixed"):
      effort_policy = "tiered"
    compact_strategy = (
        os.environ.get("COMPACT_STRATEGY", "append_only").strip().lower()
    )
    if compact_strategy not in ("append_only", "in_place_prune"):
      compact_strategy = "append_only"
    return cls(
        model=model,
        base_url=os.environ.get("MODEL_BASE_URL") or None,
        api_key=os.environ.get("MODEL_API_KEY") or "none",
        enable_structured_phases=_flag("ENABLE_STRUCTURED_PHASES", True),
        enable_smart_tools=_flag("ENABLE_SMART_TOOLS", True),
        enable_hard_gate_audit=_flag("ENABLE_HARD_GATE_AUDIT", True),
        enable_llm_verifier=_flag("ENABLE_LLM_VERIFIER", True),
        enable_pareto_controls=_flag("ENABLE_PARETO_CONTROLS", True),
        reasoning_effort=(
            os.environ.get("REASONING_EFFORT", "").strip().lower()
            or default_effort
        ),
        effort_policy=effort_policy,
        compact_strategy=compact_strategy,
        compact_at_tokens=_int("COMPACT_AT_TOKENS", 150_000, 16_000),
        max_output_tokens=_int("MAX_OUTPUT_TOKENS", 32_000, 1024),
        tool_result_chars=_int("TOOL_RESULT_CHARS", 18_000, 2000),
        keep_recent_results=_int("KEEP_RECENT_RESULTS", 10, 2),
        max_repair_rounds=_int("MAX_REPAIR_ROUNDS", 2, 0),
        max_llm_calls=_int("MAX_LLM_CALLS", 220, 10),
        max_total_tokens=_int("MAX_TOTAL_TOKENS", 18_000_000, 50_000),
        finish_margin_sec=_int("FINISH_MARGIN_SEC", 240, 15),
        verify_reserve_sec=_int("VERIFY_RESERVE_SEC", 900, 30),
    )
