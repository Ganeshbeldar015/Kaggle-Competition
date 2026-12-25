# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Model-aware reasoning effort clamping, phase routing, and budget guards."""

from __future__ import annotations

import dataclasses

# Exact allowlists from google-research/ple docs/models.md.
# Gemini 4 Neon/Hydrogen accept low..xhigh; Argon/Carbon accept low..high;
# Helium accepts minimal..xhigh; Claude/GLM/GPT-6/DeepSeek-V4 accept max.
EFFORT_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max")


def allowed_efforts(model: str) -> tuple[str, ...]:
  low = model.lower()
  if "gemini-helium" in low:
    return ("minimal", "low", "medium", "high", "xhigh")
  if "gemini-4-neon" in low or "gemini-4-hydrogen" in low:
    return ("low", "medium", "high", "xhigh")
  if (
      "gemini-4-argon" in low
      or "gemini-4-carbon" in low
      or "gemini-3" in low
      or "gemini-" in low
  ):
    return ("low", "medium", "high")
  if any(m in low for m in ("claude", "glm", "gpt-6", "deepseek-v4")):
    return ("low", "medium", "high", "max")
  return ("low", "medium", "high")


def clamp_effort(model: str, requested: str | None) -> str:
  allowed = allowed_efforts(model)
  if not requested:
    return allowed[-1]
  req = requested.strip().lower()
  if req in allowed:
    return req
  req_idx = EFFORT_ORDER.index(req) if req in EFFORT_ORDER else 3
  # Pick highest allowed effort <= requested, else lowest allowed.
  lower = [e for e in allowed if EFFORT_ORDER.index(e) <= req_idx]
  return lower[-1] if lower else allowed[0]


def effort_for_phase(
    model: str, ceiling: str, policy: str, phase: str, pareto_enabled: bool
) -> str:
  cap = clamp_effort(model, ceiling)
  if not pareto_enabled or policy != "tiered":
    return cap
  if phase in ("recon", "packaging", "finish", "compact"):
    return clamp_effort(model, "medium")
  if phase in ("solve", "plan", "verify", "repair"):
    return cap
  return cap


@dataclasses.dataclass
class BudgetGuard:
  """Tracks hard time, LLM-call, and total-token limits per task."""

  finish_margin_sec: int
  verify_reserve_sec: int
  max_llm_calls: int
  max_total_tokens: int
  _task_margin: float | None = None

  def configure_task(self, initial_time_left_sec: float | None) -> float:
    """Locks the wrap-up margin once at task start (never shrinks with time_left)."""
    if initial_time_left_sec is None:
      self._task_margin = float(self.finish_margin_sec)
    else:
      self._task_margin = min(
          float(self.finish_margin_sec), max(initial_time_left_sec, 0.0) / 4.0
      )
    return self._task_margin

  def finish_margin(self, time_left_sec: float | None) -> float:
    if self._task_margin is not None:
      return self._task_margin
    if time_left_sec is None:
      return float(self.finish_margin_sec)
    return float(self.finish_margin_sec)

  def exec_timeout(
      self, requested: int, container_cap: int, time_left_sec: float | None
  ) -> int:
    cap = max(1, int(container_cap))
    if time_left_sec is not None:
      margin = self.finish_margin(time_left_sec)
      cap = min(cap, max(1, int(time_left_sec - margin)))
    try:
      req = int(requested)
    except (TypeError, ValueError):
      req = 120
    return max(1, min(req if req > 0 else 120, cap))

  def should_stop(
      self, time_left_sec: float | None, llm_calls: int, total_tokens: int
  ) -> str | None:
    if time_left_sec is not None and time_left_sec < self.finish_margin(
        time_left_sec
    ):
      return "Time is almost up."
    if self.max_llm_calls > 0 and llm_calls >= self.max_llm_calls:
      return (
          f"Reached LLM call budget ({llm_calls}/{self.max_llm_calls})."
      )
    if self.max_total_tokens > 0 and total_tokens >= self.max_total_tokens:
      return (
          f"Reached token budget ({total_tokens:,}/{self.max_total_tokens:,})."
      )
    return None

  def can_run_llm_verifier(
      self, time_left_sec: float | None, llm_calls: int, total_tokens: int
  ) -> bool:
    if time_left_sec is not None and time_left_sec < self.verify_reserve_sec:
      return False
    if self.max_llm_calls > 0 and llm_calls >= self.max_llm_calls - 3:
      return False
    if (
        self.max_total_tokens > 0
        and total_tokens >= int(self.max_total_tokens * 0.92)
    ):
      return False
    return True
