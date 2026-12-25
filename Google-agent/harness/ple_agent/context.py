# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Context management: append-only KV-cache prefix invariant & stall guard."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .prompts import SUMMARY_PROMPT


def clip_middle(text: str, limit: int) -> str:
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  tail = max(0, limit - head)
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut ...]\n"
      f"{text[-tail:] if tail else ''}"
  )


def estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
  """Approximates tokens at ~4 JSON chars/token (skipping Responses blobs)."""
  total = 0
  for msg in messages:
    clean = {k: v for k, v in msg.items() if k != "output_items"}
    total += len(json.dumps(clean, ensure_ascii=False))
  return total // 4


def unread_tool_messages(
    messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
  last_assistant = max(
      (i for i, m in enumerate(messages) if m.get("role") == "assistant"),
      default=0,
  )
  return [m for m in messages[last_assistant:] if m.get("role") == "tool"]


def prune_old_tool_results(
    messages: list[dict[str, Any]],
    keep_recent: int,
    force: bool,
    target_tokens: int | None,
    current_tokens: int,
) -> tuple[int, int]:
  """Legacy in-place pruning (only used when COMPACT_STRATEGY=in_place_prune)."""
  unread_ids = {id(m) for m in unread_tool_messages(messages)}
  results = [(i, m) for i, m in enumerate(messages) if m.get("role") == "tool"]
  candidates = results if force else results[:-keep_recent]
  cut_count = 0
  size = current_tokens
  for _, m in candidates:
    if force and target_tokens is not None and size <= target_tokens:
      break
    content = m.get("content", "")
    if len(content) > 600 and id(m) not in unread_ids:
      size -= (len(content) - 400) // 4
      m["content"] = (
          content[:400]
          + "\n[... removed to save context; run the tool again if needed ...]"
      )
      cut_count += 1
  return cut_count, size


def cut_index_for_summary(messages: list[dict[str, Any]], keep_tail: int = 6) -> int | None:
  """Picks a safe boundary before `keep_tail` without orphaning tool results."""
  cut = len(messages) - keep_tail
  while cut > 3 and messages[cut].get("role") == "tool":
    cut -= 1
  return cut if cut >= 10 else None


def replace_with_summary(
    messages: list[dict[str, Any]], cut: int, summary_text: str
) -> list[dict[str, Any]]:
  """Replaces messages[2:cut] with structured notes, keeping system/task & tail."""
  return (
      messages[:2]
      + [{
          "role": "user",
          "content": (
              "Your engineering notes on the work so far (earlier turns were "
              "compacted to keep context sharp):\n"
              + summary_text
          ),
      }]
      + messages[cut:]
  )


def summary_request_messages(
    messages: list[dict[str, Any]], cut: int
) -> list[dict[str, Any]]:
  return messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}]


def cut_unread_results(
    messages: list[dict[str, Any]],
    unread_keep: int,
    compact_at_tokens: int | None,
    context_window: int | None,
) -> bool:
  unread = [
      m
      for m in unread_tool_messages(messages)
      if len(m.get("content", "")) > 2 * unread_keep
  ]
  if not unread:
    return False
  share = None
  if context_window and compact_at_tokens is not None:
    unread_tokens = sum(len(m["content"]) for m in unread) // 4
    rest = estimate_prompt_tokens(messages) - unread_tokens
    share = max(unread_keep, (compact_at_tokens - rest) * 4 // len(unread))
  for m in unread:
    size = len(m["content"])
    keep = size // 2 if share is None or share >= size - 100 else share
    m["content"] = clip_middle(m["content"], max(unread_keep, keep))
  return True


class StallGuard:
  """Detects repetitive failing or unchanged tool calls and triggers a pivot."""

  def __init__(self, fail_threshold: int = 3, repeat_threshold: int = 4):
    self.fail_threshold = fail_threshold
    self.repeat_threshold = repeat_threshold
    self._last_sig: str = ""
    self._streak: int = 0

  @staticmethod
  def _is_error_output(name: str, output: str) -> bool:
    low = output.lstrip()[:240].lower()
    if low.startswith("error:"):
      return True
    if name == "bash" and low.startswith("exit code ") and not low.startswith("exit code 0"):
      return True
    return False

  @staticmethod
  def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:16]

  def observe(self, name: str, args: dict[str, Any], output: str) -> str | None:
    canonical = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    is_err = self._is_error_output(name, output)
    sig = f"{name}|{self._digest(canonical)}|{int(is_err)}|{self._digest(output[:600])}"
    if sig == self._last_sig:
      self._streak += 1
    else:
      self._last_sig = sig
      self._streak = 1

    threshold = self.fail_threshold if is_err else self.repeat_threshold
    if self._streak >= threshold:
      count = self._streak
      self._streak = 0  # Reset after nudging to avoid nagging every turn.
      kind = "failing" if is_err else "unchanged"
      return (
          f"\n[STALL GUARD: '{name}' returned {count} consecutive {kind} "
          "results with identical inputs. Do NOT repeat the exact same call. "
          "Inspect the error/file path/units, try an alternative method, or "
          "check saved logs in /tmp/ple_state/.]"
      )
    return None
