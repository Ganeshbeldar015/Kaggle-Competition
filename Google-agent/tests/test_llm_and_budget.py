# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Offline unit tests for budget, effort clamping, and LLM request guards."""

from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from ple_agent.budget import BudgetGuard, clamp_effort, effort_for_phase
from ple_agent.llm_client import (
    LLMClient,
    marked_for_cache,
    merge_extra,
    parse_tool_arguments,
    sanitize_chat_kwargs,
)


class TestBudgetAndGuards(unittest.TestCase):

  def test_model_effort_allowlists(self):
    self.assertEqual(clamp_effort("gemini-4-neon", "xhigh"), "xhigh")
    self.assertEqual(clamp_effort("gemini-4-neon", "max"), "xhigh")
    self.assertEqual(clamp_effort("gemini-4-hydrogen", "max"), "xhigh")
    self.assertEqual(clamp_effort("gemini-helium", "minimal"), "minimal")
    self.assertEqual(clamp_effort("gemini-4-argon", "xhigh"), "high")
    self.assertEqual(clamp_effort("gemini-4-carbon", "max"), "high")
    self.assertEqual(clamp_effort("claude-opus-5-5", "max"), "max")
    self.assertEqual(clamp_effort("gpt-oss-120b", "xhigh"), "high")

  def test_tiered_effort_routing(self):
    self.assertEqual(
        effort_for_phase("gemini-4-neon", "xhigh", "tiered", "recon", True),
        "medium",
    )
    self.assertEqual(
        effort_for_phase("gemini-4-neon", "xhigh", "tiered", "solve", True),
        "xhigh",
    )
    self.assertEqual(
        effort_for_phase("gemini-4-neon", "xhigh", "tiered", "verify", True),
        "xhigh",
    )
    self.assertEqual(
        effort_for_phase("gemini-4-neon", "xhigh", "fixed", "recon", True),
        "xhigh",
    )
    self.assertEqual(
        effort_for_phase("gemini-4-neon", "xhigh", "tiered", "recon", False),
        "xhigh",
    )

  def test_budget_guard_limits(self):
    g = BudgetGuard(240, 900, max_llm_calls=50, max_total_tokens=100_000)
    self.assertEqual(g.configure_task(21_600), 240.0)
    self.assertIsNotNone(g.should_stop(100, 5, 1000))
    self.assertIsNotNone(g.should_stop(5000, 50, 1000))
    self.assertIsNotNone(g.should_stop(5000, 5, 100_000))
    self.assertIsNone(g.should_stop(5000, 10, 50_000))
    self.assertFalse(g.can_run_llm_verifier(600, 10, 10_000))
    self.assertTrue(g.can_run_llm_verifier(1800, 10, 10_000))
    self.assertEqual(g.exec_timeout(600, 600, 300), 60)

    short = BudgetGuard(240, 900, max_llm_calls=50, max_total_tokens=100_000)
    self.assertEqual(short.configure_task(120), 30.0)
    self.assertIsNotNone(short.should_stop(20, 1, 100))
    self.assertIsNone(short.should_stop(60, 1, 100))

  def test_claude_and_gemini_forbidden_params_absent(self):
    kw_c = sanitize_chat_kwargs(
        "claude-opus-5-5", "max", "required", "max_completion_tokens", 32000
    )
    self.assertEqual(kw_c["tool_choice"], "auto")
    for banned in ("temperature", "top_p", "top_k", "budget_tokens", "thinking", "web_search_options"):
      self.assertNotIn(banned, kw_c)

    kw_g = sanitize_chat_kwargs(
        "gemini-4-neon", "max", "auto", "max_completion_tokens", 32000
    )
    self.assertEqual(kw_g["reasoning_effort"], "xhigh")
    self.assertNotIn("thinkingBudget", kw_g)
    self.assertNotIn("web_search_options", kw_g)

  def test_cache_markers_claude_only(self):
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old"},
        {"role": "user", "content": "new"},
    ]
    g_out = marked_for_cache("gemini-4-neon", msgs)
    self.assertIsInstance(g_out[0]["content"], str)
    c_out = marked_for_cache("claude-opus-5-5", msgs)
    self.assertEqual(c_out[0]["content"][0]["cache_control"], {"type": "ephemeral"})
    self.assertIsInstance(c_out[1]["content"], str)
    self.assertEqual(c_out[2]["content"][0]["cache_control"], {"type": "ephemeral"})

  def test_thinking_blocks_and_extra_merge(self):
    merged = merge_extra(
        {"thinking_blocks": [{"type": "thinking", "thinking": "a"}]},
        {"thinking_blocks": [{"type": "thinking", "thinking": "b", "signature": "sig1"}]},
    )
    self.assertEqual(len(merged["thinking_blocks"]), 1)
    self.assertEqual(merged["thinking_blocks"][0]["thinking"], "ab")
    self.assertEqual(merged["thinking_blocks"][0]["signature"], "sig1")

  def test_adapt_400_and_parse_args(self):
    cli = LLMClient("gpt-oss-120b", None, "none")
    self.assertTrue(cli.adapt_400("unsupported parameter: max_completion_tokens"))
    self.assertEqual(cli.token_limit, "max_tokens")
    self.assertTrue(cli.adapt_400("max_tokens must be at most 8192"))
    self.assertEqual(cli.output_ceiling, 8192)
    self.assertTrue(cli.adapt_400("unknown field reasoning_effort"))
    self.assertFalse(cli.effort_enabled)

    bad = {"arguments": "{not json"}
    err = parse_tool_arguments(bad)
    self.assertIsInstance(err, str)
    self.assertEqual(bad["arguments"], "{}")


if __name__ == "__main__":
  unittest.main()
