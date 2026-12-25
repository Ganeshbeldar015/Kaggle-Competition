# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""VeriGate-PLE orchestrator: phased loop, zero-token gate, prefix-safe context."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import openai
import taskbridge

from ple_agent.budget import BudgetGuard, effort_for_phase
from ple_agent.config import Config
from ple_agent.context import (
    StallGuard,
    cut_index_for_summary,
    cut_unread_results,
    estimate_prompt_tokens,
    prune_old_tool_results,
    replace_with_summary,
    summary_request_messages,
)
from ple_agent.llm_client import (
    CONTEXT_FULL,
    RETRY_WAITS,
    CutOff,
    LLMClient,
    OutOfTime,
    Reply,
    StreamBadRequest,
    StreamCut,
    parse_tool_arguments,
    usage_tuple,
    visible_text,
)
from ple_agent.prompts import BASE_SYSTEM, PHASED_SYSTEM
from ple_agent.telemetry import Telemetry
from ple_agent.tools import Toolbox
from ple_agent.verifier import (
    build_verifier_messages,
    format_preflight_feedback,
    parse_verifier_verdict,
    run_preflight,
)


class VeriGateAgent:
  """Drives one PLE task over `taskbridge.Session`."""

  def __init__(
      self,
      session: taskbridge.Session,
      cfg: Config | None = None,
      llm_client: Any = None,
  ):
    self.session = session
    self.cfg = cfg or Config.from_env()
    self.budget = BudgetGuard(
        finish_margin_sec=self.cfg.finish_margin_sec,
        verify_reserve_sec=self.cfg.verify_reserve_sec,
        max_llm_calls=self.cfg.max_llm_calls,
        max_total_tokens=self.cfg.max_total_tokens,
    )
    self.llm = LLMClient(
        model=self.cfg.model,
        base_url=self.cfg.base_url,
        api_key=self.cfg.api_key,
        timeout_sec=self.cfg.request_timeout_sec,
        max_output_tokens=self.cfg.max_output_tokens,
        min_output=self.cfg.min_output,
        context_margin=self.cfg.context_margin,
        client=llm_client,
    )
    self.toolbox = Toolbox(session, self.cfg, self.budget)
    self.telemetry = Telemetry(model=self.cfg.model)
    self.stall = StallGuard()
    self.messages: list[dict[str, Any]] = []
    self.phase = "recon"
    self.repair_rounds = 0
    self.preflight_done_clean = False
    self.verifier_done = False

  def _compact_threshold(self) -> int:
    win = self.llm.context_window
    if not win:
      return self.cfg.compact_at_tokens
    room = min(self.llm.output_ceiling, win // 2)
    return max(
        win // 4,
        min(self.cfg.compact_at_tokens, win - room - self.cfg.context_margin),
    )

  def _system_prompt(self, mcp_section: str, left: float | None) -> str:
    minutes = int(left / 60) if left else "unlimited"
    if not self.cfg.enable_structured_phases:
      return BASE_SYSTEM.format(
          workdir=self.session.workdir, mcp=mcp_section, minutes=minutes
      )
    extra = (
        ", glob_files, grep_text, inspect_pdf"
        if self.cfg.enable_smart_tools
        else ""
    )
    return PHASED_SYSTEM.format(
        workdir=self.session.workdir,
        extra_tools=extra,
        mcp=mcp_section,
        state_dir=self.cfg.state_dir,
        minutes=minutes,
    )

  def _active_effort(self, phase: str) -> str:
    return effort_for_phase(
        self.cfg.model,
        self.cfg.reasoning_effort,
        self.cfg.effort_policy,
        phase,
        self.cfg.enable_pareto_controls,
    )

  async def _record(self, reply: Reply, phase: str, effort: str) -> None:
    if reply.usage is None:
      self.llm.prompt_tokens = estimate_prompt_tokens(self.messages)
      self.telemetry.record_llm(phase, effort, self.llm.prompt_tokens, 0, 0)
      return
    prompt, completion, cached = usage_tuple(reply.usage)
    self.llm.prompt_tokens = prompt
    self.telemetry.record_llm(phase, effort, prompt, completion, cached)
    await self.session.usage(self.cfg.model, prompt, completion, cached)

  async def _complete(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]] | None,
      tool_choice: str,
      phase: str,
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    left = self.session.time_left()
    margin = self.budget.finish_margin(left) if reserve is None else reserve
    effort = self._active_effort(phase)
    waits = iter(RETRY_WAITS)
    while True:
      now_left = self.session.time_left()
      tout = None if now_left is None else max(1.0, now_left - margin)
      try:
        reply = await self.llm.stream(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            effort=effort,
            timeout_sec=tout,
            msg_count=len(messages),
            on_partial=(
                (lambda t: setattr(self.session, "final_message", t or self.session.final_message))
                if head is not None
                else None
            ),
        )
        if reply.finish is None:
          raise StreamCut("stream ended without finish_reason")
        await self._record(reply, phase, effort)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and await self._remedy(str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self._remedy(str(exc)):
          continue
        raise
      except (openai.APIError, StreamCut) as exc:
        failure = exc

      wait = next(waits, None)
      if wait is None:
        raise failure
      now_left = self.session.time_left()
      if now_left is not None and now_left - wait < margin:
        await self.session.log(
            f"model error ({str(failure)[:260]}); no time left for {wait}s retry"
        )
        raise OutOfTime(str(failure)[:260]) from failure
      await self.session.log(
          f"model error ({str(failure)[:260]}); retrying in {wait}s"
      )
      await asyncio.sleep(wait)

  async def _remedy(self, error: str) -> bool:
    if CONTEXT_FULL.search(error):
      sent = self.llm.max_output
      measured = self.llm.learn_context(error)
      room = self.llm.room()
      if measured and room is not None and room >= self.cfg.min_output:
        if self.llm.output_limit() < sent:
          return True
      if await self.compact(force=True):
        return True
      if not measured and self.llm.output_limit() < sent:
        return True
      return cut_unread_results(
          self.messages,
          self.cfg.unread_keep,
          self._compact_threshold(),
          self.llm.context_window,
      )
    return self.llm.adapt_400(error)

  async def compact(self, force: bool = False) -> bool:
    """Append-only prefix compaction by default; optional legacy in-place mode."""
    target = self._compact_threshold()
    current = max(
        estimate_prompt_tokens(self.messages),
        self.llm.prompt_tokens if force else 0,
    )
    did_prune = False
    if self.cfg.compact_strategy == "in_place_prune" or force:
      # Only prune in-place when explicitly ablated or forced by a 400 error.
      if self.cfg.compact_strategy == "in_place_prune":
        cuts, _ = prune_old_tool_results(
            self.messages,
            self.cfg.keep_recent_results,
            force=force,
            target_tokens=target if self.llm.context_window else None,
            current_tokens=current,
        )
        if cuts:
          did_prune = True
          self.telemetry.compactions += 1
          await self.session.log(f"context: pruned {cuts} old tool results")
          self.llm.prompt_tokens = estimate_prompt_tokens(self.messages)
          if not force or not self.llm.context_window or self.llm.prompt_tokens <= target:
            return True

    cut = cut_index_for_summary(self.messages, keep_tail=6)
    if cut is None:
      return did_prune
    left = self.session.time_left()
    margin = self.budget.finish_margin(left)
    tout = None if left is None else max(1.0, left - margin)
    effort = self._active_effort("compact")
    try:
      notes = await self.llm.stream(
          messages=summary_request_messages(self.messages, cut),
          tools=self.toolbox.tools,
          tool_choice="none",
          effort=effort,
          timeout_sec=tout,
          msg_count=cut + 1,
      )
      await self._record(notes, "compact", effort)
    except (openai.APIError, StreamCut, asyncio.TimeoutError) as exc:
      await self.session.log(f"context: summary failed ({str(exc)[:180]})")
      return did_prune
    text = visible_text(notes.text)
    if notes.finish is None or not text:
      return did_prune
    if notes.finish == "length":
      text += "\n[notes hit output token limit]"
    self.messages = replace_with_summary(self.messages, cut, text)
    self.telemetry.compactions += 1
    self.llm.prompt_tokens = estimate_prompt_tokens(self.messages)
    await self.session.log(f"context: compacted {cut - 2} messages into notes")
    return True

  async def _save_telemetry(self) -> None:
    snap = self.telemetry.snapshot()
    print(f"verigate telemetry: {json.dumps(snap)}", file=sys.stderr)
    try:
      await self.session.write_file(
          f"{self.cfg.state_dir}/telemetry.json", json.dumps(snap, indent=2)
      )
    except taskbridge.TaskError:
      pass

  async def _finish(self, why: str) -> str:
    self.phase = "finish"
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop tool work now and deliver your concise final "
            "engineering summary: exact deliverable paths, governing code/units, "
            "and verified key results."
        ),
    })
    left = self.session.time_left()
    reserve = (
        0.0
        if left is None
        else max(0.0, left - max(5.0, taskbridge.time_share(left, 30)))
    )
    try:
      reply = await self._complete(
          self.messages,
          self.toolbox.tools,
          "none",
          phase="finish",
          reserve=reserve,
          head="",
      )
      text = visible_text(reply.text)
    except (CutOff, openai.OpenAIError, OutOfTime):
      text = ""
    return text or self.session.final_message

  async def _maybe_gate(self, draft_summary: str) -> str | None:
    """Runs zero-token preflight + bounded LLM peer verifier. Returns repair msg or None."""
    if not self.cfg.enable_hard_gate_audit:
      return None
    if self.repair_rounds >= self.cfg.max_repair_rounds:
      return None

    self.telemetry.preflight_runs += 1
    try:
      report = await run_preflight(self.session, self.session.instruction)
    except taskbridge.TaskError as exc:
      await self.session.log(f"preflight skipped: {exc}")
      return None

    hard_failures = report.get("hard_failures") or []
    if hard_failures:
      self.telemetry.preflight_blocks += 1
      self.repair_rounds += 1
      self.telemetry.repair_rounds = self.repair_rounds
      self.phase = "repair"
      await self.session.log(
          f"preflight BLOCKED finish ({len(hard_failures)} issue(s), round {self.repair_rounds})"
      )
      return format_preflight_feedback(report)

    self.preflight_done_clean = True
    if (
        not self.cfg.enable_llm_verifier
        or self.verifier_done
        or not self.budget.can_run_llm_verifier(
            self.session.time_left(),
            self.telemetry.llm_calls,
            self.telemetry.total_tokens,
        )
    ):
      return None

    self.verifier_done = True
    self.telemetry.verifier_runs += 1
    v_msgs = build_verifier_messages(
        self.session.instruction, report, draft_summary
    )
    try:
      v_reply = await self._complete(
          v_msgs, tools=None, tool_choice="none", phase="verify"
      )
      verdict = parse_verifier_verdict(visible_text(v_reply.text))
    except (CutOff, openai.OpenAIError, OutOfTime) as exc:
      await self.session.log(f"verifier skipped: {str(exc)[:180]}")
      return None

    if verdict["verdict"] == "REPAIR" and verdict["issues"]:
      self.repair_rounds += 1
      self.telemetry.repair_rounds = self.repair_rounds
      self.phase = "repair"
      bullets = "\n".join(f"- {issue}" for issue in verdict["issues"])
      await self.session.log(
          f"verifier requested REPAIR ({len(verdict['issues'])} issue(s), round {self.repair_rounds})"
      )
      return (
          "[INDEPENDENT VERIFIER — HARD-GATE DEFECTS FOUND]\n"
          f"{bullets}\n"
          "Address each concrete defect, re-verify affected deliverables by script, "
          "and provide an updated final engineering summary."
      )
    await self.session.log(f"verifier PASS: {verdict.get('notes', '')}")
    return None

  async def run(self) -> str:
    try:
      mcp_section = await self.toolbox.connect_mcp()
      left = self.session.time_left()
      self.budget.configure_task(left)
      self.messages = [
          {"role": "system", "content": self._system_prompt(mcp_section, left)},
          {"role": "user", "content": self.session.instruction},
      ]
      nudges, head = 0, ""
      while True:
        stop_reason = self.budget.should_stop(
            self.session.time_left(),
            self.telemetry.llm_calls,
            self.telemetry.total_tokens,
        )
        if stop_reason:
          return await self._finish(stop_reason)

        # Transition recon -> solve naturally after initial inspection turns.
        if self.phase == "recon" and self.telemetry.llm_calls >= 3:
          self.phase = "solve"

        try:
          reply = await self._complete(
              self.messages,
              self.toolbox.tools,
              "auto",
              phase=self.phase,
              head=head,
          )
        except OutOfTime:
          return await self._finish(
              "Time is almost up, and the model is not answering."
          )
        except CutOff:
          return await self._finish("Time is almost up.")

        args_list = [parse_tool_arguments(c) for c in reply.calls.values()]
        if reply.text or reply.calls:
          self.messages.append(reply.to_message())

        text = visible_text(head + reply.text)
        if text:
          self.session.final_message = text

        if not reply.calls:
          if visible_text(reply.text) and reply.finish == "length":
            nudges, head = 0, head + reply.text
            self.messages.append({
                "role": "user",
                "content": (
                    f"Your reply hit the {self.llm.max_output}-token limit. "
                    "Continue where it stopped, and write long content to files."
                ),
            })
            continue
          if visible_text(reply.text):
            repair_prompt = await self._maybe_gate(text)
            if repair_prompt:
              nudges, head = 0, ""
              self.messages.append({"role": "user", "content": repair_prompt})
              continue
            return text or self.session.final_message
          if nudges >= 2:
            return text or self.session.final_message
          nudges += 1
          self.messages.append({
              "role": "user",
              "content": (
                  "Continue working on the task; when finished, send your "
                  "engineering summary without calling a tool."
              ),
          })
          continue

        nudges, head = 0, ""
        for call, args in zip(reply.calls.values(), args_list):
          self.telemetry.record_tool()
          if isinstance(args, dict):
            result = await self.toolbox.dispatch(call["name"], args)
            if self.cfg.enable_pareto_controls:
              nudge = self.stall.observe(call["name"], args, result)
              if nudge:
                self.telemetry.stall_pivots += 1
                result += nudge
          else:
            result = args
          if reply.finish == "length" and isinstance(args, str):
            result += (
                f" Output hit {self.llm.max_output}-token limit; write large files in parts."
            )
          self.messages.append({
              "role": "tool",
              "tool_call_id": call["id"],
              "content": result,
          })

        left = self.session.time_left()
        if left is not None:
          self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"

        if self.llm.prompt_tokens > self._compact_threshold():
          await self.compact()
    finally:
      await self._save_telemetry()


async def solve(session: taskbridge.Session) -> str:
  cfg = Config.from_env()
  print(
      f"verigate-ple start: workdir={session.workdir}, model={cfg.model}, "
      f"mcp={len(session.mcp_servers)}, phases={cfg.enable_structured_phases}, "
      f"gate={cfg.enable_hard_gate_audit}, verifier={cfg.enable_llm_verifier}, "
      f"compact={cfg.compact_strategy}",
      file=sys.stderr,
  )
  return await VeriGateAgent(session, cfg).run()
