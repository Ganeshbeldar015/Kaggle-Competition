# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Streaming OpenAI-compatible client with provider guards & cache markers.

Preserves Google PLE custom-openai streaming resilience:
- Gemini extra_content thought-signature round-tripping
- Claude signed thinking_blocks preservation + explicit cache_control marks
- GPT-6 Responses API fallback with encrypted reasoning round-tripping
- Retry backoff on 408/409/429/5xx/dropped streams; never blind-retries 400
- Zero provider-hosted tools, zero thinkingBudget on Gemini 4/Helium,
  zero temperature/top_p/forced tool_choice on Claude Opus 5.5.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from typing import Any

import openai

from .budget import clamp_effort

RETRY_WAITS = (5, 15, 30, 60, 120)
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)|extra (inputs|fields)|unexpected",
    re.I,
)
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "bad_request",
    "invalid_argument",
    "unprocessable_entity",
})
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}
CACHE_MARKER = {"type": "ephemeral"}


class OutOfTime(Exception):
  pass


class CutOff(asyncio.TimeoutError):
  pass


class StreamBadRequest(openai.OpenAIError):
  pass


class StreamCut(openai.OpenAIError):
  pass


def visible_text(text: str) -> str:
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def parse_tool_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  def reject(constant: str):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def sanitize_chat_kwargs(
    model: str,
    effort: str | None,
    tool_choice: str,
    token_limit_key: str,
    max_output: int,
) -> dict[str, Any]:
  """Builds strictly compliant Chat Completions kwargs per docs/models.md."""
  low = model.lower()
  safe_choice = tool_choice if tool_choice in ("auto", "none") else "auto"
  kwargs: dict[str, Any] = {
      "tool_choice": safe_choice,
      "stream": True,
      "stream_options": {"include_usage": True},
      token_limit_key: max(1024, int(max_output)),
  }
  # Never pass temperature/top_p/top_k/thinkingBudget/web_search_options.
  if effort:
    clamped = clamp_effort(model, effort)
    # Claude/GLM/Gemini/gpt-oss all accept reasoning_effort when enabled.
    kwargs["reasoning_effort"] = clamped
  # Explicitly double-guard Claude Opus 5.5 from forbidden knobs.
  if "claude" in low:
    for banned in ("temperature", "top_p", "top_k", "budget_tokens", "thinking"):
      kwargs.pop(banned, None)
  return kwargs


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merge_thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def merge_extra(old: Any, new: Any, key: str = "") -> Any:
  if key == "thinking_blocks" and isinstance(new, list):
    return merge_thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merge_extra(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def marked_for_cache(
    model: str, messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
  """Adds Claude ephemeral cache_control marks on system and newest message."""
  if "claude" not in model.lower() or not messages:
    return messages
  out = list(messages)
  for idx in {0, len(out) - 1}:
    msg = out[idx]
    content = msg.get("content")
    if isinstance(content, str) and content:
      out[idx] = {
          **msg,
          "content": [
              {"type": "text", "text": content, "cache_control": CACHE_MARKER}
          ],
      }
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  items: list[dict[str, Any]] = []
  for msg in messages:
    role = msg["role"]
    if role == "assistant" and msg.get("output_items"):
      items.extend(msg["output_items"])
      continue
    if role == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": msg["tool_call_id"],
          "output": msg.get("content") or "",
      })
      continue
    content = msg.get("content")
    if isinstance(content, str) and content:
      items.append({"role": role, "content": content})
    if role == "assistant":
      for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        items.append({
            "type": "function_call",
            "call_id": tc.get("id") or "",
            "name": fn.get("name") or "",
            "arguments": fn.get("arguments") or "{}",
        })
  return items


def stream_error(error: Any) -> openai.OpenAIError:
  if isinstance(error, dict):
    msg = str(error.get("message") or error)
    code = str(error.get("code") or "")
    kind = str(error.get("type") or "")
  else:
    msg = str(getattr(error, "message", None) or error)
    code = str(getattr(error, "code", None) or "")
    kind = str(getattr(error, "type", None) or "")
  if code.lower() in BAD_REQUEST or kind.lower() in BAD_REQUEST:
    return StreamBadRequest(msg)
  return StreamCut(msg)


@dataclasses.dataclass
class Reply:
  text: str = ""
  reasoning: str = ""
  calls: dict[int, dict[str, Any]] = dataclasses.field(default_factory=dict)
  finish: str | None = None
  usage: Any = None
  extra: dict[str, Any] = dataclasses.field(default_factory=dict)

  def add_call(self, part: Any) -> None:
    idx = getattr(part, "index", None)
    idx = 0 if idx is None else int(idx)
    call = self.calls.setdefault(
        idx,
        {
            "id": "",
            "name": "",
            "arguments": "",
            "extra": {},
            "function_extra": {},
        },
    )
    if getattr(part, "id", None):
      call["id"] = part.id
    call["extra"] = merge_extra(call["extra"], extra_fields(part, CALL_FIELDS))
    fn = getattr(part, "function", None)
    if fn is not None:
      if getattr(fn, "name", None):
        call["name"] += fn.name
      if getattr(fn, "arguments", None):
        call["arguments"] += fn.arguments
      call["function_extra"] = merge_extra(
          call["function_extra"], extra_fields(fn, FUNCTION_FIELDS)
      )

  def to_message(self) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant"}
    if self.text:
      msg["content"] = self.text
    elif not self.calls:
      msg["content"] = ""
    if self.reasoning:
      msg["reasoning_content"] = self.reasoning
    if self.extra:
      for k, v in self.extra.items():
        msg[k] = v
    if self.calls:
      tool_calls = []
      for _, c in sorted(self.calls.items()):
        entry: dict[str, Any] = {
            "id": c["id"],
            "type": "function",
            "function": {
                "name": c["name"],
                "arguments": c["arguments"],
                **c.get("function_extra", {}),
            },
            **c.get("extra", {}),
        }
        tool_calls.append(entry)
      msg["tool_calls"] = tool_calls
    return msg


def usage_tuple(usage: Any) -> tuple[int, int, int]:
  """Returns (prompt_tokens, completion_tokens, cached_tokens)."""
  if usage is None:
    return (0, 0, 0)
  prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
  completion = int(getattr(usage, "completion_tokens", 0) or 0)
  details = getattr(usage, "prompt_tokens_details", None)
  cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
  return (prompt, completion, cached)


class LLMClient:
  """Injectable streaming OpenAI-compatible client with auto-adaptation."""

  def __init__(
      self,
      model: str,
      base_url: str | None,
      api_key: str,
      timeout_sec: int = 900,
      max_output_tokens: int = 32_000,
      min_output: int = 1024,
      context_margin: int = 1024,
      client: Any = None,
  ):
    self.model = model
    self.output_ceiling = max_output_tokens
    self.min_output = min_output
    self.context_margin = context_margin
    self.context_window: int | None = None
    self.prompt_tokens = 0
    self.max_output = max_output_tokens
    self.token_limit = "max_completion_tokens"
    self.effort_enabled = True
    self.responses = model.lower().startswith(RESPONSES_MODELS)
    self._client = client
    self._base_url = base_url
    self._api_key = api_key
    self._timeout_sec = timeout_sec

  @property
  def client(self) -> Any:
    if self._client is None:
      self._client = openai.AsyncOpenAI(
          base_url=self._base_url,
          api_key=self._api_key or "none",
          max_retries=0,
          timeout=self._timeout_sec,
      )
    return self._client

  def room(self) -> int | None:
    if not self.context_window:
      return None
    return self.context_window - self.prompt_tokens - self.context_margin

  def output_limit(self) -> int:
    r = self.room()
    if r is None:
      return self.output_ceiling
    return max(self.min_output, min(self.output_ceiling, r))

  def learn_context(self, error: str) -> bool:
    win = WINDOW_RE.search(error)
    prm = PROMPT_RE.search(error)
    if win:
      self.context_window = int(next(g for g in win.groups() if g))
    if prm:
      self.prompt_tokens = int(next(g for g in prm.groups() if g))
    return bool(win and prm)

  def adapt_400(self, error: str) -> bool:
    """Applies non-context 400 parameter adaptations; returns True if changed."""
    if not self.responses and RESPONSES_ONLY.search(error):
      self.responses = True
      return True
    if (
        self.token_limit == "max_completion_tokens"
        and "max_completion_tokens" in error
        and UNSUPPORTED.search(error)
    ):
      self.token_limit = "max_tokens"
      return True
    if self.effort_enabled and re.search(r"reasoning[._]effort", error):
      self.effort_enabled = False
      return True
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < self.min_output:
      return False
    self.output_ceiling = new
    return True

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]] | None,
      tool_choice: str,
      effort: str | None,
      timeout_sec: float | None,
      msg_count: int = 0,
      on_partial: Any = None,
  ) -> Reply:
    self.max_output = self.output_limit()
    reply = Reply()
    active_effort = effort if self.effort_enabled else None

    async def _read():
      if self.responses:
        await self._respond(reply, messages, tools or [], tool_choice, active_effort)
        return
      kwargs = sanitize_chat_kwargs(
          self.model, active_effort, tool_choice, self.token_limit, self.max_output
      )
      if tools:
        kwargs["tools"] = tools
      stream = await self.client.chat.completions.create(
          model=self.model,
          messages=marked_for_cache(self.model, messages),
          **kwargs,
      )
      async for chunk in stream:
        if getattr(chunk, "usage", None) is not None:
          reply.usage = chunk.usage
        choices = getattr(chunk, "choices", None) or []
        if not choices:
          continue
        delta = choices[0].delta
        reply.finish = choices[0].finish_reason or reply.finish
        if getattr(delta, "content", None):
          reply.text += delta.content
        rc = (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        if rc:
          reply.reasoning += rc
        reply.extra = merge_extra(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in getattr(delta, "tool_calls", None) or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(_read(), timeout_sec)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if on_partial is not None and reply.text:
        on_partial(visible_text(reply.text))
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc

    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{msg_count}"
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def _respond(
      self,
      reply: Reply,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      tool_choice: str,
      effort: str | None,
  ) -> None:
    kwargs: dict[str, Any] = {
        "model": self.model,
        "input": response_input(messages),
        "tool_choice": tool_choice if tool_choice in ("auto", "none") else "auto",
        "stream": True,
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": self.max_output,
    }
    if tools:
      kwargs["tools"] = [
          {"type": "function", **t["function"], "strict": False} for t in tools
      ]
    if effort:
      kwargs["reasoning"] = {"effort": clamp_effort(self.model, effort)}
    stream = await self.client.responses.create(**kwargs)
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        u = getattr(done, "usage", None)
        if u is not None:
          inp = getattr(u, "input_tokens", 0) or 0
          out = getattr(u, "output_tokens", 0) or 0
          det = getattr(u, "input_tokens_details", None)
          cached = getattr(det, "cached_tokens", 0) or 0 if det else 0
          reply.usage = type(
              "_Usage",
              (),
              {
                  "prompt_tokens": inp,
                  "completion_tokens": out,
                  "prompt_tokens_details": type(
                      "_D", (), {"cached_tokens": cached}
                  )(),
              },
          )()
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"
