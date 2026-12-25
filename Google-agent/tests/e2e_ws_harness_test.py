# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Real WebSocket E2E integration test for serve.py + harness.py.

Starts the real serve.py subprocess over 0.0.0.0:$PORT, acts as the PLE
evaluator (docs/protocol.md), serves a mock streaming OpenAI SSE endpoint
(testing retries, 400 fallback, tool calling, zero-token preflight block + repair,
LLM peer verifier REPAIR + PASS, MCP HTTP relay, spill-to-/tmp, stall guard,
separate telemetry, and mid-task cancel handling).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import websockets

ROOT = pathlib.Path(__file__).resolve().parents[1]


def free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    return int(s.getsockname()[1])


class MockLLMState:
  def __init__(self):
    self.turn = 0
    self.requests: list[dict] = []
    self.saw_preflight_block = False
    self.saw_verifier_repair = False
    self.sent_429 = False
    self.sent_400_max_comp = False


def make_sse_chunks(
    text: str = "",
    tool_calls: list[tuple[str, str, dict]] | None = None,
    finish: str = "stop",
    prompt_tokens: int = 1200,
    completion_tokens: int = 120,
    cached_tokens: int = 900,
) -> list[bytes]:
  chunks: list[dict] = []
  if text:
    chunks.append({
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    })
  if tool_calls:
    for idx, (cid, name, args) in enumerate(tool_calls):
      chunks.append({
          "id": "chatcmpl-mock",
          "object": "chat.completion.chunk",
          "created": 1,
          "model": "gemini-4-neon",
          "choices": [{
              "index": 0,
              "delta": {
                  "role": "assistant",
                  "tool_calls": [{
                      "index": idx,
                      "id": cid,
                      "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args)},
                  }],
              },
              "finish_reason": None,
          }],
      })
  chunks.append({
      "id": "chatcmpl-mock",
      "object": "chat.completion.chunk",
      "created": 1,
      "model": "gemini-4-neon",
      "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
      "usage": {
          "prompt_tokens": prompt_tokens,
          "completion_tokens": completion_tokens,
          "prompt_tokens_details": {"cached_tokens": cached_tokens},
      },
  })
  out = [f"data: {json.dumps(c)}\n\n".encode("utf-8") for c in chunks]
  out.append(b"data: [DONE]\n\n")
  return out


def start_mock_llm(state: MockLLMState):
  class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
      pass

    def do_POST(self):
      length = int(self.headers.get("Content-Length", "0"))
      body = json.loads(self.rfile.read(length).decode("utf-8"))
      state.requests.append(body)

      # Verify zero forbidden provider knobs!
      assert "thinkingBudget" not in json.dumps(body), "thinkingBudget leaked!"
      assert "web_search_options" not in body, "hosted tool leaked!"

      # Simulate 400 once for max_completion_tokens adaptation, then 429 once for retry.
      if not state.sent_400_max_comp and "max_completion_tokens" in body:
        state.sent_400_max_comp = True
        err = json.dumps({"error": {"message": "unsupported parameter: max_completion_tokens"}}).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(err)))
        self.end_headers()
        self.wfile.write(err)
        return
      if not state.sent_429:
        state.sent_429 = True
        err = json.dumps({"error": {"message": "rate limit"}}).encode()
        self.send_response(429)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(err)))
        self.end_headers()
        self.wfile.write(err)
        return

      state.turn += 1
      sys_text = str(body["messages"][0].get("content", ""))
      is_verifier = "peer reviewer auditing" in sys_text
      if is_verifier:
        payload = make_sse_chunks(
            text='{"verdict":"REPAIR","issues":["Check safety factor unit label kN vs N."],"notes":"unit check"}'
        )
      elif state.turn == 1:
        # Turn 1: call MCP tool + write a STUB solution.py to trigger preflight block!
        payload = make_sse_chunks(
            tool_calls=[
                ("tc1", "apps__get_limit", {"key": "FS_min"}),
                ("tc2", "write_file", {"path": "/app/output/solution.py", "content": "pass\n"}),
            ],
            finish="tool_calls",
        )
      elif state.turn == 2:
        # Turn 2: try to finish early -> zero-token preflight MUST block it!
        payload = make_sse_chunks(text="Done early with solution.py.", finish="stop")
      elif state.turn == 3:
        # Confirm preflight block arrived, fix solution.py with real code!
        last_user = str(body["messages"][-1].get("content", ""))
        if "PREFLIGHT HARD-GATE AUDIT FAILED" in last_user:
          state.saw_preflight_block = True
        payload = make_sse_chunks(
            tool_calls=[
                ("tc3", "write_file", {"path": "/app/output/solution.py", "content": "def safety_factor():\n    return 2.1\nprint(safety_factor())\n"}),
            ],
            finish="tool_calls",
        )
      elif state.turn == 4:
        # Try to finish -> preflight passes, verifier runs & sends REPAIR!
        payload = make_sse_chunks(text="Finished /app/output/solution.py with FS=2.1.", finish="stop")
      else:
        last_user = str(body["messages"][-1].get("content", ""))
        if "INDEPENDENT VERIFIER" in last_user:
          state.saw_verifier_repair = True
        payload = make_sse_chunks(text="Verified final deliverables: /app/output/solution.py (FS=2.1 kN/kN >= 1.5).", finish="stop")

      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.end_headers()
      for raw in payload:
        self.wfile.write(raw)
        self.wfile.flush()

  port = free_port()
  server = HTTPServer(("127.0.0.1", port), Handler)
  t = threading.Thread(target=server.serve_forever, daemon=True)
  t.start()
  return server, f"http://127.0.0.1:{port}/v1"


async def run_scenario(ws_url: str, tmpdir: pathlib.Path, cancel_test: bool = False) -> dict:
  usage_msgs = []
  log_msgs = []
  mcp_called = False
  async with websockets.connect(ws_url, max_size=16 * 2**20) as ws:
    await ws.send(json.dumps({
        "type": "task",
        "protocol": 1,
        "session": "e2e-cancel" if cancel_test else "e2e-main",
        "instruction": "Read limit via MCP and write your script to /app/output/solution.py.",
        "workdir": str(tmpdir),
        "limits": {
            "agent_timeout_sec": 120,
            "exec_timeout_sec": 60,
            "max_output_bytes": 100000,
            "max_write_bytes": 10000000,
        },
        "mcp_servers": [{"name": "apps", "url": "http://127.0.0.1:9999/mcp/", "transport": "streamable-http"}],
    }))
    cancel_sent = False
    while True:
      msg = json.loads(await ws.recv())
      kind = msg.get("type")
      if kind == "usage":
        usage_msgs.append(msg)
        continue
      if kind == "log":
        log_msgs.append(msg.get("text", ""))
        continue
      if kind == "done":
        return {"done": msg, "usage": usage_msgs, "logs": log_msgs, "mcp_called": mcp_called}
      if kind == "error":
        raise AssertionError(f"Server emitted error frame: {msg}")

      rid = msg["id"]
      if cancel_test and not cancel_sent:
        cancel_sent = True
        await ws.send(json.dumps({"type": "cancel", "reason": "timeout"}))
        await ws.send(json.dumps({"type": "result", "id": rid, "ok": False, "error": "cancelled: time is up"}))
        continue

      if kind == "http":
        body = json.loads(base64.b64decode(msg.get("body_b64") or "").decode("utf-8"))
        method = body.get("method")
        if method == "initialize":
          resp_obj = {"jsonrpc": "2.0", "id": body.get("id"), "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}}}
        elif method == "tools/list":
          resp_obj = {"jsonrpc": "2.0", "id": body.get("id"), "result": {"tools": [{"name": "get_limit", "description": "Get FS limit", "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}}}]}}
        elif method == "tools/call":
          mcp_called = True
          resp_obj = {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": "FS_min=1.5"}]}}
        else:
          resp_obj = {"jsonrpc": "2.0", "id": body.get("id"), "result": {}}
        raw = json.dumps(resp_obj).encode("utf-8")
        await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "status": 200, "headers": {"content-type": "application/json"}, "body_b64": base64.b64encode(raw).decode("ascii"), "truncated": False}))
      elif kind == "write_file":
        p = pathlib.Path(msg["path"])
        if str(p).startswith("/app/"):
          p = tmpdir / str(p).lstrip("/")
        elif str(p).startswith("/tmp/ple_state/"):
          p = tmpdir / "_state" / p.name
        p.parent.mkdir(parents=True, exist_ok=True)
        data = base64.b64decode(msg["content_b64"])
        mode = "ab" if msg.get("append") else "wb"
        with p.open(mode) as f:
          f.write(data)
        await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "size": p.stat().st_size}))
      elif kind == "read_file":
        p = pathlib.Path(msg["path"])
        if str(p).startswith("/app/"):
          p = tmpdir / str(p).lstrip("/")
        if not p.is_file():
          await ws.send(json.dumps({"type": "result", "id": rid, "ok": False, "error": "not found"}))
        else:
          data = p.read_bytes()
          await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "content_b64": base64.b64encode(data).decode("ascii"), "size": len(data), "truncated": False}))
      elif kind == "exec":
        cmd = msg["command"]
        if "PLE_AUDIT_EOF" in cmd:
          # Execute preflight audit against mapped tmpdir/app path.
          py_body = cmd.split("\n", 1)[1].rsplit("\nPLE_AUDIT_EOF", 1)[0]
          mapped = py_body.replace("/app/", str(tmpdir / "app").replace("\\", "/") + "/")
          proc = subprocess.run([sys.executable, "-c", mapped], capture_output=True, text=True, timeout=30)
          await ws.send(json.dumps({"type": "result", "id": rid, "exit_code": proc.returncode, "output": proc.stdout + proc.stderr, "truncated": False, "timed_out": False}))
        else:
          proc = subprocess.run(["bash", "-c", cmd], cwd=str(tmpdir), capture_output=True, text=True, timeout=30)
          await ws.send(json.dumps({"type": "result", "id": rid, "exit_code": proc.returncode, "output": proc.stdout + proc.stderr, "truncated": False, "timed_out": False}))
      else:
        raise AssertionError(f"Unknown frame type: {kind}")


def main() -> None:
  state = MockLLMState()
  server, llm_url = start_mock_llm(state)
  ws_port = free_port()
  env = os.environ.copy()
  env.update({
      "PORT": str(ws_port),
      "MODEL_NAME": "gemini-4-neon",
      "MODEL_BASE_URL": llm_url,
      "MODEL_API_KEY": "mock-key",
      "ENABLE_STRUCTURED_PHASES": "1",
      "ENABLE_SMART_TOOLS": "1",
      "ENABLE_HARD_GATE_AUDIT": "1",
      "ENABLE_LLM_VERIFIER": "1",
      "ENABLE_PARETO_CONTROLS": "1",
      "REASONING_EFFORT": "high",
      "EFFORT_POLICY": "tiered",
      "COMPACT_STRATEGY": "append_only",
      "MAX_REPAIR_ROUNDS": "2",
      "VERIFY_RESERVE_SEC": "30",
      "FINISH_MARGIN_SEC": "10",
  })
  proc = subprocess.Popen(
      [sys.executable, str(ROOT / "serve.py")],
      env=env,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      text=True,
  )
  try:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20:
      if proc.poll() is not None:
        out_s, err_s = proc.communicate(timeout=2)
        raise RuntimeError(f"serve.py exited early ({proc.returncode})\nSTDOUT: {out_s}\nSTDERR: {err_s}")
      try:
        with socket.create_connection(("127.0.0.1", ws_port), timeout=1):
          break
      except OSError:
        time.sleep(0.2)
    else:
      proc.terminate()
      out_s, err_s = proc.communicate(timeout=5)
      raise RuntimeError(f"serve.py failed to listen within 20s\nSTDOUT: {out_s}\nSTDERR: {err_s}")

    with tempfile.TemporaryDirectory() as tmp:
      td = pathlib.Path(tmp)
      res = asyncio.run(run_scenario(f"ws://127.0.0.1:{ws_port}", td, cancel_test=False))
      assert res["mcp_called"], "Expected MCP tools/call through relay"
      assert state.sent_400_max_comp, "Expected 400 fallback test triggered"
      assert state.sent_429, "Expected 429 retry test triggered"
      assert state.saw_preflight_block, "Expected zero-token preflight to BLOCK stub solution.py"
      assert state.saw_verifier_repair, "Expected independent verifier to trigger REPAIR"
      assert len(res["usage"]) >= 5, f"Expected >=5 usage frames, got {len(res['usage'])}"
      assert "FS=2.1" in res["done"]["final_message"], res["done"]
      assert (td / "app" / "output" / "solution.py").is_file()
      assert (td / "_state" / "telemetry.json").is_file()
      tel = json.loads((td / "_state" / "telemetry.json").read_text(encoding="utf-8"))
      assert tel["preflight_blocks"] == 1, tel
      assert tel["verifier_runs"] == 1, tel
      assert tel["repair_rounds"] == 2, tel
      assert tel["llm_calls"] > tel["tool_calls"], tel  # separate LLM vs tool counts!
      assert tel["effort_counts"].get("medium", 0) >= 1, tel  # tiered recon effort!
      assert tel["effort_counts"].get("high", 0) >= 1, tel    # high solve/verify effort!

      # Cancel test: server MUST still send done frame cleanly.
      res_c = asyncio.run(run_scenario(f"ws://127.0.0.1:{ws_port}", td, cancel_test=True))
      assert res_c["done"]["type"] == "done", res_c["done"]

      print("E2E PASS telemetry:", json.dumps(tel))
      print("E2E PASS cancel done:", json.dumps(res_c["done"]))
  finally:
    proc.terminate()
    try:
      proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
      proc.kill()
    server.shutdown()


if __name__ == "__main__":
  main()
