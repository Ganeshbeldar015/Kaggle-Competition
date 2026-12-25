# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Container tools, output spill-to-/tmp, PDF helper, and MCP discovery."""

from __future__ import annotations

import json
import posixpath
import re
import shlex
from typing import Any

import taskbridge

from .budget import BudgetGuard
from .config import Config
from .context import clip_middle
from .prompts import MCP_CATALOG, MCP_DIRECT


def make_tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


CORE_TOOLS = [
    make_tool(
        "bash",
        "Run a bash command in the task container and return exit code and "
        "output. Each call is a fresh shell in workdir; files persist.",
        ["command"],
        command={"type": "string"},
        timeout_sec={"type": "integer", "description": "Default 120s."},
    ),
    make_tool(
        "read_file",
        "Read a UTF-8 text file from the task container (optionally by line range).",
        ["path"],
        path={"type": "string"},
        start_line={"type": "integer", "description": "1-indexed inclusive start line."},
        end_line={"type": "integer", "description": "1-indexed inclusive end line."},
    ),
    make_tool(
        "write_file",
        "Create or overwrite a file in the task container; parent dirs are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={"type": "boolean", "description": "Append to write large files in parts."},
    ),
    make_tool(
        "edit_file",
        "Replace exact text in a file. old_text must match once unless replace_all=true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]

SMART_EXTRA_TOOLS = [
    make_tool(
        "glob_files",
        "List files matching a path/pattern inside the task container (capped at 200 paths).",
        ["root"],
        root={"type": "string", "description": "Directory to scan (e.g. /app or .)."},
        pattern={"type": "string", "description": "Optional filename glob like *.pdf or *.xlsx."},
    ),
    make_tool(
        "grep_text",
        "Search text files for a literal or regex pattern (capped output).",
        ["path", "pattern"],
        path={"type": "string", "description": "Directory or file path."},
        pattern={"type": "string", "description": "Regex pattern to search."},
        case_insensitive={"type": "boolean"},
    ),
    make_tool(
        "inspect_pdf",
        "Extract page count and layout-preserving text from a PDF inside the container.",
        ["path"],
        path={"type": "string"},
        first_page={"type": "integer", "description": "1-indexed first page (default 1)."},
        last_page={"type": "integer", "description": "1-indexed last page (default 5)."},
    ),
]

MCP_TOOLS = [
    make_tool(
        "mcp_find",
        "Show descriptions and JSON schemas for task MCP tools matching a query.",
        ["query"],
        query={"type": "string"},
    ),
    make_tool(
        "mcp_call",
        "Call one of the task's MCP tools by listed name.",
        ["tool", "arguments"],
        tool={"type": "string"},
        arguments={"type": "object"},
    ),
]


def unique_name(name: str, taken: Any) -> str:
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


class MCPServer(taskbridge.MCPClient):
  """Lazy MCP client wrapper supporting session initialization and tool calls."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"])
    self.name = str(spec.get("name") or "mcp")
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    res = await self.call_tool(name, arguments)
    if isinstance(res, str):
      return res
    content = res.get("content") if isinstance(res, dict) else None
    if isinstance(content, list):
      parts = []
      for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
          parts.append(str(item.get("text") or ""))
        else:
          parts.append(json.dumps(item, ensure_ascii=False))
      return "\n".join(parts)
    return json.dumps(res, ensure_ascii=False)


class Toolbox:
  """Executes core, smart engineering, and MCP tools inside the task container."""

  def __init__(
      self, session: taskbridge.Session, cfg: Config, budget: BudgetGuard
  ):
    self.session = session
    self.cfg = cfg
    self.budget = budget
    self.tools: list[dict[str, Any]] = list(CORE_TOOLS)
    if cfg.enable_smart_tools:
      self.tools += SMART_EXTRA_TOOLS
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self._spill_seq = 0

  def resolve(self, path: str) -> str:
    if path.startswith("/"):
      return path
    return posixpath.join(self.session.workdir, path)

  async def connect_mcp(self) -> str:
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        raw = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(raw, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= self.cfg.direct_mcp_chars
        and len(self.tools) + len(functions) <= self.cfg.max_tools
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    by_server: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      by_server.setdefault(server.name, []).append(name)
    catalog = "\n".join(f"{s}: {', '.join(names)}" for s, names in by_server.items())
    return MCP_CATALOG.format(catalog=catalog)

  def find_mcp(self, query: str) -> str:
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return f"no tool matches {query!r}; check server catalog in system prompt"
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters: "
        f"{json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > self.cfg.tool_result_chars:
      found.pop()
    return "\n\n".join(found)

  async def _spill_if_large(self, text: str) -> str:
    limit = self.cfg.tool_result_chars
    if len(text) <= limit:
      return text
    if not self.cfg.enable_smart_tools:
      return clip_middle(text, limit)
    self._spill_seq += 1
    log_path = f"{self.cfg.state_dir}/cmd_{self._spill_seq}.log"
    try:
      await self.session.write_file(log_path, text)
      lines = text.count("\n") + 1
      head = limit * 2 // 3
      tail = max(0, limit - head)
      return (
          f"{text[:head]}\n"
          f"[... {len(text) - limit} chars omitted; full {lines}-line output saved "
          f"to {log_path} — inspect with grep_text or read_file(start_line=...) ...]\n"
          f"{text[-tail:] if tail else ''}"
      )
    except taskbridge.TaskError:
      return clip_middle(text, limit)

  async def dispatch(self, name: str, args: dict[str, Any]) -> str:
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    try:
      if name == "mcp_call":
        target = str(args.get("tool", ""))
        sub_args = args.get("arguments") or {}
        if isinstance(sub_args, str):
          sub_args = json.loads(sub_args)
        if target not in self.mcp:
          return f"error: no tool named {target!r}; use mcp_find"
        server, spec = self.mcp[target]
        return await self._spill_if_large(await server.call(spec["name"], sub_args))
      if name in self.mcp:
        server, spec = self.mcp[name]
        return await self._spill_if_large(await server.call(spec["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handlers = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
          "glob_files": self.glob_files,
          "grep_text": self.grep_text,
          "inspect_pdf": self.inspect_pdf,
      }
      fn = handlers.get(name)
      if fn is None:
        return f"error: there is no tool named {name}"
      return await self._spill_if_large(await fn(**args))
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    tout = self.budget.exec_timeout(timeout_sec, cap, self.session.time_left())
    result = await self.session.exec(command, tout)
    note = " (timed out)" if result.get("timed_out") else ""
    out = result.get("output") or "(no output)"
    return f"exit code {result['exit_code']}{note}\n{out}"

  async def read_file(
      self,
      path: str,
      start_line: int | None = None,
      end_line: int | None = None,
  ) -> str:
    data = await self.session.read_file(self.resolve(path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect with "
          "inspect_pdf (for PDFs) or bash (python3, unzip -l, etc.)."
      )
    text = data.decode("utf-8", "replace")
    if not text:
      return "(empty file)"
    if start_line is None and end_line is None:
      return text
    lines = text.splitlines()
    s = max(1, int(start_line or 1))
    e = min(len(lines), int(end_line or len(lines)))
    if s > len(lines):
      return f"(start_line {s} > total lines {len(lines)})"
    chunk = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
    return f"[{path} lines {s}-{e} of {len(lines)}]\n{chunk}"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    size = await self.session.write_file(
        self.resolve(path), content, append=bool(append)
    )
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    resolved = self.resolve(path)
    text = (await self.session.read_file(resolved)).decode("utf-8", "replace")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context or "
          "set replace_all=true"
      )
    updated = text.replace(old_text, new_text, -1 if replace_all else 1)
    await self.session.write_file(resolved, updated)
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  async def glob_files(self, root: str, pattern: str = "*") -> str:
    r = shlex.quote(self.resolve(root))
    p = shlex.quote(pattern or "*")
    cmd = f"find {r} -maxdepth 6 -name {p} 2>/dev/null | sort | head -n 200"
    return await self.bash(cmd, timeout_sec=30)

  async def grep_text(
      self, path: str, pattern: str, case_insensitive: bool = False
  ) -> str:
    flag = "-i" if case_insensitive else ""
    target = shlex.quote(self.resolve(path))
    pat = shlex.quote(pattern)
    cmd = (
        f"grep -rnE {flag} --binary-files=without-match -- {pat} {target} "
        "2>/dev/null | head -n 120"
    )
    return await self.bash(cmd, timeout_sec=30)

  async def inspect_pdf(
      self, path: str, first_page: int = 1, last_page: int = 5
  ) -> str:
    resolved = self.resolve(path)
    fp = max(1, int(first_page or 1))
    lp = max(fp, min(fp + 15, int(last_page or fp + 4)))
    script = (
        "import shutil, subprocess, sys\n"
        f"p = {resolved!r}\n"
        f"f, l = {fp}, {lp}\n"
        "if shutil.which('pdfinfo'):\n"
        "    print('=== pdfinfo ===')\n"
        "    r = subprocess.run(['pdfinfo', p], capture_output=True, text=True)\n"
        "    print(r.stdout[:1200])\n"
        "if shutil.which('pdftotext'):\n"
        "    print(f'=== pdftotext pages {f}-{l} ===')\n"
        "    r = subprocess.run(['pdftotext', '-layout', '-f', str(f), '-l', str(l), p, '-'], capture_output=True, text=True)\n"
        "    print(r.stdout or '(no embedded text; PDF may be scanned/vector)')\n"
        "    sys.exit(0)\n"
        "for mod in ('pypdf', 'PyPDF2', 'fitz'):\n"
        "    try:\n"
        "        m = __import__(mod)\n"
        "        if mod == 'fitz':\n"
        "            doc = m.open(p)\n"
        "            print(f'pages={len(doc)}')\n"
        "            for i in range(f-1, min(l, len(doc))):\n"
        "                print(f'--- page {i+1} ---\\n' + doc[i].get_text())\n"
        "        else:\n"
        "            rd = m.PdfReader(p)\n"
        "            print(f'pages={len(rd.pages)}')\n"
        "            for i in range(f-1, min(l, len(rd.pages))):\n"
        "                print(f'--- page {i+1} ---\\n' + (rd.pages[i].extract_text() or ''))\n"
        "        sys.exit(0)\n"
        "    except Exception:\n"
        "        pass\n"
        "print('No PDF text extractor found (install-free fallback: inspect via python3).')\n"
    )
    return await self.bash(f"python3 -c {shlex.quote(script)}", timeout_sec=60)
