# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Comprehensive stress & edge-case tests executed on Kaggle CPU CI."""

from __future__ import annotations

import asyncio
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from ple_agent.budget import BudgetGuard
from ple_agent.config import Config
from ple_agent.llm_client import response_input
from ple_agent.tools import Toolbox
from ple_agent.verifier import build_preflight_script, parse_preflight_output


def run_preflight_local(paths: list[str], cwd: pathlib.Path) -> dict:
  script = build_preflight_script(paths, str(cwd))
  py_body = script.split("\n", 1)[1].rsplit("\nPLE_AUDIT_EOF", 1)[0]
  proc = subprocess.run(
      [sys.executable, "-c", py_body],
      capture_output=True,
      text=True,
      timeout=30,
      check=True,
  )
  return parse_preflight_output(proc.stdout)


class TestAdvancedEdgeCases(unittest.TestCase):

  def test_ten_defect_preflight_matrix_and_zero_false_positives(self):
    """Tests 10 real engineering deliverable defect types + 1 clean bundle."""
    with tempfile.TemporaryDirectory() as tmp:
      td = pathlib.Path(tmp)

      # 1. Missing required file
      missing = str(td / "output" / "solution.py")
      # 2. Empty file
      empty_md = td / "empty.md"
      empty_md.write_text("", encoding="utf-8")
      # 3. Python stub
      stub_py = td / "stub.py"
      stub_py.write_text('"""doc"""\npass\n', encoding="utf-8")
      # 4. Python syntax error
      syntax_py = td / "bad_syntax.py"
      syntax_py.write_text("def f(:\n  return 1\n", encoding="utf-8")
      # 5. XLSX uncached formula (<f> without <v>)
      uncached_xlsx = td / "uncached.xlsx"
      with zipfile.ZipFile(uncached_xlsx, "w") as zf:
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row r="1"><c r="A1"><f>1+2</f></c></row></sheetData></worksheet>',
        )
      # 6. XLSX error cell (t="e")
      err_xlsx = td / "err.xlsx"
      with zipfile.ZipFile(err_xlsx, "w") as zf:
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row r="1"><c r="A1" t="e"><v>#DIV/0!</v></c></row></sheetData></worksheet>',
        )
      # 7. Corrupt DOCX
      bad_docx = td / "memo.docx"
      bad_docx.write_bytes(b"corrupt docx bytes")
      # 8. Empty IFC (0 entities)
      bad_ifc = td / "empty.ifc"
      bad_ifc.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n", encoding="utf-8")
      # 9. Invalid PDF
      bad_pdf = td / "sheet.pdf"
      bad_pdf.write_bytes(b"not a pdf")
      # 10. submission.zip with case collision + nested uncached xlsx + syntax error py
      bad_zip = td / "bad_submission.zip"
      with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("Report.md", "a")
        zf.writestr("report.md", "b")
        zf.writestr("calc.py", "def broken(:\n")

      rep = run_preflight_local(
          [
              missing,
              str(empty_md),
              str(stub_py),
              str(syntax_py),
              str(uncached_xlsx),
              str(err_xlsx),
              str(bad_docx),
              str(bad_ifc),
              str(bad_pdf),
              str(bad_zip),
          ],
          td,
      )
      joined = "\n".join(rep["hard_failures"])
      expectations = [
          ("missing", "MISSING deliverable"),
          ("empty", "EMPTY deliverable"),
          ("stub_py", "STUB python file"),
          ("syntax_py", "SYNTAX ERROR"),
          ("uncached_xlsx", "UNCACHED EXCEL FORMULAS"),
          ("err_xlsx", "EXCEL FORMULA ERROR"),
          ("bad_docx", "CORRUPT ZIP/OFFICE"),
          ("bad_ifc", "EMPTY IFC"),
          ("bad_pdf", "INVALID PDF header"),
          ("case_collision", "CASE COLLISION inside ZIP"),
          ("nested_py", "calc.py"),
      ]
      for label, needle in expectations:
        self.assertIn(needle, joined, f"Defect not caught: {label}")

      # Clean passing Mechanical/Electrical submission.zip MUST yield 0 hard failures!
      clean_zip = td / "clean_submission.zip"
      with zipfile.ZipFile(clean_zip, "w") as zf:
        zf.writestr("calc.py", "voltage_drop_pct = 1.82\nassert voltage_drop_pct <= 3.0\n")
        zf.writestr("design_basis.json", json.dumps({"code": "NEC 2023", "vd_pct": 1.82}))
        zf.writestr(
            "model.ifc",
            "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=IFCPROJECT('ok');\nENDSEC;\nEND-ISO-10303-21;\n",
        )
        import io
        xb = io.BytesIO()
        with zipfile.ZipFile(xb, "w") as xf:
          xf.writestr(
              "xl/worksheets/sheet1.xml",
              '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
              '<sheetData><row r="1"><c r="A1"><f>1+2</f><v>3</v></c></row></sheetData></worksheet>',
          )
        zf.writestr("schedule.xlsx", xb.getvalue())
        db = io.BytesIO()
        with zipfile.ZipFile(db, "w") as df:
          df.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("memo.docx", db.getvalue())
      clean_rep = run_preflight_local([str(clean_zip)], td)
      self.assertEqual(clean_rep["hard_failures"], [], f"False positive: {clean_rep}")

  def test_large_mcp_catalog_uses_find_and_call(self):
    """When MCP catalog exceeds 128 tools, harness exposes lazy mcp_find/mcp_call."""
    class LargeMCPSess:
      workdir = "/app"
      limits = {"exec_timeout_sec": 60}
      mcp_servers = [{"name": "apps", "url": "http://127.0.0.1:9999/mcp/"}]
      def time_left(self): return 3600
      async def log(self, m): pass
      async def http(self, url, method, headers, body, timeout_sec=120):
        req = json.loads(body.decode("utf-8"))
        m = req["method"]
        if m == "initialize":
          out = {"jsonrpc": "2.0", "id": req["id"], "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
        elif m == "tools/list":
          out = {
              "jsonrpc": "2.0",
              "id": req["id"],
              "result": {
                  "tools": [
                      {
                          "name": f"cad_sheet_op_{i}",
                          "description": f"Inspect engineering drawing sheet {i} voltage drop" if i == 42 else f"Generic op {i}",
                          "inputSchema": {"type": "object", "properties": {"sheet": {"type": "integer"}}},
                      }
                      for i in range(150)
                  ]
              },
          }
        elif m == "tools/call":
          out = {"jsonrpc": "2.0", "id": req["id"], "result": {"content": [{"type": "text", "text": "sheet42_ok"}]}}
        else:
          out = {"jsonrpc": "2.0", "id": req.get("id"), "result": {}}
        return {"ok": True, "status": 200, "headers": {"content-type": "application/json"}, "body": json.dumps(out).encode("utf-8"), "truncated": False}

    cfg = Config.from_env()
    tb = Toolbox(LargeMCPSess(), cfg, BudgetGuard(240, 900, 220, 18_000_000))
    section = asyncio.run(tb.connect_mcp())
    names = [t["function"]["name"] for t in tb.tools]
    self.assertIn("mcp_find", names)
    self.assertIn("mcp_call", names)
    self.assertNotIn("apps__cad_sheet_op_0", names)
    self.assertIn("apps__cad_sheet_op_42", section)
    found = asyncio.run(tb.dispatch("mcp_find", {"query": "voltage drop"}))
    self.assertIn("apps__cad_sheet_op_42", found)
    called = asyncio.run(tb.dispatch("mcp_call", {"tool": "apps__cad_sheet_op_42", "arguments": {"sheet": 42}}))
    self.assertEqual(called, "sheet42_ok")

  def test_responses_api_roundtrip_conversion(self):
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "ok", "output_items": [{"type": "reasoning", "encrypted_content": "abc"}, {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "res"},
    ]
    items = response_input(msgs)
    self.assertEqual(items[2]["type"], "reasoning")
    self.assertEqual(items[2]["encrypted_content"], "abc")
    self.assertEqual(items[4]["type"], "function_call_output")
    self.assertEqual(items[4]["call_id"], "call_1")


if __name__ == "__main__":
  unittest.main()
