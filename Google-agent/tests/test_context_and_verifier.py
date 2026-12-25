# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Offline unit tests for append-only context, stall guard, and verifier."""

from __future__ import annotations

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

from ple_agent.context import (
    StallGuard,
    clip_middle,
    cut_index_for_summary,
    estimate_prompt_tokens,
    replace_with_summary,
)
from ple_agent.telemetry import Telemetry, estimate_cost_usd
from ple_agent.verifier import (
    build_preflight_script,
    extract_candidate_outputs,
    parse_preflight_output,
    parse_verifier_verdict,
)


class TestContextAndVerifier(unittest.TestCase):

  def test_clip_and_compaction_boundary(self):
    text = "A" * 500 + "B" * 500
    c = clip_middle(text, 200)
    self.assertIn("characters cut", c)
    self.assertTrue(c.startswith("A"))
    self.assertTrue(c.endswith("B"))

    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(8):
      msgs.append({"role": "assistant", "tool_calls": [{"id": f"c{i}"}]})
      msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 200})
    cut = cut_index_for_summary(msgs, keep_tail=5)
    self.assertIsNotNone(cut)
    self.assertNotEqual(msgs[cut]["role"], "tool")
    compacted = replace_with_summary(msgs, cut, "state notes")
    self.assertEqual(compacted[0]["role"], "system")
    self.assertEqual(compacted[1]["role"], "user")
    self.assertIn("state notes", compacted[2]["content"])
    self.assertGreater(estimate_prompt_tokens(msgs), 0)

  def test_stall_guard_triggers_once_then_resets(self):
    sg = StallGuard(fail_threshold=3, repeat_threshold=4)
    self.assertIsNone(sg.observe("bash", {"command": "ls"}, "exit code 1\nboom"))
    self.assertIsNone(sg.observe("bash", {"command": "ls"}, "exit code 1\nboom"))
    nudge = sg.observe("bash", {"command": "ls"}, "exit code 1\nboom")
    self.assertIsNotNone(nudge)
    self.assertIn("STALL GUARD", nudge)
    # Resets after nudging.
    self.assertIsNone(sg.observe("bash", {"command": "ls"}, "exit code 1\nboom"))

  def test_extract_candidates_and_real_preflight_execution(self):
    instr = (
        "Read input from /app/files/spec.pdf and write your final Python solver "
        "to /app/files/job/output/solution.py and package /filesystem/run/output/submission.zip."
    )
    cands = extract_candidate_outputs(instr)
    self.assertIn("/app/files/job/output/solution.py", cands)
    self.assertIn("/filesystem/run/output/submission.zip", cands)

    with tempfile.TemporaryDirectory() as tmp:
      td = pathlib.Path(tmp)
      bad_py = td / "solution.py"
      bad_py.write_text("pass\n", encoding="utf-8")
      bad_xlsx = td / "broken.xlsx"
      with zipfile.ZipFile(bad_xlsx, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", "<sheetData><c><v>#REF!</v></c></sheetData>")
      good_ifc = td / "model.ifc"
      good_ifc.write_text(
          "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=IFCPROJECT('id');\nENDSEC;\nEND-ISO-10303-21;\n",
          encoding="utf-8",
      )
      good_zip = td / "submission.zip"
      with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("summary.md", "Verified design margin 1.42.")
      bad_pdf = td / "report.pdf"
      bad_pdf.write_bytes(b"NOTAPDF")

      script = build_preflight_script(
          [str(bad_py), str(bad_xlsx), str(good_ifc), str(good_zip), str(bad_pdf)],
          str(td),
      )
      # Run script without python3 heredoc wrapper on Windows if bash absent.
      py_body = script.split("\n", 1)[1].rsplit("\nPLE_AUDIT_EOF", 1)[0]
      proc = subprocess.run(
          [sys.executable, "-c", py_body],
          capture_output=True,
          text=True,
          timeout=30,
          check=True,
      )
      rep = parse_preflight_output(proc.stdout)
      joined = "\n".join(rep["hard_failures"])
      self.assertIn("STUB python file", joined)
      self.assertIn("EXCEL FORMULA ERROR", joined)
      self.assertIn("INVALID PDF header", joined)
      self.assertNotIn("model.ifc", joined)
      self.assertNotIn("submission.zip", joined)
      self.assertIn("IFC entities=1", rep["snapshots"][str(good_ifc)])

  def test_verifier_verdict_and_telemetry(self):
    v = parse_verifier_verdict('```json\n{"verdict":"REPAIR","issues":["wrong units: kips vs lbs"]}\n```')
    self.assertEqual(v["verdict"], "REPAIR")
    self.assertEqual(len(v["issues"]), 1)
    # Fail-open on garbage output.
    self.assertEqual(parse_verifier_verdict("looks great")["verdict"], "PASS")

    tel = Telemetry("gemini-4-neon")
    tel.record_llm("recon", "medium", 1000, 100, 800)
    tel.record_tool()
    tel.record_tool()
    snap = tel.snapshot()
    self.assertEqual(snap["llm_calls"], 1)
    self.assertEqual(snap["tool_calls"], 2)
    self.assertAlmostEqual(snap["cache_hit_rate"], 0.8)
    self.assertTrue(snap["cost_is_estimate_only"])
    self.assertGreater(estimate_cost_usd("gemini-4-neon", 1_000_000, 800_000, 100_000), 0)


if __name__ == "__main__":
  unittest.main()
