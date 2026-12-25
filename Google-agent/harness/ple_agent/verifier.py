# Copyright 2026 VeriGate-PLE Contributors
# Licensed under the Apache License, Version 2.0
"""Zero-token deterministic pre-finish gate + bounded LLM peer verifier."""

from __future__ import annotations

import json
import re
from typing import Any

import taskbridge

from .prompts import VERIFIER_SYSTEM, VERIFIER_USER

# Generic path extraction from task instructions (zero hardcoded task IDs).
ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(/(?:app|filesystem)/[A-Za-z0-9_./-]{2,200})"
)
OUTPUT_HINT_RE = re.compile(
    r"\b(output|deliver|submission|solution|write|save|create|produce|generate|"
    r"export|place|put|store|result|final|package|report|memo|workbook|model)\b",
    re.I,
)
TRAILING_PUNCT = ".,;:)`'\"!?"
MAX_ARTIFACT_FILE_BYTES = 95 * 1024 * 1024  # GitHub 100 MiB safety cap


def extract_candidate_outputs(instruction: str) -> list[str]:
  """Extracts likely output file paths mentioned in the task instruction."""
  candidates: list[str] = []
  seen: set[str] = set()
  for m in ABS_PATH_RE.finditer(instruction or ""):
    raw = m.group(1).rstrip(TRAILING_PUNCT)
    if raw in seen or raw.endswith("/"):
      continue
    start = max(0, m.start() - 100)
    end = min(len(instruction), m.end() + 40)
    context = instruction[start:end]
    low = raw.lower()
    is_output_named = any(
        k in low
        for k in ("/output/", "/submission/", "submission.zip", "solution.py", "model.ifc")
    )
    if is_output_named or OUTPUT_HINT_RE.search(context):
      candidates.append(raw)
      seen.add(raw)
  return candidates[:20]


def build_preflight_script(candidate_paths: list[str], workdir: str) -> str:
  """Builds a stdlib-only Python audit script executed inside the task container."""
  payload = json.dumps({"candidates": candidate_paths, "workdir": workdir})
  return f"""python3 - <<'PLE_AUDIT_EOF'
import ast, csv, io, json, os, re, xml.etree.ElementTree as ET, zipfile

cfg = json.loads({payload!r})
candidates = cfg["candidates"]
report = {{
    "hard_failures": [],
    "warnings": [],
    "checked_files": [],
    "snapshots": {{}},
}}
ERROR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!")
STUB_RE = re.compile(r"\\b(TBD|FIXME|PLACEHOLDER)\\b")
SKIP_DIRS = {{".git", "__pycache__", ".venv", "node_modules", ".cache"}}

def scan_text_stubs(path, text):
    hits = []
    for i, line in enumerate(text.splitlines()[:800], 1):
        if STUB_RE.search(line):
            hits.append(f"L{{i}}: {{line.strip()[:80]}}")
            if len(hits) >= 5:
                break
    if hits:
        report["warnings"].append(f"{{path}}: placeholder markers found: " + "; ".join(hits))

def audit_xlsx_stream(label, xf):
    bad = xf.testzip()
    if bad is not None:
        report["hard_failures"].append(f"CORRUPT XLSX member {{bad}} in {{label}}")
        return
    uncached_count = 0
    error_cells = []
    for xn in xf.namelist():
        if not (xn.startswith("xl/worksheets/") and xn.endswith(".xml")):
            continue
        raw = xf.read(xn)
        txt = raw.decode("utf-8", errors="ignore")
        for tok in ERROR_TOKENS:
            if tok in txt:
                error_cells.append(f"{{xn}}:{{tok}}")
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            report["hard_failures"].append(f"MALFORMED XLSX XML {{xn}} in {{label}}: {{exc}}")
            continue
        for elem in root.iter():
            tag = elem.tag.split("}}")[-1]
            if tag != "c":
                continue
            ref = elem.attrib.get("r", "?")
            if elem.attrib.get("t") == "e":
                error_cells.append(f"{{xn}}:{{ref}}(t=e)")
            has_f = False
            has_v = False
            for child in elem:
                ctag = child.tag.split("}}")[-1]
                if ctag == "f":
                    has_f = True
                elif ctag == "v" and (
                    (child.text is not None and child.text != "")
                    or elem.attrib.get("t") == "str"
                ):
                    has_v = True
            if has_f and not has_v:
                uncached_count += 1
    if error_cells:
        report["hard_failures"].append(
            f"EXCEL FORMULA ERROR {{error_cells[:8]}} in {{label}}"
        )
    if uncached_count > 0:
        report["hard_failures"].append(
            f"UNCACHED EXCEL FORMULAS ({{uncached_count}} cell(s) have <f> without cached <v>) in {{label}} — recalculate via LibreOffice headless before finishing"
        )

def audit_py_text(label, src):
    tree = ast.parse(src, filename=label)
    body = tree.body
    if not body or all(
        isinstance(n, (ast.Pass, ast.Expr))
        and not (isinstance(n, ast.Expr) and not isinstance(n.value, ast.Constant))
        for n in body
    ):
        report["hard_failures"].append(f"STUB python file (no executable logic): {{label}}")
    if "NotImplementedError" in src:
        report["warnings"].append(f"{{label}}: contains NotImplementedError")
    scan_text_stubs(label, src)

def audit_ifc_text(label, txt):
    for marker in ("ISO-10303-21;", "HEADER;", "DATA;", "ENDSEC;", "END-ISO-10303-21;"):
        if marker not in txt:
            report["hard_failures"].append(f"INVALID IFC missing {{marker}} in {{label}}")
    entities = len(re.findall(r"=\\s*IFC[A-Z0-9_]+\\(", txt))
    if entities == 0:
        report["hard_failures"].append(f"EMPTY IFC (0 IFC entities) in {{label}}")
    return entities

def inspect_file(path, required=False):
    if not os.path.lexists(path):
        if required:
            report["hard_failures"].append(f"MISSING deliverable: {{path}}")
        return
    if os.path.islink(path):
        report["hard_failures"].append(f"SYMLINK not allowed for deliverable: {{path}}")
        return
    if os.path.isdir(path):
        return
    size = os.path.getsize(path)
    report["checked_files"].append({{"path": path, "size": size}})
    if size == 0:
        report["hard_failures"].append(f"EMPTY deliverable (0 bytes): {{path}}")
        return
    if size > {MAX_ARTIFACT_FILE_BYTES}:
        report["hard_failures"].append(f"OVERSIZE (>95 MiB): {{path}} ({{size}} bytes)")
        return
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".py":
            src = open(path, "r", encoding="utf-8", errors="replace").read()
            audit_py_text(path, src)
            report["snapshots"][path] = src[:1200]
        elif ext == ".json":
            raw = open(path, "r", encoding="utf-8").read()
            json.loads(raw)
            report["snapshots"][path] = raw[:800]
        elif ext == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    report["hard_failures"].append(f"CORRUPT ZIP member {{bad}} in {{path}}")
                names = zf.namelist()
                if not names:
                    report["hard_failures"].append(f"EMPTY ZIP archive: {{path}}")
                lower_seen = {{}}
                for n in names:
                    if n.startswith("/") or ".." in n.split("/"):
                        report["hard_failures"].append(f"UNSAFE ZIP path {{n}} in {{path}}")
                    if "__MACOSX/" in n:
                        report["warnings"].append(f"{{path}}: contains __MACOSX metadata")
                    ln = n.lower().rstrip("/")
                    if ln in lower_seen and lower_seen[ln] != n.rstrip("/"):
                        report["hard_failures"].append(
                            f"CASE COLLISION inside ZIP: {{lower_seen[ln]}} vs {{n}} in {{path}}"
                        )
                    lower_seen[ln] = n.rstrip("/")
                empty_m = [i.filename for i in zf.infolist() if not i.is_dir() and i.file_size == 0]
                if empty_m:
                    report["warnings"].append(f"{{path}}: empty zip entries: {{empty_m[:5]}}")
                report["snapshots"][path] = "ZIP members: " + ", ".join(names[:40])
                for n in names:
                    nl = n.lower()
                    if nl.endswith(".xlsx"):
                        try:
                            with zipfile.ZipFile(io.BytesIO(zf.read(n))) as xf:
                                audit_xlsx_stream(f"{{path}}::{{n}}", xf)
                        except zipfile.BadZipFile:
                            report["hard_failures"].append(f"CORRUPT nested XLSX {{path}}::{{n}}")
                    elif nl.endswith((".docx", ".pptx")):
                        try:
                            with zipfile.ZipFile(io.BytesIO(zf.read(n))) as of:
                                if of.testzip() is not None:
                                    report["hard_failures"].append(f"CORRUPT nested Office file {{path}}::{{n}}")
                        except zipfile.BadZipFile:
                            report["hard_failures"].append(f"CORRUPT nested Office file {{path}}::{{n}}")
                    elif nl.endswith(".py"):
                        try:
                            audit_py_text(f"{{path}}::{{n}}", zf.read(n).decode("utf-8", errors="replace"))
                        except SyntaxError as exc:
                            report["hard_failures"].append(f"SYNTAX ERROR in {{path}}::{{n}}: {{exc}}")
                    elif nl.endswith(".json"):
                        try:
                            json.loads(zf.read(n).decode("utf-8"))
                        except Exception as exc:
                            report["hard_failures"].append(f"INVALID JSON in {{path}}::{{n}}: {{exc}}")
                    elif nl.endswith(".ifc"):
                        audit_ifc_text(f"{{path}}::{{n}}", zf.read(n).decode("utf-8", errors="replace"))
        elif ext == ".xlsx":
            with zipfile.ZipFile(path, "r") as xf:
                audit_xlsx_stream(path, xf)
            report["snapshots"][path] = f"XLSX valid zip ({{size}} bytes)"
        elif ext in (".docx", ".pptx"):
            with zipfile.ZipFile(path, "r") as of:
                bad = of.testzip()
                if bad is not None:
                    report["hard_failures"].append(f"CORRUPT OFFICE member {{bad}} in {{path}}")
                if not of.namelist():
                    report["hard_failures"].append(f"EMPTY OFFICE archive: {{path}}")
            report["snapshots"][path] = f"Office archive valid ({{size}} bytes)"
        elif ext == ".ifc":
            txt = open(path, "r", encoding="utf-8", errors="replace").read()
            entities = audit_ifc_text(path, txt)
            report["snapshots"][path] = f"IFC entities={{entities}}, size={{size}} bytes"
        elif ext == ".pdf":
            with open(path, "rb") as pf:
                head = pf.read(16)
                pf.seek(max(0, size - 1024))
                tail = pf.read(1024)
            if not head.startswith(b"%PDF-"):
                report["hard_failures"].append(f"INVALID PDF header in {{path}}")
            if b"%%EOF" not in tail:
                report["warnings"].append(f"{{path}}: missing %%EOF trailer")
            report["snapshots"][path] = f"PDF header ok, size={{size}} bytes"
        elif ext == ".csv":
            with open(path, "r", encoding="utf-8", errors="replace", newline="") as cf:
                rows = [r for _, r in zip(range(50), csv.reader(cf))]
            if not rows:
                report["hard_failures"].append(f"EMPTY CSV rows in {{path}}")
            else:
                widths = set(len(r) for r in rows if r)
                if len(widths) > 1:
                    report["warnings"].append(f"{{path}}: inconsistent CSV column counts {{sorted(widths)}}")
            report["snapshots"][path] = "\\n".join(",".join(r) for r in rows[:8])[:800]
        elif ext in (".md", ".txt", ".yaml", ".yml"):
            txt = open(path, "r", encoding="utf-8", errors="replace").read()
            scan_text_stubs(path, txt)
            report["snapshots"][path] = txt[:1200]
    except SyntaxError as exc:
        report["hard_failures"].append(f"SYNTAX ERROR in {{path}}: {{exc}}")
    except zipfile.BadZipFile:
        report["hard_failures"].append(f"CORRUPT ZIP/OFFICE container: {{path}}")
    except Exception as exc:
        report["warnings"].append(f"{{path}}: audit warning {{type(exc).__name__}}: {{exc}}")

for p in candidates:
    pl = p.lower()
    req = any(k in pl for k in ("/output/", "/submission/", "submission.zip", "solution.py", "model.ifc"))
    inspect_file(p, required=req)

for base in ("/app/output", "/app/files", "/filesystem"):
    if not os.path.isdir(base):
        continue
    seen_count = 0
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in files:
            full = os.path.join(root, fn)
            if full not in [c["path"] for c in report["checked_files"]]:
                if any(k in full.lower() for k in ("/output/", "/submission/")):
                    inspect_file(full, required=False)
                    seen_count += 1
                    if seen_count >= 25:
                        break
        if seen_count >= 25:
            break

if not report["checked_files"] and not report["hard_failures"]:
    report["warnings"].append("No explicit output deliverable files were detected yet in /output/ or /submission/.")

print(json.dumps(report))
PLE_AUDIT_EOF"""


def parse_preflight_output(output: str) -> dict[str, Any]:
  """Extracts the JSON audit report from container bash output."""
  for line in reversed((output or "").splitlines()):
    line = line.strip()
    if line.startswith("{") and line.endswith("}"):
      try:
        parsed = json.loads(line)
        if isinstance(parsed, dict) and "hard_failures" in parsed:
          return parsed
      except json.JSONDecodeError:
        continue
  return {
      "hard_failures": [],
      "warnings": ["Preflight script did not emit parseable JSON."],
      "checked_files": [],
      "snapshots": {},
  }


def format_preflight_feedback(report: dict[str, Any]) -> str:
  fails = report.get("hard_failures") or []
  warns = report.get("warnings") or []
  lines = ["[PREFLIGHT HARD-GATE AUDIT FAILED — FIX BEFORE FINISHING]"]
  for f in fails:
    lines.append(f"- FAIL: {f}")
  for w in warns[:6]:
    lines.append(f"- WARN: {w}")
  lines.append("Fix the failures above, re-verify by script, then summarize your final deliverables.")
  return "\n".join(lines)


def build_verifier_messages(
    instruction: str,
    preflight_report: dict[str, Any],
    draft_summary: str,
) -> list[dict[str, Any]]:
  snaps = preflight_report.get("snapshots") or {}
  snap_text = (
      "\n\n".join(f"--- {k} ---\n{v}" for k, v in list(snaps.items())[:8])
      or "(no text snapshots collected)"
  )
  audit_summary = json.dumps(
      {
          "hard_failures": preflight_report.get("hard_failures") or [],
          "warnings": preflight_report.get("warnings") or [],
          "checked_files": preflight_report.get("checked_files") or [],
      },
      indent=2,
  )
  return [
      {"role": "system", "content": VERIFIER_SYSTEM},
      {
          "role": "user",
          "content": VERIFIER_USER.format(
              instruction=instruction[:12_000],
              preflight_report=audit_summary[:6000],
              deliverable_snapshot=snap_text[:8000],
              draft_summary=draft_summary[:4000],
          ),
      },
  ]


def parse_verifier_verdict(raw_text: str) -> dict[str, Any]:
  text = (raw_text or "").strip()
  text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
  match = re.search(r"\{.*\}", text, flags=re.S)
  if match:
    try:
      data = json.loads(match.group(0))
      if isinstance(data, dict):
        verdict = str(data.get("verdict") or "PASS").upper()
        issues = data.get("issues") or []
        if not isinstance(issues, list):
          issues = [str(issues)]
        return {
            "verdict": "REPAIR" if verdict == "REPAIR" and issues else "PASS",
            "issues": [str(i) for i in issues[:8]],
            "notes": str(data.get("notes") or ""),
        }
    except json.JSONDecodeError:
      pass
  # Fail open on unparseable reviewer JSON to never stall a completed task.
  return {"verdict": "PASS", "issues": [], "notes": "unparseable verifier reply"}


async def run_preflight(
    session: taskbridge.Session, instruction: str
) -> dict[str, Any]:
  candidates = extract_candidate_outputs(instruction)
  script = build_preflight_script(candidates, session.workdir)
  res = await session.exec(script, 60)
  return parse_preflight_output(res.get("output") or "")
