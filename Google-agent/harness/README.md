# VeriGate-PLE

**Gate-Verified, Prefix-Stable Autonomous Engineering Agent Harness** for [Physical-Engineering's Last Exam (PLE)](https://www.kaggle.com/competitions/physical-engineerings-last-exam).

Licensed under **Apache-2.0**. Contains **zero API keys** and **zero task-specific hard-coding**.

## Architecture

| File | Role |
|---|---|
| `submission.yaml` | Entry config (`model_api: google-cloud/gemini-4-neon`, ablation env flags, `uv` build under `/opt/harness/venv`) |
| `serve.py` | Root WebSocket server entrypoint using `taskbridge.py` (`0.0.0.0:$PORT`, `ping_interval=None`) |
| `harness.py` | 5-phase engineering loop (`Recon → Contract → Commit-Early Execute → Zero-Token Preflight & Peer Verifier → Package`) |
| `taskbridge.py` | Verbatim serve protocol bridge from `google-research/ple` |
| `ple_agent/config.py` | Single-flag ablation toggles (`ENABLE_STRUCTURED_PHASES`, `ENABLE_SMART_TOOLS`, `ENABLE_HARD_GATE_AUDIT`, `ENABLE_LLM_VERIFIER`, `ENABLE_PARETO_CONTROLS`, `EFFORT_POLICY`, `COMPACT_STRATEGY`) |
| `ple_agent/budget.py` | Model-aware `reasoning_effort` allowlists, tiered effort routing, time/LLM-call/token guards |
| `ple_agent/llm_client.py` | Streaming OpenAI-compatible client (Gemini thought signatures, Claude signed thinking + cache marks, GPT-6 Responses API fallback, retry backoff, forbidden-param guards) |
| `ple_agent/context.py` | Append-only prefix-stable compaction (plus `in_place_prune` ablation mode) and `StallGuard` loop detector |
| `ple_agent/tools.py` | `bash` (with auto output spill to `/tmp/ple_state/`), `read_file` (line slicing), `write_file`, `edit_file`, `glob_files`, `grep_text`, `inspect_pdf`, and smart MCP discovery (`mcp_find` / `mcp_call`) |
| `ple_agent/verifier.py` | Zero-token deterministic preflight gate (AST, stub, ZIP/XLSX error scan, IFC STEP markers, PDF magic/EOF, JSON/CSV, symlink/95 MiB checks) + bounded independent LLM peer verifier (`REPAIR` capped at `MAX_REPAIR_ROUNDS`) |
| `ple_agent/telemetry.py` | Tracks `llm_calls` separately from `tool_calls`, KV-cache hit rate, per-phase effort/tokens, and indicative cost estimates |

## Key Design Decisions

1. **Hard-gate cliff protection (`s = 0.4p + 0.6·G·O'`)**: Zero-token deterministic preflight catches missing/empty/corrupt/stub deliverables and Excel `#REF!`/`#DIV/0!`/`#VALUE!`/`#NAME?`/`#N/A`/`#NUM!` errors **before** accepting a finish, while KV-cache is warm.
2. **Append-only prefix invariant**: Avoids mutating older tool results on normal turns so KV-cache prefixes stay valid across 100+ turn engineering trajectories.
3. **Hidden-set discipline shift readiness**: Hidden test tasks shift heavily toward Mechanical (41.1%) and Electrical (32.1%) = **73.2%** vs. 55.2% on dev; prompts and gates explicitly cover all 4 disciplines.
4. **Separate LLM-call vs. tool-call telemetry**: Avoids Harbor's `serve_requests` blind spot and tracks budget ceilings even when offline LiteLLM cost maps omit sponsored models.

## Running Verification & Dev Evaluation

On a Docker-enabled Linux/WSL2 host with `google-research/ple` cloned next to this repo and `local.env` configured (never committed):

```bash
# 1. Offline unit tests + hygiene + E2E WebSocket test
python3 -m unittest discover -s tests
python3 tests/e2e_ws_harness_test.py
python3 scripts/check_repo_clean.py

# 2. Official PLE validation & container smoke/MCP/cancel check
MODE=pilot ./scripts/run_eval_pipeline.sh ../ple

# 3. Full 29-task dev run + artifact check + offline re-grade
MODE=full ./scripts/run_eval_pipeline.sh ../ple
```

## Generating Writeup Figures

```bash
python3 scripts/analyze_runs.py artifacts/manifest.json experiments/
python3 scripts/make_figures.py --out-dir figures/ --summary-json experiments/dev_summary.json
```
