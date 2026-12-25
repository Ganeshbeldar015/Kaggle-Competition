# Google — Agent Harness on Physical-Engineering's Last Exam (`VeriGate-PLE`)

Section mirror inside `Ganeshbeldar015/Kaggle-Competition` (`main`).

> **Important Repo-Root Note:** Kaggle requires `submission.yaml`, `serve.py`, `harness.py`, `LICENSE`, and unpacked `artifacts/` **at the root of the submitted GitHub repo**. Keep the standalone submission repo (`D:\WorkSpace\ple-agent-harness`, pushed to its own GitHub repository) clean for Kaggle submission, and mirror source/tests/scripts/figures/writeup drafts here (without nested `.git` or heavy `artifacts/`).

## Layout

| Folder | Contents |
|---|---|
| `harness/` | Clean mirror of standalone `verigate-ple` submission (`submission.yaml`, `serve.py`, `harness.py`, `taskbridge.py`, `ple_agent/`, `LICENSE`) |
| `tests/` | Offline unit tests + real WebSocket E2E protocol test |
| `scripts/` | Hygiene audit, turn-key Docker/PLE eval runner (`run_eval_pipeline.sh`), failure analyzer, figure generator |
| `kaggle_ci/` | Self-contained Kaggle CPU CI kernel (`ganeshbeldar/verigate-ple-ci`) — runs all tests, live upstream `kit.spec` check, E2E WS test, and figure generation on **Kaggle compute** |
| `figures/` | Downloaded verified outputs from Kaggle CI (`cover_image.png`, `fig1_architecture.png`, `fig2_score_vs_cost.png`, `fig3_failure_breakdown.png`) |
| `experiments/` | Kaggle CI JSON report (`ci_report.json`) + future live dev-run summaries |
| `writeup/` | Draft Kaggle Writeup (`<= 2,000` words) mapped to all 5 Stage 1 rubric criteria |

## Current Status

- [x] Modular `VeriGate-PLE` harness built (Apache-2.0, zero secrets, zero task hard-coding)
- [x] Single-flag ablation toggles (`ENABLE_STRUCTURED_PHASES`, `ENABLE_SMART_TOOLS`, `ENABLE_HARD_GATE_AUDIT`, `ENABLE_LLM_VERIFIER`, `ENABLE_PARETO_CONTROLS`, `EFFORT_POLICY`, `COMPACT_STRATEGY`)
- [x] **Kaggle CPU CI v7 (`ganeshbeldar/verigate-ple-ci`) — ALL 6/6 STEPS PASSED** (`hygiene`, live upstream `kit/spec.py` validation for `google-cloud/gemini-4-neon`, **14/14 unit & stress tests** incl. 10-defect zero-false-positive preflight matrix with OpenXML uncached Excel formula detection + 150-tool lazy `mcp_find`/`mcp_call` + GPT-6 Responses round-trip, real WebSocket E2E protocol test, output spill check, 4 figures rendered remotely)
- [ ] Create standalone GitHub repo for `D:\WorkSpace\ple-agent-harness` & push (required for repo-root `submission.yaml`, `serve.py`, `harness.py`, `LICENSE`, `artifacts/`)
- [ ] Run Docker `kit check` & 29-task `eval/run.py` (`artifacts/`) on a Docker-enabled Linux/WSL2 host with `HF_TOKEN` + LLM/Vertex API key
- [ ] Replace `[PENDING]` writeup figures/tables with live dev-run numbers & submit Kaggle Writeup before **Jan 6, 2027 05:29 AM IST**
