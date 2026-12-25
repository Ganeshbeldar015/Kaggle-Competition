# VeriGate-PLE: Gate-Verified, Prefix-Stable Agent Harness for Physical-Engineering's Last Exam

**Submission Repo:** `[INSERT STANDALONE GITHUB REPO URL AFTER CREATION]`  
**Commit SHA (`git rev-parse HEAD`):** `[INSERT 40-CHAR SHA AFTER LIVE DEV RUN & FINAL COMMIT]`  
**Target Stage 2 Model (`submission.yaml`):** `google-cloud/gemini-4-neon`  
**Local Dev Model / Judge Disclosure:** `[INSERT EXACT DEV MODEL & JUDGE_MODEL USED FOR artifacts/]`  
**License:** Apache-2.0 (code) · CC BY 4.0 (writeup)

> **Headline Finding:** *(Draft — replace bracketed placeholders with measured `eval/run.py` results once `HF_TOKEN` + model API key + Docker-enabled eval host run completes.)* On Physical-Engineering's Last Exam (PLE), models lose the bulk of their score not on isolated textbook math, but on **hard safety/feasibility gates** (`s = 0.4p + 0.6·G·O'`, where a single failure sets `G = 0` and caps the task at `0.40`), **context rot / KV-cache thrashing** on 100+ turn trajectories, and **deliverable packaging defects**. **VeriGate-PLE** combines (1) a **zero-token deterministic pre-finish gate** (AST/stub/ZIP/XLSX-error/IFC/PDF/symlink checks while KV-cache is warm), (2) a **bounded independent peer verifier**, (3) an **append-only prefix compaction invariant**, (4) **model-aware tiered reasoning effort** + stall-pivot guard, and (5) **separate LLM-call vs. tool-call telemetry** in a minimal Apache-2.0 harness (`serve.py` + `harness.py`).

---

## 1. Insight & Failure Analysis (25 pts)

In physical engineering tasks, breaking even one hard safety, code, clearance, or format constraint sets `G = 0`, collapsing reward to `0.4p`. In the official Pi starter's public 29-task dev baseline (mean `0.4912`, median `0.516`), **4 tasks (13.8%) scored `0.0`** and **9 tasks (31.0%) landed in `(0, 0.4)`** — meaning **44.8%** of tasks suffered either total failure or the `G = 0` ceiling. On executable-check tasks alone, **10 of 15 scored `≤ 0.40`**.

We also highlight a critical **dev → hidden discipline shift**:
- Dev (29 tasks): Mechanical `24.1%` (7), Electrical `31.0%` (9), Civil `31.0%` (9), Structural `13.8%` (4) → M+E = **`55.2%`**.
- Hidden (56 tasks): **Mechanical `41.1%` (23)**, **Electrical `32.1%` (18)**, Civil `16.1%` (9), Structural `10.7%` (6) → M+E = **`73.2%`**.

Over-tuning solely on dev civil/structural prompts risks missing **73.2%** of the hidden test set.

### Controlled Ablation Table (Stratified Pilot / Dev-29)

| Variant | Env Flag Toggle | Dev Mean | `G=0` / `≤0.40` Count | Zeros | Mean LLM Calls | Cache Hit % | Est. Cost / Task |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`custom-openai` equivalent) | All flags `0`, `in_place_prune` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| + Structured 5-Phase + Contract | `ENABLE_STRUCTURED_PHASES=1` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| + Smart Tools (spill + line-slice + PDF) | `ENABLE_SMART_TOOLS=1` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| + Zero-Token Preflight Gate | `ENABLE_HARD_GATE_AUDIT=1` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| + Bounded LLM Peer Verifier (≤2 rounds) | `ENABLE_LLM_VERIFIER=1` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| + Append-Only Prefix + Tiered Effort + Stall Guard | `ENABLE_PARETO_CONTROLS=1`, `append_only` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### What Failed / Did Not Help
- **In-place tool-output pruning during normal turns**: Mutating `messages[i]["content"]` mid-run breaks exact-prefix KV-caching across cloud/local engines, increasing uncached re-prefill tokens. Switching to `COMPACT_STRATEGY=append_only` keeps `messages[]` immutable until `COMPACT_AT_TOKENS` (`150k`).
- **Blind LiteLLM offline spend caps**: Public audit work showed 7 of 11 sponsored models lacked prices in LiteLLM `1.90.0`'s bundled offline cost map (logging `$0`). We added explicit internal `MAX_LLM_CALLS` and `MAX_TOTAL_TOKENS` budget guards independent of external proxy pricing.
- *(Add negative ablation results from live dev runs here.)*

---

## 2. Engineering Reasoning Walkthrough (25 pts)

*(After the live 29-task run, insert one concrete dev-task trajectory walkthrough — e.g. `data-hall-mep-routing`, `lv-cable-sizing`, or `roof-deck-design` — comparing step-by-step against a licensed engineer's workflow:)*
1. **Document reconnaissance & precedence** (addenda/RFIs overriding older sheets).
2. **Contract checklist** (`/tmp/ple_state/contract.json`: deliverable paths, codes/editions, SI/US units, hard gates `G`).
3. **Scripted calculation / modeling** (avoiding mental math and unit drops).
4. **Deterministic preflight + peer verifier catch** (exact defect caught before release, e.g., `#REF!`, missing file, unit mismatch, or clearance violation).
5. **Licensed-engineer gap analysis** (where reasoning held up vs. where it took shortcuts).

---

## 3. Cross-Model Generalizability (15 pts)

Published `ple-bench.com` 56-task ranges already show harness choice swings Gemini 4 models dramatically: **Gemini 4 Neon** (`0.450 → 0.525`, Δ`0.075`), **Gemini 4 Hydrogen** (`0.291 → 0.437`, Δ`0.146`), and **Gemini 4 Carbon** (`0.238 → 0.468`, Δ`0.230`), whereas **Claude Opus 5.5** is tighter (`0.464 → 0.486`, Δ`0.022`). **VeriGate-PLE** enforces strict per-model parameter guards (`ple_agent/budget.py`, `ple_agent/llm_client.py`): no `thinkingBudget` on Gemini 4/Helium, no `temperature`/`top_p`/forced `tool_choice` on Claude Opus 5.5, explicit `cache_control` marks only for Claude, and exact `reasoning_effort` allowlists.

### Dev-29 Cross-Model Comparison Table

| Model (`model_api`) | Family | Baseline Dev-29 | VeriGate-PLE Dev-29 | Δ Score | Tokens / Task | Est. Cost / Task |
|---|---|---:|---:|---:|---:|---:|
| `google-cloud/gemini-4-neon` (submitted target) | Gemini | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `[SECOND MODEL, e.g. gemini-4-hydrogen or gpt-oss-120b]` | `[FAMILY]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

*(Document which changes helped every model universally vs. helped only one model family.)*

---

## 4. Efficiency & Scaling (20 pts)

Harbor's `serve_requests` field reports container tool RPCs rather than LLM forward passes. **VeriGate-PLE** separates `llm_calls` from `tool_calls` and tracks `cached_tokens / prompt_tokens` explicitly. Three mechanisms keep the harness on the **performance–cost Pareto frontier**:
- **Zero-token deterministic preflight** catches structural/format/formula/stub errors at zero LLM token cost before invoking any verifier call.
- **Append-only prefix stability** preserves KV-cache hits until `150k` tokens (avoiding both cache thrashing and >`200k` context rot).
- **Tiered reasoning effort** routes `recon`/`compact`/`finish` turns to `medium` while reserving `high`/`xhigh` for `solve`, `verify`, and `repair`.
- **Automatic output spill to `/tmp/ple_state/cmd_N.log`** keeps oversized solver logs from bloating every future turn while letting the agent `grep` exact lines on demand.

*(Embed `fig2_score_vs_cost.png` here after running `scripts/make_figures.py --results-json ...` and report the exact plateau budget + remaining headroom.)*

---

## 5. Architecture, Visuals & Reproducibility (15 pts)

- **Cover Image:** `figures/cover_image.png`
- **Figure 1 (Architecture):** `figures/fig1_architecture.png`
- **Figure 2 (Score vs. Cost):** `figures/fig2_score_vs_cost.png` *(currently verified public harness-sensitivity reference; regenerate with `--results-json` after live eval)*
- **Figure 3 (Failure Breakdown & Discipline Shift):** `figures/fig3_failure_breakdown.png` *(currently public starter buckets + exact dev→hidden shift; regenerate with `--summary-json` after live eval)*

### Verification Completed (Kaggle CPU CI `ganeshbeldar/verigate-ple-ci` v7 — All 6/6 Passed)
- Static hygiene, secret scan, LF endings, and artifact size checks (`scripts/check_repo_clean.py`).
- Live upstream `google-research/ple` `kit/spec.py` + `kit/models.py` validation (`verigate-ple`, `google-cloud/gemini-4-neon`, 12 sponsored models recognized).
- Offline unit & stress tests (`tests/test_llm_and_budget.py`, `tests/test_context_and_verifier.py`, `tests/test_advanced_edge_cases.py` — **14/14 passing**): includes a **10-defect, 0-false-positive preflight matrix** catching missing/empty/stub/syntax-error files, OpenXML **uncached Excel formulas (`<f>` without `<v>`)** & `t="e"` errors, corrupt `.docx`/`.zip`, ZIP case collisions, nested `.py` errors, empty IFC4 models, and invalid PDFs; a **150-tool lazy MCP catalog** (`mcp_find`/`mcp_call`); and **GPT-6 Responses API** round-tripping. (CI v1 caught and fixed `verifier.py` f-string escaping and `budget.py` dynamic margin bugs!)
- End-to-end WebSocket protocol test (`tests/e2e_ws_harness_test.py` — caught and fixed `harness.py` root relative-import bug in CI v2/v3!): streaming SSE, `400` parameter fallback, `429` retry, MCP relay, zero-token preflight block & repair, bounded LLM verifier `REPAIR` & `PASS`, separate telemetry (`llm_calls=6`, `tool_calls=3`, `cache_hit_rate=0.75`, `effort_counts={"medium": 2, "high": 4}`), and mid-task `cancel` handling (`done` frame emitted).
- Output spill-to-`/tmp/ple_state/cmd_1.log` verified (`18,138` chars returned vs `25,012` chars saved).
- All 4 writeup visuals rendered on Kaggle compute and visually inspected (`fig1_architecture.png` polished in v5 to eliminate all crossing arrows).

### Still Required Before Final Submission
1. Run `MODE=full ./scripts/run_eval_pipeline.sh <ple_clone>` on a Docker-enabled Linux/WSL2 host with `HF_TOKEN` and model API credentials to generate real `artifacts/` and pass `kit check --cancel-test --rebuild` (`ready to submit`).
2. Re-run `scripts/analyze_runs.py` and `scripts/make_figures.py` on real `manifest.json` / ablation outputs.
3. Replace all `[PENDING]` fields above, confirm total length ≤ 2,000 words, attach the standalone GitHub repo URL + 40-char SHA, and click **Submit** on Kaggle.
