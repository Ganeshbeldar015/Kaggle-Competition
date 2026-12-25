#!/usr/bin/env bash
# Turn-key evaluation & submission gate runner for a Docker-enabled Linux/WSL2 host.
# Usage:
#   HF_TOKEN=... MODEL_PROXY_URL=... MODEL_PROXY_KEY=... ./scripts/run_eval_pipeline.sh /path/to/ple
set -euo pipefail

PLE_DIR="${1:-../ple}"
ENTRY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ENV_FILE:-${PLE_DIR}/local.env}"
MODE="${MODE:-pilot}"   # pilot | full | validate

echo "=== VeriGate-PLE pipeline: ENTRY=${ENTRY_DIR} PLE=${PLE_DIR} MODE=${MODE} ==="
python3 "${ENTRY_DIR}/scripts/check_repo_clean.py" "${ENTRY_DIR}"

cd "${PLE_DIR}"
uv run python -m kit validate "${ENTRY_DIR}"

if [[ "${MODE}" == "validate" ]]; then
  exit 0
fi

uv run python -m kit check "${ENTRY_DIR}" --env-file "${ENV_FILE}" --cancel-test

if [[ "${MODE}" == "pilot" ]]; then
  # Stratified 6-task pilot (all 4 disciplines + checks/checks-judge + M/E bias).
  TASKS="wind-diaphragm-shear,roof-deck-design,data-center-site-model,lv-cable-sizing,data-hall-mep-routing,heat-rejection-life-cycle-cost"
  uv run python eval/run.py "${ENTRY_DIR}" --env-file "${ENV_FILE}" --tasks "${TASKS}" --no-export
elif [[ "${MODE}" == "full" ]]; then
  uv run python eval/run.py "${ENTRY_DIR}" --env-file "${ENV_FILE}"
  uv run python -m kit artifacts "${ENTRY_DIR}"
  uv run python -m kit check "${ENTRY_DIR}" --env-file "${ENV_FILE}" --cancel-test --rebuild
  uv run python eval/run.py --artifacts "${ENTRY_DIR}" --env-file "${ENV_FILE}"
else
  echo "Unknown MODE=${MODE} (use validate|pilot|full)" >&2
  exit 2
fi
