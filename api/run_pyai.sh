#!/bin/bash
# Convenience runner for evaluating PyAI Hear via api/run_api.sh.
# Usage:
#   PYAI_API_KEY=<key> HF_TOKEN=<token> bash api/run_pyai.sh
#   PYAI_API_KEY=<key> DATASETS="ami_cleaned:test" RESULTS_BUCKET="" bash api/run_pyai.sh

set -euo pipefail

: "${PYAI_API_KEY:?Set PYAI_API_KEY in the environment before running.}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL="${MODEL:-pyai/pyai-hear 8}"
exec bash "${SCRIPT_DIR}/run_api.sh"
