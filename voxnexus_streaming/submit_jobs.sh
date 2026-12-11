#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VOXNEXUS_PACKAGE_DIR="${SCRIPT_DIR}"
exec bash "${SCRIPT_DIR}/../voxnexus/submit_jobs.sh" "$@"
