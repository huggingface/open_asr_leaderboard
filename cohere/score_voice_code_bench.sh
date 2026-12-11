#!/usr/bin/env bash
# Grade VoiceCodeBench CTEM locally with the upstream scorer on one GPU, e.g. in the
# vllm/vllm-openai:v0.28.0-cu129 image. Nothing is uploaded.
set -euo pipefail
if [[ -z ${RESULTS_ROOT:-} && -z ${RUN_ID:-} ]]; then
    echo "Set RESULTS_ROOT or reuse the RUN_ID from the completed inference run." >&2
    exit 2
fi
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/config.sh"
PYTHON=${VCB_PYTHON:-${PYTHON:-python3}}
VCB_VERIFIER_WORKERS=${VCB_VERIFIER_WORKERS:-64}
VCB_CACHE_ROOT=${VCB_CACHE_ROOT:-"$OASR_ROOT/voice-code-bench-cache/$RUN_ID"}

mkdir -p "$OASR_ROOT/tmp" "$OASR_ROOT/hf-home" "$VCB_CACHE_ROOT"
export TMPDIR="$OASR_ROOT/tmp"
export HF_HOME="$OASR_ROOT/hf-home"
export HF_DATASETS_CACHE="$OASR_ROOT/hf-datasets"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON" -m pip install -r "$REPO_ROOT/requirements/requirements_voice_code_bench_scoring.txt"
package_dir=$("$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
from normalizer.voice_code_bench import DATASET_ID, DATASET_REVISION

print(snapshot_download(
    DATASET_ID,
    repo_type="dataset",
    revision=DATASET_REVISION,
    allow_patterns=["pyproject.toml", "README.md", "LICENSE", "scripts/voice_code_bench/**"],
))
PY
)
"$PYTHON" -m pip install --no-deps "$package_dir"

for model_label in "${MODEL_LABELS[@]}"; do
    model_settings "$model_label"
    manifest="$RESULTS_ROOT/$model_label/results/MODEL_${MODEL_FOLDER}_DATASET_besimple-ai-voice-code-bench_default_test.jsonl"
    if [[ ! -f $manifest ]]; then
        echo "Missing complete VoiceCodeBench manifest: $manifest" >&2
        exit 2
    fi
    # The judge serves on port 8000; wait until the previous manifest's server has released it.
    until "$PYTHON" -c 'import socket; socket.socket().bind(("127.0.0.1", 8000))' 2>/dev/null; do
        sleep 10
    done
    "$PYTHON" -m normalizer.voice_code_bench \
        --manifest "$manifest" \
        --verifier-cache "$VCB_CACHE_ROOT/$model_label.json" \
        --verifier-mode live-fill \
        --verifier-workers "$VCB_VERIFIER_WORKERS"
    "$PYTHON" - "$manifest" <<'PY'
import json
from pathlib import Path
import sys

manifest = Path(sys.argv[1])
metadata = json.loads(manifest.with_suffix(".metadata.json").read_text(encoding="utf-8"))
ctem = json.loads(manifest.with_suffix(".ctem.json").read_text(encoding="utf-8"))
print(
    f"VoiceCodeBench: WER {metadata['wer_percent']:.2f}% / RTFx {metadata['rtfx']:.2f}; "
    f"CTEM {ctem['ctem_percent']:.2f}% ({ctem['correct_entities']}/{ctem['total_entities']})"
)
PY
done
