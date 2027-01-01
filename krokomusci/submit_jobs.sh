#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ "${1:-}" != "" && "${1:-}" != --dry-run ]]; then
    echo 'Usage: [RESULTS_BUCKET=OWNER/BUCKET] bash krokomusci/submit_jobs.sh [--dry-run]' >&2
    exit 2
fi

RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
if [[ ! "$RESULTS_BUCKET" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    echo 'RESULTS_BUCKET must be in OWNER/BUCKET form.' >&2
    exit 2
fi

# Pinned container image built from the Banafo/KrokoMusci-OpenASR Space (hf-audio/open-asr-leaderboard-krokomusci).
# Its suite.json is the reference suite for the published aggregates; override with IMAGE=...
image="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-krokomusci:20261222}"
run_id="krokomusci-openasr-$(date -u +%Y%m%dT%H%M%SZ)-$$-${RANDOM}"
manifest="${run_id}/voice_code_bench/results/MODEL_Banafo-KrokoMusci_DATASET_besimple-ai-voice-code-bench_default_test.jsonl"

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
upstream_dir=$(dirname "$script_dir")
# Shared helpers (scripts/submit_utils.sh): the pinned dataset revisions, ONLY_DATASETS filtering, VoiceCodeBench.
source "$upstream_dir/scripts/submit_utils.sh"

# Datasets: the default English list (set ONLY_DATASETS to a space-separated list of its names to run a subset).
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
DATASET_PINS=("${DEFAULT_ENGLISH_DATASET_PINS[@]}")

filter_only_datasets || exit 1
vcb_init

# evaluate.py entries: "dataset_name config split [repo]", with config - for a repo's default config.
KM_ENTRIES=()
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r name split dataset_path <<< "$cfg"
    if [[ -z "$dataset_path" ]]; then
        KM_ENTRIES+=("$name $name $split")
    elif [[ "$dataset_path" == "$VCB_DATASET_PATH" ]]; then
        KM_ENTRIES+=("$name default $split $dataset_path")
    else
        KM_ENTRIES+=("$name - $split $dataset_path")
    fi
done

dataset_configs=$(printf '%s\n' "${KM_ENTRIES[@]}")
dataset_pins=$(printf '%s\n' "${DATASET_PINS[@]}")
KM_DATASET_CONFIGS="$dataset_configs" KM_DATASET_PINS="$dataset_pins" \
    python -c 'import runpy, sys; runpy.run_path(sys.argv[1])["load_suite"]()' "$script_dir/evaluate.py"

# Compress both evaluators and the checkout normalizer into one launch payload.
# Keep grader-only sources out of the ASR job, as upstream's local_normalizer_inject does.
payload=$(tar --exclude='normalizer/voice_arena_entity_maps' --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='normalizer/voice_code_bench_judge.py' --exclude='normalizer/voice_code_bench_prompt.txt' \
    -czf - -C "$script_dir" run_eval.py evaluate.py -C "$upstream_dir" normalizer | base64 | tr -d '\n')
overlay_sha256=$(printf '%s' "$payload" | python -c \
    'import base64, hashlib, sys; print(hashlib.sha256(base64.b64decode(sys.stdin.buffer.read(), validate=True)).hexdigest())')
checkout_revision=
checkout_dirty=
if checkout_revision=$(git -C "$upstream_dir" rev-parse --verify HEAD 2>/dev/null); then
    checkout_dirty=0
    checkout_changes=$(git -C "$upstream_dir" status --porcelain --untracked-files=normal -- krokomusci normalizer)
    if [[ -n "$checkout_changes" ]]; then
        checkout_dirty=1
    fi
fi
job_command=$(
    cat <<'JOB'
set -euo pipefail
# The image runs as an unprivileged user. Stage the overlay in a writable directory.
app_dir=$(mktemp -d /tmp/krokomusci-eval.XXXXXXXX)
cp -R /app/. "$app_dir/"
JOB
    printf "echo '%s' | base64 -d | tar --no-same-owner -xzf - -C \"\$app_dir\"\n" "$payload"
    cat <<'JOB'
cd "$app_dir"
export KM_LLM_PY=/opt/krokomusci/venv-llm/bin/python
reviewer_python=/opt/krokomusci/venv-reviewer/bin/python
export KM_FGA_SITE=/opt/krokomusci/venv-reviewer/lib/python3.12/site-packages
export KM_MODELS_DIR=/tmp/krokomusci-models
export KM_THREADS=4
export PYTHONPATH="$app_dir:$app_dir/qwen/code"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$KM_FGA_SITE/tensorrt_libs:$KM_FGA_SITE/nvidia/cu13/lib"
export HF_HUB_DISABLE_PROGRESS_BARS=1

nvidia-smi
"$reviewer_python" "$app_dir/fetch_models.py"
exec "$reviewer_python" "$app_dir/evaluate_fusion.py" \
    --model-id Banafo/Kroko-ASR-XL-EN-Offline \
    --model-revision 8c1fb9b89831c6cd9f63d0295f2ccb2be6da2964 \
    --output-dir "$KM_RESULTS" --mode full --batch-size 256 --workers 1 --beam 6 \
    --precision fp16 --min-audio-seconds 0.1 --opt-audio-seconds 10 --max-audio-seconds 40 \
    --warmup-steps 5
JOB
)
command_bytes=$(printf '%s' "$job_command" | wc -c)
if (( command_bytes >= 131072 )); then
    printf 'The evaluation command is %d bytes and exceeds the Linux job argument limit.\n' "$command_bytes" >&2
    exit 1
fi

output_dir="$script_dir/results/$run_id"
options=(
    --image "$image"
    --flavor h200 --timeout 90m --stage inference
    --secret HF_TOKEN --bucket "$RESULTS_BUCKET"
    --record "$output_dir/inference-job.json"
    --env "KM_RESULTS=/results/${run_id}"
    --env KM_SPEED_RECIPE=packed-retain
    --env "KM_DATASET_CONFIGS=$dataset_configs"
    --env "KM_DATASET_PINS=$dataset_pins"
    --env "KM_OVERLAY_SHA256=$overlay_sha256"
    --env "KM_CHECKOUT_REVISION=$checkout_revision"
    --env "KM_CHECKOUT_DIRTY=$checkout_dirty"
)
if [[ -n "${ORG_NAME:-}" ]]; then
    options+=(--namespace "$ORG_NAME")
fi
if [[ "${1:-}" == --dry-run ]]; then
    printf 'Image: %s\nGPU: H200\nJob command: %d bytes\n' "$image" "$command_bytes"
    printf 'Selected datasets:\n'
    printf '  %s\n' "${KM_ENTRIES[@]}"
    if (( VCB_COUNT > 0 )); then
        printf 'After successful inference, grade VoiceCodeBench with the official BF16 judge on H200.\nManifest: hf://buckets/%s/%s\n' "$RESULTS_BUCKET" "$manifest"
    fi
    exit 0
fi

printf 'Results directory: hf://buckets/%s/%s\n' "$RESULTS_BUCKET" "$run_id"
# Use the shared submitter so grading starts only after inference reaches COMPLETED.
python "$upstream_dir/scripts/run_voice_code_bench_job.py" "${options[@]}" -- bash -c "$job_command"
if (( VCB_COUNT == 0 )); then
    exit 0
fi

# The job can finish just before the bucket mount makes its last writes visible.
python - "$RESULTS_BUCKET" "$manifest" <<'PY'
import sys
from time import sleep

from huggingface_hub import HfApi

bucket, manifest = sys.argv[1:]
api = HfApi()
for attempt in range(12):
    if any(item.path == manifest and getattr(item, "size", 0) > 0
           for item in api.list_bucket_tree(bucket, prefix=manifest)):
        break
    if attempt < 11:
        sleep(5)
else:
    raise SystemExit(f"VoiceCodeBench manifest did not appear at hf://buckets/{bucket}/{manifest}")
PY

# The suite writes into a nested run directory. Pass its exact manifest path to the shared grader.
JOB_RECORD="$output_dir/voice-code-bench-grading-job.json" \
VCB_JUDGE=bf16 VERIFIER_MODE=live-fill ALLOW_PARTIAL=0 SCORING_FLAVOR=h200 \
SCORING_TIMEOUT="${SCORING_TIMEOUT:-45m}" vcb_submit_grading "$manifest"

PYTHONPATH="$upstream_dir" python "$upstream_dir/scripts/summarize_voice_code_bench.py" \
    --bucket "$RESULTS_BUCKET" --manifest-path "$manifest" --model-id Banafo/KrokoMusci \
    --run-id "$run_id" --judge bf16 --output-dir "$output_dir" --publish-to "${manifest%/*}"
