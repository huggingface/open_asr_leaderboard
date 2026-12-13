#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ "${1:-}" != "" && "${1:-}" != --dry-run ]]; then
    echo 'Usage: RESULTS_BUCKET=OWNER/BUCKET bash krokomusci/submit_jobs.sh [--dry-run]' >&2
    exit 2
fi

: "${RESULTS_BUCKET:?Set RESULTS_BUCKET to a private bucket you can write to, in OWNER/BUCKET form}"
if [[ ! "$RESULTS_BUCKET" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    echo 'RESULTS_BUCKET must be in OWNER/BUCKET form.' >&2
    exit 2
fi

# A reviewer can set SPACE_ID to a copy built from the reference revision.
# Hugging Face Jobs pulls the latest build of the selected Space.
space_id="${SPACE_ID:-Banafo/KrokoMusci-OpenASR}"
run_id="krokomusci-openasr-$(date -u +%Y%m%dT%H%M%SZ)-$$-${RANDOM}"
manifest="${run_id}/voice_code_bench/results/MODEL_Banafo-KrokoMusci_DATASET_besimple-ai-voice-code-bench_default_test.jsonl"

# Dataset ID, config (or - for the dataset's default config), split, and optionally its Hub repo.
# Edit this list or set ONLY_DATASETS to a space-separated list of dataset IDs.
DATASET_CONFIGS=(
    "ami ami_cleaned test"
    "voice_code_bench default test besimple-ai/voice-code-bench"
    "gigaspeech gigaspeech_cleaned test"
    "voxpopuli voxpopuli_cleaned_aa test"
    "earnings22 - test ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "spgispeech spgispeech test"
    "urgent2024_noisy urgent2024 test"
    "urgent2024_clean urgent2024_clean test"
    "monsoon - test VoiceArena/Monsoon_en_IN_test"
)
DATASET_PINS=(
    "hf-audio/open-asr-leaderboard de79e57adf9983993bcc72586d7313460825f5eb"
    "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked 27f7d0056d593231974a752ce03c1e965da69b3f"
    "ArtificialAnalysis/Earnings22-Cleaned-AA 5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276"
    "VoiceArena/Monsoon_en_IN_test bc1da7b42ef6e2853123c97bf6d22067e4802d11"
    "besimple-ai/voice-code-bench bef2824f83ef1c796f3e79731a3b0741708730df"
)

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
upstream_dir=$(dirname "$script_dir")
source "$upstream_dir/scripts/submit_utils.sh"
filter_only_datasets
vcb_init

dataset_configs=$(printf '%s\n' "${DATASET_CONFIGS[@]}")
dataset_pins=$(printf '%s\n' "${DATASET_PINS[@]}")
KM_DATASET_CONFIGS="$dataset_configs" KM_DATASET_PINS="$dataset_pins" \
    python -c 'import runpy, sys; runpy.run_path(sys.argv[1])["load_suite"]()' "$script_dir/evaluate.py"

# Compress both evaluators and the checkout normalizer into one launch payload.
# Keep grader-only sources out of the ASR job, as upstream's local_normalizer_inject does.
payload=$(tar --exclude='__pycache__' --exclude='*.pyc' \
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
# The Space image runs as an unprivileged user. Stage the overlay in a writable directory.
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
    --image "hf.co/spaces/$space_id"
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
    printf 'Space image: hf.co/spaces/%s\nGPU: H200\nJob command: %d bytes\n' "$space_id" "$command_bytes"
    printf 'Selected datasets:\n'
    printf '  %s\n' "${DATASET_CONFIGS[@]}"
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
