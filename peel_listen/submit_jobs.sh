#!/bin/bash
# Local script to submit HF Jobs for BananaPeelLabs/peel-listen-1 on the English short-form sets (+ VoiceCodeBench).
# The model's 8-bit operators only have CPU kernels: the jobs run on the h200 flavor like the other models, but only
# use its host CPU cores (--workers clips at once, see run_eval.py), not the GPU.
# Usage: RESULTS_BUCKET=owner/bucket HF_TOKEN=hf_... bash peel_listen/submit_jobs.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ───────────────────────────────────────────────────────────
# The CPU image of TinyASR has the leaderboard's Python packages. sherpa-onnx is the only one missing.
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-tinyasr@sha256:2b3c750fc1745aed377b013b74e45a0786f93c96797e80cf8bc941cac4b82e07}"    # tag 20261222
SHERPA_ONNX_VERSION="2.0.4"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
FLAVOR="${FLAVOR:-h200}"
TIMEOUT="${TIMEOUT:-8h}"    # per job
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# The image has no copy of this run_eval.py or of normalizer/, so the local ones are always used.
USE_LOCAL_SCRIPT=1
USE_LOCAL_NORMALIZER=1
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner)

# ── Model (pinned revision of the Hub repo) ──────────────────────────────────
MODEL_ID="BananaPeelLabs/peel-listen-1"
REVISION="53107e98fa259856a11193e615781767f2d0a968"
MODEL_FOLDER="${MODEL_ID//\//-}"
BATCH_SIZE="${BATCH_SIZE:-1024}"   # clips per timed batch
# Clips transcribed at once: unset = every core the job may use (run_eval.py default).
WORKERS_ARG="${WORKERS:+--workers=${WORKERS}}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:--1}"

# ── Datasets ─────────────────────────────────────────────────────────────────
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
filter_only_datasets || exit 1
vcb_init

# Job output goes to $JOB_LOG_DIR/<name>.log when that is set, else nowhere.
job_log() { if [[ -n "${JOB_LOG_DIR:-}" ]]; then echo "${JOB_LOG_DIR}/$1.log"; else echo /dev/null; fi; }

echo "Evaluating: ${MODEL_ID} @ ${REVISION}"
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET SPLIT DATASET_PATH <<< "$cfg"
    if [[ -n "$DATASET_PATH" ]]; then
        DATASET_CONFIG=""
    else
        DATASET_PATH="$DEFAULT_DATASET_PATH"
        DATASET_CONFIG="$DATASET"
    fi
    vcb_dataset_config
    DATASET_REVISION_ARG=$(dataset_revision_arg "$DATASET_PATH") || exit 1

    echo "Submitting job: dataset_path=${DATASET_PATH} dataset=${DATASET} split=${SPLIT} batch_size=${BATCH_SIZE}"

    NAMESPACE_ARG=""
    [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

    hf jobs run \
        --flavor "$FLAVOR" \
        --timeout "$TIMEOUT" \
        --secrets HF_TOKEN \
        ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
        "$IMAGE" \
        bash -c "
            ${LOCAL_NORMALIZER_INJECT}
            ${LOCAL_SCRIPT_INJECT}
            pip install -q sherpa-onnx==${SHERPA_ONNX_VERSION} sherpa-onnx-core==${SHERPA_ONNX_VERSION} &&
            PYTHONPATH=/app python run_eval.py \
                --model_id=${MODEL_ID} \
                --revision=${REVISION} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET_CONFIG} \
                ${DATASET_REVISION_ARG} \
                --split=${SPLIT} \
                --batch_size=${BATCH_SIZE} \
                ${WORKERS_ARG} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results/${MODEL_FOLDER} &&
            cp results/*.jsonl /results/${MODEL_FOLDER}/
        " > "$(job_log "${DATASET}")" 2>&1 &
done
if [ -n "$ORG_NAME" ]; then
    echo "For live status see: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
else
    echo "For live status see: https://huggingface.co/settings/jobs"
fi

wait
echo "All jobs finished for ${MODEL_ID}."
sleep 10  # allow time for the last results to be flushed to the bucket

mkdir -p "./results/${MODEL_FOLDER}"
RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
    --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
    --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
    --expected "${#DATASET_CONFIGS[@]}")

PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}')
"

# VoiceCodeBench CTEM, if it was evaluated: one grading job, then CTEM and WER are printed.
vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
vcb_grade
