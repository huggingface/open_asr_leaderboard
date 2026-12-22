#!/bin/bash
# Local script to submit HF Jobs for TelegramMessenger/TinyASR on the English short-form sets (+ VoiceCodeBench).
# TinyASR is a CPU library (Rust, C API): the jobs run on the h200 flavor like the other models, but only use its
# host CPU cores (--workers clips at once, see run_eval.py), not the GPU.
# Usage: HF_TOKEN=hf_... bash submit_jobs.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ───────────────────────────────────────────────────────────
SPACE="${SPACE:-hf-audio/open-asr-leaderboard-tinyasr}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
DEFAULT_DATASET_PATH="${DEFAULT_DATASET_PATH:-hf-audio/open-asr-leaderboard}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Set USE_LOCAL_SCRIPT=0 to run the copy of run_eval.py baked into the Space instead.
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py tinyasr_runtime.py) || exit 1

# Set USE_LOCAL_NORMALIZER=0 to use the Space's normalizer/ instead of the local one.
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner)

# ── Model (pinned revision of the TelegramMessenger/TinyASR Hub repo) ────────
# English uses the en-es-it-pt pack; run_eval.py picks it from the language.
MODEL_ID="TelegramMessenger/TinyASR"
REVISION="444b8ff30da9237f4b0e9532bf483d158dde40cb"
LANGUAGE="en"
BATCH_SIZE="${BATCH_SIZE:-64}"     # clips per timed batch
# Clips transcribed at once: unset = the job's own CPU allowance (run_eval*.py default).
WORKERS_ARG="${WORKERS:+--workers=${WORKERS}}"
MODEL_CONFIGS=("${MODEL_ID}")

# ── Datasets: "name split [dataset_path]" ─────────────────────────────────────
# dataset_path defaults to $DEFAULT_DATASET_PATH when omitted.
# An entry that names its own repo (e.g. VoiceArena/Monsoon_en_IN_test) passes no
# config name: the first field is only a label for selection and result files.
DATASET_CONFIGS=(
    "ami_cleaned test"
    "gigaspeech_cleaned test"
    "voxpopuli_cleaned_aa test"
    "earnings22_cleaned_aa_chunked test ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "spgispeech test"
    "urgent2024 test"
    "urgent2024_clean test"
    "monsoon_en_in test VoiceArena/Monsoon_en_IN_test"
    "voice_code_bench test besimple-ai/voice-code-bench"
)
# Optional: restrict this run to specific datasets, matched against the first
# field of each DATASET_CONFIGS entry, e.g.:
#   ONLY_DATASETS="monsoon_en_in" bash <this script>
filter_only_datasets || exit 1
vcb_init

# Job output goes to $JOB_LOG_DIR/<name>.log when that is set, else nowhere.
job_log() { if [[ -n "${JOB_LOG_DIR:-}" ]]; then echo "${JOB_LOG_DIR}/$1.log"; else echo /dev/null; fi; }

for MODEL_ID in "${MODEL_CONFIGS[@]}"; do
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "================================================================================"
    echo "  Evaluating: ${MODEL_ID} @ ${REVISION}"
    echo "================================================================================"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT DATASET_PATH <<< "$cfg"
        if [[ -n "$DATASET_PATH" ]]; then
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config
        JOB_BATCH_SIZE="$BATCH_SIZE"
        # VoiceCodeBench recordings are 35-123 s long: fewer clips per batch.
        [[ "$DATASET_PATH" == "$VCB_DATASET_PATH" ]] && JOB_BATCH_SIZE=16

        echo "Submitting job: model=${MODEL_ID} dataset_path=${DATASET_PATH} dataset=${DATASET} split=${SPLIT} batch_size=${JOB_BATCH_SIZE}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 8h \
            --secrets HF_TOKEN \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "hf.co/spaces/${SPACE}" \
            bash -c "
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                PYTHONPATH=/app python run_eval.py \
                    --model_id=${MODEL_ID} \
                    --revision=${REVISION} \
                    --language=${LANGUAGE} \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --batch_size=${JOB_BATCH_SIZE} \
                    ${WORKERS_ARG} \
                    --max_eval_samples=-1 &&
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

    vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
done

# VoiceCodeBench CTEM, if it was evaluated: one grading job per model, then CTEM and WER are printed.
vcb_grade
