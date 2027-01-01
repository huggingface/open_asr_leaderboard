#!/bin/bash
# Local script to submit HF Jobs for Hojo ASR V2 evaluation.
# Usage: HF_TOKEN=hf_... bash submit_jobs.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hojoai/open-asr-leaderboard-hojo-asr:v2-0.2.0}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
MAX_NEW_TOKENS=500  

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Set USE_LOCAL_SCRIPT=1 to run your local run_eval.py instead of the version
# baked into the image (useful for iterating without rebuilding the image).
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py) || exit 1

# Set USE_LOCAL_NORMALIZER=1 to inject your local normalizer/ package into the
# job (so normalizer changes take effect without rebuilding the image).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models ────────────────────────────────────────────────────────────────────
MODEL_CONFIGS=(
    "HojoAI/Hojo-ASR-V2 d3b6e52878d869cbf0d0532c42c60c52b0ad644a"
)

# ── Datasets ─────────────────────────────────────────────────────────────────
# Recordings of 35-123 s; run_eval.py transcribes them in 30 s chunks.
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-64}"
add_batch_sizes || exit 1
filter_only_datasets || exit 1
vcb_init


# ── Submit one job per model/dataset combination ─────────────────────────────
for MODEL_CFG in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID MODEL_REVISION <<< "$MODEL_CFG"
    MODEL_FOLDER="${MODEL_ID//\//-}"
    JOB_LOG_DIR="./results/${MODEL_FOLDER}/job_logs/$(date -u +%Y%m%dT%H%M%S)"
    mkdir -p "${JOB_LOG_DIR}"
    JOB_PIDS=()
    JOB_DATASETS=()

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID}"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT BATCH_SIZE DATASET_PATH <<< "$cfg"
        if [[ -n "$DATASET_PATH" ]]; then
            # Entry names its own repo: pass no config. Such repos hold a single
            # (default) config, and the name here is just a label.
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config
        DATASET_REVISION_ARG=$(dataset_revision_arg "$DATASET_PATH") || exit 1
        # The default limit fits short clips; VoiceCodeBench recordings run to 123 s, which would cut the text off.
        JOB_MAX_NEW_TOKENS="$MAX_NEW_TOKENS"
        [[ "$DATASET_PATH" == "$VCB_DATASET_PATH" ]] && JOB_MAX_NEW_TOKENS=2048

        echo "Submitting job: model=${MODEL_ID} dataset_path=${DATASET_PATH} dataset=${DATASET} split=${SPLIT} batch_size=${BATCH_SIZE}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 8h \
            --secrets HF_TOKEN \
            --env HF_AUDIO_DECODER_BACKEND="soundfile" \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "$IMAGE" \
            bash -c "
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                PYTHONPATH=/app /opt/venvs/fa/bin/python run_eval.py \
                    --model_id=${MODEL_ID} \
                    --revision=${MODEL_REVISION} \
                    --dataset_path=${DATASET_PATH} ${DATASET_REVISION_ARG} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --device=0 \
                    --batch_size=${BATCH_SIZE} \
                    --max_eval_samples=-1 \
                    --max_new_tokens=${JOB_MAX_NEW_TOKENS} &&
                mkdir -p /results/${MODEL_FOLDER} &&
                cp results/*.jsonl /results/${MODEL_FOLDER}/
            " > "${JOB_LOG_DIR}/${DATASET}.log" 2>&1 &
        JOB_PIDS+=("$!")
        JOB_DATASETS+=("${DATASET}")
    done
    if [ -n "$ORG_NAME" ]; then
        echo "For live status see: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
    else
        echo "For live status see: https://huggingface.co/settings/jobs"
    fi

    JOB_FAILED=0
    for i in "${!JOB_PIDS[@]}"; do
        if ! wait "${JOB_PIDS[$i]}"; then
            echo "ERROR: ${JOB_DATASETS[$i]} job command failed; see ${JOB_LOG_DIR}/${JOB_DATASETS[$i]}.log" >&2
            JOB_FAILED=1
        fi
    done
    [[ "$JOB_FAILED" == 0 ]] || exit 1
    echo "All job commands finished for ${MODEL_ID}."
    sleep 10  # allow time for the last results to be flushed to the bucket

    mkdir -p "./results/${MODEL_FOLDER}"
    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#DATASET_CONFIGS[@]}") || exit 1

    PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}')
" || exit 1

    vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
done

# VoiceCodeBench CTEM, if it was evaluated: one grading job per model, then CTEM and WER are printed.
vcb_grade
