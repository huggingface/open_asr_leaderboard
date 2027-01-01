#!/bin/bash
# Local script to submit HF Jobs for nl1cs/vi-asr-2b evaluation (Vietnamese).
# Runs on the shared pinned Transformers image (cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222).
# If the image does not include CohereAsrV2ForConditionalGeneration, installs pinned transformers==5.27.1.
# Usage: RESULTS_BUCKET="<your-bucket>" HF_TOKEN=hf_... bash vi_asr/submit_jobs_ml.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-5.27.1}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
MODEL_LANGUAGE="${MODEL_LANGUAGE:-auto}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# The shared image does not contain vi_asr/run_eval_ml.py, so always inject it.
USE_LOCAL_SCRIPT=1
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_ml.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner) || exit 1

# ── Models: "model_id revision batch_size" ──────────────────────────────────
MODEL_CONFIGS=(
    "nl1cs/vi-asr-2b 9943f25e0b53a349445730c89354dcca0b1c1097 64"
)

SUPPORTED_LANGUAGES="vi"

# ── Datasets/languages: Vietnamese FLEURS and MCV ───────────────────────────
use_default_multilingual_datasets
filter_only_datasets_languages || exit 1

# ── Submit one job per model/dataset combination ────────────────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID REVISION BATCH_SIZE <<< "$model_cfg"
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID} @ ${REVISION} (batch_size=${BATCH_SIZE})"
    echo "████████████████████████████████████████████████████████████████████████████████"

    JOB_PIDS=()
    JOB_LOGS=()

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        CONFIG_NAME="${DATASET}_${LANGUAGE}"
        JOB_LOG="./results/${MODEL_FOLDER}/${CONFIG_NAME}.job.log"
        echo "Submitting job: model=${MODEL_ID} dataset=${DATASET_PATH} config=${CONFIG_NAME} batch_size=${BATCH_SIZE}"

        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            continue
        fi

        mkdir -p "./results/${MODEL_FOLDER}"
        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        DATASET_REVISION_ARG=$(dataset_revision_arg "${DATASET_PATH}") || exit 1
        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 4h \
            --secrets HF_TOKEN \
            --env HF_AUDIO_DECODER_BACKEND="soundfile" \
            --env USE_HUB_KERNELS="NO" \
            --env TOKENIZERS_PARALLELISM="false" \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "$IMAGE" \
            bash -c "
                set -eo pipefail
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                if ! python -c 'from transformers import CohereAsrV2ForConditionalGeneration' 2>/dev/null; then
                    pip install --no-cache-dir transformers==${TRANSFORMERS_VERSION}
                fi &&
                mkdir -p /app/eval_work && cd /app/eval_work &&
                PYTHONPATH=/app python /app/run_eval_ml.py \
                    --model_id=${MODEL_ID} \
                    --revision=${REVISION} \
                    --dataset=${DATASET_PATH} ${DATASET_REVISION_ARG} \
                    --config_name=${CONFIG_NAME} \
                    --language=${MODEL_LANGUAGE} \
                    --dataset_language=${LANGUAGE} \
                    --split=test \
                    --device=0 \
                    --batch_size=${BATCH_SIZE} \
                    --max_new_tokens=${MAX_NEW_TOKENS} \
                    --max_eval_samples=-1 &&
                mkdir -p /results/${MODEL_FOLDER} &&
                cp results/*.jsonl /results/${MODEL_FOLDER}/
            " > "${JOB_LOG}" 2>&1 &
        JOB_PIDS+=("$!")
        JOB_LOGS+=("${JOB_LOG}")
    done

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        continue
    fi

    if [ -n "$ORG_NAME" ]; then
        echo "For live status see: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
    else
        echo "For live status see: https://huggingface.co/settings/jobs"
    fi

    JOB_FAILED=0
    for i in "${!JOB_PIDS[@]}"; do
        if ! wait "${JOB_PIDS[$i]}"; then
            echo "ERROR: job failed; see ${JOB_LOGS[$i]}" >&2
            JOB_FAILED=1
        fi
    done
    if [[ "${JOB_FAILED}" != "0" ]]; then
        exit 1
    fi
    echo "All jobs finished for ${MODEL_ID}."
    sleep 10

    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#DATASET_CONFIGS[@]}")

    PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', multilingual=True, language='vi', families=['ml_vi'], csv_only=True)
"
done
