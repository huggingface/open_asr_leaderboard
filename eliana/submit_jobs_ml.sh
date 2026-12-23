#!/bin/bash
# Local script to submit HF Jobs for Eliana-ASR evaluation (Vietnamese).
# Eliana-ASR-2.0-vi is a Vietnamese-only CTC model, so only the "vi" configs are run.
# It runs in the shared Transformers image (torch 2.8, Transformers from main, datasets 3.6.0): the job
# installs the `eliana-asr` package from PyPI without dependencies (all of them are in the image, except
# sentencepiece), and run_eval_ml.py and normalizer/ are injected from this repo.
# This script runs on your local machine.
# Usage: HF_TOKEN=hf_... bash submit_jobs_ml.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-transformers); override with IMAGE=...
ELIANA_VERSION="${ELIANA_VERSION:-2.0.0}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# The shared image does not contain eliana/run_eval_ml.py, so the local copy is always injected.
USE_LOCAL_SCRIPT=1
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_ml.py) || exit 1

# Set USE_LOCAL_NORMALIZER=1 to inject your local normalizer/ package into the
# job (so normalizer changes take effect without rebuilding the image).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models: "model_id batch_size" ───────────────────────────────────────────
# batch_size is the number of clips per call; inside a call the package groups clips
# by length into forward passes of up to 3000 s of audio.
MODEL_CONFIGS=(
    "nhathoangdev/Eliana-ASR-2.0-vi      256"
)
# Pinned checkpoint (the decoding parameters are stored in its config).
REVISION="${REVISION:-7215286ed2d112a70132a7aff0bbd10c60111d8b}"

SUPPORTED_LANGUAGES="vi"

# ── Datasets/languages: the shared multilingual datasets of SUPPORTED_LANGUAGES ──
use_default_multilingual_datasets
filter_only_datasets_languages || exit 1

# ── Submit one job per model/dataset/language combination ───────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID BATCH_SIZE <<< "$model_cfg"
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID}"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        CONFIG_NAME="${DATASET}_${LANGUAGE}"
        echo "Submitting job: model=${MODEL_ID} dataset=${DATASET_PATH} config=${CONFIG_NAME} batch_size=${BATCH_SIZE}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        DATASET_REVISION_ARG=$(dataset_revision_arg "${DATASET_PATH}") || exit 1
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
                pip install --no-cache-dir --no-deps eliana-asr==${ELIANA_VERSION} sentencepiece &&
                PYTHONPATH=/app python run_eval_ml.py \
                    --model_id=${MODEL_ID} \
                    --revision=${REVISION} \
                    --dataset=${DATASET_PATH} ${DATASET_REVISION_ARG} \
                    --config_name=${CONFIG_NAME} \
                    --language=${LANGUAGE} \
                    --split=test \
                    --device=0 \
                    --batch_size=${BATCH_SIZE} \
                    --max_eval_samples=-1 &&
                mkdir -p /results/${MODEL_FOLDER} &&
                cp results/*.jsonl /results/${MODEL_FOLDER}/
            " > /dev/null 2>&1 &    # suppress output and run in background
    done
    if [ -n "$ORG_NAME" ]; then
        echo "For live status see: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
    else
        echo "For live status see: https://huggingface.co/settings/jobs"
    fi

    wait
    echo "All jobs finished."
    sleep 10  # allow time for the last results to be flushed to the bucket

    mkdir -p "./results/${MODEL_FOLDER}"
    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#DATASET_CONFIGS[@]}")

    PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', multilingual=True, language='vi', families=['ml_vi'], csv_only=True)
"
done
