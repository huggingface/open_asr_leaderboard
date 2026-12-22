#!/bin/bash
# Local script to submit HF Jobs for Granite NAR ASR multilingual evaluation.
# Usage: HF_TOKEN=hf_... bash submit_jobs_nar_ml.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-granite-nar:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-granite-nar); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
ESLO_TELEPHONY_DATASET_PATH="${ESLO_TELEPHONY_DATASET_PATH:-BrunoHays/eslo-telephony-fr}"
ACCUEIL_UBS_DATASET_PATH="${ACCUEIL_UBS_DATASET_PATH:-BrunoHays/accueil-ubs-fr}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
REVISION="99a4df9007ac5682f9daa093fb7008ff606e9a5d"
BATCH_SIZE=128

# ── Models ────────────────────────────────────────────────────────────────────
MODEL_CONFIGS=(
    "ibm-granite/granite-speech-4.1-2b-nar"
)

# Set USE_LOCAL_SCRIPT=1 to run your local run_eval_nar_ml.py instead of the
# version committed to the Space (useful for iterating without pushing to the Space).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_nar_ml.py) || exit 1

# Set USE_LOCAL_NORMALIZER=1 (the default) to inject your local normalizer/ package into the
# job, so the chunked-dataset support takes effect without updating the HF Space.
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner) || exit 1

# ── Datasets/languages: "dataset language" (comment / uncomment to select) ──
# Granite NAR supports French, German, Spanish, Portuguese (no Italian).
DATASET_CONFIGS=(
    "fleurs de"
    "fleurs fr"
    "fleurs es"
    "fleurs pt"
    "mcv de"
    "mcv es"
    "mcv fr"
    "mls es"
    "mls fr"
    "mls pt"
    "eslo-telephony fr"
    "accueil-ubs fr"
)

# Optional: ONLY_DATASETS / ONLY_LANGUAGES restrict the run (see scripts/submit_utils.sh).
filter_only_datasets_languages || exit 1

# ── Submit one job per model/dataset/language combination ───────────────────
for MODEL_ID in "${MODEL_CONFIGS[@]}"; do
    # Sanitize model ID for use as a folder name
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID}"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        CONFIG_NAME="${DATASET}_${LANGUAGE}"
        if [[ "$DATASET" == "eslo-telephony" || "$DATASET" == "accueil-ubs" ]]; then
            # Standalone French telephony repos, "chunked" config (<= 30 s chunks, scored per call).
            if [[ "$DATASET" == "eslo-telephony" ]]; then
                JOB_DATASET="${ESLO_TELEPHONY_DATASET_PATH}"
            else
                JOB_DATASET="${ACCUEIL_UBS_DATASET_PATH}"
            fi
            CONFIG_NAME="chunked"
            CONFIG_ARG="--config_name=${CONFIG_NAME} --language=${LANGUAGE}"
        else
            JOB_DATASET="${DATASET_PATH}"
        fi
        echo "Submitting job: model=${MODEL_ID} config=${CONFIG_NAME} batch_size=${BATCH_SIZE}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 8h \
            --secrets HF_TOKEN="$HF_TOKEN" \
            --env HF_AUDIO_DECODER_BACKEND="soundfile" \
            --env PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
            --env PYTORCH_ALLOC_CONF="expandable_segments:True" \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "$IMAGE" \
            bash -c "
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                PYTHONPATH=/app python run_eval_nar_ml.py \
                    --model_id=${MODEL_ID} \
                    --revision=${REVISION} \
                    --dataset=${JOB_DATASET} \
                    --config_name=${CONFIG_NAME} \
                    --language=${LANGUAGE} \
                    --split=test \
                    --device=0 \
                    --batch_size=${BATCH_SIZE} \
                    --max_eval_samples=-1 &&
                mkdir -p /results/${MODEL_FOLDER} &&
                cp results/*.jsonl /results/${MODEL_FOLDER}/
            " > /dev/null 2>&1 &
    done
    if [ -n "$ORG_NAME" ]; then
        echo "For live status see: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
    else
        echo "For live status see: https://huggingface.co/settings/jobs"
    fi

    # Wait for all background job submissions to complete
    wait
    echo "All jobs finished."
    sleep 10  # allow time for the last results to be flushed to the bucket

    # Download results and score
    mkdir -p "./results/${MODEL_FOLDER}"

    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#DATASET_CONFIGS[@]}")

    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

    # Collect the set of languages actually evaluated (across all datasets)
    ALL_LANGUAGES=()
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        if [[ ! " ${ALL_LANGUAGES[*]} " == *" ${LANGUAGE} "* ]]; then
            ALL_LANGUAGES+=("$LANGUAGE")
        fi
    done

    # Evaluate results: one call per language, so each is normalized with the
    # correct language-specific normalizer and only its "ml_<lang>" family
    # CSV block is printed.
    for LANGUAGE in "${ALL_LANGUAGES[@]}"; do
        PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', multilingual=True, language='${LANGUAGE}', families=['ml_${LANGUAGE}'], csv_only=True)
"
    done

done
