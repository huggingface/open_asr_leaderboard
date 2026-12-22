#!/bin/bash
# Local script to submit HF Jobs for OpenWhispr Ribbon 1 multilingual evaluation (FLEURS, MCV, MLS).
# Runs on hf-audio/open-asr-leaderboard-fluid-speech (NeMo 3.0.0) with this folder's run_eval_ml.py and
# openwhispr_ribbon.py injected into /app.
# Usage: HF_TOKEN=hf_... bash openwhispr/submit_jobs_ml.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-fluid-speech:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-fluid-speech); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
ESLO_TELEPHONY_DATASET_PATH="${ESLO_TELEPHONY_DATASET_PATH:-BrunoHays/eslo-telephony-fr}"
ACCUEIL_UBS_DATASET_PATH="${ACCUEIL_UBS_DATASET_PATH:-BrunoHays/accueil-ubs-fr}"
ORG_NAME="${ORG_NAME:-}"
FLAVOR="${FLAVOR:-h200}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_ml.py openwhispr_ribbon.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models: "model_id batch_size" ────────────────────────────────────────────
MODEL_CONFIGS=(
    "${MODEL_ID_OVERRIDE:-OpenWhispr/ribbon-1} 128"
)
MODEL_REVISION="${MODEL_REVISION:-cce3561247a90ecaf99e5a1891b7a2fb5659d45e}"

# ── Datasets/languages: "dataset language" ───────────────────────────────────
DATASET_CONFIGS=(
    "fleurs de"
    "fleurs fr"
    "fleurs it"
    "fleurs es"
    "fleurs pt"
    "fleurs nl"
    "mcv de"
    "mcv es"
    "mcv fr"
    "mcv it"
    "mcv nl"
    "mls es"
    "mls fr"
    "mls it"
    "mls pt"
    "mls nl"
    "eslo-telephony fr"
    "accueil-ubs fr"
)
# Transcription mode exception: FLEURS consists of read Wikipedia prose with standard written numbers/quantities
# and no disfluencies; MCV and MLS run verbatim.
CLEAN_MODE_DATASETS="fleurs"

filter_only_datasets_languages || exit 1

# ── Submit one job per model/dataset/language combination ───────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID BATCH_SIZE <<< "$model_cfg"
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID} (multilingual)"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        CONFIG_NAME="${DATASET}_${LANGUAGE}"
        MODE_ARG=""
        [[ " ${CLEAN_MODE_DATASETS} " == *" ${DATASET} "* ]] && MODE_ARG="--clean_mode"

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
        echo "Submitting job: model=${MODEL_ID}@${MODEL_REVISION:0:7} dataset=${JOB_DATASET} config=${CONFIG_NAME} batch_size=${BATCH_SIZE} ${MODE_ARG}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 8h \
            --secrets HF_TOKEN="$HF_TOKEN" \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "$IMAGE" \
            bash -c "
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                PYTHONPATH=/app python run_eval_ml.py \
                    --model_id=${MODEL_ID} \
                    --model_revision=${MODEL_REVISION} \
                    --dataset=${JOB_DATASET} \
                    --config_name=${CONFIG_NAME} \
                    --language=${LANGUAGE} \
                    --split=test \
                    --device=0 \
                    --batch_size=${BATCH_SIZE} \
                    --max_eval_samples=-1 ${MODE_ARG} &&
                mkdir -p /results/${MODEL_FOLDER} &&
                cp results/*.jsonl /results/${MODEL_FOLDER}/
            " > /dev/null 2>&1 &
    done
    if [ -n "$ORG_NAME" ]; then
        echo "For live status see: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
    else
        echo "For live status see: https://huggingface.co/settings/jobs"
    fi

    wait
    echo "All multilingual jobs finished for ${MODEL_ID}."
    sleep 10

    mkdir -p "./results/${MODEL_FOLDER}"
    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#DATASET_CONFIGS[@]}")

    ALL_LANGUAGES=()
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        [[ " ${ALL_LANGUAGES[*]} " == *" ${LANGUAGE} "* ]] || ALL_LANGUAGES+=("$LANGUAGE")
    done
    for LANGUAGE in "${ALL_LANGUAGES[@]}"; do
        PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', multilingual=True, language='${LANGUAGE}', families=['ml_${LANGUAGE}'], csv_only=True)
"
    done
done
