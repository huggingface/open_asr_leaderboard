#!/bin/bash
# Submit HF Jobs for Trelis/streaming-transcription-1 on the Multilingual Open ASR Leaderboard.
# Usage: HF_TOKEN=hf_... bash submit_jobs_ml.sh
#        HF_TOKEN=hf_... ONLY_LANGUAGES="nl" bash submit_jobs_ml.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
SPACE="${SPACE:-Trelis/open-asr-leaderboard-trelis-streaming}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
ESLO_TELEPHONY_DATASET_PATH="${ESLO_TELEPHONY_DATASET_PATH:-BrunoHays/eslo-telephony-fr}"
ACCUEIL_UBS_DATASET_PATH="${ACCUEIL_UBS_DATASET_PATH:-BrunoHays/accueil-ubs-fr}"
MONSOON_DATASET_PATH="${MONSOON_DATASET_PATH:-VoiceArena/Monsoon_hi_test}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
MODEL_REVISION="${MODEL_REVISION:-5877b44b1217f7ec982df4780bd64cd96a9dbead}"
export USE_LOCAL_SCRIPT="${USE_LOCAL_SCRIPT:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_ml.py trelis_streaming.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner) || exit 1

# ── Models: "model_id batch_size languages..." ───────────────────────────────
MODEL_CONFIGS=(
    "Trelis/streaming-transcription-1 ${BATCH_SIZE:-128} de fr it es pt nl hi vi pl"
)

# ── Datasets/languages: "dataset language" ───────────────────────────────────
# "monsoon hi" uses the standalone VoiceArena/Monsoon_hi_test repo (no config);
# "eslo-telephony fr" and "accueil-ubs fr" use the "chunked" config of their standalone repos;
# all others are configs of ${DATASET_PATH}.
DATASET_CONFIGS=(
    "fleurs pl"
    "mls pl"
    "fleurs de"
    "fleurs fr"
    "fleurs it"
    "fleurs es"
    "fleurs pt"
    "fleurs nl"
    "fleurs vi"
    "mcv de"
    "mcv es"
    "mcv fr"
    "mcv it"
    "mcv nl"
    "mcv vi"
    "mls es"
    "mls fr"
    "mls it"
    "mls pt"
    "mls nl"
    "monsoon hi"
    "eslo-telephony fr"
    "accueil-ubs fr"
)
filter_only_datasets_languages || exit 1

for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID MODEL_BATCH_SIZE MODEL_LANGUAGES <<< "$model_cfg"
    MODEL_FOLDER="${MODEL_ID//\//-}"

    MODEL_DATASET_CONFIGS=()
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r _dataset _language <<< "$cfg"
        if [[ " $MODEL_LANGUAGES " == *" $_language "* ]]; then
            MODEL_DATASET_CONFIGS+=("$cfg")
        fi
    done
    if [[ ${#MODEL_DATASET_CONFIGS[@]} -eq 0 ]]; then
        echo "Skipping ${MODEL_ID}: no configured dataset/language combinations selected."
        continue
    fi

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating Multilingual: ${MODEL_ID} (revision=${MODEL_REVISION})"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${MODEL_DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        if [[ "$DATASET" == "fleurs" && "$LANGUAGE" == "pl" ]]; then
            JOB_DATASET="google/fleurs"
            CONFIG_NAME=$(python "${REPO_ROOT}/normalizer/fleurs.py" "$LANGUAGE") || exit 1
            CONFIG_ARG="--config_name=${CONFIG_NAME} --language=${LANGUAGE}"
        elif [[ "$DATASET" == "monsoon" ]]; then
            JOB_DATASET="${MONSOON_DATASET_PATH}"
            CONFIG_NAME="(none)"
            CONFIG_ARG="--language=${LANGUAGE}"
        elif [[ "$DATASET" == "eslo-telephony" || "$DATASET" == "accueil-ubs" ]]; then
            if [[ "$DATASET" == "eslo-telephony" ]]; then
                JOB_DATASET="${ESLO_TELEPHONY_DATASET_PATH}"
            else
                JOB_DATASET="${ACCUEIL_UBS_DATASET_PATH}"
            fi
            CONFIG_NAME="chunked"
            CONFIG_ARG="--config_name=${CONFIG_NAME} --language=${LANGUAGE}"
        else
            JOB_DATASET="${DATASET_PATH}"
            CONFIG_NAME="${DATASET}_${LANGUAGE}"
            CONFIG_ARG="--config_name=${CONFIG_NAME} --language=${LANGUAGE}"
        fi
        echo "Submitting job: model=${MODEL_ID} dataset=${JOB_DATASET} config=${CONFIG_NAME} batch_size=${MODEL_BATCH_SIZE}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 8h \
            --secrets HF_TOKEN="$HF_TOKEN" \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "hf.co/spaces/${SPACE}" \
            bash -c "
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                PYTHONPATH=/app python run_eval_ml.py \
                    --model_id=${MODEL_ID} \
                    --model_revision=${MODEL_REVISION} \
                    --dataset=${JOB_DATASET} \
                    ${CONFIG_ARG} \
                    --split=test \
                    --device=0 \
                    --batch_size=${MODEL_BATCH_SIZE} \
                    --max_eval_samples=-1 &&
                mkdir -p /results/${MODEL_FOLDER} &&
                cp results/*.jsonl /results/${MODEL_FOLDER}/
            " > /dev/null 2>&1 &
    done

    wait
    echo "All multilingual jobs finished for ${MODEL_ID}."
    sleep 10

    mkdir -p "./results/${MODEL_FOLDER}"
    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#MODEL_DATASET_CONFIGS[@]}")

    ALL_LANGUAGES=()
    for cfg in "${MODEL_DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        if [[ ! " ${ALL_LANGUAGES[*]} " == *" ${LANGUAGE} "* ]]; then
            ALL_LANGUAGES+=("$LANGUAGE")
        fi
    done

    for lang in "${ALL_LANGUAGES[@]}"; do
        PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', multilingual=True, language='${lang}', families=['ml_${lang}'], csv_only=True)
"
    done
done
