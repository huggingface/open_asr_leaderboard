#!/usr/bin/env bash
# Local script to submit HF Jobs for multilingual MOSS-Transcribe-Diarize evaluation.
# Usage: HF_TOKEN=hf_... bash submit_jobs_ml.sh
#        HF_TOKEN=hf_... ONLY_LANGUAGES="nl" bash submit_jobs_ml.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

set -euo pipefail

SPACE="${SPACE:-hf-audio/open-asr-leaderboard-moss-transcribe-diarize}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
ESLO_TELEPHONY_DATASET_PATH="${ESLO_TELEPHONY_DATASET_PATH:-BrunoHays/eslo-telephony-fr}"
ACCUEIL_UBS_DATASET_PATH="${ACCUEIL_UBS_DATASET_PATH:-BrunoHays/accueil-ubs-fr}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
MODEL_ID="${MODEL_ID:-OpenMOSS-Team/MOSS-Transcribe-Diarize}"
MODEL_REVISION="${MODEL_REVISION:-e5118b411bf5a77d7a90c4941066bec93c967312}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
BATCH_MAX_NEW_TOKENS="${BATCH_MAX_NEW_TOKENS:-512}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:--1}"
WARMUP_STEPS="${WARMUP_STEPS:-1}"
BATCH_SIZE="${BATCH_SIZE:-256}"
JOB_TIMEOUT="${JOB_TIMEOUT:-8h}"

DATASET_CONFIGS=(
    "fleurs de"
    "fleurs fr"
    "fleurs it"
    "fleurs es"
    "fleurs pt"
    "fleurs nl"
    "fleurs zh"
    "aishell1 zh"
    "fleurs ko"
    "mcv de"
    "mcv es"
    "mcv fr"
    "mcv it"
    "mcv nl"
    "mcv ko"
    "gigaspeechbench ko"
    "mls es"
    "mls fr"
    "mls it"
    "mls pt"
    "mls nl"
    "eslo-telephony fr"
    "accueil-ubs fr"
)

# Optional smoke-test override: DATASETS="fleurs:pt mcv:de" bash ...
if [[ -n "${DATASETS:-}" ]]; then
    DATASET_CONFIGS=()
    for pair in ${DATASETS}; do
        DATASET_CONFIGS+=("${pair/:/ }")
    done
fi

# Optional: restrict this run to specific datasets and/or languages, matched
# against the first and second field of each DATASET_CONFIGS entry, e.g.:
#   ONLY_LANGUAGES="nl" bash <this script>
#   ONLY_DATASETS="fleurs mcv" ONLY_LANGUAGES="nl de" bash <this script>
filter_only_datasets_languages || exit 1

if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "HF_TOKEN is required" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_FOLDER="${MODEL_ID//\//-}"

# Use the local scripts while iterating; set USE_LOCAL_SCRIPT=0 to use the
# versions committed to the evaluator Space.
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py run_eval_ml.py) || exit 1

# Keep scoring identical to the local repository while iterating.
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

NAMESPACE_ARGS=()
if [[ -n "${ORG_NAME}" ]]; then
    NAMESPACE_ARGS=(--namespace "${ORG_NAME}")
fi

pids=()
for config in "${DATASET_CONFIGS[@]}"; do
    read -r dataset language <<< "${config}"
    config_name="${dataset}_${language}"
    dataset_path="${DATASET_PATH}"
    if [[ "$config_name" == fleurs_ko ]]; then
        dataset_path=google/fleurs
        config_name=ko_kr
    fi
    if [[ "${dataset}" == "eslo-telephony" || "${dataset}" == "accueil-ubs" ]]; then
        # French telephony repos, "chunked" config (<= 30 s chunks, scored per call).
        config_name="chunked"
        if [[ "${dataset}" == "eslo-telephony" ]]; then
            dataset_path="${ESLO_TELEPHONY_DATASET_PATH}"
        else
            dataset_path="${ACCUEIL_UBS_DATASET_PATH}"
        fi
    fi
    echo "Submitting model=${MODEL_ID} config=${config_name} batch_size=${BATCH_SIZE}"

    (
        hf jobs run \
            --flavor "${FLAVOR}" \
            --timeout "${JOB_TIMEOUT}" \
            --secrets HF_TOKEN \
            --env HF_AUDIO_DECODER_BACKEND=soundfile \
            "${NAMESPACE_ARGS[@]}" \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "hf.co/spaces/${SPACE}" \
            bash -c "
                set -euo pipefail
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                PYTHONPATH=/app python run_eval_ml.py \
                    --model_id='${MODEL_ID}' \
                    --model_revision='${MODEL_REVISION}' \
                    --dataset='${dataset_path}' \
                    --config_name='${config_name}' \
                    --language='${language}' \
                    --split='test' \
                    --device=0 \
                    --batch_size='${BATCH_SIZE}' \
                    --batch_max_new_tokens='${BATCH_MAX_NEW_TOKENS}' \
                    --max_new_tokens='${MAX_NEW_TOKENS}' \
                    --max_eval_samples='${MAX_EVAL_SAMPLES}' \
                    --warmup_steps='${WARMUP_STEPS}'
                mkdir -p '/results/${MODEL_FOLDER}'
                cp results/*.jsonl '/results/${MODEL_FOLDER}/'
            "
    ) &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        failed=1
    fi
done
if [[ "${failed}" -ne 0 ]]; then
    echo "One or more HF Jobs failed" >&2
    exit 1
fi

sleep 10

local_results="${REPO_ROOT}/results/${MODEL_FOLDER}"
mkdir -p "${local_results}"
RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
    --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
    --local-dir "${local_results}" --since "${RUN_START}")

missing=0
for config in "${DATASET_CONFIGS[@]}"; do
    read -r dataset language <<< "${config}"
    config_name="${dataset}_${language}"
    dataset_path="${DATASET_PATH}"
    if [[ "$config_name" == fleurs_ko ]]; then
        dataset_path=google/fleurs
        config_name=ko_kr
    fi
    if [[ "${dataset}" == "eslo-telephony" || "${dataset}" == "accueil-ubs" ]]; then
        # French telephony repos, "chunked" config (<= 30 s chunks, scored per call).
        config_name="chunked"
        if [[ "${dataset}" == "eslo-telephony" ]]; then
            dataset_path="${ESLO_TELEPHONY_DATASET_PATH}"
        else
            dataset_path="${ACCUEIL_UBS_DATASET_PATH}"
        fi
    fi
    expected="MODEL_${MODEL_FOLDER}_DATASET_${dataset_path//\//-}_${config_name}_test.jsonl"
    if [[ ! -f "${RUN_RESULTS}/${expected}" ]]; then
        echo "Missing result: ${expected}" >&2
        missing=1
    fi
done
if [[ "${missing}" -ne 0 ]]; then
    exit 1
fi

languages=()
for config in "${DATASET_CONFIGS[@]}"; do
    read -r _ language <<< "${config}"
    if [[ ! " ${languages[*]} " == *" ${language} "* ]]; then
        languages+=("${language}")
    fi
done

for language in "${languages[@]}"; do
    PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', multilingual=True, language='${language}', families=['ml_${language}'], csv_only=True)
"
done

echo "All MOSS-Transcribe-Diarize multilingual HF Jobs completed and scored."
