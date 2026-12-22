#!/bin/bash
# Local script to submit HF Jobs for the multilingual evaluation of TelegramMessenger/TinyASR, on the leaderboard
# languages the model supports: de, fr, it, es, pt, nl, zh, vi, hi, hy, ur.
# Evaluates on FLEURS, MCV (Mozilla Common Voice), MLS (Multilingual LibriSpeech), AISHELL-1 (zh) and Voice Arena
# Monsoon (hi). Each language runs with the TinyASR pack that covers it (tinyasr_runtime.LANGUAGE_PACKS).
# Usage: HF_TOKEN=hf_... bash submit_jobs_ml.sh
#        HF_TOKEN=hf_... ONLY_LANGUAGES="nl" bash submit_jobs_ml.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ───────────────────────────────────────────────────────────
SPACE="${SPACE:-hf-audio/open-asr-leaderboard-tinyasr}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
ARMENIAN_DATASET_PATH="${ARMENIAN_DATASET_PATH:-Metric-AI/open-asr-leaderboard-multilingual-datasets}"
MONSOON_DATASET_PATH="${MONSOON_DATASET_PATH:-VoiceArena/Monsoon_hi_test}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_ml.py tinyasr_runtime.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner)

# ── Model (pinned revision of the TelegramMessenger/TinyASR Hub repo) ────────
MODEL_ID="TelegramMessenger/TinyASR"
REVISION="444b8ff30da9237f4b0e9532bf483d158dde40cb"
BATCH_SIZE="${BATCH_SIZE:-64}"     # clips per timed batch
# Clips transcribed at once: unset = the job's own CPU allowance (run_eval*.py default).
WORKERS_ARG="${WORKERS:+--workers=${WORKERS}}"
MODEL_LANGUAGES="de fr it es pt nl zh vi hi hy ur pl"

# ── Datasets/languages: "dataset language" ───────────────────────────────────
# "monsoon hi" uses the standalone VoiceArena/Monsoon_hi_test repo (no config); Armenian is in its own dataset repo;
# Urdu FLEURS is the google/fleurs config ur_pk; all others are configs of ${DATASET_PATH}.
DATASET_CONFIGS=(
    "fleurs de"
    "fleurs fr"
    "fleurs it"
    "fleurs es"
    "fleurs pt"
    "fleurs nl"
    "fleurs pl"
    "mls pl"
    "fleurs zh"
    "fleurs vi"
    "fleurs hy"
    "fleurs ur"
    "mcv de"
    "mcv es"
    "mcv fr"
    "mcv it"
    "mcv nl"
    "mcv vi"
    "mcv hy"
    "mls es"
    "mls fr"
    "mls it"
    "mls pt"
    "mls nl"
    "aishell1 zh"
    "monsoon hi"
)

# Optional: restrict this run to specific datasets and/or languages, e.g.:
#   ONLY_LANGUAGES="nl" bash <this script>
#   ONLY_DATASETS="fleurs mcv" ONLY_LANGUAGES="nl de" bash <this script>
filter_only_datasets_languages || exit 1

job_log() { if [[ -n "${JOB_LOG_DIR:-}" ]]; then echo "${JOB_LOG_DIR}/$1.log"; else echo /dev/null; fi; }

MODEL_FOLDER="${MODEL_ID//\//-}"
MODEL_DATASET_CONFIGS=()
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r _dataset _language <<< "$cfg"
    if [[ " $MODEL_LANGUAGES " == *" $_language "* ]]; then
        MODEL_DATASET_CONFIGS+=("$cfg")
    fi
done
[[ ${#MODEL_DATASET_CONFIGS[@]} -gt 0 ]] || { echo "No dataset/language combinations selected."; exit 0; }

echo "================================================================================"
echo "  Evaluating: ${MODEL_ID} @ ${REVISION}"
echo "================================================================================"

for cfg in "${MODEL_DATASET_CONFIGS[@]}"; do
    read -r DATASET LANGUAGE <<< "$cfg"
    JOB_DATASET="${DATASET_PATH}"
    set_ml_config "$DATASET" "$LANGUAGE" || exit 1
    if [[ "$DATASET" == "monsoon" ]]; then
        JOB_DATASET="${MONSOON_DATASET_PATH}"
        CONFIG_NAME=""
    elif [[ "$LANGUAGE" == "hy" ]]; then
        JOB_DATASET="${ARMENIAN_DATASET_PATH}"
    elif [[ "$LANGUAGE" == "ur" ]]; then
        JOB_DATASET="google/fleurs"
        CONFIG_NAME="ur_pk"
    fi
    echo "Submitting job: model=${MODEL_ID} dataset=${JOB_DATASET} config=${CONFIG_NAME:-(none)} language=${LANGUAGE} batch_size=${BATCH_SIZE}"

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
            PYTHONPATH=/app python run_eval_ml.py \
                --model_id=${MODEL_ID} \
                --revision=${REVISION} \
                --dataset=${JOB_DATASET} \
                --config_name=${CONFIG_NAME} \
                --language=${LANGUAGE} \
                --split=test \
                --batch_size=${BATCH_SIZE} \
                ${WORKERS_ARG} \
                --max_eval_samples=-1 &&
            mkdir -p /results/${MODEL_FOLDER} &&
            cp results/*.jsonl /results/${MODEL_FOLDER}/
        " > "$(job_log "${DATASET}_${LANGUAGE}")" 2>&1 &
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
    --expected "${#MODEL_DATASET_CONFIGS[@]}")

# Collect the languages actually evaluated, then score one call per language so each is normalised with its own
# normaliser and only its "ml_<lang>" family block is printed.
ALL_LANGUAGES=()
for cfg in "${MODEL_DATASET_CONFIGS[@]}"; do
    read -r _dataset LANGUAGE <<< "$cfg"
    [[ " ${ALL_LANGUAGES[*]} " == *" ${LANGUAGE} "* ]] || ALL_LANGUAGES+=("$LANGUAGE")
done
for LANGUAGE in "${ALL_LANGUAGES[@]}"; do
    PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', multilingual=True, language='${LANGUAGE}', families=['ml_${LANGUAGE}'], csv_only=True)
"
done
