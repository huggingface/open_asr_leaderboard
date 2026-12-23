#!/bin/bash
# Local script to submit HF Jobs for multilingual Whisper ASR evaluation.
# Evaluates on FLEURS, MCV (Mozilla Common Voice), and MLS (Multilingual LibriSpeech).
# This script is NOT pushed to the HF Space — it runs on your local machine.
# Usage: HF_TOKEN=hf_... bash submit_jobs_whisper_ml.sh
#        HF_TOKEN=hf_... ONLY_LANGUAGES="nl" bash submit_jobs_whisper_ml.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
SPACE="${SPACE:-hf-audio/open-asr-leaderboard-transformers}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
ARMENIAN_DATASET_PATH="${ARMENIAN_DATASET_PATH:-Metric-AI/open-asr-leaderboard-multilingual-datasets}"
MONSOON_DATASET_PATH="${MONSOON_DATASET_PATH:-VoiceArena/Monsoon_hi_test}"
ESLO_TELEPHONY_DATASET_PATH="${ESLO_TELEPHONY_DATASET_PATH:-BrunoHays/eslo-telephony-fr}"
ACCUEIL_UBS_DATASET_PATH="${ACCUEIL_UBS_DATASET_PATH:-BrunoHays/accueil-ubs-fr}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Set USE_LOCAL_SCRIPT=1 to run your local run_eval_ml.py instead of the version
# committed to the Space (useful for iterating without pushing to the Space).
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_ml.py) || exit 1

# Set USE_LOCAL_NORMALIZER=1 to inject your local normalizer/ package into the
# job (so normalizer changes take effect without updating the HF Space).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner) || exit 1

# ── Models: "model_id batch_size languages..." ──────────────────────────────
# Each model entry lists the languages selected for benchmark jobs.
MODEL_CONFIGS=(
    "openai/whisper-large-v3-turbo      64 de fr it es pt nl hi zh vi ne ne"
    "openai/whisper-large-v3            64 de fr it es pt nl hy hi zh vi ne ne"
    "openai/whisper-large-v3-turbo      64 de fr it es pt nl hi zh vi ur"
    "openai/whisper-large-v3            64 de fr it es pt nl hy hi zh vi ur"
    "vinai/PhoWhisper-large             64 vi"
    # BuzzASR: one Whisper-large-v3 fine-tune per language (https://huggingface.co/BuzzASR).
    # Each model is evaluated only on its own language. Models with Whisper's tokenizer
    # (is_multilingual=True) get language/task from this script; models with a
    # language-specific tokenizer (fr, hy, hi, zh) carry language/task in their generation_config.
    "BuzzASR/german                     64 de"
    "BuzzASR/french                     64 fr"
    "BuzzASR/italian                    64 it"
    "BuzzASR/spanish                    64 es"
    "BuzzASR/portuguese                 64 pt"
    "BuzzASR/dutch                      64 nl"
    "BuzzASR/armenian                   64 hy"
    "BuzzASR/hindi                      64 hi"
    "BuzzASR/mandarin                   64 zh"
)

# ── Datasets/languages: "dataset language" (comment / uncomment to select) ──
# German, French, Italian, Spanish, Portuguese, Dutch, Armenian, Chinese, Hindi, Vietnamese, Urdu
# "monsoon hi" uses the standalone VoiceArena/Monsoon_hi_test repo (no config);
# "eslo-telephony fr" and "accueil-ubs fr" (French telephony calls) use the
# "chunked" config of the standalone repos BrunoHays/eslo-telephony-fr and
# BrunoHays/accueil-ubs-fr (chunks <= 30 s, scored per call);
# all other entries are configs of ${DATASET_PATH}.
DATASET_CONFIGS=(
    "fleurs de"
    "fleurs fr"
    "fleurs it"
    "fleurs es"
    "fleurs pt"
    "fleurs nl"
    "fleurs vi"
    "fleurs hy"
    
    "fleurs ne""mcv hy"
    "fleurs ur"
    "mcv hy"
    "fleurs zh"
    "aishell1 zh"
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

# Optional: restrict this run to specific datasets and/or languages, matched
# against the first and second field of each DATASET_CONFIGS entry, e.g.:
#   ONLY_LANGUAGES="nl" bash <this script>
#   ONLY_DATASETS="fleurs mcv" ONLY_LANGUAGES="nl de" bash <this script>
filter_only_datasets_languages || exit 1

# ── Submit one job per model/dataset/language combination ───────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID BATCH_SIZE MODEL_LANGUAGES <<< "$model_cfg"
    # Sanitize model ID for use as a folder name (e.g. "openai/whisper" -> "openai-whisper")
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
    echo "  Evaluating: ${MODEL_ID}"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${MODEL_DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        if [[ "$DATASET" == "monsoon" ]]; then
            # Standalone single-config dataset repo — no --config_name.
            JOB_DATASET="${MONSOON_DATASET_PATH}"
            CONFIG_ARG="--language=${LANGUAGE}"
            CONFIG_NAME="(none)"
        elif [[ "$DATASET" == "eslo-telephony" || "$DATASET" == "accueil-ubs" ]]; then
            # Standalone French telephony repos, "chunked" config (<= 30 s chunks).
            if [[ "$DATASET" == "eslo-telephony" ]]; then
                JOB_DATASET="${ESLO_TELEPHONY_DATASET_PATH}"
            else
                JOB_DATASET="${ACCUEIL_UBS_DATASET_PATH}"
            fi
            CONFIG_NAME="chunked"
            CONFIG_ARG="--config_name=${CONFIG_NAME} --language=${LANGUAGE}"
        else
            JOB_DATASET="${DATASET_PATH}"
            [[ "$LANGUAGE" == "hy" ]] && JOB_DATASET="${ARMENIAN_DATASET_PATH}"
            if [[ "$LANGUAGE" == "ne" ]]; then

                JOB_DATASET="google/fleurs"

                CONFIG_NAME="ne_np"

            else

                CONFIG_NAME="${DATASET}_${LANGUAGE}"

            if [[ "$LANGUAGE" == "ur" ]]; then
                JOB_DATASET="google/fleurs"
                CONFIG_NAME="ur_pk"
            else
                CONFIG_NAME="${DATASET}_${LANGUAGE}"
            fi
            CONFIG_ARG="--config_name=${CONFIG_NAME} --language=${LANGUAGE}"
        fi
        echo "Submitting job: model=${MODEL_ID} dataset=${JOB_DATASET} config=${CONFIG_NAME} batch_size=${BATCH_SIZE}"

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
                    --dataset=${JOB_DATASET} \
                    ${CONFIG_ARG} \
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

    # Wait for all background job submissions to complete
    wait
    echo "All jobs finished."
    sleep 10  # allow time for the last results to be flushed to the bucket

    # Download results and score
    mkdir -p "./results/${MODEL_FOLDER}"

    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#MODEL_DATASET_CONFIGS[@]}")

    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

    # Collect the set of languages actually evaluated (across all datasets)
    ALL_LANGUAGES=()
    for cfg in "${MODEL_DATASET_CONFIGS[@]}"; do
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
