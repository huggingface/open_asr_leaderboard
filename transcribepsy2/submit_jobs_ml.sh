#!/bin/bash
# Local script to submit HF Jobs for multilingual TranscribePsy2 evaluation (FLEURS, MCV, MLS). Runs on the
# leaderboard's NeMo Space hf-audio/open-asr-leaderboard-nemo with this folder's run_eval_ml.py and transcribepsy2.py
# injected into /app.
# Usage: HF_TOKEN=hf_... bash submit_jobs_ml.sh
#        HF_TOKEN=hf_... ONLY_LANGUAGES="nl" bash submit_jobs_ml.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
SPACE="${SPACE:-hf-audio/open-asr-leaderboard-nemo}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
ESLO_TELEPHONY_DATASET_PATH="${ESLO_TELEPHONY_DATASET_PATH:-BrunoHays/eslo-telephony-fr}"
ACCUEIL_UBS_DATASET_PATH="${ACCUEIL_UBS_DATASET_PATH:-BrunoHays/accueil-ubs-fr}"
ORG_NAME="${ORG_NAME:-}"
FLAVOR="${FLAVOR:-h200}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Injects this folder's run_eval_ml.py and transcribepsy2.py (USE_LOCAL_SCRIPT=1, the default). Keep it on: the NeMo
# Space's own run_eval_ml.py neither loads TranscribePsy2-0.6B nor runs beam search.
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_ml.py transcribepsy2.py) || exit 1

# Injects your local normalizer/ package into the job (the default; set USE_LOCAL_NORMALIZER=0 to use the Space's copy).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models: "model_id revision batch_size beam_size" ─────────────────────────
# Keep in sync with submit_jobs.sh: the same models, commits, batch sizes and beam sizes as the English runs.
MODEL_CONFIGS=(
    "qvac/TranscribePsy2-0.6B        262713ce81f8284619a16847a53c98554b07ee4c 128 4"
    "qvac/TranscribePsy2-250M-EU-sub c3f5ba66eac916473f9ca74b22cacfc292382200 128 6"
)

# ── Datasets/languages: "dataset language" (comment / uncomment to select) ──
# German, French, Italian, Spanish, Portuguese, Dutch: the languages Parakeet TDT 0.6B v3 (the base model of
# TranscribePsy2-0.6B) is evaluated on in nemo_asr/submit_jobs_ml.sh, all of them supported by both models. Each entry is
# a config of ${DATASET_PATH}. All run verbatim (no --clean_mode), like the English sets other than SPGISpeech.
DATASET_CONFIGS=(
    "fleurs pl"
    "mls pl"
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
# Optional: restrict this run to specific datasets and/or languages, matched
# against the first and second field of each DATASET_CONFIGS entry, e.g.:
#   ONLY_LANGUAGES="nl" bash <this script>
#   ONLY_DATASETS="fleurs mcv" ONLY_LANGUAGES="nl de" bash <this script>
filter_only_datasets_languages || exit 1

# ── Submit one job per model/dataset/language combination ───────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID MODEL_REVISION BATCH_SIZE BEAM_SIZE <<< "$model_cfg"
    [[ "${MODEL_REVISION}" =~ ^[0-9a-f]{40}$ ]] || { echo "Pin ${MODEL_ID} to a 40-character commit sha" >&2; exit 1; }
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID} (multilingual)"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET LANGUAGE <<< "$cfg"
        CONFIG_NAME="${DATASET}_${LANGUAGE}"
        JOB_DATASET="${DATASET_PATH}"
        if [[ "$DATASET" == "fleurs" && "$LANGUAGE" == "pl" ]]; then
            JOB_DATASET="google/fleurs"
            CONFIG_NAME=$(python "${REPO_ROOT}/normalizer/fleurs.py" "$LANGUAGE") || exit 1
        elif [[ "$DATASET" == "eslo-telephony" || "$DATASET" == "accueil-ubs" ]]; then
            # Standalone French telephony repos, "chunked" config (<= 30 s chunks, scored per call).
            if [[ "$DATASET" == "fleurs" && "$LANGUAGE" == "pl" ]]; then
            JOB_DATASET="google/fleurs"
            CONFIG_NAME=$(python "${REPO_ROOT}/normalizer/fleurs.py" "$LANGUAGE") || exit 1
        elif [[ "$DATASET" == "eslo-telephony" ]]; then
                JOB_DATASET="${ESLO_TELEPHONY_DATASET_PATH}"
            else
                JOB_DATASET="${ACCUEIL_UBS_DATASET_PATH}"
            fi
            CONFIG_NAME="chunked"
        fi
        echo "Submitting job: model=${MODEL_ID}@${MODEL_REVISION:0:7} dataset=${JOB_DATASET} config=${CONFIG_NAME} batch_size=${BATCH_SIZE} beam_size=${BEAM_SIZE}"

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
                    --config_name=${CONFIG_NAME} \
                    --language=${LANGUAGE} \
                    --split=test \
                    --device=0 \
                    --batch_size=${BATCH_SIZE} \
                    --beam_size=${BEAM_SIZE} \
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

    wait
    echo "All multilingual jobs finished for ${MODEL_ID}."
    sleep 10  # allow time for the last results to be flushed to the bucket

    mkdir -p "./results/${MODEL_FOLDER}"
    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#DATASET_CONFIGS[@]}")

    # One scoring call per language, so each is normalized with its language's normalizer.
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
