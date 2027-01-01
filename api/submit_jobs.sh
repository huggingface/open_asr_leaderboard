#!/bin/bash
# Submit HF Jobs for API-based ASR evaluation.
# Usage:
#   HF_TOKEN=hf_... \
#   OPENAI_API_KEY=... \
#   ASSEMBLYAI_API_KEY=... \
#   ELEVENLABS_API_KEY=... \
#   REVAI_API_KEY=... \
#   SPEECHMATICS_API_KEY=... \
#   AQUAVOICE_API_KEY=... \
#   ZOOM_API_KEY=... \
#   AZURE_API_KEY=... \
#   bash submit_jobs.sh

# Global defaults (can be left as-is; per-model `max_workers` will override)

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-apis:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-apis); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
# API jobs are CPU-only (no model weights loaded locally)
FLAVOR="${FLAVOR:-cpu-basic}"
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Set USE_LOCAL_SCRIPT=1 to run your local run_eval.py instead of the version
# baked into the image (useful for iterating without rebuilding the image).
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py:api/run_eval.py) || exit 1

# Set USE_LOCAL_NORMALIZER=1 to inject your local normalizer/ package into the
# job (so normalizer changes take effect without rebuilding the image).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)


# ── Models: "model_id max_workers" ──────────────────────────────────────────
# Fields:
#  - model_id:    provider-prefixed model name (e.g. 'elevenlabs/scribe_v1')
#  - max_workers: number of concurrent threads for this model (required)
MODEL_CONFIGS=(
    # "gladia/solaria-3              20"
    # "openai/gpt-4o-transcribe      16"
    # "openai/gpt-4o-mini-transcribe 16"
    # "openai/whisper-1              16"
    # "assembly/universal-3-pro      4"   # `cpu-xl` needed for spgispeech
    # "assembly/universal-3-5-pro    4"   # `cpu-xl` needed for spgispeech
    # "assembly/assemblyai-stt-3-7   24"   # `cpu-xl` needed for spgispeech
    # "elevenlabs/scribe_v1          16"
    # "revai/machine                 8"
    # "revai/fusion                  8"
    # "speechmatics/enhanced         8"    # `cpu-xl` needed for spgispeech
    # "aquavoice/avalon-v1-en        16"
    # "zoom/scribe_v1                32"
    # "microsoft/azure-speech-06-2026  4"
    # "reson8/resonant-1             16"
    # "reson8/resonant-1-flash       16"
    # "reson8/rumble-2               16"
    # "SperoAI/odesa-1-pro             8"
    # "chariot-ai/chariot-1-asr-realtime 32"
)

# ── Datasets ─────────────────────────────────────────────────────────────────
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
filter_only_datasets || exit 1
vcb_init


# ── Submit one job per model/dataset combination ─────────────────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID MODEL_MAX_WORKERS <<< "$model_cfg"
    PROVIDER_INJECT=""
    PROVIDER_SECRETS=()
    if [[ "$MODEL_ID" == gladia/* ]]; then
        PROVIDER_INJECT=$(local_script_inject "$SCRIPT_DIR" providers/gladia_provider.py:api/providers/gladia_provider.py) || exit 1
        PROVIDER_SECRETS=(--secrets GLADIA_API_KEY)
    fi
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID}"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT DATASET_PATH <<< "$cfg"
        if [[ -n "$DATASET_PATH" ]]; then
            # Entry names its own repo: pass no config. Such repos hold a single
            # (default) config, and the name here is just a label.
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config

        PROMPT_ARG=""
        if [[ "$MODEL_ID" == "microsoft/azure-speech-09-2026" && "$DATASET" == "spgispeech" ]]; then
            # SPGISpeech references remove some repetitions, so disable Azure's verbatim prompt.
            PROMPT_ARG="--prompt="
        fi
        if [[ "$MODEL_ID" == "assembly/assemblyai-stt-3-7" && "$DATASET" == "spgispeech" ]]; then
            # SPGISpeech references leave out repetitions and filler words: disfluencies=false.
            PROMPT_ARG="--prompt=clean"
        fi

        echo "Submitting job: model=${MODEL_ID} dataset_path=${DATASET_PATH} dataset=${DATASET} split=${SPLIT}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 8h \
            "${PROVIDER_SECRETS[@]}" \
            --secrets HF_TOKEN \
            --secrets OPENAI_API_KEY="$OPENAI_API_KEY" \
            --secrets ASSEMBLYAI_API_KEY="$ASSEMBLYAI_API_KEY" \
            --secrets ELEVENLABS_API_KEY="$ELEVENLABS_API_KEY" \
            --secrets REVAI_API_KEY="$REVAI_API_KEY" \
            --secrets SPEECHMATICS_API_KEY="$SPEECHMATICS_API_KEY" \
            --secrets AQUAVOICE_API_KEY="$AQUAVOICE_API_KEY" \
            --secrets ZOOM_API_KEY="$ZOOM_API_KEY" \
            --secrets AZURE_API_KEY="$AZURE_API_KEY" \
            --secrets ODESA_API_KEY="$ODESA_API_KEY" \
            --secrets CHARIOT_API_KEY="$CHARIOT_API_KEY" \
            --env AZURE_REGION="$AZURE_REGION" \
            --env HF_AUDIO_DECODER_BACKEND="soundfile" \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "$IMAGE" \
            bash -c "
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                ${PROVIDER_INJECT}
                PYTHONPATH=/app python run_eval.py \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --model_name=${MODEL_ID} \
                    --max_workers=${MODEL_MAX_WORKERS} \
                    ${PROMPT_ARG} &&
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
    echo "All jobs finished for ${MODEL_ID}."
    sleep 10  # allow time for the last results to be flushed to the bucket

    mkdir -p "./results/${MODEL_FOLDER}"
    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#DATASET_CONFIGS[@]}")

    PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}')
"

    vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
done

# VoiceCodeBench CTEM, if it was evaluated: one grading job per model, then CTEM and WER are printed.
vcb_grade
