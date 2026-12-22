#!/bin/bash
# Local script to submit HF Jobs for VibeVoice ASR evaluation.
# Usage: HF_TOKEN=hf_... bash submit_jobs_vibevoice.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-transformers); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
DEFAULT_DATASET_PATH="${DEFAULT_DATASET_PATH:-hf-audio/open-asr-leaderboard}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
MAX_NEW_TOKENS=512  # matches the official qwen-asr package default

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Set USE_LOCAL_SCRIPT=1 to run your local run_eval.py instead of the version
# committed to the Space (useful for iterating without pushing to the Space).
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py) || exit 1

# Set USE_LOCAL_NORMALIZER=1 to inject your local normalizer/ package into the
# job (so normalizer changes take effect without updating the HF Space).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models: "model_id revision" (revision pinned to a commit SHA; comment / uncomment to select) ─────────
MODEL_IDs=(
    "Qwen/Qwen3-ASR-0.6B-hf 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"
    "Qwen/Qwen3-ASR-1.7B-hf bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
    "Musci-research/Musci-ASR-qwen-1019-hf 90caacb67144e9f105dc1b66964789ae803b6b29"
    "oruk/orukqwen-asr-1.7b 2c150c1c228192051150392ed52893c67484fa62"
    "oruk/oruk-fourier-2b f6380e78e53e25c29f011548dcb86fee7548e10a"
    "AISpeech/aispeech-ASR-1206-hf 39b01beffffe49f1c86a214d0d05341d6fbb903a"
    "SperoAI/odesa-1-mini ccc89bf1a71db2c3f97f521a0a2b59862a6b71a7"
)

# ── Datasets: "name split batch_size [dataset_path]" ──────────────────────────
# dataset_path defaults to $DEFAULT_DATASET_PATH when omitted.
# An entry that names its own repo (e.g. VoiceArena/Monsoon_en_IN_test) passes no
# config name: the first field is only a label for selection and result files.
DATASET_CONFIGS=(
    "ami_cleaned test 256"
    "gigaspeech_cleaned test 256"
    "voxpopuli_cleaned_aa test 256"
    "earnings22_cleaned_aa_chunked test 256 ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "spgispeech test 256"
    "urgent2024 test 256"
    "urgent2024_clean test 256"
    "monsoon_en_in test 256 VoiceArena/Monsoon_en_IN_test"
    # Recordings of 35-123 s (the others are shorter than 30 s), so a smaller batch.
    "voice_code_bench test 64 besimple-ai/voice-code-bench"
)
# Optional: restrict this run to specific datasets, matched against the first
# field of each DATASET_CONFIGS entry, e.g.:
#   ONLY_DATASETS="monsoon_en_in" bash <this script>
#   ONLY_DATASETS="ami_cleaned spgispeech" bash <this script>
filter_only_datasets || exit 1
vcb_init


# ── Submit one job per model/dataset combination ─────────────────────────────
for MODEL_CFG in "${MODEL_IDs[@]}"; do
    read -r MODEL_ID MODEL_REVISION <<< "$MODEL_CFG"
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID}@${MODEL_REVISION:0:7}"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT EFFECTIVE_BATCH_SIZE DATASET_PATH <<< "$cfg"
        if [[ -n "$DATASET_PATH" ]]; then
            # Entry names its own repo: pass no config. Such repos hold a single
            # (default) config, and the name here is just a label.
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config
        if [[ -z "${EFFECTIVE_BATCH_SIZE}" ]]; then
            echo "ERROR: batch_size missing for '${DATASET} ${SPLIT}' in DATASET_CONFIGS" >&2
            exit 1
        fi
        # oruk/oruk-fourier-2b and AISpeech/aispeech-ASR-1206-hf use num_beams=3 in generation_config.json
        # (3x audio encoder batch expansion); cap batch_size at 64 to fit comfortably on H200.
        if [[ ("${MODEL_ID}" == "oruk/oruk-fourier-2b" || "${MODEL_ID}" == "AISpeech/aispeech-ASR-1206-hf") && "${EFFECTIVE_BATCH_SIZE}" -gt 64 ]]; then
            EFFECTIVE_BATCH_SIZE=64
        fi
        # VoiceCodeBench clips run 35-123 s, so batch 64 runs out of GPU memory with beam search; use 16.
        if [[ ("${MODEL_ID}" == "oruk/oruk-fourier-2b" || "${MODEL_ID}" == "AISpeech/aispeech-ASR-1206-hf") && "${DATASET_PATH}" == "${VCB_DATASET_PATH}" && "${EFFECTIVE_BATCH_SIZE}" -gt 16 ]]; then
            EFFECTIVE_BATCH_SIZE=16
        fi

        echo "Submitting job: model=${MODEL_ID}@${MODEL_REVISION:0:7} dataset_path=${DATASET_PATH} dataset=${DATASET} split=${SPLIT} batch_size=${EFFECTIVE_BATCH_SIZE}"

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
                PYTHONPATH=/app python run_eval.py \
                    --model_id=${MODEL_ID} \
                    --revision=${MODEL_REVISION} \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --device=0 \
                    --batch_size=${EFFECTIVE_BATCH_SIZE} \
                    --max_eval_samples=-1 \
                    --max_new_tokens=${MAX_NEW_TOKENS} &&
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
