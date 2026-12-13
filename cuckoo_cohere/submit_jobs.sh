#!/bin/bash
# Local script to submit HF Jobs for Cohere Transcribe 2.0 Cuckoo (2.15B & Nano 456M)
# Open ASR Leaderboard evaluation.
# Usage: HF_TOKEN=hf_... bash submit_jobs.sh
# Subset test: ONLY_DATASETS="voxpopuli_cleaned_aa earnings22_cleaned_aa_chunked" HF_TOKEN=hf_... bash submit_jobs.sh
# Single model: ONLY_MODELS="Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo" HF_TOKEN=hf_... bash submit_jobs.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
SPACE="${SPACE:-hf-audio/open-asr-leaderboard-cuckoo-cohere}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
DEFAULT_DATASET_PATH="${DEFAULT_DATASET_PATH:-hf-audio/open-asr-leaderboard}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models (pinned commit SHAs for reproducibility) ──────────────────────────
# Format: "<model_id> <revision_sha> <batch_size>"
MODEL_CONFIGS=(
    "Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo 09675512af4a81fa956a97d6127779d9f2f83c06 16"
    "Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo 5359d0695316fecc636cd0fe873af50d98f4d30b 16"
)

# ── Default Public English Short-Form Splits (+ VoiceCodeBench) ──────────────
DATASET_CONFIGS=(
    "ami_cleaned test"
    "gigaspeech_cleaned test"
    "voxpopuli_cleaned_aa test"
    "earnings22_cleaned_aa_chunked test ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "spgispeech test"
    "urgent2024 test"
    "urgent2024_clean test"
    "monsoon_en_in test VoiceArena/Monsoon_en_IN_test"
    "voice_code_bench test besimple-ai/voice-code-bench"
)
filter_only_datasets || exit 1
vcb_init

for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID REVISION BATCH_SIZE <<< "$model_cfg"
    if [[ -n "${ONLY_MODELS:-}" ]]; then
        matched=0
        for want_m in ${ONLY_MODELS}; do
            if [[ "$MODEL_ID" == "$want_m" || "${MODEL_ID##*/}" == "$want_m" ]]; then
                matched=1
            fi
        done
        [[ $matched -eq 1 ]] || continue
    fi
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "================================================================================"
    echo "  Evaluating: ${MODEL_ID} @ ${REVISION}"
    echo "================================================================================"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT DATASET_PATH <<< "$cfg"
        if [[ -n "$DATASET_PATH" ]]; then
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config
        echo "Submitting job: model=${MODEL_ID} dataset_path=${DATASET_PATH} dataset=${DATASET} split=${SPLIT}"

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
                PYTHONPATH=/app:/app/cohere-transcribe-2-cuckoo python run_eval.py \
                    --model_id=${MODEL_ID} \
                    --revision=${REVISION} \
                    --backend=cuda \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --device=0 \
                    --batch_size=${BATCH_SIZE} \
                    --language=en \
                    --mode=auto \
                    --max_new_tokens=512 \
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
    echo "All jobs finished."
    sleep 10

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

vcb_grade
