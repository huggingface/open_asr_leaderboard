#!/bin/bash
# Local script to submit HF Jobs for Cohere Transcribe 2.0 Cuckoo (2.15B & Nano 456M, Cuckoo Runtime v0.1.0 SDK)
# Open ASR Leaderboard evaluation.
set -uo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

SPACE="${SPACE:-hf-audio/open-asr-leaderboard-cuckoo-cohere}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
DEFAULT_DATASET_PATH="${DEFAULT_DATASET_PATH:-hf-audio/open-asr-leaderboard}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

SHORT_CALL_SIZE="${SHORT_CALL_SIZE:-8192}"
VCB_CALL_SIZE="${VCB_CALL_SIZE:-64}"
ENC_BATCH_SIZE="${ENC_BATCH_SIZE:-256}"
DEC_BATCH_SIZE="${DEC_BATCH_SIZE:-1024}"

MODEL_CONFIGS=(
    "Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo 09675512af4a81fa956a97d6127779d9f2f83c06"
    "Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo 5359d0695316fecc636cd0fe873af50d98f4d30b"
)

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

mkdir -p "./logs"

for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID REVISION <<< "$model_cfg"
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
    echo "  Evaluating: ${MODEL_ID} @ ${REVISION} (cuckoo-runtime v0.1.0 batched: enc=${ENC_BATCH_SIZE}, dec=${DEC_BATCH_SIZE})"
    echo "================================================================================"

    JOB_PIDS=()
    JOB_NAMES=()

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT DATASET_PATH <<< "$cfg"
        if [[ -n "${DATASET_PATH:-}" ]]; then
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config
        CALL_SIZE="$SHORT_CALL_SIZE"
        MODE="verbatim"
        if [[ "$DATASET" == "voice_code_bench" ]]; then
            CALL_SIZE="$VCB_CALL_SIZE"
        fi
        if [[ "$DATASET" == "spgispeech" ]]; then
            MODE="clean"
        fi
        echo "Submitting job: model=${MODEL_ID} dataset=${DATASET} split=${SPLIT} mode=${MODE} call_size=${CALL_SIZE}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        LOG_FILE="./logs/${MODEL_FOLDER}__${DATASET}__${SPLIT}.log"
        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 8h \
            --secrets HF_TOKEN="$HF_TOKEN" \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "hf.co/spaces/${SPACE}" \
            bash -c "
                set -euo pipefail
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                PYTHONPATH=/app:/opt/cuckoo/python python run_eval.py \
                    --model_id=${MODEL_ID} \
                    --revision=${REVISION} \
                    --backend=cuda \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --device=0 \
                    --call_size=${CALL_SIZE} \
                    --enc_batch_size=${ENC_BATCH_SIZE} \
                    --dec_batch_size=${DEC_BATCH_SIZE} \
                    --language=auto \
                    --dataset_language=en \
                    --mode=${MODE} \
                    --max_new_tokens=512 \
                    --max_eval_samples=-1 &&
                mkdir -p /results/${MODEL_FOLDER} &&
                cp results/*.jsonl /results/${MODEL_FOLDER}/
            " > "${LOG_FILE}" 2>&1 &
        JOB_PIDS+=("$!")
        JOB_NAMES+=("${DATASET}")
    done

    if [ -n "$ORG_NAME" ]; then
        echo "For live status see: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
    else
        echo "For live status see: https://huggingface.co/settings/jobs"
    fi

    FAILED=0
    for idx in "${!JOB_PIDS[@]}"; do
        if ! wait "${JOB_PIDS[$idx]}"; then
            echo "[ERROR] Job failed for dataset=${JOB_NAMES[$idx]} (see ./logs/${MODEL_FOLDER}__${JOB_NAMES[$idx]}__*.log)" >&2
            FAILED=$((FAILED + 1))
        fi
    done
    if [ "$FAILED" -ne 0 ]; then
        echo "[ERROR] ${FAILED} job(s) failed; aborting aggregation." >&2
        exit 1
    fi
    echo "All jobs finished cleanly."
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
