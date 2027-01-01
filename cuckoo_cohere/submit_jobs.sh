#!/bin/bash
# Local script to submit HF Jobs for Cohere Transcribe 2.0 Cuckoo (2.15B & Nano 456M, Cuckoo Engine v3.0.0 CUDA 12.4 SDK)
# Open ASR Leaderboard evaluation (English short-form + VoiceCodeBench).
# Usage: RESULTS_BUCKET="<bucket>" HF_TOKEN=hf_... bash cuckoo_cohere/submit_jobs.sh
# Subset test: ONLY_MODELS="Cohere-Transcribe-2.0-DOT-Cuckoo" ONLY_DATASETS="voxpopuli_cleaned_aa" bash cuckoo_cohere/submit_jobs.sh
set -uo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# Reuse the existing lightweight hf-audio Cuckoo container (Ubuntu 24.04 + ASR eval Python deps, zero PyTorch)
# and fetch the SHA-256-verified prebuilt Cuckoo Engine v3.0.0 CUDA 12.4 static SDK (~35.7 MB) at job startup.
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-cuckoo:20261222}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

CUCKOO_SDK_URL="${CUCKOO_SDK_URL:-https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz}"
CUCKOO_SDK_SHA256="${CUCKOO_SDK_SHA256:-42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-8192}"
BATCH_SIZE_voice_code_bench="${BATCH_SIZE_voice_code_bench:-64}"
ENC_BATCH_SIZE="${ENC_BATCH_SIZE:-256}"
DEC_BATCH_SIZE="${DEC_BATCH_SIZE:-1024}"
MODEL_LANGUAGE="${MODEL_LANGUAGE:-en}"

MODEL_CONFIGS=(
    "Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo 94bfc469a42668f734afe0b5b45e8ff9ac099ba6"
    "Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo 46cb2aa76ff10ed5855edb83d6305530ea2ca8fa"
)

DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
add_batch_sizes || exit 1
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
    echo "  Evaluating: ${MODEL_ID} @ ${REVISION} (Cuckoo Engine v3.0.0 CUDA: lang=${MODEL_LANGUAGE}, enc=${ENC_BATCH_SIZE}, dec=${DEC_BATCH_SIZE})"
    echo "================================================================================"

    JOB_PIDS=()
    JOB_NAMES=()

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT EFFECTIVE_BATCH_SIZE DATASET_PATH <<< "$cfg"
        if [[ -n "${DATASET_PATH:-}" ]]; then
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config
        DATASET_REVISION_ARG=$(dataset_revision_arg "$DATASET_PATH") || exit 1
        CALL_SIZE="$EFFECTIVE_BATCH_SIZE"
        MODE="verbatim"
        if [[ "$DATASET" == "spgispeech" ]]; then
            MODE="clean"
        fi
        echo "Submitting job: model=${MODEL_ID} dataset=${DATASET} split=${SPLIT} lang=${MODEL_LANGUAGE} mode=${MODE} call_size=${CALL_SIZE}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        LOG_FILE="./logs/${MODEL_FOLDER}__${DATASET}__${SPLIT}.log"
        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 8h \
            --secrets HF_TOKEN \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "$IMAGE" \
            bash -c "
                set -euo pipefail
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                if [[ ! -f /opt/cuckoo/lib/libsph_shared.so ]]; then
                    mkdir -p /opt/cuckoo
                    python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' '${CUCKOO_SDK_URL}' /tmp/cuckoo-sdk.tar.gz
                    echo '${CUCKOO_SDK_SHA256}  /tmp/cuckoo-sdk.tar.gz' | sha256sum -c -
                    tar -xzf /tmp/cuckoo-sdk.tar.gz --strip-components=1 -C /opt/cuckoo
                    rm -f /tmp/cuckoo-sdk.tar.gz
                    python3 -B -O /opt/cuckoo/python/cuckoo_engine.py --verify-abi-headers /opt/cuckoo/include/sph/sph_format.h
                fi
                CUCKOO_SDK_DIR=/opt/cuckoo \
                CUCKOO_LIB_PATH=/opt/cuckoo/lib/libsph_shared.so \
                PYTHONPATH=/app:/opt/cuckoo/python \
                python run_eval.py \
                    --model_id=${MODEL_ID} \
                    --revision=${REVISION} \
                    --backend=cuda \
                    --dataset_path=${DATASET_PATH} \
                    ${DATASET_REVISION_ARG} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --device=0 \
                    --call_size=${CALL_SIZE} \
                    --enc_batch_size=${ENC_BATCH_SIZE} \
                    --dec_batch_size=${DEC_BATCH_SIZE} \
                    --language=${MODEL_LANGUAGE} \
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
