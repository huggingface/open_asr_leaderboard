#!/bin/bash
# Local script to submit HF Jobs for FUTO asr4all evaluation.
# Usage: ORG_NAME=<org> RESULTS_BUCKET=<bucket> bash submit_jobs.sh
# VoiceCodeBench: its 35-123 s recordings are split into
# 20 s windows (--chunk_length_s) so the 256-token punctuation/casing pass never truncates; windows are joined in order.

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-asr4all:20261222.1}"    # pinned container image (hf-audio/open-asr-leaderboard-asr4all); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
REVISION="${REVISION:-open-asr-leaderboard}"  # trust_remote_code: pinned tag on each model repo

# One decoding configuration for every dataset. --trunk_op 256,64 decodes clips up to 10.24 s in a
# single window (full context); longer audio uses a 100-back / 64-ahead sliding window, computed
# block-sparse with FlexAttention. Warmup is the first --warmup_steps (default 10) batches.
EVAL_FLAGS="--dtype bfloat16 --kernels ldsa,fir --torch_compile max-autotune --pad_multiple 32000 \
--trunk_op 256,64 --sort desc"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Set USE_LOCAL_SCRIPT=1 to run your local run_eval.py instead of the version
# baked into the image (useful for iterating without rebuilding the image).
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py) || exit 1

# Set USE_LOCAL_NORMALIZER=1 to inject your local normalizer/ package into the
# job (so normalizer changes take effect without rebuilding the image).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models ────────────────────────────────────────────────────────────────────
MODEL_CONFIGS=(
    # "futo-org/asr4all-l"
)
if [[ -n "${ONLY_MODELS:-}" ]]; then
    MODEL_CONFIGS=(${ONLY_MODELS})
fi

# ── Datasets ─────────────────────────────────────────────────────────────────
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-256}"
BATCH_SIZE_spgispeech="${BATCH_SIZE_spgispeech:-1024}"
# Recordings of 35-123 s (the others are shorter than 30 s), so a smaller batch.
BATCH_SIZE_voice_code_bench="${BATCH_SIZE_voice_code_bench:-128}"
add_batch_sizes || exit 1
# Per-model batch overrides ("model dataset batch"): the dataset table above is the default for every
# model; a larger model may need a smaller maximum batch to fit in H200 memory.
BATCH_OVERRIDES=(
    "futo-org/asr4all-m spgispeech 512"
    "futo-org/asr4all-l spgispeech 512"
)
filter_only_datasets || exit 1
vcb_init

# ── Submit one job per model/dataset combination ─────────────────────────────
for MODEL_ID in "${MODEL_CONFIGS[@]}"; do
    MODEL_FOLDER="${MODEL_ID//\//-}"
    echo "Evaluating: ${MODEL_ID} @ ${REVISION}"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT BATCH_SIZE DATASET_PATH <<< "$cfg"
        for _ov in "${BATCH_OVERRIDES[@]}"; do
            read -r _m _d _b <<< "$_ov"
            [[ "$_m" == "$MODEL_ID" && "$_d" == "$DATASET" ]] && BATCH_SIZE="$_b"
        done
        if [[ -n "$DATASET_PATH" ]]; then
            DATASET_CONFIG=""  # own-repo datasets: empty config, as the scorer and upstream scripts expect
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        [[ "$DATASET" == earnings22* ]] && DATASET_CONFIG="$DATASET"
        vcb_dataset_config
        JOB_BATCH_SIZE="$BATCH_SIZE"
        EXTRA_ARGS=""
        if [[ "$DATASET_PATH" == "$VCB_DATASET_PATH" ]]; then
            # 35-123 s recordings are cut into 20 s windows (PCEC token cap), so each window is a normal-size input.
            EXTRA_ARGS="--chunk_length_s=20"
            JOB_BATCH_SIZE=128
        fi
        echo "Submitting job: model=${MODEL_ID} dataset_path=${DATASET_PATH} dataset=${DATASET_CONFIG} split=${SPLIT} batch_size=${JOB_BATCH_SIZE} ${EXTRA_ARGS}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        hf jobs run \
            --flavor "$FLAVOR" \
            --name "asr4all-${MODEL_FOLDER##*-}-${DATASET}-${SPLIT//./_}" \
            --timeout 8h \
            --secrets HF_TOKEN \
            --env HF_AUDIO_DECODER_BACKEND="soundfile" \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "$IMAGE" \
            bash -c "
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                PYTHONPATH=/app python run_eval.py \
                    --model_id=${MODEL_ID} \
                    --revision=${REVISION} \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --device=0 \
                    --batch_size=${JOB_BATCH_SIZE} \
                    ${EXTRA_ARGS} \
                    ${EVAL_FLAGS} &&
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
