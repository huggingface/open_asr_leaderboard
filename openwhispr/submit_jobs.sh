#!/bin/bash
# Local script to submit HF Jobs for OpenWhispr Ribbon 1 English short-form + VoiceCodeBench evaluation.
# Runs on hf-audio/open-asr-leaderboard-fluid-speech (NeMo 3.0.0) with this folder's run_eval.py and
# openwhispr_ribbon.py injected into /app.
# Usage: HF_TOKEN=hf_... bash openwhispr/submit_jobs.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-fluid-speech:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-fluid-speech); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
ORG_NAME="${ORG_NAME:-}"
FLAVOR="${FLAVOR:-h200}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py openwhispr_ribbon.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models: "model_id batch_size" ────────────────────────────────────────────
MODEL_CONFIGS=(
    "${MODEL_ID_OVERRIDE:-OpenWhispr/ribbon-1} 128"
)
MODEL_REVISION="${MODEL_REVISION:-cce3561247a90ecaf99e5a1891b7a2fb5659d45e}"

# ── Datasets ─────────────────────────────────────────────────────────────────
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
# Transcription mode exception: SPGISpeech uses edited (non-verbatim) references without fillers/repetitions.
# All other datasets (including VoiceCodeBench) run verbatim with identical 4-beam TDT decoding.
CLEAN_MODE_DATASETS="spgispeech"

filter_only_datasets || exit 1
vcb_init

# ── Submit one job per model/dataset combination ─────────────────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID BATCH_SIZE <<< "$model_cfg"
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID}"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT DATASET_PATH <<< "$cfg"
        if [[ -n "$DATASET_PATH" ]]; then
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config
        JOB_BATCH_SIZE="$BATCH_SIZE"
        [[ "$DATASET_PATH" == "$VCB_DATASET_PATH" ]] && JOB_BATCH_SIZE=32

        MODE_ARG=""
        [[ " ${CLEAN_MODE_DATASETS} " == *" ${DATASET} "* ]] && MODE_ARG="--clean_mode"

        echo "Submitting job: model=${MODEL_ID}@${MODEL_REVISION:0:7} dataset_path=${DATASET_PATH} dataset=${DATASET} split=${SPLIT} batch_size=${JOB_BATCH_SIZE} ${MODE_ARG}"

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
                    --model_revision=${MODEL_REVISION} \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --device=0 \
                    --batch_size=${JOB_BATCH_SIZE} \
                    --max_eval_samples=-1 ${MODE_ARG} &&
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
