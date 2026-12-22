#!/bin/bash
# Local script to submit HF Jobs for OpenWhispr Ribbon 1 English long-form evaluation
# (earnings21, earnings22, and the eight CORAAL subsets).
# Runs on hf-audio/open-asr-leaderboard-fluid-speech (NeMo 3.0.0) with this folder's run_eval_long.py and
# openwhispr_ribbon.py injected into /app.
# Usage: HF_TOKEN=hf_... bash openwhispr/submit_jobs_longform.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-fluid-speech:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-fluid-speech); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_longform}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_long.py openwhispr_ribbon.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models: "model_id batch_size" ────────────────────────────────────────────
MODEL_CONFIGS=(
    "${MODEL_ID_OVERRIDE:-OpenWhispr/ribbon-1} 1"
)
MODEL_REVISION="${MODEL_REVISION:-cce3561247a90ecaf99e5a1891b7a2fb5659d45e}"

# ── Datasets: "dataset_path dataset" ─────────────────────────────────────────
DATASET_CONFIGS=(
    "hf-audio/asr-leaderboard-longform earnings21"
    "hf-audio/asr-leaderboard-longform earnings22"
    "bezzam/coraal ATL"
    "bezzam/coraal DCA"
    "bezzam/coraal DCB"
    "bezzam/coraal DTA"
    "bezzam/coraal LES"
    "bezzam/coraal PRV"
    "bezzam/coraal ROC"
    "bezzam/coraal VLD"
)
filter_only_datasets 2 || exit 1

# ── Submit one job per model/dataset combination ─────────────────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID BATCH_SIZE <<< "$model_cfg"
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID} (long-form)"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET_PATH DATASET <<< "$cfg"

        echo "Submitting job: model=${MODEL_ID}@${MODEL_REVISION:0:7} dataset_path=${DATASET_PATH} dataset=${DATASET} batch_size=${BATCH_SIZE}"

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
                PYTHONPATH=/app python run_eval_long.py \
                    --model_id=${MODEL_ID} \
                    --model_revision=${MODEL_REVISION} \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET} \
                    --split=test \
                    --device=0 \
                    --batch_size=${BATCH_SIZE} \
                    --max_eval_samples=-1 \
                    --longform \
                    --streaming &&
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
    echo "All long-form jobs finished for ${MODEL_ID}."
    sleep 10

    mkdir -p "./results/${MODEL_FOLDER}"
    RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
        --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
        --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
        --expected "${#DATASET_CONFIGS[@]}")

    PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', families=['longform'])
"
done
