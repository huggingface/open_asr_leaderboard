#!/bin/bash
# Local script to submit HF Jobs for the multilingual evaluation of d3xvn/stapes-nl, a Dutch-only model.
# Evaluates on FLEURS, MCV (Mozilla Common Voice) and MLS (Multilingual LibriSpeech), Dutch.
# Usage: HF_TOKEN=hf_... bash submit_jobs_ml.sh
#        HF_TOKEN=hf_... ONLY_DATASETS="fleurs" bash submit_jobs_ml.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ───────────────────────────────────────────────────────────
# The Stapes image extends the Transformers image with KenLM and pyctcdecode.
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-stapes:20270101}"
USE_LOCAL_SCRIPT=1  # The evaluation code is injected from this checkout.
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval_ml.py stapes_runtime.py) || exit 1
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner) || exit 1

# ── Model (pinned revision of the d3xvn/stapes-nl Hub repo) ──────────────────
# Greedy CTC is not evaluated: the model is released with its KenLM 3-gram, decoded with the beam width,
# alpha and beta from its config (64, 0.3, 0.0), the same on every dataset.
MODEL_ID="d3xvn/stapes-nl"
REVISION="212ede82ddf794bec5433563e59423c68c8a346e"
BATCH_SIZE="${BATCH_SIZE:-256}"    # clips per timed batch
# Beam-search processes: unset = the job's own CPU allowance (run_eval_ml.py default).
WORKERS_ARG="${WORKERS:+--workers=${WORKERS}}"

# ── Datasets: "dataset language" ─────────────────────────────────────────────
SUPPORTED_LANGUAGES="nl"
use_default_multilingual_datasets

# Optional: restrict this run to specific datasets, e.g.:
#   ONLY_DATASETS="fleurs mcv" bash <this script>
filter_only_datasets_languages || exit 1
[[ ${#DATASET_CONFIGS[@]} -gt 0 ]] || { echo "No dataset/language combinations selected."; exit 0; }

job_log() { if [[ -n "${JOB_LOG_DIR:-}" ]]; then echo "${JOB_LOG_DIR}/$1.log"; else echo /dev/null; fi; }

MODEL_FOLDER="${MODEL_ID//\//-}"

echo "================================================================================"
echo "  Evaluating: ${MODEL_ID} @ ${REVISION}"
echo "================================================================================"

for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET LANGUAGE <<< "$cfg"
    JOB_DATASET="$DATASET_PATH"
    set_ml_config "$DATASET" "$LANGUAGE" || exit 1
    DATASET_REVISION_ARG=$(dataset_revision_arg "$JOB_DATASET") || exit 1
    echo "Submitting job: model=${MODEL_ID} dataset=${JOB_DATASET} config=${CONFIG_NAME} language=${LANGUAGE} batch_size=${BATCH_SIZE}"

    NAMESPACE_ARG=""
    [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

    hf jobs run \
        --flavor "$FLAVOR" \
        --timeout 2h \
        --secrets HF_TOKEN \
        ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
        "$IMAGE" \
        bash -c "
            ${LOCAL_NORMALIZER_INJECT}
            ${LOCAL_SCRIPT_INJECT}
            PYTHONPATH=/app python run_eval_ml.py \
                --model_id=${MODEL_ID} \
                --revision=${REVISION} \
                --dataset=${JOB_DATASET} ${DATASET_REVISION_ARG} \
                --config_name=${CONFIG_NAME} \
                --language=${LANGUAGE} \
                --split=test \
                --batch_size=${BATCH_SIZE} \
                ${WORKERS_ARG} \
                --max_eval_samples=-1 &&
            mkdir -p /results/${MODEL_FOLDER} &&
            cp results/*.jsonl /results/${MODEL_FOLDER}/
        " > "$(job_log "${CONFIG_NAME}")" 2>&1 &
done
if [ -n "$ORG_NAME" ]; then
    echo "For live status see: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
else
    echo "For live status see: https://huggingface.co/settings/jobs"
fi

wait
echo "All jobs finished."
sleep 10  # allow time for the last results to be flushed to the bucket

mkdir -p "./results/${MODEL_FOLDER}"
RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
    --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
    --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
    --expected "${#DATASET_CONFIGS[@]}")

PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', multilingual=True, language='nl', families=['ml_nl'], csv_only=True)
"
