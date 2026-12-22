#!/bin/bash
# Local script to submit HF Jobs for GigaAM-Multilingual-v2 English short-form + VoiceCodeBench evaluation.
# Usage: HF_TOKEN=hf_... bash submit_jobs.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-transformers); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
MODEL_ID="ai-sage/GigaAM-Multilingual-v2"
MODEL_REVISION="c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
MODEL_FOLDER="${MODEL_ID//\//-}"
# GigaAM needs an older transformers than the image's: installed per job into a venv that reuses the image's CUDA stack.
PIP_PACKAGES="transformers==4.57.1 huggingface-hub==0.36.0 tokenizers==0.22.2 omegaconf==2.4.0 sentencepiece==0.2.3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Runs your local run_eval.py (the default; set USE_LOCAL_SCRIPT=0 to run the image's copy).
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py) || exit 1

# Injects your local normalizer/ package into the job (the default; set USE_LOCAL_NORMALIZER=0 to use the image's copy).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Datasets ─────────────────────────────────────────────────────────────────
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-128}"
add_batch_sizes || exit 1
filter_only_datasets || exit 1
vcb_init

# ── Submit one job per dataset ───────────────────────────────────────────────
echo "████████████████████████████████████████████████████████████████████████████████"
echo "  Evaluating: ${MODEL_ID}@${MODEL_REVISION:0:7}"
echo "████████████████████████████████████████████████████████████████████████████████"

for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET SPLIT EFFECTIVE_BATCH_SIZE DATASET_PATH <<< "$cfg"
    if [[ -n "$DATASET_PATH" ]]; then
        # Entry names its own repo: pass no config.
        DATASET_CONFIG=""
    else
        DATASET_PATH="$DEFAULT_DATASET_PATH"
        DATASET_CONFIG="$DATASET"
    fi
    vcb_dataset_config
    # Dataset revisions are pinned.
    case "$DATASET_PATH" in
        "$DEFAULT_DATASET_PATH") DATASET_REVISION=de79e57adf9983993bcc72586d7313460825f5eb ;;
        ArtificialAnalysis/*) DATASET_REVISION=27f7d0056d593231974a752ce03c1e965da69b3f ;;
        VoiceArena/*) DATASET_REVISION=bc1da7b42ef6e2853123c97bf6d22067e4802d11 ;;
        "$VCB_DATASET_PATH") DATASET_REVISION=bef2824f83ef1c796f3e79731a3b0741708730df ;;
        *) echo "ERROR: no pinned revision for ${DATASET_PATH}" >&2; exit 1 ;;
    esac

    echo "Submitting job: model=${MODEL_ID}@${MODEL_REVISION:0:7} dataset_path=${DATASET_PATH} dataset=${DATASET} split=${SPLIT} batch_size=${EFFECTIVE_BATCH_SIZE}"

    NAMESPACE_ARG=""
    [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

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
            cd /app
            runtime=\$(mktemp -d)
            python -m venv --without-pip --system-site-packages \$runtime
            \$runtime/bin/python -m pip install --disable-pip-version-check ${PIP_PACKAGES}
            \$runtime/bin/python run_eval.py \
                --model_id=${MODEL_ID} \
                --revision=${MODEL_REVISION} \
                --dtype=bfloat16 \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET_CONFIG} \
                --dataset_revision=${DATASET_REVISION} \
                --split=${SPLIT} \
                --batch_size=${EFFECTIVE_BATCH_SIZE} &&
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
score_results('${RUN_RESULTS}', '${MODEL_ID}', language='en')
"

vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"

# VoiceCodeBench CTEM, if it was evaluated: one grading job per model, then CTEM and WER are printed.
vcb_grade
