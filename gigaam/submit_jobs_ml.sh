#!/bin/bash
# Local script to submit HF Jobs for multilingual GigaAM-Multilingual-v2 evaluation (FLEURS, MCV, MLS, French telephony).
# Usage: HF_TOKEN=hf_... bash submit_jobs_ml.sh
#        HF_TOKEN=hf_... ONLY_LANGUAGES="de" bash submit_jobs_ml.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS / ONLY_LANGUAGES filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-transformers); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
DATASET_REVISION="${DATASET_REVISION:-2a6022fd57eea78ca23a54ec4325644fe248edd6}"
ARMENIAN_DATASET_PATH="${ARMENIAN_DATASET_PATH:-Metric-AI/open-asr-leaderboard-multilingual-datasets}"
ARMENIAN_DATASET_REVISION="${ARMENIAN_DATASET_REVISION:-3b8e656538d6058d89a92be45572c5939d1251ef}"
ESLO_TELEPHONY_DATASET_PATH="${ESLO_TELEPHONY_DATASET_PATH:-BrunoHays/eslo-telephony-fr}"
ACCUEIL_UBS_DATASET_PATH="${ACCUEIL_UBS_DATASET_PATH:-BrunoHays/accueil-ubs-fr}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
MODEL_ID="ai-sage/GigaAM-Multilingual-v2"
MODEL_REVISION="c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
MODEL_FOLDER="${MODEL_ID//\//-}"

SUPPORTED_LANGUAGES="de es fr hy it nl pt"
BATCH_SIZE="${BATCH_SIZE:-128}"
# GigaAM needs an older transformers than the image's: installed per job into a venv that reuses the image's CUDA stack.
PIP_PACKAGES="transformers==4.57.1 huggingface-hub==0.36.0 tokenizers==0.22.2 omegaconf==2.4.0 sentencepiece==0.2.3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Runs your local run_eval.py and run_eval_ml.py (the default; set USE_LOCAL_SCRIPT=0 to run the image's copies).
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py run_eval_ml.py) || exit 1

# Injects your local normalizer/ package into the job (the default; set USE_LOCAL_NORMALIZER=0 to use the image's copy).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Datasets ─────────────────────────────────────────────────────────────────
use_default_multilingual_datasets
filter_only_datasets_languages || exit 1

# ── Submit one job per dataset/language combination ──────────────────────────
echo "████████████████████████████████████████████████████████████████████████████████"
echo "  Evaluating: ${MODEL_ID}@${MODEL_REVISION:0:7} (multilingual)"
echo "████████████████████████████████████████████████████████████████████████████████"

for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET LANGUAGE <<< "$cfg"
    CONFIG_NAME="${DATASET}_${LANGUAGE}"
    JOB_DATASET="${DATASET_PATH}"
    JOB_DATASET_REVISION="${DATASET_REVISION}"
    if [[ "$LANGUAGE" == "hy" ]]; then
        JOB_DATASET="${ARMENIAN_DATASET_PATH}"
        JOB_DATASET_REVISION="${ARMENIAN_DATASET_REVISION}"
    fi
    if [[ "$DATASET" == "eslo-telephony" || "$DATASET" == "accueil-ubs" ]]; then
        # Standalone French telephony repos, "chunked" config (<= 30 s chunks, scored per call).
        if [[ "$DATASET" == "eslo-telephony" ]]; then
            JOB_DATASET="${ESLO_TELEPHONY_DATASET_PATH}"
        else
            JOB_DATASET="${ACCUEIL_UBS_DATASET_PATH}"
        fi
        CONFIG_NAME="chunked"
        JOB_DATASET_REVISION="main"
    fi
    echo "Submitting job: model=${MODEL_ID}@${MODEL_REVISION:0:7} dataset=${JOB_DATASET} config=${CONFIG_NAME} batch_size=${BATCH_SIZE}"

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
            \$runtime/bin/python run_eval_ml.py \
                --model_id=${MODEL_ID} \
                --revision=${MODEL_REVISION} \
                --dtype=bfloat16 \
                --dataset=${JOB_DATASET} \
                --dataset_revision=${JOB_DATASET_REVISION} \
                --config_name=${CONFIG_NAME} \
                --language=${LANGUAGE} \
                --batch_size=${BATCH_SIZE} &&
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
echo "All multilingual jobs finished for ${MODEL_ID}."
sleep 10  # allow time for the last results to be flushed to the bucket

mkdir -p "./results/${MODEL_FOLDER}"
RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
    --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
    --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
    --expected "${#DATASET_CONFIGS[@]}")

# One scoring call per language, so each is normalized with its language's normalizer.
ALL_LANGUAGES=()
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET LANGUAGE <<< "$cfg"
    [[ " ${ALL_LANGUAGES[*]} " == *" ${LANGUAGE} "* ]] || ALL_LANGUAGES+=("$LANGUAGE")
done
for LANGUAGE in "${ALL_LANGUAGES[@]}"; do
    PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}', multilingual=True, language='${LANGUAGE}', families=['ml_${LANGUAGE}'], csv_only=True)
"
done
