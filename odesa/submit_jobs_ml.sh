#!/usr/bin/env bash
# Submit HF Jobs for multilingual evaluation of SperoAI/odesa-1-pro.
# Usage: HF_TOKEN=hf_... bash submit_jobs_ml.sh
#        HF_TOKEN=hf_... ONLY_LANGUAGES="de fr" bash submit_jobs_ml.sh
#        PRINT_PLAN=1 bash submit_jobs_ml.sh
set -Eeuo pipefail
umask 077

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection, ONLY_DATASETS filtering, and fetching
# this run's results.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_ID="${MODEL_ID:-SperoAI/odesa-1-pro}"
MODEL_REVISION="${MODEL_REVISION:-60e09ead0dfc3aece23e8dfef9c9a7cdb41de1cf}"
MODEL_FOLDER="${MODEL_ID//\//-}"

# The 9 active leaderboard languages that SperoAI/odesa-1-pro supports; no French telephony sets.
SUPPORTED_LANGUAGES="de es fr hi it ko nl pt vi zh"
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-odesa:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-odesa); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
FLAVOR="${FLAVOR:-h200}"
JOB_TIMEOUT="${JOB_TIMEOUT:-8h}"
ORG_NAME="${ORG_NAME:-}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:--1}"

# ── Datasets ─────────────────────────────────────────────────────────────────
use_default_multilingual_datasets
drop_datasets eslo-telephony accueil-ubs

filter_only_datasets_languages >&2 || exit 1

# resolve_dataset ENTRY: sets dataset, language, dataset_path and config from a DATASET_CONFIGS entry.
resolve_dataset() {
    read -r dataset language <<<"$1"
    local JOB_DATASET="${ML_DATASET_PATH:-$DATASET_PATH}" CONFIG_NAME
    set_ml_config "$dataset" "$language" || exit 1
    dataset_path="$JOB_DATASET" config="$CONFIG_NAME"
    if [[ "${dataset}" == "monsoon" ]]; then
        dataset_path="VoiceArena/Monsoon_hi_test" config=""  # standalone repo, no config
    fi
}

if [[ "${PRINT_PLAN:-0}" == "1" ]]; then
    printf 'track\tlabel\tlanguage\tdataset_path\tconfig\tsplit\tmodel\trevision\n'
    for cfg in "${DATASET_CONFIGS[@]}"; do
        resolve_dataset "${cfg}"
        printf 'multilingual\t%s\t%s\t%s\t%s\ttest\t%s\t%s\n' \
            "${dataset}" "${language}" "${dataset_path}" "${config}" "${MODEL_ID}" "${MODEL_REVISION:0:7}"
    done
    exit 0
fi

# ── Submit ───────────────────────────────────────────────────────────────────
for name in HF_TOKEN IMAGE RESULTS_BUCKET; do
    [[ -n "${!name:-}" ]] || { echo "ERROR: ${name} must be set." >&2; exit 2; }
done
command -v hf >/dev/null || { echo "ERROR: hf CLI is not installed." >&2; exit 2; }

# Runs your local run_eval_ml.py, odesa_core.py and stage_runner.py and normalizer/ (the default; set USE_LOCAL_SCRIPT=0 / USE_LOCAL_NORMALIZER=0 to use the
# image's copies). Each is its own argument of the job's `bash -c` ($1, $2): together they would exceed the 131072-byte
# limit on a single argument.
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner) || exit 1
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" odesa_core.py stage_runner.py run_eval_ml.py) || exit 1
UNPACK='set -euo pipefail; eval "$1 true"; eval "$2 true";'

LOG_DIR="${SUBMISSION_LOG_DIR:-${SCRIPT_DIR}/submission_logs/multilingual-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "${LOG_DIR}"
echo "Job logs: ${LOG_DIR}"
JOB_PIDS=()
JOB_LABELS=()

# submit_job LABEL COMMAND: starts an HF Job on the image in the background, logging to ${LOG_DIR}/LABEL.log.
submit_job() {
    local label=$1 command=$2 safe=${1//[^a-zA-Z0-9_.-]/_} namespace_args=()
    [[ -n "${ORG_NAME}" ]] && namespace_args=(--namespace "${ORG_NAME}")
    hf jobs run \
        --name "odesa-${safe//[._]/-}" \
        --flavor "${FLAVOR}" \
        --timeout "${JOB_TIMEOUT}" \
        --secrets HF_TOKEN \
        --env HF_AUDIO_DECODER_BACKEND=soundfile \
        --env TOKENIZERS_PARALLELISM=false \
        --env VLLM_USE_FLASHINFER_SAMPLER=0 \
        --env NUMBA_CACHE_DIR=/tmp/numba_cache \
        "${namespace_args[@]}" \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
        "$IMAGE" \
        bash -c "${UNPACK} ${command}" _ "${LOCAL_NORMALIZER_INJECT}" "${LOCAL_SCRIPT_INJECT}" \
        >"${LOG_DIR}/${safe}.log" 2>&1 &
    JOB_PIDS+=("$!")
    JOB_LABELS+=("${label}")
}

if [[ "${SINGLE_JOB:-0}" == "1" ]]; then
    ARGS_QUOTED=""
    for cfg in "${DATASET_CONFIGS[@]}"; do
        resolve_dataset "${cfg}"
        DATASET_REVISION_ARG=$(dataset_revision_arg "${dataset_path}") || exit 1
        line="--dataset=${dataset_path} ${DATASET_REVISION_ARG} --config_name=${config} --language=${language} --split=test --max_eval_samples=${MAX_EVAL_SAMPLES}"
        ARGS_QUOTED+=" '${line}'"
    done
    echo "Submitting one multilingual job for ${#DATASET_CONFIGS[@]} dataset(s) (${MODEL_ID}@${MODEL_REVISION:0:7})"
    job_command="printf '%s\\n'${ARGS_QUOTED} > /tmp/eval_args.txt && \
PYTHONPATH=/app python /app/run_eval_ml.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--eval_args_file=/tmp/eval_args.txt \
--results_dest_dir=/results/${MODEL_FOLDER}"
    submit_job "multilingual-all" "${job_command}"
else
    for cfg in "${DATASET_CONFIGS[@]}"; do
        resolve_dataset "${cfg}"
        DATASET_REVISION_ARG=$(dataset_revision_arg "${dataset_path}") || exit 1
        echo "Submitting multilingual job: ${dataset}/${language} (${MODEL_ID}@${MODEL_REVISION:0:7})"
        job_command="PYTHONPATH=/app python /app/run_eval_ml.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--dataset=${dataset_path} ${DATASET_REVISION_ARG} --config_name=${config} --language=${language} --split=test \
--max_eval_samples=${MAX_EVAL_SAMPLES} \
--results_dest_dir=/results/${MODEL_FOLDER}"
        submit_job "multilingual-${dataset}-${language}" "${job_command}"
    done
fi

if [[ -n "${ORG_NAME}" ]]; then
    echo "Live status: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
else
    echo "Live status: https://huggingface.co/settings/jobs"
fi
failed=0
for i in "${!JOB_PIDS[@]}"; do
    if wait "${JOB_PIDS[$i]}"; then
        echo "Completed: ${JOB_LABELS[$i]}"
    else
        echo "ERROR: HF Job failed: ${JOB_LABELS[$i]}" >&2
        tail -n 100 "${LOG_DIR}/${JOB_LABELS[$i]//[^a-zA-Z0-9_.-]/_}.log" >&2 || true
        failed=1
    fi
done
[[ ${failed} -eq 0 ]] || exit 1
sleep 10  # allow time for the last results to be flushed to the bucket

mkdir -p "${REPO_ROOT}/results/${MODEL_FOLDER}"
RUN_RESULTS="$(python "${FETCH_RUN_RESULTS}" --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
    --local-dir "${REPO_ROOT}/results/${MODEL_FOLDER}" --since "${RUN_START}" --expected "${#DATASET_CONFIGS[@]}")"

LANGUAGES=()
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r _dataset language _rest <<<"${cfg}"
    if [[ ! " ${LANGUAGES[*]} " == *" ${language} "* ]]; then
        LANGUAGES+=("${language}")
    fi
done

for language in "${LANGUAGES[@]}"; do
    RUN_RESULTS="${RUN_RESULTS}" MODEL_ID="${MODEL_ID}" LANGUAGE="${language}" PYTHONPATH="${REPO_ROOT}" \
        python -c 'import os; from normalizer.eval_utils import score_results; lang=os.environ["LANGUAGE"]; score_results(os.environ["RUN_RESULTS"], os.environ["MODEL_ID"], multilingual=True, language=lang, families=[f"ml_{lang}"], csv_only=True)'
done
