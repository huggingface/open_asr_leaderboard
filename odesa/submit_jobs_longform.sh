#!/usr/bin/env bash
# Submit HF Jobs for English long-form evaluation of SperoAI/odesa-1-pro
# (Earnings21, Earnings22, and the 8 CORAAL splits).
# Usage: HF_TOKEN=hf_... bash submit_jobs_longform.sh
#        HF_TOKEN=hf_... ONLY_DATASETS="earnings21 earnings22" bash submit_jobs_longform.sh
#        PRINT_PLAN=1 bash submit_jobs_longform.sh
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
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-odesa:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-odesa); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_longform}"
FLAVOR="${FLAVOR:-h200}"
JOB_TIMEOUT="${JOB_TIMEOUT:-12h}"
ORG_NAME="${ORG_NAME:-}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:--1}"

# ── Datasets: "label dataset_path config split" ──────────────────────────────
DATASET_CONFIGS=()
for _cfg in "${DEFAULT_LONGFORM_DATASET_CONFIGS[@]}"; do
    read -r _path _config <<< "${_cfg}"
    DATASET_CONFIGS+=("${_config} ${_path} ${_config} test")
done

filter_only_datasets || exit 1

if [[ "${PRINT_PLAN:-0}" == "1" ]]; then
    printf 'track\tlabel\tdataset_path\tconfig\tsplit\tstreaming\tmodel\trevision\n'
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r label dataset_path config split <<<"${cfg}"
        printf 'longform\t%s\t%s\t%s\t%s\ttrue\t%s\t%s\n' \
            "${label}" "${dataset_path}" "${config}" "${split}" "${MODEL_ID}" "${MODEL_REVISION:0:7}"
    done
    exit 0
fi

# ── Submit ───────────────────────────────────────────────────────────────────
for name in HF_TOKEN IMAGE RESULTS_BUCKET; do
    [[ -n "${!name:-}" ]] || { echo "ERROR: ${name} must be set." >&2; exit 2; }
done
command -v hf >/dev/null || { echo "ERROR: hf CLI is not installed." >&2; exit 2; }

# Runs your local run_eval_longform.py, run_eval.py, odesa_core.py and stage_runner.py and normalizer/ (the default; set USE_LOCAL_SCRIPT=0 / USE_LOCAL_NORMALIZER=0 to use the
# image's copies). Each is its own argument of the job's `bash -c` ($1, $2): together they would exceed the 131072-byte
# limit on a single argument.
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner) || exit 1
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" odesa_core.py stage_runner.py run_eval.py run_eval_longform.py) || exit 1
UNPACK='set -euo pipefail; eval "$1 true"; eval "$2 true";'

LOG_DIR="${SUBMISSION_LOG_DIR:-${SCRIPT_DIR}/submission_logs/longform-$(date -u +%Y%m%dT%H%M%SZ)}"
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
        read -r label dataset_path config split <<<"${cfg}"
        DATASET_REVISION_ARG=$(dataset_revision_arg "${dataset_path}") || exit 1
        line="--dataset_path=${dataset_path} ${DATASET_REVISION_ARG} --dataset=${config} --split=${split} --prompt_style=verbatim --max_eval_samples=${MAX_EVAL_SAMPLES} --streaming"
        ARGS_QUOTED+=" '${line}'"
    done
    echo "Submitting one long-form job for ${#DATASET_CONFIGS[@]} dataset(s) (${MODEL_ID}@${MODEL_REVISION:0:7})"
    job_command="printf '%s\\n'${ARGS_QUOTED} > /tmp/eval_args.txt && \
PYTHONPATH=/app python /app/run_eval_longform.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--eval_args_file=/tmp/eval_args.txt \
--results_dest_dir=/results/${MODEL_FOLDER}"
    submit_job "longform-all" "${job_command}"
else
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r label dataset_path config split <<<"${cfg}"
        DATASET_REVISION_ARG=$(dataset_revision_arg "${dataset_path}") || exit 1
        echo "Submitting long-form job: ${label} (${MODEL_ID}@${MODEL_REVISION:0:7})"
        job_command="PYTHONPATH=/app python /app/run_eval_longform.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--dataset_path=${dataset_path} ${DATASET_REVISION_ARG} --dataset=${config} --split=${split} \
--prompt_style=verbatim --max_eval_samples=${MAX_EVAL_SAMPLES} --streaming \
--results_dest_dir=/results/${MODEL_FOLDER}"
        submit_job "longform-${label}" "${job_command}"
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
python "${REPO_ROOT}/scripts/score_bucket_results.py" \
    --family longform \
    --model_id "${MODEL_ID}" \
    --local_dir "${RUN_RESULTS}" \
    --skip_sync \
    --no_upload_scores
