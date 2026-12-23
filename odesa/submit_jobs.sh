#!/usr/bin/env bash
# Submit HF Jobs for English short-form + VoiceCodeBench evaluation of SperoAI/odesa-1-pro.
# Usage: HF_TOKEN=hf_... bash submit_jobs.sh
#        HF_TOKEN=hf_... ONLY_DATASETS="voxpopuli_cleaned_aa" bash submit_jobs.sh
#        PRINT_PLAN=1 bash submit_jobs.sh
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
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
FLAVOR="${FLAVOR:-h200}"
JOB_TIMEOUT="${JOB_TIMEOUT:-8h}"
ORG_NAME="${ORG_NAME:-}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:--1}"

# ── Datasets ─────────────────────────────────────────────────────────────────
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
# Transcription mode (prompt_style): clean mode for SPGISpeech's non-verbatim references, verbatim_latin for Voice
# Arena Monsoon's romanized references, verbatim for the rest.
CLEAN_MODE_DATASETS="spgispeech"
VERBATIM_LATIN_DATASETS="monsoon_en_in"

# resolve_dataset ENTRY: sets label, dataset_path, config, split and prompt_style from a DATASET_CONFIGS entry.
resolve_dataset() {
    read -r label split dataset_path <<<"$1"
    if [[ -n "${dataset_path}" ]]; then
        config=""
    else
        dataset_path="${DEFAULT_DATASET_PATH}"
        config="${label}"
    fi
    DATASET_PATH="${dataset_path}" DATASET_CONFIG="${config}"
    vcb_dataset_config
    dataset_path="${DATASET_PATH}" config="${DATASET_CONFIG}"
    prompt_style=verbatim
    [[ " ${CLEAN_MODE_DATASETS} " == *" ${label} "* ]] && prompt_style=clean
    [[ " ${VERBATIM_LATIN_DATASETS} " == *" ${label} "* ]] && prompt_style=verbatim_latin
    return 0
}

filter_only_datasets || exit 1
vcb_init

if [[ "${PRINT_PLAN:-0}" == "1" ]]; then
    printf 'track\tlabel\tdataset_path\tconfig\tsplit\tprompt_style\tmodel\trevision\n'
    for cfg in "${DATASET_CONFIGS[@]}"; do
        resolve_dataset "${cfg}"
        printf 'english\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "${label}" "${dataset_path}" "${config}" "${split}" "${prompt_style}" "${MODEL_ID}" "${MODEL_REVISION:0:7}"
    done
    exit 0
fi

# ── Submit ───────────────────────────────────────────────────────────────────
for name in HF_TOKEN IMAGE RESULTS_BUCKET; do
    [[ -n "${!name:-}" ]] || { echo "ERROR: ${name} must be set." >&2; exit 2; }
done
command -v hf >/dev/null || { echo "ERROR: hf CLI is not installed." >&2; exit 2; }

# Runs your local run_eval.py, odesa_core.py and stage_runner.py and normalizer/ (the default; set USE_LOCAL_SCRIPT=0 / USE_LOCAL_NORMALIZER=0 to use the
# image's copies). Each is its own argument of the job's `bash -c` ($1, $2): together they would exceed the 131072-byte
# limit on a single argument.
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject --no-same-owner) || exit 1
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" odesa_core.py stage_runner.py run_eval.py) || exit 1
UNPACK='set -euo pipefail; eval "$1 true"; eval "$2 true";'

LOG_DIR="${SUBMISSION_LOG_DIR:-${SCRIPT_DIR}/submission_logs/english-$(date -u +%Y%m%dT%H%M%SZ)}"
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
    # Set SINGLE_JOB=1 for one H200 HF Job that evaluates the whole track (the checkpoint loads once).
    # By default one HF Job per dataset is submitted, and the jobs run in parallel.
    ARGS_QUOTED=""
    for cfg in "${DATASET_CONFIGS[@]}"; do
        resolve_dataset "${cfg}"
        line="--dataset_path=${dataset_path} --dataset=${config} --split=${split} --prompt_style=${prompt_style} --max_eval_samples=${MAX_EVAL_SAMPLES}"
        ARGS_QUOTED+=" '${line}'"
    done
    echo "Submitting one English job for ${#DATASET_CONFIGS[@]} dataset(s) (${MODEL_ID}@${MODEL_REVISION:0:7})"
    job_command="printf '%s\\n'${ARGS_QUOTED} > /tmp/eval_args.txt && \
PYTHONPATH=/app python /app/run_eval.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--eval_args_file=/tmp/eval_args.txt \
--results_dest_dir=/results/${MODEL_FOLDER}"
    submit_job "english-all" "${job_command}"
else
    for cfg in "${DATASET_CONFIGS[@]}"; do
        resolve_dataset "${cfg}"
        echo "Submitting English job: ${label} (${MODEL_ID}@${MODEL_REVISION:0:7})"
        job_command="PYTHONPATH=/app python /app/run_eval.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--dataset_path=${dataset_path} --dataset=${config} --split=${split} \
--prompt_style=${prompt_style} --max_eval_samples=${MAX_EVAL_SAMPLES} \
--results_dest_dir=/results/${MODEL_FOLDER}"
        submit_job "english-${label}-${split}" "${job_command}"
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
RUN_RESULTS="${RUN_RESULTS}" MODEL_ID="${MODEL_ID}" PYTHONPATH="${REPO_ROOT}" \
    python -c 'import os; from normalizer.eval_utils import score_results; score_results(os.environ["RUN_RESULTS"], os.environ["MODEL_ID"], families=["public", "extra"])'

vcb_track_model "${MODEL_ID}" "${MODEL_FOLDER}"
vcb_grade
