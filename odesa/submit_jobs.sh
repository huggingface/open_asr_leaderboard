#!/usr/bin/env bash
# Submit HF Jobs for English short-form + VoiceCodeBench evaluation of SperoAI/odesa-1-pro.
# Usage: HF_TOKEN=hf_... bash submit_jobs.sh
#        HF_TOKEN=hf_... ONLY_DATASETS="voxpopuli_cleaned_aa" bash submit_jobs.sh
#        PRINT_PLAN=1 bash submit_jobs.sh
set -Eeuo pipefail

RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/submit_jobs_common.sh"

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

require_submission_environment
prepare_injection
start_submission_logs english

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
    submit_hf_job "english-all" "${job_command}"
else
    for cfg in "${DATASET_CONFIGS[@]}"; do
        resolve_dataset "${cfg}"
        echo "Submitting English job: ${label} (${MODEL_ID}@${MODEL_REVISION:0:7})"
        job_command="PYTHONPATH=/app python /app/run_eval.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--dataset_path=${dataset_path} --dataset=${config} --split=${split} \
--prompt_style=${prompt_style} --max_eval_samples=${MAX_EVAL_SAMPLES} \
--results_dest_dir=/results/${MODEL_FOLDER}"
        submit_hf_job "english-${label}-${split}" "${job_command}"
    done
fi

print_jobs_url
wait_for_submitted_jobs
sleep 10

RUN_RESULTS="$(fetch_this_run "${#DATASET_CONFIGS[@]}")"
RUN_RESULTS="${RUN_RESULTS}" MODEL_ID="${MODEL_ID}" PYTHONPATH="${REPO_ROOT}" \
    python -c 'import os; from normalizer.eval_utils import score_results; score_results(os.environ["RUN_RESULTS"], os.environ["MODEL_ID"], families=["public", "extra"])'

vcb_track_model "${MODEL_ID}" "${MODEL_FOLDER}"
vcb_grade
