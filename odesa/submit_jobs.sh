#!/usr/bin/env bash
# Submit HF Jobs for English short-form + VoiceCodeBench evaluation of SperoAI/odesa-1-pro.
# Usage: HF_TOKEN=hf_... bash submit_jobs.sh
#        HF_TOKEN=hf_... ONLY_DATASETS="voxpopuli_cleaned_aa" bash submit_jobs.sh
#        PRINT_PLAN=1 bash submit_jobs.sh
set -Eeuo pipefail

RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/submit_jobs_common.sh"

DEFAULT_DATASET_PATH="${DEFAULT_DATASET_PATH:-hf-audio/open-asr-leaderboard}"

# ── Datasets: "label dataset_path config split prompt_style" ─────────────────
# Transcription mode (prompt_style): "clean" for SPGISpeech's non-verbatim references,
# "verbatim_latin" for Voice Arena Monsoon's romanized references, "verbatim" for the rest.
DATASET_CONFIGS=(
    "ami_cleaned ${DEFAULT_DATASET_PATH} ami_cleaned test verbatim"
    "gigaspeech_cleaned ${DEFAULT_DATASET_PATH} gigaspeech_cleaned test verbatim"
    "voxpopuli_cleaned_aa ${DEFAULT_DATASET_PATH} voxpopuli_cleaned_aa test verbatim"
    "earnings22_cleaned_aa_chunked ArtificialAnalysis/Earnings22-Cleaned-AA-chunked - test verbatim"
    "spgispeech ${DEFAULT_DATASET_PATH} spgispeech test clean"
    "urgent2024 ${DEFAULT_DATASET_PATH} urgent2024 test verbatim"
    "urgent2024_clean ${DEFAULT_DATASET_PATH} urgent2024_clean test verbatim"
    "monsoon_en_in VoiceArena/Monsoon_en_IN_test - test verbatim_latin"
    "voice_code_bench besimple-ai/voice-code-bench default test verbatim"
)

filter_only_datasets || exit 1
vcb_init

if [[ "${PRINT_PLAN:-0}" == "1" ]]; then
    printf 'track\tlabel\tdataset_path\tconfig\tsplit\tprompt_style\tmodel\trevision\n'
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r label dataset_path config split prompt_style <<<"${cfg}"
        [[ "${config}" == "-" ]] && config=""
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
        read -r label dataset_path config split prompt_style <<<"${cfg}"
        [[ "${config}" == "-" ]] && config=""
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
        read -r label dataset_path config split prompt_style <<<"${cfg}"
        [[ "${config}" == "-" ]] && config=""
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
