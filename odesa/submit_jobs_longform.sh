#!/usr/bin/env bash
# Submit HF Jobs for English long-form evaluation of SperoAI/odesa-1-pro
# (Earnings21, Earnings22, the 8 CORAAL splits and AppTek Call-Center Dialogues).
# Usage: HF_TOKEN=hf_... bash submit_jobs_longform.sh
#        HF_TOKEN=hf_... ONLY_DATASETS="earnings21 earnings22" bash submit_jobs_longform.sh
#        PRINT_PLAN=1 bash submit_jobs_longform.sh
set -Eeuo pipefail

RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_longform}"
JOB_TIMEOUT="${JOB_TIMEOUT:-12h}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/submit_jobs_common.sh"

# ── Datasets: "label dataset_path config split" ──────────────────────────────
DATASET_CONFIGS=(
    "earnings21 hf-audio/asr-leaderboard-longform earnings21 test"
    "earnings22 hf-audio/asr-leaderboard-longform earnings22 test"
    "ATL bezzam/coraal ATL test"
    "DCA bezzam/coraal DCA test"
    "DCB bezzam/coraal DCB test"
    "DTA bezzam/coraal DTA test"
    "LES bezzam/coraal LES test"
    "PRV bezzam/coraal PRV test"
    "ROC bezzam/coraal ROC test"
    "VLD bezzam/coraal VLD test"
    "apptek_callcenter apptek-com/apptek_callcenter_dialogues leaderboard_longform test"
)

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

require_submission_environment
prepare_injection
start_submission_logs longform

if [[ "${SINGLE_JOB:-0}" == "1" ]]; then
    ARGS_QUOTED=""
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r label dataset_path config split <<<"${cfg}"
        line="--dataset_path=${dataset_path} --dataset=${config} --split=${split} --prompt_style=verbatim --max_eval_samples=${MAX_EVAL_SAMPLES} --streaming"
        ARGS_QUOTED+=" '${line}'"
    done
    echo "Submitting one long-form job for ${#DATASET_CONFIGS[@]} dataset(s) (${MODEL_ID}@${MODEL_REVISION:0:7})"
    job_command="printf '%s\\n'${ARGS_QUOTED} > /tmp/eval_args.txt && \
PYTHONPATH=/app python /app/run_eval_longform.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--eval_args_file=/tmp/eval_args.txt \
--results_dest_dir=/results/${MODEL_FOLDER}"
    submit_hf_job "longform-all" "${job_command}"
else
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r label dataset_path config split <<<"${cfg}"
        echo "Submitting long-form job: ${label} (${MODEL_ID}@${MODEL_REVISION:0:7})"
        job_command="PYTHONPATH=/app python /app/run_eval_longform.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--dataset_path=${dataset_path} --dataset=${config} --split=${split} \
--prompt_style=verbatim --max_eval_samples=${MAX_EVAL_SAMPLES} --streaming \
--results_dest_dir=/results/${MODEL_FOLDER}"
        submit_hf_job "longform-${label}" "${job_command}"
    done
fi

print_jobs_url
wait_for_submitted_jobs
sleep 10

RUN_RESULTS="$(fetch_this_run "${#DATASET_CONFIGS[@]}")"
python "${REPO_ROOT}/scripts/score_bucket_results.py" \
    --family longform \
    --model_id "${MODEL_ID}" \
    --local_dir "${RUN_RESULTS}" \
    --skip_sync \
    --no_upload_scores
