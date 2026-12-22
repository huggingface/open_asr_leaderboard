#!/usr/bin/env bash
# Submit HF Jobs for multilingual evaluation of SperoAI/odesa-1-pro.
# Usage: HF_TOKEN=hf_... bash submit_jobs_ml.sh
#        HF_TOKEN=hf_... ONLY_LANGUAGES="de fr" bash submit_jobs_ml.sh
#        PRINT_PLAN=1 bash submit_jobs_ml.sh
set -Eeuo pipefail

RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/submit_jobs_common.sh"

ML_DATASET_PATH="${ML_DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"

# ── Datasets/languages: "dataset language dataset_path config" ───────────────
# Covers all 9 active leaderboard multilingual languages supported by SperoAI/odesa-1-pro
# (de, fr, it, es, pt, nl, zh, vi, hi).
DATASET_CONFIGS=(
    "fleurs ko google/fleurs ko_kr"
    "fleurs de ${ML_DATASET_PATH} fleurs_de"
    "mcv de ${ML_DATASET_PATH} mcv_de"
    "fleurs fr ${ML_DATASET_PATH} fleurs_fr"
    "mcv fr ${ML_DATASET_PATH} mcv_fr"
    "mls fr ${ML_DATASET_PATH} mls_fr"
    "fleurs it ${ML_DATASET_PATH} fleurs_it"
    "mcv it ${ML_DATASET_PATH} mcv_it"
    "mls it ${ML_DATASET_PATH} mls_it"
    "fleurs es ${ML_DATASET_PATH} fleurs_es"
    "mcv es ${ML_DATASET_PATH} mcv_es"
    "mls es ${ML_DATASET_PATH} mls_es"
    "mls pt ${ML_DATASET_PATH} mls_pt"
    "fleurs pt ${ML_DATASET_PATH} fleurs_pt"
    "fleurs nl ${ML_DATASET_PATH} fleurs_nl"
    "mcv nl ${ML_DATASET_PATH} mcv_nl"
    "mls nl ${ML_DATASET_PATH} mls_nl"
    "fleurs zh ${ML_DATASET_PATH} fleurs_zh"
    "aishell1 zh ${ML_DATASET_PATH} aishell1_zh"
    "fleurs vi ${ML_DATASET_PATH} fleurs_vi"
    "mcv vi ${ML_DATASET_PATH} mcv_vi"
    "monsoon hi VoiceArena/Monsoon_hi_test -"
)

filter_only_datasets_languages >&2 || exit 1

if [[ "${PRINT_PLAN:-0}" == "1" ]]; then
    printf 'track\tlabel\tlanguage\tdataset_path\tconfig\tsplit\tmodel\trevision\n'
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r dataset language dataset_path config <<<"${cfg}"
        [[ "${config}" == "-" ]] && config=""
        printf 'multilingual\t%s\t%s\t%s\t%s\ttest\t%s\t%s\n' \
            "${dataset}" "${language}" "${dataset_path}" "${config}" "${MODEL_ID}" "${MODEL_REVISION:0:7}"
    done
    exit 0
fi

require_submission_environment
prepare_injection
start_submission_logs multilingual

if [[ "${SINGLE_JOB:-0}" == "1" ]]; then
    ARGS_QUOTED=""
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r dataset language dataset_path config <<<"${cfg}"
        [[ "${config}" == "-" ]] && config=""
        line="--dataset=${dataset_path} --config_name=${config} --language=${language} --split=test --max_eval_samples=${MAX_EVAL_SAMPLES}"
        ARGS_QUOTED+=" '${line}'"
    done
    echo "Submitting one multilingual job for ${#DATASET_CONFIGS[@]} dataset(s) (${MODEL_ID}@${MODEL_REVISION:0:7})"
    job_command="printf '%s\\n'${ARGS_QUOTED} > /tmp/eval_args.txt && \
PYTHONPATH=/app python /app/run_eval_ml.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--eval_args_file=/tmp/eval_args.txt \
--results_dest_dir=/results/${MODEL_FOLDER}"
    submit_hf_job "multilingual-all" "${job_command}"
else
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r dataset language dataset_path config <<<"${cfg}"
        [[ "${config}" == "-" ]] && config=""
        echo "Submitting multilingual job: ${dataset}/${language} (${MODEL_ID}@${MODEL_REVISION:0:7})"
        job_command="PYTHONPATH=/app python /app/run_eval_ml.py \
--model_id=${MODEL_ID} --revision=${MODEL_REVISION} \
--dataset=${dataset_path} --config_name=${config} --language=${language} --split=test \
--max_eval_samples=${MAX_EVAL_SAMPLES} \
--results_dest_dir=/results/${MODEL_FOLDER}"
        submit_hf_job "multilingual-${dataset}-${language}" "${job_command}"
    done
fi

print_jobs_url
wait_for_submitted_jobs
sleep 10

RUN_RESULTS="$(fetch_this_run "${#DATASET_CONFIGS[@]}")"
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
