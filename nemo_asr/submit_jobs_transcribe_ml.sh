#!/usr/bin/env bash
set -Eeuo pipefail

RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/submit_jobs_transcribe_common.sh"

SUPPORTED_LANGUAGES="de es fr hi it ko nl pl pt tl tr vi zh"

ML_DATASET_PATH="${ML_DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
ML_CONCURRENCY="${ML_CONCURRENCY:-192}"
ML_WARMUP_SAMPLES="${ML_WARMUP_SAMPLES:-192}"

# The shared multilingual datasets of these languages, as "dataset language dataset_path config prompt_profile concurrency"
# (config - is the repository's default config; FLEURS has its own prompt profile).
use_default_multilingual_datasets
_configs=("${DATASET_CONFIGS[@]}")
DATASET_CONFIGS=()
for _cfg in "${_configs[@]}"; do
    read -r _dataset _language <<< "${_cfg}"
    JOB_DATASET="$ML_DATASET_PATH"
    set_ml_config "$_dataset" "$_language" || exit 1
    _path="$JOB_DATASET" _config="$CONFIG_NAME" _profile=default
    case "${_dataset}" in
        fleurs) _profile=fleurs ;;
        monsoon) _path=VoiceArena/Monsoon_hi_test _config="-" _profile=monsoon_hi ;;
        vistaar|vaani) _profile=monsoon_hi ;;  # Hindi transcripts with English words in Latin or Devanagari
        eslo-telephony) _path=BrunoHays/eslo-telephony-fr _config=chunked ;;  # French telephony calls: "chunked" config (chunks <= 30 s, scored per call)
        accueil-ubs) _path=BrunoHays/accueil-ubs-fr _config=chunked ;;
    esac
    DATASET_CONFIGS+=("${_dataset} ${_language} ${_path} ${_config} ${_profile} ${ML_CONCURRENCY}")
done
unset _configs _cfg _dataset _language _path _config _profile

filter_only_datasets_languages >&2 || exit 1

if [[ "${PRINT_PLAN:-0}" == "1" ]]; then
    printf 'track\tlabel\tdataset_path\tconfig\tsplit\tlanguage\tprompt_profile\tconcurrency\tstreaming\n'
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r dataset language dataset_path config prompt_profile concurrency <<<"${cfg}"
        [[ "${config}" == "-" ]] && config=""
        printf 'multilingual\t%s\t%s\t%s\ttest\t%s\t%s\t%s\tfalse\n' \
            "${dataset}" "${dataset_path}" "${config}" "${language}" "${prompt_profile}" "${concurrency}"
    done
    exit 0
fi

require_submission_environment
prepare_injection
start_submission_logs multilingual

if [[ "${SINGLE_JOB:-1}" == "1" ]]; then
    # One HF Job for the whole track: vLLM starts (and JIT-compiles) once and every dataset
    # is evaluated against the same server. Set SINGLE_JOB=0 for one job per dataset.
    ARGS_QUOTED=""
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r dataset language dataset_path config prompt_profile concurrency <<<"${cfg}"
        DATASET_REVISION_ARG=$(dataset_revision_arg "${dataset_path}") || exit 1
        [[ "${config}" == "-" ]] && config=""
        line="--dataset_path=${dataset_path} ${DATASET_REVISION_ARG} --dataset=${config} --split=test --language=${language} --prompt_profile=${prompt_profile} --batch_size=${concurrency} --warmup_samples=${ML_WARMUP_SAMPLES} --max_eval_samples=${MAX_EVAL_SAMPLES} --request_timeout_s=${REQUEST_TIMEOUT_S} --max_retries=${MAX_RETRIES}"
        ARGS_QUOTED+=" '${line}'"
    done
    echo "Submitting one multilingual job for ${#DATASET_CONFIGS[@]} datasets"
    job_command="${LOCAL_NORMALIZER_INJECT} ${LOCAL_SCRIPT_INJECT} \
printf '%s\\n'${ARGS_QUOTED} > /tmp/eval_args.txt; \
EVAL_ARGS_FILE=/tmp/eval_args.txt RESULTS_DEST_DIR=/results/${MODEL_FOLDER} bash /app/run_transcribe.sh"
    submit_hf_job "multilingual-all" "${job_command}"
else

for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r dataset language dataset_path config prompt_profile concurrency <<<"${cfg}"
    DATASET_REVISION_ARG=$(dataset_revision_arg "${dataset_path}") || exit 1
    [[ "${config}" == "-" ]] && config=""
    echo "Submitting multilingual job: ${dataset}/${language}"

    job_command="${LOCAL_NORMALIZER_INJECT} ${LOCAL_SCRIPT_INJECT} \
RESULTS_DEST_DIR=/results/${MODEL_FOLDER} bash /app/run_transcribe.sh \
--dataset_path=${dataset_path} ${DATASET_REVISION_ARG} --dataset=${config} --split=test --language=${language} \
--prompt_profile=${prompt_profile} --batch_size=${concurrency} \
--warmup_samples=${ML_WARMUP_SAMPLES} --max_eval_samples=${MAX_EVAL_SAMPLES} \
--request_timeout_s=${REQUEST_TIMEOUT_S} --max_retries=${MAX_RETRIES}"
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
