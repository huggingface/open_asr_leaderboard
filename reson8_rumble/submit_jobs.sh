#!/usr/bin/env bash
# One H200 job for Rumble; all selected datasets share the vLLM engines.
# Usage: HF_TOKEN=hf_... RESULTS_BUCKET=your/bucket bash reson8_rumble/submit_jobs.sh
# VoiceCodeBench: its recordings are 35-123 s long and are sent whole
# to vLLM (request limit of 4096 tokens, up to 1024 generated for VoiceCodeBench; see run_eval.py).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE=vllm/vllm-openai:v0.30.0@sha256:8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90
MODEL_ID=Reson8/Rumble-2-Flash
MODEL_FOLDER="${MODEL_ID//\//-}"

SUPPORTED_LANGUAGES="de es fr hi it ko nl pl pt tl tr vi zh"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
ORG_NAME="${ORG_NAME:-}"
: "${HF_TOKEN:?Set HF_TOKEN to a token with model/dataset, Jobs and results-bucket access}"
NUM_ENGINES="${NUM_ENGINES:-4}"

# Datasets: "name split [dataset_path [config [language [revision]]]]"
# Without a path, name selects a config in hf-audio/open-asr-leaderboard.
# With a path, config defaults to the repository default; "-" also selects it.
# Language defaults to en. Config and language are explicit for multilingual sets.
# Built from the shared English list and the shared multilingual list of these languages (scripts/submit_utils.sh).
DATASET_CONFIGS=()
for _cfg in "${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}"; do
    [[ "${_cfg}" == *"${VCB_DATASET_PATH}" ]] && _cfg="${_cfg} default"  # VoiceCodeBench names its one config
    DATASET_CONFIGS+=("${_cfg}")
done
_english=("${DATASET_CONFIGS[@]}")
use_default_multilingual_datasets
for _cfg in "${DATASET_CONFIGS[@]}"; do
    read -r _dataset _language <<< "${_cfg}"
    JOB_DATASET="$DATASET_PATH"
    set_ml_config "$_dataset" "$_language"
    _name="${_dataset}_${_language}" _path="$JOB_DATASET" _config="$CONFIG_NAME"
    case "${_dataset}" in
        monsoon) _path=VoiceArena/Monsoon_hi_test _config="-" ;;
        eslo-telephony) _name=eslo-telephony-fr _path=BrunoHays/eslo-telephony-fr _config=chunked ;;  # French telephony calls: "chunked" config (chunks <= 30 s)
        accueil-ubs) _name=accueil-ubs-fr _path=BrunoHays/accueil-ubs-fr _config=chunked ;;
    esac
    _revision=$(dataset_revision "$_path")
    _english+=("${_name} test ${_path} ${_config} ${_language} ${_revision}")
done
DATASET_CONFIGS=("${_english[@]}")
unset _english _revision _cfg _dataset _language _name _path _config
filter_only_datasets 1 || exit 1
vcb_init

# The upstream image has no evaluator, so always send the local runtime files.
LOCAL_SCRIPT_INJECT=$(USE_LOCAL_SCRIPT=1 local_script_inject "$SCRIPT_DIR/.." \
    reson8_rumble/run_eval.py \
    reson8_rumble/run_rumble.sh \
    reson8_rumble/serve_vllm.sh \
    requirements/requirements_jobs.txt \
    requirements/requirements_reson8_rumble.txt)
LOCAL_NORMALIZER_INJECT=$(USE_LOCAL_NORMALIZER=1 local_normalizer_inject)
DATASET_SPEC=$(printf '%s\n' "${DATASET_CONFIGS[@]}")

namespace_args=()
if [[ -n "$ORG_NAME" ]]; then
    namespace_args=(--namespace "$ORG_NAME")
fi
echo "Submitting one H200 job for ${#DATASET_CONFIGS[@]} datasets with $NUM_ENGINES engines"
hf jobs run \
    --flavor h200 --timeout 8h --secrets HF_TOKEN ${namespace_args[@]+"${namespace_args[@]}"} \
    --volume "hf://buckets/${RESULTS_BUCKET}/${MODEL_FOLDER}:/app/results:rw" \
    "$IMAGE" -- bash -c "
        set -euo pipefail
        mkdir -p /app/reson8_rumble /app/requirements
        cd /app
        ${LOCAL_SCRIPT_INJECT}
        ${LOCAL_NORMALIZER_INJECT}
        exec bash reson8_rumble/run_rumble.sh \"\$@\"
    " bash "$DATASET_SPEC" "$NUM_ENGINES"

# A non-detached hf jobs run waits and fails if the remote job fails.
sleep 10  # allow the final bucket writes to become visible
mkdir -p "./results/${MODEL_FOLDER}"
python "$FETCH_RUN_RESULTS" \
    --bucket "$RESULTS_BUCKET" --model-folder "$MODEL_FOLDER" \
    --local-dir "./results/${MODEL_FOLDER}" --since "$RUN_START" \
    --expected "${#DATASET_CONFIGS[@]}"

# VoiceCodeBench CTEM, if it was evaluated: one grading job, then CTEM and WER are printed.
vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
vcb_grade
