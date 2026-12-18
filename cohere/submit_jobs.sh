#!/usr/bin/env bash
# Submit HF Jobs: one job per model evaluates every selected dataset on one GPU, the
# models in parallel. The image is the public Docker Space hf-audio/open-asr-leaderboard-cohere.
# Usage: HF_TOKEN=hf_... bash cohere/submit_jobs.sh
#        ONLY_DATASETS="ami_cleaned voice-code-bench" ... bash cohere/submit_jobs.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# fetching this run's results and VoiceCodeBench grading.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/config.sh"

: "${HF_TOKEN:?Set HF_TOKEN: it reads the Space and the models, and writes the results bucket.}"
# The bucket must be writable with HF_TOKEN; use hf-audio/asr_leaderboard_multilingual for SUITES=multilingual.
RESULTS_BUCKET=${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}
FLAVOR=${FLAVOR:-h200}
TIMEOUT=${TIMEOUT:-8h}
ORG_NAME=${ORG_NAME:-}
PYTHON=${PYTHON:-python}
SUITES=${SUITES:-public}
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
select_datasets

# USE_LOCAL_SCRIPT=0 / USE_LOCAL_NORMALIZER=0 use the Space's copies instead.
LOCAL_SCRIPT_INJECT=$(local_script_inject "$SCRIPT_DIR" run_eval.py)
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# Is VoiceCodeBench among the datasets of this run?
DATASET_CONFIGS=("${DATASETS[@]//|/ }")
vcb_init

NAMESPACE_ARGS=()
if [[ -n $ORG_NAME ]]; then
    NAMESPACE_ARGS=(--namespace "$ORG_NAME")
fi
if [[ -e $RESULTS_ROOT ]]; then
    echo "Refusing to overwrite existing results: $RESULTS_ROOT" >&2
    exit 2
fi
mkdir -p "$RESULTS_ROOT"

# One model's job script. The quoted heredoc body runs inside the job, against the
# variables serialized above it.
job_command() {
    local label=$1 entry dataset_path dataset split
    local -a JOB_DATASET_ARGS=() LOG_NAMES=()
    model_args "$label"
    for entry in "${DATASETS[@]}"; do
        dataset_args "$entry"
        JOB_DATASET_ARGS+=("$(printf '%q ' "${DATASET_ARGS[@]}")")
        IFS='|' read -r _ dataset_path dataset split _ <<< "$entry"
        LOG_NAMES+=("${dataset_path##*/}-$dataset-$split")
    done
    local DESTINATION=/results/$MODEL_FOLDER
    declare -p MODEL_ARGS JOB_DATASET_ARGS LOG_NAMES DESTINATION FAST_GPU_ASR_COMMIT LEADERBOARD_COMMIT
    # datasets decodes audio with torchcodec, which the Space image lacks (its torch is the CPU build): install FFmpeg and
    # the libpython shared library torchcodec loads, plus the torchcodec build that matches torch 2.14 (an unpinned
    # install pulls a CUDA build that cannot load).
    printf '%s\n' "$LOCAL_NORMALIZER_INJECT" "$LOCAL_SCRIPT_INJECT" "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg libpython3.12t64) >/dev/null &&" "uv pip install -q --no-deps --index-url https://download.pytorch.org/whl/cpu torchcodec==0.12.0 &&"
    cat <<'JOB'
if [[ $(cat /app/FAST_GPU_ASR_COMMIT) != "$FAST_GPU_ASR_COMMIT" ]]; then
    echo "The Space has fast-gpu-asr $(cat /app/FAST_GPU_ASR_COMMIT), not $FAST_GPU_ASR_COMMIT." >&2
    exit 1
fi
export FAST_GPU_ASR_COMMIT LEADERBOARD_COMMIT
mkdir -p /app/evaluation "$DESTINATION"
cd /app/evaluation
for i in "${!JOB_DATASET_ARGS[@]}"; do
    eval "dataset_args=(${JOB_DATASET_ARGS[$i]})"
    python /app/run_eval.py "${MODEL_ARGS[@]}" "${dataset_args[@]}" 2>&1 | tee "$DESTINATION/${LOG_NAMES[$i]}.log"
    cp results/*.jsonl results/*.metadata.json "$DESTINATION/"
done
JOB
}

# Run one model's job to completion, logging to RESULTS_ROOT/LABEL/job.log. A failed
# job (e.g. a GPU out-of-memory error) does not stop the run, so whatever it produced is
# still scored, but the script then exits non-zero.
submit_job() {
    local label=$1 log="$RESULTS_ROOT/$1/job.log" command
    command=$(job_command "$label")
    if ! hf jobs run \
        --flavor "$FLAVOR" \
        --timeout "$TIMEOUT" \
        --secrets HF_TOKEN \
        "${NAMESPACE_ARGS[@]}" \
        --volume "hf://buckets/$RESULTS_BUCKET:/results" \
        -- "hf.co/spaces/$SPACE" \
        bash -euo pipefail -c "$command" \
        > "$log" 2>&1
    then
        echo "ERROR: job for $label exited non-zero; see $log" >&2
        touch "$RESULTS_ROOT/$label/FAILED"
    fi
}

for label in "${MODEL_LABELS[@]}"; do
    model_settings "$label"
    mkdir -p "$RESULTS_ROOT/$label"
    echo "Submitting $MODEL_ID: ${#DATASETS[@]} datasets in one job; output in $RESULTS_ROOT/$label/job.log"
    submit_job "$label" &
done
wait
sleep 10  # Allow the last results to be flushed to the bucket.

for label in "${MODEL_LABELS[@]}"; do
    model_settings "$label"
    "$PYTHON" "$FETCH_RUN_RESULTS" \
        --bucket "$RESULTS_BUCKET" --model-folder "$MODEL_FOLDER" \
        --local-dir "$RESULTS_ROOT/$label/results" --since "$RUN_START" \
        --expected "${#DATASETS[@]}" > /dev/null
done
"$PYTHON" "$SCRIPT_DIR/summarize_results.py" "$RESULTS_ROOT"

for label in "${MODEL_LABELS[@]}"; do
    model_settings "$label"
    vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
done
# VoiceCodeBench CTEM, if it was evaluated: one grading job per model, then CTEM and WER are printed.
vcb_grade

failed=("$RESULTS_ROOT"/*/FAILED)
if [[ -e ${failed[0]} ]]; then
    echo "ERROR: model jobs failed: ${failed[*]%/FAILED}" >&2
    exit 1
fi
