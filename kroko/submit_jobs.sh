#!/usr/bin/env bash
# Local script to submit the HF Job for the Kroko-ASR-XL-EN-Offline evaluation: all English short-form splits of the
# leaderboard, including VoiceCodeBench, in one job (the TensorRT engines are built once and shared).
# Sign in with `hf auth login` using an account with model and dataset access.
# Usage: bash kroko/submit_jobs.sh [--dry-run]
#        ONLY_DATASETS="voice_code_bench" bash kroko/submit_jobs.sh   (selected datasets only)
# At the end a separate GPU job grades VoiceCodeBench (see scripts/submit_utils.sh, voice_code_bench.md).
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        *) echo 'Usage: bash kroko/submit_jobs.sh [--dry-run]' >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/scripts/submit_utils.sh"

IMAGE="${IMAGE:-cr.hf.co/hf-audio/kroko-asr-xl-en-offline-eval:20261222}"    # pinned container image; override with IMAGE=...
MODEL_ID="Banafo/Kroko-ASR-XL-EN-Offline"
MODEL_REVISION="8c1fb9b89831c6cd9f63d0295f2ccb2be6da2964"
MODEL_FOLDER="${MODEL_ID//\//-}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
JOB_TIMEOUT="${JOB_TIMEOUT:-3h}"

DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
filter_only_datasets || exit 1
vcb_init

options=(--flavor h200 --timeout "$JOB_TIMEOUT" --name Kroko-ASR-XL-EN-Offline-OpenASR
    --env PYTHONUNBUFFERED=1 --env HF_HUB_DISABLE_TELEMETRY=1
    --secrets HF_TOKEN --volume "hf://buckets/${RESULTS_BUCKET}:/results")
if [[ -n "${ORG_NAME:-}" ]]; then
    options+=(--namespace "$ORG_NAME")
fi
if (( DRY_RUN )); then
    options+=(--dry-run)
fi

# One run_eval.py call per dataset, at the pinned dataset revision. Datasets in their own repository use the
# repository's default config (empty), except VoiceCodeBench, which names its one config.
RUNS=""
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET SPLIT DATASET_PATH <<< "$cfg"
    if [[ -n "$DATASET_PATH" ]]; then
        DATASET_CONFIG=""
    else
        DATASET_PATH="$DEFAULT_DATASET_PATH"
        DATASET_CONFIG="$DATASET"
    fi
    vcb_dataset_config
    runner=/app/run_eval.py
    if [[ "$DATASET" == voicearena_entity ]]; then
        # Leave the image's original suite and runner intact for every other dataset.
        runner=entity/run_eval.py
        RUNS+="export PYTHONPATH=/app:\${PYTHONPATH:-}
python - $(dataset_revision "$DATASET_PATH") <<'PYTHON'
$(cat "$REPO_ROOT/kroko/prepare_entity.py")
PYTHON
"
    fi
    RUNS+="python $runner --model-id ${MODEL_ID} --model-revision ${MODEL_REVISION} \\
    --report-name ${MODEL_ID} --model-family zipformer \\
    --decoder-type transducer_modified_beam_search --beam 6 --blank-penalty 0.0 \\
    --batch-size 256 --workers 3 --precision fp16 --device 0 --optimization-level 5 \\
    --min-audio-seconds 0.1 --opt-audio-seconds 10.0 --max-audio-seconds 40.0 --warmup-steps 5 \\
    --engine-cache /app/engines --dataset-path ${DATASET_PATH} --dataset '${DATASET_CONFIG}' \\
    --dataset-revision $(dataset_revision "$DATASET_PATH") --split ${SPLIT} --max-eval-samples -1
"
done

echo "Submitting one job for ${#DATASET_CONFIGS[@]} datasets: ${MODEL_ID} @ ${MODEL_REVISION}"
hf jobs run "${options[@]}" -- "$IMAGE" bash -euo pipefail -c "
mkdir -p /tmp/work && cd /tmp/work
${RUNS}
mkdir -p /results/${MODEL_FOLDER}
cp results/*.jsonl results/*.metadata.json /results/${MODEL_FOLDER}/
"
(( DRY_RUN )) && exit 0

sleep 10  # allow time for the last results to be flushed to the bucket
mkdir -p "./results/${MODEL_FOLDER}"
RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
    --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
    --local-dir "./results/${MODEL_FOLDER}" --since "${RUN_START}" \
    --expected "${#DATASET_CONFIGS[@]}")

PYTHONPATH="${REPO_ROOT}" python -c "
from normalizer.eval_utils import score_results
score_results('${RUN_RESULTS}', '${MODEL_ID}')
"

# VoiceCodeBench CTEM, if it was evaluated: one grading job, then CTEM and WER are printed.
vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
vcb_grade
