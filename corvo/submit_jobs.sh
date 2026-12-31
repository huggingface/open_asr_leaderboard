#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One pinned English run and its official VoiceCodeBench grader.
set -eo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$DIR/../scripts/submit_utils.sh"
MODEL_ID="${MODEL_ID:-argonrobotics-ai/corvo}"
REVISION="${REVISION:-}"
while (( $# )); do
    case "$1" in
        --model_id) MODEL_ID="${2:?Missing model id}"; shift 2 ;;
        --revision) REVISION="${2:?Missing revision}"; shift 2 ;;
        *) echo 'Expected --model_id or --revision' >&2; exit 2 ;;
    esac
done
case "$MODEL_ID" in
    argonrobotics-ai/corvo) REVISION="${REVISION:-df075ab1317789011d03018ccc716f9d6badcdcb}" ;;
    argonrobotics-ai/corvo-mini) REVISION="${REVISION:-b7b2753b9befd6e027eb07cc44bcec2a067ba538}" ;;
    *) echo 'Unknown model id' >&2; exit 2 ;;
esac
DRY_RUN="${DRY_RUN:-0}"
if [[ ! "$REVISION" =~ ^[0-9a-f]{40}$ ]]; then
    echo 'Use the full Hub commit SHA' >&2
    exit 2
fi
MODEL_FOLDER="${MODEL_ID//\//-}"
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-256}"
BATCH_SIZE_voice_code_bench="${BATCH_SIZE_voice_code_bench:-48}"
BATCH_SIZE_earnings22_cleaned_aa_chunked="${BATCH_SIZE_earnings22_cleaned_aa_chunked:-128}"
add_batch_sizes || exit 1
filter_only_datasets || exit 1
vcb_init
args=(--model_id "$MODEL_ID" --revision "$REVISION" --export "/results/$MODEL_FOLDER")
PARENT_REVISION="$(dataset_revision ArtificialAnalysis/Earnings22-Cleaned-AA)" || exit 1
args+=(--earnings_parent_revision "$PARENT_REVISION")
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET SPLIT BATCH DATASET_PATH <<< "$cfg"
    DATASET_CONFIG="_"
    if [[ -z "$DATASET_PATH" ]]; then
        DATASET_PATH="$DEFAULT_DATASET_PATH"
        DATASET_CONFIG="$DATASET"
    fi
    vcb_dataset_config
    DATA_REVISION="$(dataset_revision "$DATASET_PATH")" || exit 1
    MODE=verbatim
    if [[ "$DATASET" == spgispeech ]]; then MODE=clean; fi
    args+=(--task "$DATASET_PATH" "$DATASET_CONFIG" "$SPLIT" "$BATCH" "$MODE" "$DATA_REVISION")
    echo "$DATASET $SPLIT batch=$BATCH mode=$MODE"
done
IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222}"
USE_LOCAL_SCRIPT=1
USE_LOCAL_NORMALIZER=1
NORMALIZER="$(local_normalizer_inject)"
SCRIPT="$(local_script_inject "$DIR" run_eval.py)"
COMMAND="mkdir -p /app && cd /app && $NORMALIZER $SCRIPT python -m pip install uv==0.14.0 || exit 1"'
    export PYTHONPATH=/app USE_HUB_KERNELS=0 TORCHDYNAMO_DISABLE=1
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_XET_NUM_CONCURRENT_RANGE_GETS=6 HF_HUB_DISABLE_PROGRESS_BARS=1
    uv run --isolated --no-project --python 3.12 \
        --with torch==2.10.0 \
        --with transformers==5.27.1 \
        --with huggingface-hub==2.9.0 \
        --with safetensors==0.8.0 \
        --with librosa==0.11.0 \
        --with soundfile==0.14.0 \
        --with soxr==0.5.0 \
        --with kaldialign==0.12.0 \
        --with regex==2026.12.32 \
        --with numpy==2.3.5 \
        --with tokenizers==0.23.3 \
        --with pyarrow==27.0.0 \
        --with datasets==5.2.0 \
        --with num2words==0.5.14 \
        python -u run_eval.py "$@"
'
if (( ${#COMMAND} > 128000 )); then echo 'Injection too large' >&2; exit 1; fi
if [[ "$DRY_RUN" == 1 ]]; then
    echo "DRY RUN $MODEL_ID revision=$REVISION image=$IMAGE tasks=${#DATASET_CONFIGS[@]} CTEM=$VCB_COUNT"
    printf '%q ' "${args[@]}"
    echo
    exit 0
fi
[[ "$DRY_RUN" == 0 && -n "$REVISION" ]] || { echo 'Live jobs require DRY_RUN=0 and a pinned revision' >&2; exit 2; }
: "${RESULTS_BUCKET:?Set a writable results bucket}"
: "${HF_TOKEN:?Set the job credential in the environment}"
namespace=()
if [[ -n "${ORG_NAME:-}" ]]; then namespace=(--namespace "$ORG_NAME"); fi
hf jobs run --flavor h200 --timeout "${JOB_TIMEOUT:-120m}" \
    --secrets HF_TOKEN "${namespace[@]}" --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
    -- "$IMAGE" bash -ec "$COMMAND" corvo "${args[@]}"
RUN_RESULTS=$(python "$FETCH_RUN_RESULTS" --bucket "$RESULTS_BUCKET" --model-folder "$MODEL_FOLDER" \
    --local-dir "$DIR/results/$MODEL_FOLDER" --since "$RUN_START" --expected "${#DATASET_CONFIGS[@]}")
if [[ $(find "$RUN_RESULTS" -name '*.jsonl' | wc -l) -ne ${#DATASET_CONFIGS[@]} ]]; then
    echo 'Incomplete or mixed run' >&2
    exit 1
fi
PYTHONPATH="$DIR/.." python -c 'from normalizer.eval_utils import score_results; import sys; score_results(*sys.argv[1:])' "$RUN_RESULTS" "$MODEL_ID"
for manifest in "$RUN_RESULTS"/*_DATASET_VoiceArena-Entity_ASR_Dataset__test.jsonl; do
    if [[ -f "$manifest" ]]; then
        PYTHONPATH="$DIR/.." python -m normalizer.voice_arena_entity --manifest "$manifest"
    fi
done
vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
if (( VCB_COUNT > 0 && ${#VCB_MODELS[@]} == 0 )); then echo 'Missing CTEM input' >&2; exit 1; fi
vcb_grade
