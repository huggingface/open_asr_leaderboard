#!/usr/bin/env bash
# Run from the leaderboard checkout. Each selected split is a billable HF job.
set -e -o pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$DIR/../scripts/submit_utils.sh"
: "${RESULTS_BUCKET:?Set RESULTS_BUCKET to your writable HF bucket (owner/name)}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    : "${HF_TOKEN:?Export a Hugging Face token for model access and grading}"
fi
# Default to the measured container. SPACE accepts an optional pre-built image.
IMAGE="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime"
SETUP='python -m pip install --target /tmp/deps -q -r /app/requirements-skim.txt'
if [[ -n "${SPACE:-}" ]]; then
    IMAGE="hf.co/spaces/$SPACE"
    if [[ "$SPACE" == hf-audio/open-asr-leaderboard-transformers ]]; then
        SETUP='python -m pip install --target /tmp/deps -q torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 && python -m pip install --target /tmp/deps -q -r /app/requirements-skim.txt'
    else
        SETUP="true"
    fi
fi
PAYLOAD="$(local_normalizer_inject) $(local_script_inject "$DIR" run_eval.py requirements.txt:requirements-skim.txt)"
if (( ${#PAYLOAD} > 128000 )); then echo 'Injection too large' >&2; exit 1; fi
MODEL_ID=milk-labs/skim-0.5_cohere-transcribe-2.0-nano
MODEL_FOLDER="${MODEL_ID//\//-}"
REVISION=f860f2ea60257aa0683044a9f89afa240162fa10
DATASET_CONFIGS=(
    "voice_code_bench test 16 besimple-ai/voice-code-bench"
    "urgent2024_clean test 128"
    "voxpopuli_cleaned_aa test 128"
    "urgent2024 test 128"
    "monsoon_en_in test 128 VoiceArena/Monsoon_en_IN_test"
    "ami_cleaned test 192"
    "gigaspeech_cleaned test 192"
    "spgispeech test 192"
    "earnings22_cleaned_aa_chunked test 96 ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
)
PROFILE="${PROFILE:-wide}"
case "$PROFILE" in
    standard|wide) ;;
    *) echo "Choose PROFILE=standard or PROFILE=wide" >&2; exit 1 ;;
esac
filter_only_datasets || exit 1
vcb_init
namespace=()
if [[ -n "${ORG_NAME:-}" ]]; then namespace=(--namespace "$ORG_NAME"); fi
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET SPLIT BATCH DATASET_PATH <<< "$cfg"
    DATASET_CONFIG=""
    if [[ -z "$DATASET_PATH" ]]; then
        DATASET_PATH=hf-audio/open-asr-leaderboard
        DATASET_CONFIG="$DATASET"
    fi
    vcb_dataset_config
    BEAM_BATCH=48
    if [[ "$PROFILE" == wide ]]; then
        case "$DATASET" in
            ami_cleaned|gigaspeech_cleaned|spgispeech) BATCH=768; BEAM_BATCH=160 ;;
            voxpopuli_cleaned_aa|urgent2024|monsoon_en_in) BATCH=512; BEAM_BATCH=160 ;;
            earnings22_cleaned_aa_chunked) BATCH=341; BEAM_BATCH=160 ;;
        esac
    fi
    MODE=verbatim
    if [[ "$DATASET" == spgispeech ]]; then MODE=clean; fi
    echo "Running $DATASET, batch $BATCH, mode $MODE"
    if [[ "${DRY_RUN:-0}" == 1 ]]; then continue; fi
    hf jobs run --flavor h200 --timeout "${JOB_TIMEOUT:-60m}" \
        --secrets HF_TOKEN "${namespace[@]}" \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "$IMAGE" \
        bash -ec "mkdir -p /app && cd /app && $PAYLOAD $SETUP && "'export PYTHONPATH=/app:/tmp/deps:/opt/skim USE_HUB_KERNELS=0 TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=10; mkdir -p "/results/$1"; shift; python -u /app/run_eval.py "$@"' \
        skim "$MODEL_FOLDER" --model_id="$MODEL_ID" --revision="$REVISION" \
        --dataset_path="$DATASET_PATH" --dataset="$DATASET_CONFIG" --split="$SPLIT" \
        --batch_size="$BATCH" --beam_batch="$BEAM_BATCH" --mode="$MODE" --export="/results/$MODEL_FOLDER"
done
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
sleep 10
RUN_RESULTS=$(python "$FETCH_RUN_RESULTS" --bucket "$RESULTS_BUCKET" --model-folder "$MODEL_FOLDER" \
    --local-dir "$DIR/results/$MODEL_FOLDER" --since "$RUN_START" --expected "${#DATASET_CONFIGS[@]}")
PYTHONPATH="$DIR/.." python -c 'from normalizer.eval_utils import score_results; import sys; score_results(*sys.argv[1:])' "$RUN_RESULTS" "$MODEL_ID"
vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
vcb_grade
