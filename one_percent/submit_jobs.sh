#!/usr/bin/env bash
# Submit one H200 ASR job, then the official VoiceCodeBench grader.
set -eo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$DIR/../scripts/submit_utils.sh"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"

MODEL_ID=milk-labs/one-percent_cohere-transcribe-2.0
MODEL_FOLDER="${MODEL_ID//\//-}"
REVISION=5264c6ebb4b96401f6b918cfa4546b2a88e4648d
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-1024}"
# Recordings of 35-123 s (the others are shorter than 30 s), so a smaller batch.
BATCH_SIZE_voice_code_bench="${BATCH_SIZE_voice_code_bench:-112}"
BATCH_SIZE_ami_cleaned="${BATCH_SIZE_ami_cleaned:-2000}"
BATCH_SIZE_gigaspeech_cleaned="${BATCH_SIZE_gigaspeech_cleaned:-2000}"
BATCH_SIZE_spgispeech="${BATCH_SIZE_spgispeech:-2000}"
BATCH_SIZE_earnings22_cleaned_aa_chunked="${BATCH_SIZE_earnings22_cleaned_aa_chunked:-640}"
add_batch_sizes || exit 1
filter_only_datasets || exit 1
vcb_init
args=(--model_id "$MODEL_ID" --revision "$REVISION" --sample_batch 64 --export "/results/$MODEL_FOLDER")
if [[ "${SAVE_CANDIDATES:-1}" == 1 ]]; then args+=(--save_candidates); fi
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET SPLIT BATCH DATASET_PATH <<< "$cfg"
    DATASET_CONFIG="_"
    if [[ -z "$DATASET_PATH" ]]; then
        DATASET_PATH=hf-audio/open-asr-leaderboard
        DATASET_CONFIG="$DATASET"
    fi
    vcb_dataset_config
    MODE=verbatim
    if [[ "$DATASET" == spgispeech ]]; then MODE=clean; fi
    echo "Evaluating $DATASET, batch limit $BATCH, mode $MODE"
    args+=(--task "$DATASET_PATH" "$DATASET_CONFIG" "$SPLIT" "$BATCH" "$MODE")
done

PAYLOAD="$(local_normalizer_inject) $(local_script_inject "$DIR" run_eval.py)"
if (( ${#PAYLOAD} > 128000 )); then echo 'Injection too large' >&2; exit 1; fi
DEFAULT_IMAGE=cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222
# An explicitly empty IMAGE selects the original measurement image.
IMAGE="${IMAGE-$DEFAULT_IMAGE}"
if [[ "$IMAGE" == "$DEFAULT_IMAGE" ]]; then
    SETUP="python -m pip install uv==0.13.9"
elif [[ -n "$IMAGE" ]]; then
    SETUP="true"
else
    IMAGE=ghcr.io/astral-sh/uv:python3.12-bookworm
    SETUP="true"
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "Image $IMAGE, VoiceCodeBench jobs $VCB_COUNT"
    exit 0
fi
: "${HF_TOKEN:?Export a Hugging Face token with Jobs and bucket access}"
namespace=()
if [[ -n "${ORG_NAME:-}" ]]; then namespace=(--namespace "$ORG_NAME"); fi

hf jobs run --flavor h200 --timeout "${JOB_TIMEOUT:-65m}" \
    --secrets HF_TOKEN "${namespace[@]}" --volume "hf://buckets/${RESULTS_BUCKET}:/results" -- "$IMAGE" \
    bash -ec "mkdir -p /app && cd /app && $PAYLOAD $SETUP || exit 1"'
    export PYTHONPATH=/app USE_HUB_KERNELS=0 TORCHDYNAMO_DISABLE=1
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_XET_NUM_CONCURRENT_RANGE_GETS=6 HF_HUB_DISABLE_PROGRESS_BARS=1
    # Exclude the torchvision build of the image, which targets a different torch version.
    uv run --isolated --no-project --python 3.12 \
        --with torch==2.10.0 \
        --with torchaudio==2.10.0 \
        --with transformers==5.27.0 \
        --with huggingface-hub==2.7.0 \
        --with safetensors==0.8.0 \
        --with librosa==0.11.0 \
        --with soundfile==0.14.0 \
        --with soxr==0.5.0 \
        --with kaldialign==0.12.0 \
        --with regex==2026.12.10 \
        --with numpy==2.3.5 \
        --with bitsandbytes==0.51.0 \
        --with tokenizers==0.23.3 \
        --with pyarrow==26.0.1 \
        --with datasets==5.2.0 \
        --with num2words==0.5.14 \
        python -u run_eval.py "$@"
    ' one_percent "${args[@]}"

RUN_RESULTS=$(python "$FETCH_RUN_RESULTS" --bucket "$RESULTS_BUCKET" --model-folder "$MODEL_FOLDER" \
    --local-dir "$DIR/results/$MODEL_FOLDER" --since "$RUN_START" --expected "${#DATASET_CONFIGS[@]}")
if [[ $(find "$RUN_RESULTS" -name '*.jsonl' | wc -l) -ne ${#DATASET_CONFIGS[@]} ]]; then
    echo "Incomplete or mixed run. Check the job and results bucket." >&2
    exit 1
fi
PYTHONPATH="$DIR/.." python -c 'from normalizer.eval_utils import score_results; import sys; score_results(*sys.argv[1:])' "$RUN_RESULTS" "$MODEL_ID"
if [[ -z "${ONLY_DATASETS:-}" ]]; then
    echo "Use the Short-form Average for the seven core splits. Composite Results includes both extras."
fi
vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
vcb_grade
