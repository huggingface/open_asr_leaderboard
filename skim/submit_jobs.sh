#!/usr/bin/env bash
# Run from the leaderboard checkout. Each selected split is a billable HF job.
set -e -o pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$DIR/../scripts/submit_utils.sh"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    : "${HF_TOKEN:?Export a Hugging Face token for model access and grading}"
fi
SKIM_DEPS="transformers==5.27.0 soundfile==0.14.0 soxr==0.5.0 kaldialign==0.12.0 pyarrow==26.0.1 zstandard==0.26.0 numpy==2.4.3 datasets==5.2.0 num2words==0.5.14"
DEFAULT_IMAGE=cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222
# An explicitly empty IMAGE selects the original measurement image.
IMAGE="${IMAGE-$DEFAULT_IMAGE}"
if [[ "$IMAGE" == "$DEFAULT_IMAGE" ]]; then
    # Keep the image's system PyTorch and its extensions out of this run.
    SETUP='python -m pip install uv==0.13.9 &&
        uv venv --python 3.12 /app/skim-env &&
        source /app/skim-env/bin/activate &&
        uv pip install --torch-backend cu128 torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 '"$SKIM_DEPS"
elif [[ -n "$IMAGE" ]]; then
    SETUP="true"
else
    IMAGE="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime"
    SETUP='python -m pip install --target /tmp/deps -q '"$SKIM_DEPS"
fi
PAYLOAD="$(local_normalizer_inject) $(local_script_inject "$DIR" run_eval.py)"
if (( ${#PAYLOAD} > 128000 )); then echo 'Injection too large' >&2; exit 1; fi
MODEL_ID=milk-labs/skim-0.5_cohere-transcribe-2.0-nano
MODEL_FOLDER="${MODEL_ID//\//-}"
REVISION=f860f2ea60257aa0683044a9f89afa240162fa10
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-128}"
# Recordings of 35-123 s (the others are shorter than 30 s), so a smaller batch.
BATCH_SIZE_voice_code_bench="${BATCH_SIZE_voice_code_bench:-16}"
BATCH_SIZE_ami_cleaned="${BATCH_SIZE_ami_cleaned:-192}"
BATCH_SIZE_gigaspeech_cleaned="${BATCH_SIZE_gigaspeech_cleaned:-192}"
BATCH_SIZE_spgispeech="${BATCH_SIZE_spgispeech:-192}"
BATCH_SIZE_earnings22_cleaned_aa_chunked="${BATCH_SIZE_earnings22_cleaned_aa_chunked:-96}"
add_batch_sizes || exit 1
PROFILE="${PROFILE:-wide}"
case "$PROFILE" in
    standard|wide) ;;
    *) echo "Choose PROFILE=standard or PROFILE=wide" >&2; exit 1 ;;
esac
filter_only_datasets || exit 1
vcb_init
echo "Image $IMAGE, VoiceCodeBench jobs $VCB_COUNT"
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
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" -- "$IMAGE" \
        bash -ec "mkdir -p /app && cd /app && $PAYLOAD $SETUP || exit 1"'
        export PYTHONPATH=/app:/tmp/deps:/opt/skim USE_HUB_KERNELS=0 TORCHDYNAMO_DISABLE=1
        export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
        export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=10
        mkdir -p "/results/$1"
        shift
        python -u /app/run_eval.py "$@"
        ' \
        skim "$MODEL_FOLDER" --model_id="$MODEL_ID" --revision="$REVISION" \
        --dataset_path="$DATASET_PATH" --dataset="$DATASET_CONFIG" --split="$SPLIT" \
        --batch_size="$BATCH" --beam_batch="$BEAM_BATCH" --mode="$MODE" --export="/results/$MODEL_FOLDER"
done
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
sleep 10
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
