#!/usr/bin/env bash
# Edge0/Audio8-ASR-0.1B was removed from the leaderboard on 9 December 2026; this launcher is kept for reference.

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

set -euo pipefail

# Independent Audio8-ASR HF Jobs submission.
# Usage:
#   HF_TOKEN="hf_..." \
#   bash audio8_asr/submit_jobs.sh
# Override RESULTS_BUCKET and ORG_NAME when running outside the hf-audio namespace.
# VoiceCodeBench: its recordings (35-123 s) exceed the model's
# 30 s limit, so they are split into consecutive 30 s windows whose transcripts are joined (--chunk_length_s).

IMAGE="${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-audio8-asr:20261222}"    # pinned container image (hf-audio/open-asr-leaderboard-audio8-asr); override with IMAGE=...
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"
MODEL_ID="${MODEL_ID:-Edge0/Audio8-ASR-0.1B}"
MODEL_REVISION="${MODEL_REVISION:-b812eff124893ecd76a1dcde74ee58db5adab59c}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MAX_AUDIO_SECONDS="${MAX_AUDIO_SECONDS:-30}"
WARMUP_STEPS="${WARMUP_STEPS:-1}"
FEATURE_WORKERS="${FEATURE_WORKERS:-16}"
TORCH_COMPILE="${TORCH_COMPILE:-}"
JOB_TIMEOUT="${JOB_TIMEOUT:-2h}"
CUDA_ALLOC_CONF="${CUDA_ALLOC_CONF:-expandable_segments:True}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"

# Set USE_LOCAL_SCRIPT=1 to run your local run_eval.py instead of the version
# baked into the image (useful for iterating without rebuilding the image).
LOCAL_SCRIPT_INJECT=$(local_script_inject "${script_dir}" run_eval.py) || exit 1

# Set USE_LOCAL_NORMALIZER=1 to inject your local normalizer/ package into the
# job (so normalizer changes take effect without rebuilding the image).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Datasets ─────────────────────────────────────────────────────────────────
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-1024}"
BATCH_SIZE_ami_cleaned="${BATCH_SIZE_ami_cleaned:-1152}"
BATCH_SIZE_gigaspeech_cleaned="${BATCH_SIZE_gigaspeech_cleaned:-1408}"
BATCH_SIZE_spgispeech="${BATCH_SIZE_spgispeech:-2048}"
BATCH_SIZE_voxpopuli_cleaned_aa="${BATCH_SIZE_voxpopuli_cleaned_aa:-628}"
# Recordings of 35-123 s (the others are shorter than 30 s), so a smaller batch.
BATCH_SIZE_voice_code_bench="${BATCH_SIZE_voice_code_bench:-128}"
add_batch_sizes || exit 1
filter_only_datasets || exit 1
vcb_init


if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is required" >&2
  exit 1
fi

MODEL_FOLDER="${MODEL_ID//\//-}"
NAMESPACE_ARGS=()
if [[ -n "$ORG_NAME" ]]; then
  NAMESPACE_ARGS=(--namespace "$ORG_NAME")
fi

COMPILE_ARGS=""
if [[ -n "$TORCH_COMPILE" ]]; then
  COMPILE_ARGS="--torch_compile=${TORCH_COMPILE}"
fi

echo "Image: $IMAGE"
echo "Model: $MODEL_ID@$MODEL_REVISION"
echo "Results bucket: $RESULTS_BUCKET"
echo "Hardware: $FLAVOR"
echo "Job timeout: $JOB_TIMEOUT"
echo "CUDA allocator: $CUDA_ALLOC_CONF"

pids=()
for config in "${DATASET_CONFIGS[@]}"; do
  read -r dataset split batch_size dataset_path <<< "$config"
  if [[ -n "$dataset_path" ]]; then
      # Entry names its own repo: pass no config. Such repos hold a single
      # (default) config, and the name here is just a label.
      dataset_config=""
  else
      dataset_path="$DEFAULT_DATASET_PATH"
      dataset_config="$dataset"
  fi
  # VoiceCodeBench recordings are 35-123 s: window them to the model's 30 s limit; batch_size then counts windows.
  # Its manifest is named after the repo's "default" config (what vcb_dataset_config sets).
  chunk_args=""
  if [[ "$dataset_path" == "$VCB_DATASET_PATH" ]]; then
    DATASET_PATH="$dataset_path"; DATASET_CONFIG="$dataset"
    vcb_dataset_config
    dataset="$DATASET_CONFIG"
    chunk_args="--chunk_length_s=30"
  fi
  echo "Submitting dataset_path=${dataset_path} dataset=${dataset} split=${split} batch_size=${batch_size} ${chunk_args}"
  (
    hf jobs run \
      --flavor "$FLAVOR" \
      --timeout "$JOB_TIMEOUT" \
      --secrets HF_TOKEN \
      --env HF_AUDIO_DECODER_BACKEND="soundfile" \
      --env PYTORCH_CUDA_ALLOC_CONF="$CUDA_ALLOC_CONF" \
      "${NAMESPACE_ARGS[@]}" \
      --volume "hf://buckets/${RESULTS_BUCKET}:/results_bucket" \
      "$IMAGE" \
      bash -c "
        set -euo pipefail
        ${LOCAL_NORMALIZER_INJECT}
        ${LOCAL_SCRIPT_INJECT}
        cd /app
        rm -rf /app/results
        PYTHONPATH=/app python /app/run_eval.py \\
          --model_id=${MODEL_ID} \\
          --model_revision=${MODEL_REVISION} \\
          --dataset_path=${dataset_path} \\
          --dataset=${dataset} \\
          --split=${split} \\
          --device=0 \\
          --dtype=bfloat16 \\
          --attn_implementation=eager \\
          --batch_size=${batch_size} \\
          --max_eval_samples=-1 \\
          --max_new_tokens=${MAX_NEW_TOKENS} \\
          --max_audio_seconds=${MAX_AUDIO_SECONDS} \\
          --warmup_steps=${WARMUP_STEPS} \\
          --feature_workers=${FEATURE_WORKERS} \\
          --torch_cpu_threads=1 \\
          ${chunk_args} \\
          ${COMPILE_ARGS}
        mkdir -p /results_bucket/${MODEL_FOLDER}
        cp /app/results/*.jsonl /results_bucket/${MODEL_FOLDER}/
        cp /app/results/*.summary.json /results_bucket/${MODEL_FOLDER}/
      "
  ) &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
if [[ "$failed" -ne 0 ]]; then
  echo "One or more HF Jobs failed" >&2
  exit 1
fi

if [[ -n "$ORG_NAME" ]]; then
  echo "Jobs page: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
else
  echo "Jobs page: https://huggingface.co/settings/jobs"
fi

# Allow the completed Jobs' bucket writes to become visible before syncing.
sleep 10

local_results="$repo_root/results/$MODEL_FOLDER"
mkdir -p "$local_results"
RUN_RESULTS=$(python "${FETCH_RUN_RESULTS}" \
    --bucket "${RESULTS_BUCKET}" --model-folder "${MODEL_FOLDER}" \
    --local-dir "$local_results" --since "${RUN_START}")

PYTHONPATH="$repo_root" python - <<PY
from normalizer.eval_utils import score_results

score_results("$RUN_RESULTS", "$MODEL_ID", families=["public"])
PY

vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
# VoiceCodeBench CTEM, if it was evaluated: one grading job per model, then CTEM and WER are printed.
vcb_grade

echo "All Audio8-ASR public HF Jobs completed and scored."
