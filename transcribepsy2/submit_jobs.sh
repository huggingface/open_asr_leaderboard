#!/bin/bash
# Local script to submit HF Jobs for TranscribePsy2 evaluation. Runs on the leaderboard's NeMo Space
# hf-audio/open-asr-leaderboard-nemo with this folder's run_eval.py and transcribepsy2.py injected into /app.
# Usage: HF_TOKEN=hf_... bash submit_jobs.sh

# Shared helpers (scripts/submit_utils.sh): local script/normalizer injection,
# ONLY_DATASETS filtering, and fetching this run's results.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"

# ── Configuration ────────────────────────────────────────────────────────────
SPACE="${SPACE:-hf-audio/open-asr-leaderboard-nemo}"
RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_h200}"
DEFAULT_DATASET_PATH="${DEFAULT_DATASET_PATH:-hf-audio/open-asr-leaderboard}"
ORG_NAME="${ORG_NAME:-}"
FLAVOR="${FLAVOR:-h200}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Injects this folder's run_eval.py and transcribepsy2.py (USE_LOCAL_SCRIPT=1, the default). Keep it on: the NeMo
# Space's own run_eval.py neither loads TranscribePsy2-0.6B nor runs beam search.
LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py transcribepsy2.py) || exit 1

# Injects your local normalizer/ package into the job (the default; keep it on: the NeMo Space's copy predates the
# VoiceCodeBench and chunked-dataset loading that run_eval.py uses).
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)

# ── Models: "model_id revision batch_size beam_size clean_mode_datasets" ─────
# revision: the pinned commit of the model repo. beam_size: beams of the batched beam search, the same for every dataset
# of the model. clean_mode_datasets (comma-separated, "-" for none): the transcription
# mode, the checklist's one per-dataset exception. Clean mode removes repeated words and filler words, the convention
# of SPGISpeech's references; every other dataset runs verbatim, with the same model and decoding.
MODEL_CONFIGS=(
    "qvac/TranscribePsy2-0.6B        262713ce81f8284619a16847a53c98554b07ee4c 128 4 spgispeech"
    "qvac/TranscribePsy2-250M-EU-sub c3f5ba66eac916473f9ca74b22cacfc292382200 128 6 -"
)

# ── Datasets: "name split [dataset_path]" ─────────────────────────────────────
# dataset_path defaults to $DEFAULT_DATASET_PATH when omitted.
# An entry that names its own repo (e.g. VoiceArena/Monsoon_en_IN_test) passes no
# config name: the first field is only a label for selection and result files.
DATASET_CONFIGS=(
    "ami_cleaned test"
    "earnings22_cleaned_aa_chunked test ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "gigaspeech_cleaned test"
    "voxpopuli_cleaned_aa test"
    "spgispeech test"
    "urgent2024 test"
    "urgent2024_clean test"
    "monsoon_en_in test VoiceArena/Monsoon_en_IN_test"
    "voice_code_bench test besimple-ai/voice-code-bench"
)
# Optional: restrict this run to specific datasets, matched against the first
# field of each DATASET_CONFIGS entry, e.g.:
#   ONLY_DATASETS="monsoon_en_in" bash <this script>
#   ONLY_DATASETS="librispeech spgispeech" bash <this script>
filter_only_datasets || exit 1
vcb_init


# ── Submit one job per model/dataset combination ─────────────────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID MODEL_REVISION BATCH_SIZE BEAM_SIZE CLEAN_MODE_DATASETS <<< "$model_cfg"
    [[ "${MODEL_REVISION}" =~ ^[0-9a-f]{40}$ ]] || { echo "Pin ${MODEL_ID} to a 40-character commit sha" >&2; exit 1; }
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  Evaluating: ${MODEL_ID}"
    echo "████████████████████████████████████████████████████████████████████████████████"

    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r DATASET SPLIT DATASET_PATH <<< "$cfg"
        if [[ -n "$DATASET_PATH" ]]; then
            # Entry names its own repo: pass no config. Such repos hold a single
            # (default) config, and the name here is just a label.
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config
        JOB_BATCH_SIZE="$BATCH_SIZE"
        # Every VoiceCodeBench recording is 35-123 s long, much longer than the short-form clips: the FastConformer
        # encoder takes the whole recording at once (no 30 s window), so only the batch is made smaller.
        [[ "$DATASET_PATH" == "$VCB_DATASET_PATH" ]] && JOB_BATCH_SIZE=32

        MODE_ARG=""
        [[ ",${CLEAN_MODE_DATASETS}," == *",${DATASET},"* ]] && MODE_ARG="--clean_mode"

        echo "Submitting job: model=${MODEL_ID}@${MODEL_REVISION:0:7} dataset_path=${DATASET_PATH} dataset=${DATASET} split=${SPLIT} batch_size=${JOB_BATCH_SIZE} beam_size=${BEAM_SIZE} ${MODE_ARG}"

        NAMESPACE_ARG=""
        [ -n "$ORG_NAME" ] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

        hf jobs run \
            --flavor "$FLAVOR" \
            --timeout 8h \
            --secrets HF_TOKEN="$HF_TOKEN" \
            ${NAMESPACE_ARG} \
            --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
            "hf.co/spaces/${SPACE}" \
            bash -c "
                ${LOCAL_NORMALIZER_INJECT}
                ${LOCAL_SCRIPT_INJECT}
                PYTHONPATH=/app python run_eval.py \
                    --model_id=${MODEL_ID} \
                    --model_revision=${MODEL_REVISION} \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --device=0 \
                    --batch_size=${JOB_BATCH_SIZE} \
                    --beam_size=${BEAM_SIZE} \
                    --max_eval_samples=-1 ${MODE_ARG} &&
                mkdir -p /results/${MODEL_FOLDER} &&
                cp results/*.jsonl /results/${MODEL_FOLDER}/
            " > /dev/null 2>&1 &
    done
    if [ -n "$ORG_NAME" ]; then
        echo "For live status see: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
    else
        echo "For live status see: https://huggingface.co/settings/jobs"
    fi

    wait
    echo "All jobs finished for ${MODEL_ID}."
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

    vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
done

# VoiceCodeBench CTEM, if it was evaluated: one grading job per model, then CTEM and WER are printed.
vcb_grade
