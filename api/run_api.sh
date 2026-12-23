#!/bin/bash

RESULTS_BUCKET="${RESULTS_BUCKET:-hf-audio/asr_leaderboard_private}"
IMAGE_TAG="${IMAGE_TAG:-api-eval}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/." && pwd)"
# Shared helpers (filter_only_datasets, vcb_*); also records RUN_START for vcb_track_model.
source "${REPO_ROOT}/../scripts/submit_utils.sh"

if [[ -n "${RESULTS_BUCKET}" && -z "${HF_TOKEN}" ]]; then
    echo "ERROR: RESULTS_BUCKET is set but HF_TOKEN is not. Cannot write to bucket." >&2
    exit 1
fi

# ── Models: "model_id max_workers" ───────────────────────────────────────────
MODEL_CONFIGS=(
    # "Sonaflow/bessel-consensus3-r1 10"
    # "fonada/kapture-v3             16"
    # "omi-health/omi-medical-2 4"
    # "openai/gpt-transcribe 16"
    # "assembly/universal-3-pro      4"
    # "assembly/universal-3-5-pro    4"
    # "assembly/assemblyai-stt-3-7   24"
    # "eesi-ai/nur-v1                2"
    # "elevenlabs/scribe_v2          8"
    # "revai/machine                 4"
    # "revai/fusion                  4"
    # "speechmatics/enhanced         10"
    # "speechmatics/melia-1          10"
    # "aquavoice/avalon-v1-en        5"
    # "zoom/scribe_v1                32"
    # "zoom/scribe_v2_pro            8"
    # "zoom/scribe_v2.1_pro          8"
    # "smallestai/pulse              16"
    # "reson8/resonant-1             16"
    # "reson8/resonant-1-flash       16"
    # "reson8/rumble-2               16"
    # "microsoft/azure-speech-07-2026  4"
    # "microsoft/azure-speech-09-2026  4"
    # "modulate/velma-2-stt-batch     25"
    # "gladia/solaria-3             20"
    # "meta/muse-voice-transcribe    8"
    # "meta/muse-voice-transcribe-streaming    8"
    # "mistral/voxtral-mini-transcribe-3       8"
    # "mistral/voxtral-small-transcribe-3      8"
    # "soniox/stt-async-v5           20"
    # "gemini/gemini-3.5-transcribe  8"
    # "gemini/gemini-transcribe-1    8"
    # "sophea/asr-k1                 16"
    # "kiefer/sophea-asr-k2          16"
    # "sprag/symphony                8"
    # "OtterAI/speech-v3.1           128"
    # "p99lab/audrey-1                 64"
    # "opusclip/steno-v1-preview     32"
    # "yoob/yoob-asr-pro-v1          16"
    # "SperoAI/odesa-1-pro             8"
    # "SperoAI/odesa-1-fast            8"
    # "SperoAI/odesa-1-mini            8"
    # "lokutor/conv-2.0              8"
    # "gabsy/gabsy-ear               8"
    # "oruk/oruk-flagship            1"
    # "chariot-ai/chariot-1-asr-realtime 32"
)
DEFAULT_DATASET_PATH="${DEFAULT_DATASET_PATH:-hf-audio/open-asr-leaderboard}"

# ── Datasets: "name:split[:dataset_path]" ────────────────────────────────────
# dataset_path defaults to $DEFAULT_DATASET_PATH when omitted.
# An entry that names its own repo (e.g. VoiceArena/Monsoon_en_IN_test) passes no
# config name: the first field is only a label for selection and result files.
EVAL_DATASETS=(
    "ami_cleaned:test"
    "earnings22_cleaned_aa_chunked:test:ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "gigaspeech_cleaned:test"
    "spgispeech:test"
    "urgent2024:test"
    "voxpopuli_cleaned_aa:test"
    "monsoon_en_in:test:VoiceArena/Monsoon_en_IN_test"
    # Scored in two stages: WER with the other datasets, then CTEM by an HF job (see vcb_grade below).
    "voice_code_bench:test:besimple-ai/voice-code-bench"
)

# Override EVAL_DATASETS or MODEL_CONFIGS from the environment for quick runs, e.g.:
#   DATASETS="urgent2024:test urgent2024_clean:test" MODEL="modulate/velma-2-stt-batch 25" bash run_api.sh
if [[ -n "${DATASETS:-}" ]]; then
    read -ra EVAL_DATASETS <<< "$DATASETS"
fi
if [[ -n "${MODEL:-}" ]]; then
    MODEL_CONFIGS=("$MODEL")
fi

# ONLY_DATASETS="voice_code_bench" restricts the run to the named datasets (as in the submit_jobs scripts); the shared
# helpers work on DATASET_CONFIGS ("name split dataset_path"), so build it from EVAL_DATASETS and map back.
# VCB_SCORING=0 only transcribes (grade later with vcb_submit_grading), PUBLISH_RESULTS=0 skips the summary upload.
DATASET_CONFIGS=()
for entry in "${EVAL_DATASETS[@]}"; do
    IFS=":" read -r _DS _SP _DP <<< "$entry"
    DATASET_CONFIGS+=("${_DS} ${_SP} ${_DP:-$DEFAULT_DATASET_PATH}")
done
filter_only_datasets || exit 1
EVAL_DATASETS=()
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r _DS _SP _DP <<< "$cfg"
    if [[ "$_DP" == "$DEFAULT_DATASET_PATH" ]]; then EVAL_DATASETS+=("${_DS}:${_SP}"); else EVAL_DATASETS+=("${_DS}:${_SP}:${_DP}"); fi
done
vcb_init

RUNDIR="${REPO_ROOT}"
HF_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
# The API image pins datasets==2.19.0, which cannot read a dataset_info.json
# written by a newer datasets (e.g. "_type": "List", added in 4.x). Give it its
# own arrow cache so it never reads one the host wrote; it rebuilds there on the
# first run of each dataset.
DATASETS_CACHE_DIR="/hf_cache/datasets_api"

# Create the bind-mount sources up front: Docker would otherwise create them
# as root, and the containers run as the current user (see --user below).
mkdir -p "${RUNDIR}/results" "${HF_CACHE_DIR}"

# SKIP_BUILD=1 reuses the existing ${IMAGE_TAG} image: parallel runs build it once, then all share it.
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
    echo "Building Docker image ${IMAGE_TAG} (context: ${REPO_ROOT})..."
    docker build -f "${REPO_ROOT}/Dockerfile" -t "${IMAGE_TAG}" "${REPO_ROOT}"
fi

for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID MAX_WORKERS <<< "$model_cfg"
    MODEL_FOLDER="${MODEL_ID//\//-}"

    for entry in "${EVAL_DATASETS[@]}"; do
        IFS=":" read -r DATASET SPLIT DATASET_PATH <<< "$entry"
        if [[ -n "$DATASET_PATH" ]]; then
            # Entry names its own repo: pass no config. Such repos hold a single
            # (default) config, and the name here is just a label.
            DATASET_CONFIG=""
        else
            DATASET_PATH="$DEFAULT_DATASET_PATH"
            DATASET_CONFIG="$DATASET"
        fi
        vcb_dataset_config  # VoiceCodeBench's one config is "default"

        PROMPT_ARG=""
        if [[ "$MODEL_ID" == "microsoft/azure-speech-09-2026" && "$DATASET" == "spgispeech" ]]; then
            # SPGISpeech references remove some repetitions, so disable Azure's verbatim prompt.
            PROMPT_ARG="--prompt="
        fi
        if [[ "$MODEL_ID" == "assembly/assemblyai-stt-3-7" && "$DATASET" == "spgispeech" ]]; then
            # SPGISpeech references leave out repetitions and filler words: disfluencies=false.
            PROMPT_ARG="--prompt=clean"
        fi
        if [[ "$MODEL_ID" == "gabsy/gabsy-ear" && "$DATASET" == "spgispeech" ]]; then
            # SPGISpeech references leave out repetitions and filler words: Gabsy's clean transcript mode.
            PROMPT_ARG="--prompt=clean"
        fi

        docker run --rm \
            --user "$(id -u):$(id -g)" \
            -e HF_TOKEN="${HF_TOKEN:-}" \
            -e BESSEL_API_KEY="${BESSEL_API_KEY:-}" \
            -e BESSEL_API_URL="${BESSEL_API_URL:-}" \
            -e SOPHEA_API_KEY="${SOPHEA_API_KEY:-}" -e SOPHEA_API_URL="${SOPHEA_API_URL:-}" \
            -e KIEFER_API_KEY -e KIEFER_API_URL \
            -e HF_HOME=/tmp/hf_home \
            -e HF_DATASETS_CACHE="${DATASETS_CACHE_DIR}" \
            -e HF_HUB_CACHE=/hf_cache/hub \
            -e NUMBA_CACHE_DIR=/tmp/numba_cache \
            -e MODULATE_API_KEY="${MODULATE_API_KEY:-}" \
            -e GLADIA_API_KEY="${GLADIA_API_KEY:-}" \
            -e META_API_KEY="${META_API_KEY:-}" \
            -e META_FILE_MODE="${META_FILE_MODE:-}" \
            -e META_STREAM_MODE="${META_STREAM_MODE:-}" \
            -e META_STREAMING_PACE="${META_STREAMING_PACE:-}" \
            -e MISTRAL_API_KEY="${MISTRAL_API_KEY:-}" -e MISTRAL_API_URL="${MISTRAL_API_URL:-}" \
            -e OMI_API_KEY \
            -e OPENAI_API_KEY="${OPENAI_API_KEY:-}" \
            -e OTTERAI_API_KEY -e OTTERAI_API_URL \
            -e SONIOX_API_KEY="${SONIOX_API_KEY:-}" \
            -e ASSEMBLYAI_API_KEY="${ASSEMBLYAI_API_KEY:-}" \
            -e EESI_API_KEY="${EESI_API_KEY:-}" -e EESI_API_URL="${EESI_API_URL:-}" \
            -e ELEVENLABS_API_KEY="${ELEVENLABS_API_KEY:-}" \
            -e FONADA_API_KEY="${FONADA_API_KEY:-}" \
            -e REVAI_API_KEY="${REVAI_API_KEY:-}" \
            -e SPEECHMATICS_API_KEY="${SPEECHMATICS_API_KEY:-}" \
            -e AQUAVOICE_API_KEY="${AQUAVOICE_API_KEY:-}" \
            -e ZOOM_API_KEY="${ZOOM_API_KEY:-}" \
            -e SMALLESTAI_API_KEY="${SMALLESTAI_API_KEY:-}" \
            -e RESON8_API_KEY="${RESON8_API_KEY:-}" \
            -e AZURE_API_KEY="${AZURE_API_KEY:-}" \
            -e LOKUTOR_API_KEY="${LOKUTOR_API_KEY:-}" \
            -e GEMINI_API_KEY="${GEMINI_API_KEY:-}" \
            -e SPRAG_API_KEY="${SPRAG_API_KEY:-}" \
            -e SPRAG_BASE_URL="${SPRAG_BASE_URL:-}" \
            -e P99LAB_API_KEY="${P99LAB_API_KEY:-}" -e P99LAB_API_URL="${P99LAB_API_URL:-}" \
            -e OPUSCLIP_API_KEY="${OPUSCLIP_API_KEY:-}" -e OPUSCLIP_API_URL="${OPUSCLIP_API_URL:-}" \
            -e YOOB_API_KEY="${YOOB_API_KEY:-}" -e YOOB_API_URL="${YOOB_API_URL:-}" \
            -e ODESA_API_KEY="${ODESA_API_KEY:-}" -e ODESA_API_URL="${ODESA_API_URL:-}" \
            -e GABSY_API_KEY="${GABSY_API_KEY:-}" -e GABSY_API_URL="${GABSY_API_URL:-}" \
            -e ORUK_API_KEY="${ORUK_API_KEY:-}" -e ORUK_API_URL="${ORUK_API_URL:-}" \
            -e CHARIOT_API_KEY="${CHARIOT_API_KEY:-}" -e CHARIOT_API_URL="${CHARIOT_API_URL:-}" \
            -v "${RUNDIR}/results:/app/results" \
            -v "${REPO_ROOT}/../normalizer:/app/normalizer" \
            -v "${HF_CACHE_DIR}:/hf_cache" \
            "${IMAGE_TAG}" -c "
                cd /app && PYTHONPATH=/app python run_eval.py \
                    --dataset_path=${DATASET_PATH} \
                    --dataset=${DATASET_CONFIG} \
                    --split=${SPLIT} \
                    --model_name=${MODEL_ID} \
                    --max_workers=${MAX_WORKERS} \
                    ${PROMPT_ARG}
            "
    done

    MODEL_RESULTS_DIR="${RUNDIR}/results/${MODEL_FOLDER}"
    mkdir -p "${MODEL_RESULTS_DIR}"
    model_files=("${RUNDIR}/results/MODEL_${MODEL_FOLDER}_DATASET_"*.jsonl)
    if [[ -e "${model_files[0]}" ]]; then
        mv "${model_files[@]}" "${MODEL_RESULTS_DIR}/"
    else
        echo "WARNING: no result files found for ${MODEL_ID}"
    fi

    docker run --rm \
        --user "$(id -u):$(id -g)" \
        -e HF_HOME=/hf_cache \
        -v "${RUNDIR}/results:/app/results" \
        -v "${REPO_ROOT}/../normalizer:/app/normalizer" \
        -v "${HF_CACHE_DIR}:/hf_cache" \
        "${IMAGE_TAG}" -c "
            cd /app && PYTHONPATH=/app python -c \"from normalizer.eval_utils import score_results; score_results('/app/results/${MODEL_FOLDER}', '${MODEL_ID}')\"
        "

    if [[ -n "${RESULTS_BUCKET}" ]]; then
        # Only upload the specific files for the datasets in EVAL_DATASETS
        INCLUDE_ARGS=()
        for entry in "${EVAL_DATASETS[@]}"; do
            IFS=":" read -r _DS _SP _DP <<< "$entry"
            if [[ -n "$_DP" ]]; then
                _CFG=""
            else
                _DP="$DEFAULT_DATASET_PATH"
                _CFG="$_DS"
            fi
            [[ "$_DP" == "$VCB_DATASET_PATH" ]] && _CFG="default"
            # Manifest names are "MODEL_<model>_DATASET_<repo-slug>_<config>_<split>.jsonl";
            # <config> is empty for single-config repos, leaving a double underscore.
            FNAME="MODEL_${MODEL_FOLDER}_DATASET_${_DP//\//-}_${_CFG}_${_SP}.jsonl"
            if [[ -f "${MODEL_RESULTS_DIR}/${FNAME}" ]]; then
                INCLUDE_ARGS+=(--include "${FNAME}")
            else
                echo "WARNING: result file not found, skipping upload: ${MODEL_RESULTS_DIR}/${FNAME}"
            fi
        done
        if [[ ${#INCLUDE_ARGS[@]} -gt 0 ]]; then
            hf buckets sync "${MODEL_RESULTS_DIR}" "hf://buckets/${RESULTS_BUCKET}/${MODEL_FOLDER}" \
                "${INCLUDE_ARGS[@]}" > /dev/null 2>&1
        fi
    fi

    # Remember the model for grading if its VoiceCodeBench transcripts reached the bucket.
    vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
done

# VoiceCodeBench CTEM: one H200 HF job per model (Qwen judge via vLLM), then print and publish each summary.
vcb_grade
