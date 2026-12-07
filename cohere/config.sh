#!/usr/bin/env bash
# Shared configuration for run_suite.sh, submit_jobs.sh, push_space.sh and score_voice_code_bench.sh.

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OASR_ROOT=${OASR_ROOT:-"$HOME/.cache/open_asr_leaderboard/cohere"}
ENGINE_CACHE=${ENGINE_CACHE:-"$OASR_ROOT/engines"}
RUN_ID=${RUN_ID:-"cohere-$(date -u +%Y%m%dT%H%M%S)"}
RESULTS_ROOT=${RESULTS_ROOT:-"$REPO_ROOT/cohere/results/$RUN_ID"}

LEADERBOARD_COMMIT=${LEADERBOARD_COMMIT:-$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo uncommitted)}
FAST_GPU_ASR_REPOSITORY=https://github.com/julianmack-cohere/fast-gpu-asr.git
FAST_GPU_ASR_COMMIT=${FAST_GPU_ASR_COMMIT:-6ecd2d5c7a3dca12d9dbfe0c5e776fc64a6072b5}
FAST_GPU_ASR_SOURCE=${FAST_GPU_ASR_SOURCE:-"$OASR_ROOT/fast-gpu-asr-src"}
export LEADERBOARD_COMMIT FAST_GPU_ASR_COMMIT

# Docker Space used as the HF Jobs image; push_space.sh builds it.
SPACE=${SPACE:-}

# HF Hub checkpoints, pinned to immutable revisions.
MODEL_ID_05B=CohereLabs/cohere-transcribe-2.0-nano
MODEL_REVISION_05B=f99c59783033a47d6258fc658ed64b6e5be9c2de
MODEL_ID_2B=CohereLabs/cohere-transcribe-2.0
MODEL_REVISION_2B=2562dea0dd1c526a942d5e5c2b53a2af53d8b401

# Prompt language; `auto` lets the model detect it. References are always
# normalized with the dataset's language (fourth field of the dataset entries below).
MODEL_LANGUAGE=${MODEL_LANGUAGE:-auto}

# Sized for one H200 (141 GB): the 2B model peaks at about 78 GB. Keep the encoder at
# 256 rows: larger encoder batches were not faster, and TensorRT fails to build a
# 768-row encoder. More than 1024 decoder rows is slower: every decoder step runs all
# rows, also when a call has fewer clips.
ENCODER_BATCH_SIZE=${ENCODER_BATCH_SIZE:-256}
TAIL_BATCH_SIZE=${TAIL_BATCH_SIZE:-64}
DECODER_BATCH_SIZE=${DECODER_BATCH_SIZE:-1024}
OPTIMIZATION_LEVEL=${OPTIMIZATION_LEVEL:-3}
SHORT_CALL_SIZE=${SHORT_CALL_SIZE:-8192}
MULTILINGUAL_CALL_SIZE=${MULTILINGUAL_CALL_SIZE:-8192}
LONGFORM_CALL_SIZE=${LONGFORM_CALL_SIZE:-16}
WARMUP_STEPS=${WARMUP_STEPS:-5}
WARMUP_BATCH_SIZE=${WARMUP_BATCH_SIZE:-64}

# Both models run in BF16 with an FP8-linear encoder that uses the activation scales
# shipped with the checkpoint (fp8_scales.safetensors); those scales keep each
# Conformer layer's pointwise_conv2 in BF16. USE_FP8=0 disables FP8.
# MODELS selects a subset of labels; MODEL_DIR_05B / MODEL_DIR_2B replace the HF Hub
# source with a local checkpoint directory (local runs only).
read -ra MODEL_LABELS <<< "${MODELS:-0.5b 2b}"
model_settings() {
    case "$1" in
        0.5b)
            MODEL_ID=$MODEL_ID_05B
            MODEL_REVISION=$MODEL_REVISION_05B
            MODEL_DIR=${MODEL_DIR_05B:-}
            ;;
        2b)
            MODEL_ID=$MODEL_ID_2B
            MODEL_REVISION=$MODEL_REVISION_2B
            MODEL_DIR=${MODEL_DIR_2B:-}
            ;;
        *) echo "Unknown model label: $1" >&2; return 2 ;;
    esac
    MODEL_PRECISION=bf16
    MODEL_USE_FP8=${USE_FP8:-1}
    MODEL_FOLDER=${MODEL_ID//\//-}
}

# transcript_mode='verbatim' is the default but, following Nemotron-3.5-ASR, we use 'clean' for SPGISpeech since those references have disfluencies removed
declare -A TRANSCRIPT_MODE=([spgispeech]=clean)

# Dataset entries: dataset_path|dataset|split|language[|dataset_config].
# Public family (seven-set mean) plus VoiceCodeBench.
PUBLIC_DATASETS=(
    "hf-audio/open-asr-leaderboard|ami_cleaned|test|en"
    "hf-audio/open-asr-leaderboard|gigaspeech_cleaned|test|en"
    "hf-audio/open-asr-leaderboard|voxpopuli_cleaned_aa|test|en"
    "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked|earnings22_cleaned_aa_chunked|test|en"
    "hf-audio/open-asr-leaderboard|spgispeech|test|en"
    "hf-audio/open-asr-leaderboard|urgent2024|test|en"
    "VoiceArena/Monsoon_en_IN_test|monsoon_en_in|test|en|default"
    "besimple-ai/voice-code-bench|default|test|en|default"
)

# English short-form: the ten splits of soundsgoodai/config.sh plus VoiceCodeBench.
SHORT_DATASETS=(
    "hf-audio/open-asr-leaderboard|ami_cleaned|test|en"
    "hf-audio/open-asr-leaderboard|gigaspeech_cleaned|test|en"
    "hf-audio/open-asr-leaderboard|voxpopuli_cleaned_aa|test|en"
    "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked|earnings22_cleaned_aa_chunked|test|en"
    "hf-audio/open-asr-leaderboard|librispeech|test.clean|en"
    "hf-audio/open-asr-leaderboard|librispeech|test.other|en"
    "hf-audio/open-asr-leaderboard|spgispeech|test|en"
    "hf-audio/open-asr-leaderboard|urgent2024|test|en"
    "hf-audio/open-asr-leaderboard|urgent2024_clean|test|en"
    "VoiceArena/Monsoon_en_IN_test|monsoon_en_in|test|en|default"
    "besimple-ai/voice-code-bench|default|test|en|default"
)

# The multilingual sets of transformers/submit_jobs_cohere_ml.sh: FLEURS / MCV / MLS in
# de, fr, it, es, pt and nl, plus FLEURS and AISHELL-1 in zh (scored with CER).
MULTILINGUAL_DATASETS=()
for dataset in fleurs_de fleurs_fr fleurs_it fleurs_es fleurs_pt fleurs_nl fleurs_zh aishell1_zh \
    mcv_de mcv_es mcv_fr mcv_it mcv_nl mls_es mls_fr mls_it mls_pt mls_nl; do
    MULTILINGUAL_DATASETS+=("hf-audio/open-asr-leaderboard-multilingual-datasets|$dataset|test|${dataset##*_}")
done
unset dataset

# English long-form, as in transformers/submit_jobs_cohere_longform.sh.
LONGFORM_DATASETS=(
    "hf-audio/asr-leaderboard-longform|earnings21|test|en"
    "hf-audio/asr-leaderboard-longform|earnings22|test|en"
    "bezzam/coraal|ATL|test|en" "bezzam/coraal|DCA|test|en"
    "bezzam/coraal|DCB|test|en" "bezzam/coraal|DTA|test|en"
    "bezzam/coraal|LES|test|en" "bezzam/coraal|PRV|test|en"
    "bezzam/coraal|ROC|test|en" "bezzam/coraal|VLD|test|en"
)

# select_datasets: sets DATASETS to "call_size|<dataset entry>" for the suites in SUITES
# (comma-separated: public, short, multilingual, longform), keeping only the datasets
# named in ONLY_DATASETS (dataset or dataset repo name) when it is set.
select_datasets() {
    local suite entry call_size dataset_path dataset want
    local -a entries
    DATASETS=()
    for suite in ${SUITES//,/ }; do
        case $suite in
            public) entries=("${PUBLIC_DATASETS[@]}"); call_size=$SHORT_CALL_SIZE ;;
            short) entries=("${SHORT_DATASETS[@]}"); call_size=$SHORT_CALL_SIZE ;;
            multilingual) entries=("${MULTILINGUAL_DATASETS[@]}"); call_size=$MULTILINGUAL_CALL_SIZE ;;
            longform) entries=("${LONGFORM_DATASETS[@]}"); call_size=$LONGFORM_CALL_SIZE ;;
            *) echo "Unknown suite: $suite" >&2; return 2 ;;
        esac
        for entry in "${entries[@]}"; do
            IFS='|' read -r dataset_path dataset _ <<< "$entry"
            if [[ -n ${ONLY_DATASETS:-} ]]; then
                for want in $ONLY_DATASETS; do
                    if [[ $want == "$dataset" || $want == "${dataset_path##*/}" ]]; then
                        DATASETS+=("$call_size|$entry")
                    fi
                done
            else
                DATASETS+=("$call_size|$entry")
            fi
        done
    done
    if (( ${#DATASETS[@]} == 0 )); then
        echo "No datasets selected (SUITES='$SUITES', ONLY_DATASETS='${ONLY_DATASETS:-}')." >&2
        return 2
    fi
}

# model_args LABEL: sets MODEL_ARGS to the run_eval.py arguments shared by every dataset
# of one model; its engine cache is ENGINE_CACHE/LABEL.
model_args() {
    model_settings "$1"
    MODEL_ARGS=(
        --report-name "$MODEL_ID" --language "$MODEL_LANGUAGE" --device 0
        --batch-size "$ENCODER_BATCH_SIZE" --tail-batch-size "$TAIL_BATCH_SIZE"
        --decoder-batch-size "$DECODER_BATCH_SIZE" --precision "$MODEL_PRECISION"
        --min-audio-seconds 0.1 --opt-audio-seconds 10 --max-audio-seconds 35
        --optimization-level "$OPTIMIZATION_LEVEL" --engine-cache "$ENGINE_CACHE/$1"
        --warmup-steps "$WARMUP_STEPS" --warmup-batch-size "$WARMUP_BATCH_SIZE"
    )
    if [[ -n $MODEL_DIR ]]; then
        MODEL_ARGS+=(--model-dir "$MODEL_DIR")
    else
        MODEL_ARGS+=(--model-id "$MODEL_ID" --model-revision "$MODEL_REVISION")
    fi
    if [[ $MODEL_USE_FP8 == 1 ]]; then
        MODEL_ARGS+=(--fp8)
    fi
}

# dataset_args DATASET: sets DATASET_ARGS to the run_eval.py arguments of one
# select_datasets entry.
dataset_args() {
    local call_size dataset_path dataset split language dataset_config
    IFS='|' read -r call_size dataset_path dataset split language dataset_config <<< "$1"
    DATASET_ARGS=(
        --dataset-path "$dataset_path" --dataset "$dataset" --split "$split"
        --dataset-language "$language" --transcript-mode "${TRANSCRIPT_MODE[$dataset]:-verbatim}"
        --call-size "$call_size"
    )
    if [[ -n $dataset_config ]]; then
        DATASET_ARGS+=(--dataset-config "$dataset_config")
    fi
}

# fetch_fast_gpu_asr: makes FAST_GPU_ASR_COMMIT available in the FAST_GPU_ASR_SOURCE clone.
fetch_fast_gpu_asr() {
    if [[ ! -e $FAST_GPU_ASR_SOURCE/.git ]]; then
        mkdir -p "$(dirname "$FAST_GPU_ASR_SOURCE")"
        git clone --no-checkout "$FAST_GPU_ASR_REPOSITORY" "$FAST_GPU_ASR_SOURCE"
    fi
    if ! git -C "$FAST_GPU_ASR_SOURCE" cat-file -e "$FAST_GPU_ASR_COMMIT^{commit}" 2>/dev/null; then
        git -C "$FAST_GPU_ASR_SOURCE" fetch origin "$FAST_GPU_ASR_COMMIT"
    fi
}
