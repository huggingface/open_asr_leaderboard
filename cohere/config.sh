#!/usr/bin/env bash
# Shared configuration for submit_jobs.sh.

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENGINE_CACHE=${ENGINE_CACHE:-/app/engines}
RUN_ID=${RUN_ID:-"cohere-$(date -u +%Y%m%dT%H%M%S)"}
RESULTS_ROOT=${RESULTS_ROOT:-"$REPO_ROOT/cohere/results/$RUN_ID"}

LEADERBOARD_COMMIT=${LEADERBOARD_COMMIT:-$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo uncommitted)}
FAST_GPU_ASR_COMMIT=${FAST_GPU_ASR_COMMIT:-6ecd2d5c7a3dca12d9dbfe0c5e776fc64a6072b5}
export LEADERBOARD_COMMIT FAST_GPU_ASR_COMMIT

# Pinned container image used for the HF Jobs (hf-audio/open-asr-leaderboard-cohere): it bundles fast-gpu-asr at
# FAST_GPU_ASR_COMMIT. Override with IMAGE=...
IMAGE=${IMAGE:-cr.hf.co/hf-audio/open-asr-leaderboard-cohere:20261222}

# HF Hub checkpoints, pinned to immutable revisions.
MODEL_ID_05B=CohereLabs/cohere-transcribe-2.0-nano
MODEL_REVISION_05B=f99c59783033a47d6258fc658ed64b6e5be9c2de
MODEL_ID_2B=CohereLabs/cohere-transcribe-2.0
MODEL_REVISION_2B=2562dea0dd1c526a942d5e5c2b53a2af53d8b401
MODEL_ID_THISTHAT=createpjf/ThisThat-VDM-Nano-1226
MODEL_REVISION_THISTHAT=9513991a2d637d4a7ca26eb04a0556a3dd83a36a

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

# The two default models run in BF16 with an FP8-linear encoder that uses the activation scales
# shipped with the checkpoint (fp8_scales.safetensors); those scales keep each
# Conformer layer's pointwise_conv2 in BF16. USE_FP8=0 disables FP8.
# MODELS selects a subset of labels.
read -ra MODEL_LABELS <<< "${MODELS:-0.5b 2b}"
model_settings() {
    MODEL_USE_FP8=${USE_FP8:-1}
    PROMPT_LANGUAGE=$MODEL_LANGUAGE
    case "$1" in
        0.5b)
            MODEL_ID=$MODEL_ID_05B
            MODEL_REVISION=$MODEL_REVISION_05B
            ;;
        2b)
            MODEL_ID=$MODEL_ID_2B
            MODEL_REVISION=$MODEL_REVISION_2B
            ;;
        thisthat-1226)
            if [[ ${USE_LOCAL_SCRIPT:-1} != 1 || ${USE_LOCAL_NORMALIZER:-1} != 1 ]]; then
                echo "ThisThat requires the local runner and dataset loader." >&2
                return 2
            fi
            MODEL_ID=$MODEL_ID_THISTHAT
            MODEL_REVISION=$MODEL_REVISION_THISTHAT
            # The English checkpoint has no FP8 activation scales.
            MODEL_USE_FP8=0
            PROMPT_LANGUAGE=en
            ;;
        *) echo "Unknown model label: $1" >&2; return 2 ;;
    esac
    MODEL_PRECISION=bf16
    MODEL_FOLDER=${MODEL_ID//\//-}
}

# transcript_mode='verbatim' is the default but, following Nemotron-3.5-ASR, we use 'clean' for SPGISpeech since those references have disfluencies removed
declare -A TRANSCRIPT_MODE=([spgispeech]=clean)

# Dataset entries: dataset_path|dataset|split|language[|dataset_config], built from the shared default lists of
# scripts/submit_utils.sh (sourced by submit_jobs.sh).

# english_entries ENTRY...: shared English entries ("name split [dataset_path]") as dataset entries, printed one per line.
english_entries() {
    local cfg name split dataset_path
    for cfg in "$@"; do
        read -r name split dataset_path <<< "$cfg"
        if [[ -z "$dataset_path" ]]; then
            echo "${DEFAULT_DATASET_PATH}|${name}|${split}|en"
        elif [[ "$dataset_path" == "$VCB_DATASET_PATH" ]]; then
            echo "${dataset_path}|default|${split}|en|default"
        elif [[ "$name" == monsoon_en_in ]]; then
            echo "${dataset_path}|${name}|${split}|en|default"
        else
            echo "${dataset_path}|${name}|${split}|en"
        fi
    done
}

# Public family (seven-set mean) plus VoiceCodeBench.
_cfgs=()
for _cfg in "${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}"; do
    [[ "${_cfg%% *}" == urgent2024_clean ]] || _cfgs+=("$_cfg")
done
mapfile -t PUBLIC_DATASETS < <(english_entries "${_cfgs[@]}")

# English short-form: the ten splits of soundsgoodai/config.sh plus VoiceCodeBench.
mapfile -t SHORT_DATASETS < <(english_entries "${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}" "librispeech test.clean" "librispeech test.other")
unset _cfgs _cfg

# The multilingual sets of transformers/submit_jobs_cohere_ml.sh: FLEURS / MCV / MLS in de, fr, it, es, pt and nl,
# plus FLEURS and AISHELL-1 in zh (scored with CER) and the French telephony calls ("chunked" config of the
# standalone repos, chunks <= 30 s, scored per call).
multilingual_entries() {
    local DATASET_CONFIGS cfg dataset language
    local SUPPORTED_LANGUAGES="de es fr it nl pt zh"
    use_default_multilingual_datasets
    for cfg in "${DATASET_CONFIGS[@]}"; do
        read -r dataset language <<< "$cfg"
        case $dataset in
            eslo-telephony) echo "${ESLO_TELEPHONY_DATASET_PATH:-BrunoHays/eslo-telephony-fr}|chunked|test|fr" ;;
            accueil-ubs) echo "${ACCUEIL_UBS_DATASET_PATH:-BrunoHays/accueil-ubs-fr}|chunked|test|fr" ;;
            *) echo "hf-audio/open-asr-leaderboard-multilingual-datasets|${dataset}_${language}|test|${language}" ;;
        esac
    done
}
mapfile -t MULTILINGUAL_DATASETS < <(multilingual_entries)

# English long-form, as in transformers/submit_jobs_cohere_longform.sh.
mapfile -t LONGFORM_DATASETS < <(
    for _cfg in "${DEFAULT_LONGFORM_DATASET_CONFIGS[@]}"; do
        read -r _path _name <<< "$_cfg"
        echo "${_path}|${_name}|test|en"
    done
)
unset _cfg _path _name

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
        --report-name "$MODEL_ID" --language "$PROMPT_LANGUAGE" --device 0
        --batch-size "$ENCODER_BATCH_SIZE" --tail-batch-size "$TAIL_BATCH_SIZE"
        --decoder-batch-size "$DECODER_BATCH_SIZE" --precision "$MODEL_PRECISION"
        --min-audio-seconds 0.1 --opt-audio-seconds 10 --max-audio-seconds 35
        --optimization-level "$OPTIMIZATION_LEVEL" --engine-cache "$ENGINE_CACHE/$1"
        --warmup-steps "$WARMUP_STEPS" --warmup-batch-size "$WARMUP_BATCH_SIZE"
    )
    MODEL_ARGS+=(--model-id "$MODEL_ID" --model-revision "$MODEL_REVISION")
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
    if [[ $MODEL_ID == "$MODEL_ID_THISTHAT" ]]; then
        local revision
        revision=$(dataset_revision "$dataset_path") || return 1
        DATASET_ARGS+=(--dataset-revision "$revision")
        if [[ $dataset_path == ArtificialAnalysis/Earnings22-Cleaned-AA-chunked ]]; then
            revision=$(dataset_revision ArtificialAnalysis/Earnings22-Cleaned-AA) || return 1
            DATASET_ARGS+=(--parent-dataset-revision "$revision")
        fi
    fi
}
