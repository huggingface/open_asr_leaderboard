#!/bin/bash
# Multilingual settings for run_models.sh and submit_jobs.sh: FLEURS, MCV, and MLS
# in seven languages.
#   CONFIG=config_ml.sh HF_TOKEN=hf_... bash soundsgoodai/submit_jobs.sh
# Decoders and COMMON_ARGS come from config.sh; only the models, the datasets,
# the duration profile, batch size, and bucket differ.

# Set before sourcing so config.sh's ":-" default does not win; the environment
# still overrides both.
DEFAULT_DATASET_PATH=${ML_DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}  # overrides the English default set in scripts/submit_utils.sh

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

MULTILINGUAL=1
RESULTS_BUCKET=${RESULTS_BUCKET:-hf-audio/asr_leaderboard_multilingual}
RUN_ID=${RUN_ID:-fast-gpu-asr-ml-$(date -u +%Y%m%dT%H%M%S)}

MODEL_CONFIGS=(
    "nvidia/parakeet-tdt-0.6b-v3 parakeet parakeet-tdt-0.6b-v3.nemo transducer_modified_beam_search 6 192 3 (fast-gpu-asr)"
    "qvac/TranscribePsy2-0.6B parakeet TranscribePsy2-0.6B.nemo transducer_modified_beam_search 4 192 3 (fast-gpu-asr)"
    "qvac/TranscribePsy2-250M-EU-sub parakeet TranscribePsy2-250M-EU-sub.nemo transducer_modified_beam_search 6 192 3 (fast-gpu-asr)"
)

# Each entry holds a label, split, repository, config and pinned revision. Labels are
# "<dataset>_<language>": submit_jobs.sh takes the language from the suffix,
# for ONLY_LANGUAGES, for --language, and for the per-language summary, and the
# "ml_<language>" scoring families in normalizer/eval_utils.py key on it too.
SUPPORTED_LANGUAGES="de es fr it nl pt pl"

use_default_multilingual_datasets
_configs=("${DATASET_CONFIGS[@]}")
DATASET_CONFIGS=()
for _cfg in "${_configs[@]}"; do
    read -r _dataset _language <<< "${_cfg}"
    JOB_DATASET=$DEFAULT_DATASET_PATH
    case "${_dataset}" in
        eslo-telephony|accueil-ubs)
            JOB_DATASET="BrunoHays/${_dataset}-fr"
            _dataset="${_dataset}-fr"
            CONFIG_NAME=chunked ;;
        *) set_ml_config "$_dataset" "$_language" ;;
    esac
    _revision=$(dataset_revision "$JOB_DATASET")
    DATASET_CONFIGS+=("${_dataset}_${_language} test $JOB_DATASET $CONFIG_NAME $_revision")
done
unset _configs _cfg _dataset _language _revision JOB_DATASET CONFIG_NAME

# FLEURS reaches 53 seconds
COMMON_ARGS+=(--max-audio-seconds=60.0)
