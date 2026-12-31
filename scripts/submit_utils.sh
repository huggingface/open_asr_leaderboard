# Shared helpers for the */submit_jobs*.sh scripts. Source it near the top:
#
#   source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/submit_utils.sh"
#
# Sourcing also records when the run started (RUN_START), which
# scripts/fetch_run_results.py (FETCH_RUN_RESULTS) uses to fetch only this run's
# results; RESULTS_SINCE=0 takes every result in the model's bucket folder instead.

SUBMIT_UTILS_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_START="${RESULTS_SINCE:-$(date +%s)}"
FETCH_RUN_RESULTS="${SUBMIT_UTILS_REPO_ROOT}/scripts/fetch_run_results.py"

# Repo that DATASET_CONFIGS entries without their own dataset path are read from (the entry's first field is then the
# config name). Set DEFAULT_DATASET_PATH to read them from another repo.
DEFAULT_DATASET_PATH="${DEFAULT_DATASET_PATH:-hf-audio/open-asr-leaderboard}"

# _b64 FILE: FILE base64-encoded on one line (`base64 -w0` is GNU-only).
_b64() {
    base64 < "$1" | tr -d '\n'
}

# local_script_inject DIR FILE[:DEST]...
#
# With USE_LOCAL_SCRIPT=1 (the default), prints a command prefix that writes each
# local DIR/FILE to /app/DEST in the job (DEST defaults to FILE), so the job runs
# your local eval script(s) rather than the ones baked into the image.
# Prints nothing with USE_LOCAL_SCRIPT=0. Use as:
#
#   LOCAL_SCRIPT_INJECT=$(local_script_inject "${SCRIPT_DIR}" run_eval.py) || exit 1
local_script_inject() {
    [[ "${USE_LOCAL_SCRIPT:-1}" == "1" ]] || return 0
    local dir=$1 spec src dest out=""
    shift
    for spec in "$@"; do
        src=${spec%%:*}
        dest=${spec#*:}
        if [[ ! -f "${dir}/${src}" ]]; then
            echo "ERROR: ${dir}/${src} not found (set USE_LOCAL_SCRIPT=0 to use the image's copy)." >&2
            return 1
        fi
        # gzipped: the whole job command is one argument, capped at 131072 bytes (see local_normalizer_inject)
        # rm first: a file the image copied in may be read-only (voxnexus), and /app itself is writable.
        out+="rm -f /app/${dest} && echo '$(gzip -c "${dir}/${src}" | base64 | tr -d '\n')' | base64 -d | gunzip > /app/${dest} && "
    done
    printf '%s' "${out% }"
}

# local_normalizer_inject [TAR_FLAG]...
#
# With USE_LOCAL_NORMALIZER=1 (the default), prints a command prefix that unpacks
# your local normalizer/ package into /app in the job, so normalizer changes take
# effect without rebuilding the image. TAR_FLAGs are added to the extracting tar
# (e.g. --no-same-owner). Prints nothing with USE_LOCAL_NORMALIZER=0.
#
# The whole job command, this prefix included, is one argument of `hf jobs run`, and Linux caps an argument at
# 131072 bytes (the command then fails to start, silently where output is discarded). With a large run_eval.py
# (transformers/) that leaves little room, so files that only the VoiceCodeBench grading job uses are left out:
# it ships its own copy of normalizer/ (vcb_submit_grading in this file). The Voice Arena Entity maps (~650 KB, used
# only when scoring, after the jobs) are left out too: with them the command is about 232 KB.
local_normalizer_inject() {
    [[ "${USE_LOCAL_NORMALIZER:-1}" == "1" ]] || return 0
    local b64
    b64=$(tar --exclude='__pycache__' --exclude='*.pyc' \
              --exclude='normalizer/voice_code_bench_judge.py' --exclude='normalizer/voice_code_bench_prompt.txt' \
              --exclude='normalizer/voice_arena_entity_maps' \
              -czf - -C "${SUBMIT_UTILS_REPO_ROOT}" normalizer | base64 | tr -d '\n')
    printf '%s' "echo '${b64}' | base64 -d | tar ${*:+$* }-xzf - -C /app &&"
}

# ── Default English short-form datasets ──────────────────────────────────────
# "name split [dataset_path]" entries, used by the English short-form launchers as
#   DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
# Subset with ONLY_DATASETS (see "Selecting datasets" in the README).
DEFAULT_ENGLISH_DATASET_CONFIGS=(
    "ami_cleaned test"
    "gigaspeech_cleaned test"
    "voxpopuli_cleaned_aa test"
    "earnings22_cleaned_aa_chunked test ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "spgispeech test"
    "urgent2024 test"
    "urgent2024_clean test"
    "monsoon_en_in test VoiceArena/Monsoon_en_IN_test"
    "voice_code_bench test besimple-ai/voice-code-bench"
    "voicearena_entity test VoiceArena/Entity_ASR_Dataset"
)

# ── Pinned dataset revisions ─────────────────────────────────────────────────
# "repo commit_sha" for the Hub repos of DEFAULT_ENGLISH_DATASET_CONFIGS (the parent of the chunked Earnings22 set
# included), for launchers whose runner takes a dataset revision so that every run reads the same data:
#
#   DATASET_PINS=("${DEFAULT_ENGLISH_DATASET_PINS[@]}")
#   revision=$(dataset_revision "$DATASET_PATH") || exit 1
DEFAULT_ENGLISH_DATASET_PINS=(
    "hf-audio/open-asr-leaderboard de79e57adf9983993bcc72586d7313460825f5eb"
    "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked 27f7d0056d593231974a752ce03c1e965da69b3f"
    "ArtificialAnalysis/Earnings22-Cleaned-AA 5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276"
    "VoiceArena/Monsoon_en_IN_test bc1da7b42ef6e2853123c97bf6d22067e4802d11"
    "besimple-ai/voice-code-bench bef2824f83ef1c796f3e79731a3b0741708730df"
    "VoiceArena/Entity_ASR_Dataset 7f6d570ae8d1650b6d4c68839416d6ec77711841"
)

# Same for the repos of the default multilingual entries (the Armenian, Monsoon Hindi and French telephony repos
# included) and of the long-form entries.
DEFAULT_MULTILINGUAL_DATASET_PINS=(
    "hf-audio/open-asr-leaderboard-multilingual-datasets fe1a37252229ee76ae742d62657bd13be1671ad3"
    "Metric-AI/open-asr-leaderboard-multilingual-datasets 3b8e656538d6058d89a92be45572c5939d1251ef"
    "VoiceArena/Monsoon_hi_test a4b7375e9adea16c16100295976cdb0aabd9fb6d"
    "BrunoHays/eslo-telephony-fr 15cc27dbc4f1860ccd11eff8ed62954e2233aad3"
    "BrunoHays/accueil-ubs-fr 2f990b555027b2372248364f9e3b10bf726b9a56"
    "google/fleurs 70bb2e84b976b7e960aa89f1c648e09c59f894dd"
)
DEFAULT_LONGFORM_DATASET_PINS=(
    "hf-audio/asr-leaderboard-longform d6797370d3189c618e722721ab5b6c9be78c022c"
    "bezzam/coraal 76417d96197aa8bfa419eb5cc7637dab2f75cba0"
)

# dataset_revision REPO: prints REPO's commit from the DEFAULT_*_DATASET_PINS lists above (a repo set with
# DEFAULT_DATASET_PATH is looked up as hf-audio/open-asr-leaderboard); returns 1, with an error, when it has no pin.
dataset_revision() {
    local repo=$1 pin
    [[ "$repo" == "$DEFAULT_DATASET_PATH" ]] && repo="hf-audio/open-asr-leaderboard"
    for pin in "${DEFAULT_ENGLISH_DATASET_PINS[@]}" "${DEFAULT_MULTILINGUAL_DATASET_PINS[@]}" "${DEFAULT_LONGFORM_DATASET_PINS[@]}"; do
        [[ "${pin%% *}" == "$repo" ]] && { printf '%s\n' "${pin##* }"; return 0; }
    done
    echo "ERROR: no pinned revision for dataset ${repo}" >&2
    return 1
}

# dataset_revision_arg REPO: prints "--dataset_revision=<commit>" for the runner of a job reading REPO (see dataset_revision),
# or nothing with USE_LOCAL_SCRIPT=0, where the image's own runner may not take the argument. Use as
#   DATASET_REVISION_ARG=$(dataset_revision_arg "$JOB_DATASET") || exit 1
dataset_revision_arg() {
    local rev
    [[ "${USE_LOCAL_SCRIPT:-1}" == "1" ]] || return 0
    rev=$(dataset_revision "$1") || return 1
    printf '%s' "--dataset_revision=${rev}"
}

# drop_datasets NAME...
#
# Removes the DATASET_CONFIGS entries whose first field is NAME, for a model whose runner cannot evaluate that
# dataset (e.g. drop_datasets voice_code_bench). Call it before add_batch_sizes and filter_only_datasets.
drop_datasets() {
    local cfg name keep out=()
    for cfg in ${DATASET_CONFIGS[@]+"${DATASET_CONFIGS[@]}"}; do
        keep=1
        for name in "$@"; do [[ "${cfg%% *}" == "$name" ]] && keep=0; done
        [[ $keep == 1 ]] && out+=("$cfg")
    done
    DATASET_CONFIGS=(${out[@]+"${out[@]}"})
}

# add_batch_sizes
#
# Turns the "name split [dataset_path]" entries of DATASET_CONFIGS into "name split batch_size [dataset_path]". A
# dataset gets $BATCH_SIZE_<name> if that is set, else $DEFAULT_BATCH_SIZE. Set them in the launcher with
# ${VAR:-value}, so that the environment can still override them (e.g. BATCH_SIZE_voice_code_bench=32). Call it before
# filter_only_datasets:
#
#   DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
#   DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-256}"
#   BATCH_SIZE_voice_code_bench="${BATCH_SIZE_voice_code_bench:-64}"
#   add_batch_sizes || exit 1
add_batch_sizes() {
    local cfg var line words out=()
    : "${DEFAULT_BATCH_SIZE:?add_batch_sizes needs DEFAULT_BATCH_SIZE}"
    for cfg in ${DATASET_CONFIGS[@]+"${DATASET_CONFIGS[@]}"}; do
        read -ra words <<< "$cfg"
        var="BATCH_SIZE_${words[0]}"
        line="${words[0]} ${words[1]} ${!var:-$DEFAULT_BATCH_SIZE}"
        [[ ${#words[@]} -gt 2 ]] && line+=" ${words[*]:2}"
        out+=("$line")
    done
    DATASET_CONFIGS=("${out[@]}")
}

# filter_only_datasets [FIELD]
#
# If ONLY_DATASETS is set (space-separated names), keeps only the DATASET_CONFIGS
# entries whose FIELD-th word (default 1) -- or its part after the last "/" --
# is one of them. Returns 1, with an error, when nothing matches. Use as:
#
#   filter_only_datasets || exit 1
filter_only_datasets() {
    [[ -n "${ONLY_DATASETS:-}" ]] || return 0
    local field=${1:-1} cfg name want words selected=()
    for cfg in ${DATASET_CONFIGS[@]+"${DATASET_CONFIGS[@]}"}; do
        read -ra words <<< "$cfg"
        name=${words[field - 1]:-}
        for want in ${ONLY_DATASETS}; do
            if [[ "$name" == "$want" || "${name##*/}" == "$want" ]]; then
                selected+=("$cfg")
            fi
        done
    done
    if [[ ${#selected[@]} -eq 0 ]]; then
        echo "ERROR: ONLY_DATASETS='${ONLY_DATASETS}' matched no active entry in DATASET_CONFIGS." >&2
        return 1
    fi
    DATASET_CONFIGS=("${selected[@]}")
}

# ── Default English long-form datasets ───────────────────────────────────────
# "dataset_path dataset" entries (Earnings21, Earnings22 and the 8 CORAAL splits, all on the test split), used by the
# long-form launchers as
#   DATASET_CONFIGS=("${DEFAULT_LONGFORM_DATASET_CONFIGS[@]}")
# Subset with ONLY_DATASETS, which launchers apply to the second field (filter_only_datasets 2).
DEFAULT_LONGFORM_DATASET_CONFIGS=(
    "hf-audio/asr-leaderboard-longform earnings21"
    "hf-audio/asr-leaderboard-longform earnings22"
    "bezzam/coraal ATL"
    "bezzam/coraal DCA"
    "bezzam/coraal DCB"
    "bezzam/coraal DTA"
    "bezzam/coraal LES"
    "bezzam/coraal PRV"
    "bezzam/coraal ROC"
    "bezzam/coraal VLD"
)

# ── Default multilingual datasets ────────────────────────────────────────────
# "dataset language" entries of the multilingual launchers. A launcher lists the languages its model supports and
# gets the matching entries:
#
#   SUPPORTED_LANGUAGES="de es fr it nl pt"
#   use_default_multilingual_datasets
#
# Launchers whose MODEL_CONFIGS entries carry their own languages ("model_id batch_size de fr ...") can leave
# SUPPORTED_LANGUAGES out: it is then the union of those languages.
#
# Drop whole datasets with drop_datasets (e.g. drop_datasets eslo-telephony accueil-ubs), and narrow a run with
# ONLY_DATASETS / ONLY_LANGUAGES (see filter_only_datasets_languages).
#
# Where each entry is read from (by the launchers): "monsoon hi" is the standalone VoiceArena/Monsoon_hi_test repo
# (no config); "eslo-telephony fr" and "accueil-ubs fr" (French telephony calls) use the "chunked" config of the
# standalone repos BrunoHays/eslo-telephony-fr and BrunoHays/accueil-ubs-fr (chunks <= 30 s, scored per call).
# set_ml_config resolves direct google/fleurs configs from normalizer/fleurs.py.
# Other configs use the launcher's multilingual repo (including the Armenian override).
ESLO_TELEPHONY_DATASET_PATH="${ESLO_TELEPHONY_DATASET_PATH:-BrunoHays/eslo-telephony-fr}"
ACCUEIL_UBS_DATASET_PATH="${ACCUEIL_UBS_DATASET_PATH:-BrunoHays/accueil-ubs-fr}"
MONSOON_DATASET_PATH="${MONSOON_DATASET_PATH:-VoiceArena/Monsoon_hi_test}"
ARMENIAN_DATASET_PATH="${ARMENIAN_DATASET_PATH:-Metric-AI/open-asr-leaderboard-multilingual-datasets}"
DEFAULT_MULTILINGUAL_DATASET_CONFIGS=(
    "fleurs de"
    "fleurs fr"
    "fleurs it"
    "fleurs es"
    "fleurs pt"
    "fleurs nl"
    "fleurs zh"
    "fleurs vi"
    "fleurs hy"
    "fleurs ur"
    "fleurs ko"
    "fleurs ne"
    "fleurs pl"
    "fleurs tr"
    "fleurs tl"
    "mcv de"
    "mcv es"
    "mcv fr"
    "mcv it"
    "mcv nl"
    "mcv vi"
    "mcv hy"
    "mls es"
    "mls fr"
    "mls it"
    "mls pt"
    "mls nl"
    "mls pl"
    "aishell1 zh"
    "eslo-telephony fr"
    "accueil-ubs fr"
    "monsoon hi"
)

# The additional Hindi sets are prepared separately from the upstream audio.
# Leave the public matrix unchanged unless a prepared dataset and its pin are supplied.
if [[ -n "${HINDI_OIWER_REPO:-}" || -n "${HINDI_OIWER_REVISION:-}" ]]; then
    if [[ ! "${HINDI_OIWER_REPO:-}" =~ ^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$ || ! "${HINDI_OIWER_REVISION:-}" =~ ^[0-9a-f]{40}$ ]]; then
        echo "Set HINDI_OIWER_REPO and HINDI_OIWER_REVISION to the prepared dataset and its full commit SHA." >&2
        return 1
    fi
    DEFAULT_MULTILINGUAL_DATASET_PINS+=("$HINDI_OIWER_REPO $HINDI_OIWER_REVISION")
    DEFAULT_MULTILINGUAL_DATASET_CONFIGS+=("vistaar hi" "vaani hi")
fi

# use_default_multilingual_datasets: DATASET_CONFIGS = the default multilingual entries in $SUPPORTED_LANGUAGES, and
# DATASET_PATH (the repo of the config entries) defaults to the multilingual datasets repo. If SUPPORTED_LANGUAGES is not
# set, it is the union of the two-letter language codes listed in the MODEL_CONFIGS entries ("model_id batch_size de fr ...").
use_default_multilingual_datasets() {
    local cfg word out=() langs=()
    DATASET_PATH="${DATASET_PATH:-hf-audio/open-asr-leaderboard-multilingual-datasets}"
    if [[ -z "${SUPPORTED_LANGUAGES:-}" ]]; then
        for cfg in "${MODEL_CONFIGS[@]}"; do
            for word in $cfg; do
                [[ "$word" =~ ^[a-z]{2}$ ]] && langs+=("$word")
            done
        done
        SUPPORTED_LANGUAGES="$(printf '%s\n' "${langs[@]}" | sort -u | tr '\n' ' ')"
        SUPPORTED_LANGUAGES="${SUPPORTED_LANGUAGES% }"
    fi
    : "${SUPPORTED_LANGUAGES:?set SUPPORTED_LANGUAGES, or list the languages in MODEL_CONFIGS}"
    for cfg in "${DEFAULT_MULTILINGUAL_DATASET_CONFIGS[@]}"; do
        [[ " ${SUPPORTED_LANGUAGES} " == *" ${cfg##* } "* ]] && out+=("$cfg")
    done
    DATASET_CONFIGS=(${out[@]+"${out[@]}"})
}

# Set CONFIG_NAME and override JOB_DATASET for direct FLEURS and prepared Hindi configs.
# The caller initializes JOB_DATASET to its usual multilingual dataset.
set_ml_config() {
    local config=""
    if [[ "$2" == hi && ( "$1" == vistaar || "$1" == vaani ) ]]; then
        JOB_DATASET="${HINDI_OIWER_REPO:?Set HINDI_OIWER_REPO for Vistaar and Vaani}"
        CONFIG_NAME="${1}_hi"
        return 0
    fi
    if [[ "$1" == fleurs ]]; then
        config=$(python "${SUBMIT_UTILS_REPO_ROOT}/normalizer/fleurs.py" "$2") || return 1
    fi
    if [[ -n "$config" ]]; then
        JOB_DATASET="google/fleurs"
        CONFIG_NAME="$config"
    else
        CONFIG_NAME="${1}_${2}"
    fi
}

# filter_only_datasets_languages
#
# For multilingual DATASET_CONFIGS ("dataset language ..."): if ONLY_DATASETS
# and/or ONLY_LANGUAGES are set (space-separated), keeps only the entries whose
# dataset (1st word) and language (2nd word) are both allowed. Returns 1, with
# an error, when nothing matches. Use as:
#
#   filter_only_datasets_languages || exit 1
filter_only_datasets_languages() {
    [[ -n "${ONLY_DATASETS:-}" || -n "${ONLY_LANGUAGES:-}" ]] || return 0
    local cfg name lang want keep_ds keep_lang selected=()
    for cfg in ${DATASET_CONFIGS[@]+"${DATASET_CONFIGS[@]}"}; do
        read -r name lang _ <<< "$cfg"
        keep_ds=1
        if [[ -n "${ONLY_DATASETS:-}" ]]; then
            keep_ds=0
            for want in ${ONLY_DATASETS}; do [[ "$name" == "$want" ]] && keep_ds=1; done
        fi
        keep_lang=1
        if [[ -n "${ONLY_LANGUAGES:-}" ]]; then
            keep_lang=0
            for want in ${ONLY_LANGUAGES}; do [[ "$lang" == "$want" ]] && keep_lang=1; done
        fi
        [[ $keep_ds == 1 && $keep_lang == 1 ]] && selected+=("$cfg")
    done
    if [[ ${#selected[@]} -eq 0 ]]; then
        echo "ERROR: ONLY_DATASETS='${ONLY_DATASETS:-}' ONLY_LANGUAGES='${ONLY_LANGUAGES:-}' matched no entry in DATASET_CONFIGS." >&2
        return 1
    fi
    DATASET_CONFIGS=("${selected[@]}")
    echo "Restricted to ${#DATASET_CONFIGS[@]} dataset/language combination(s): ${DATASET_CONFIGS[*]}"
}

# ── VoiceCodeBench ───────────────────────────────────────────────────────────
# VoiceCodeBench is evaluated like any other dataset: its DATASET_CONFIGS entry names the repo as its dataset path,
# its transcripts go to the model's folder of $RESULTS_BUCKET, and its WER is scored with the other datasets' (reported,
# but not part of the default average). Its entity metric, CTEM (higher is better, never averaged with WERs), is graded afterwards by
# one H200 GPU job per model (all models at once) that writes the CTEM report, the judge's
# responses and a summary beside the transcripts. See voice_code_bench.md.
#
# A submit script uses these helpers, besides an entry in DATASET_CONFIGS such as
#   "voice_code_bench test besimple-ai/voice-code-bench"      (plus a batch size where its format has one):
#
#   vcb_init                                after filter_only_datasets: is it among the datasets? (sets VCB_COUNT)
#   vcb_dataset_config                      in the job loop, once DATASET_PATH and DATASET_CONFIG are set
#   vcb_track_model MODEL_ID MODEL_FOLDER   once a model's jobs are done: remember it if its transcripts were written
#                                           during this run (an old manifest must not be graded for a failed job)
#   vcb_grade                               at the end of the script: grade the remembered models, then print each
#                                           one's CTEM and WER and store its summary in its bucket folder
#
# VCB_SCORING=0 only transcribes (grade later with vcb_submit_grading MANIFEST_PATH), PUBLISH_RESULTS=0
# skips the summary upload, and VCB_JUDGE=fp8 grades with the FP8 judge experiment instead of the pinned BF16 judge.
VCB_DATASET_PATH="besimple-ai/voice-code-bench"
VCB_SCORING="${VCB_SCORING:-1}"
VCB_COUNT=0
VCB_MODELS=()  # "model_id model_folder manifest_path" of the models whose transcripts exist

vcb_init() {
    local cfg
    VCB_COUNT=0
    VCB_MODELS=()
    for cfg in ${DATASET_CONFIGS[@]+"${DATASET_CONFIGS[@]}"}; do
        [[ " ${cfg} " == *" ${VCB_DATASET_PATH} "* ]] && VCB_COUNT=$((VCB_COUNT + 1))
    done
    return 0
}

# VoiceCodeBench is run with its one config, the name its manifests and grading use.
vcb_dataset_config() {
    [[ "$DATASET_PATH" == "$VCB_DATASET_PATH" ]] && DATASET_CONFIG="default"
    return 0
}

vcb_track_model() {
    local model_id=$1 model_folder=$2 manifest
    (( VCB_COUNT > 0 )) || return 0
    manifest="${model_folder}/MODEL_${model_folder}_DATASET_besimple-ai-voice-code-bench_default_test.jsonl"
    if python - "$RESULTS_BUCKET" "$manifest" "$RUN_START" <<'PY'
import sys
from datetime import datetime, timezone
from huggingface_hub import HfApi
bucket, path, since = sys.argv[1], sys.argv[2], datetime.fromtimestamp(float(sys.argv[3]), tz=timezone.utc)
sys.exit(0 if any(getattr(f, "path", None) == path and f.uploaded_at is not None and f.uploaded_at >= since
                  for f in HfApi().list_bucket_tree(bucket, prefix=path)) else 1)
PY
    then
        VCB_MODELS+=("${model_id} ${model_folder} ${manifest}")
    else
        echo "WARNING: no VoiceCodeBench transcripts written for ${model_id} (hf://buckets/${RESULTS_BUCKET}/${manifest}); not graded."
    fi
}

# Grade one transcript manifest (path relative to $RESULTS_BUCKET) in a GPU job; waits for it and returns its status.
# Env: VCB_JUDGE (bf16 default, or fp8), VERIFIER_MODE (live-fill default, or replay on a CPU job), ALLOW_PARTIAL=1 for
# smoke tests, SCORING_IMAGE / SCORING_FLAVOR / SCORING_TIMEOUT, ORG_NAME, JOB_RECORD.
# The FP8 judge writes its own cache and report beside the BF16 ones, so it never replaces or reuses them.
vcb_submit_grading() {
    local manifest=${1:?Pass a manifest path relative to RESULTS_BUCKET.}
    local mode="${VERIFIER_MODE:-live-fill}" allow_partial="${ALLOW_PARTIAL:-0}" judge="${VCB_JUDGE:-bf16}"
    local tag cache_name report_name image flavor payload record
    case "$judge" in
        bf16) tag="";     cache_name="qwen27b-verifier-cache.json";     report_name="ctem.json" ;;
        fp8)  tag="-fp8"; cache_name="qwen27b-fp8-verifier-cache.json"; report_name="ctem-fp8.json" ;;
        *) echo "VCB_JUDGE must be bf16 or fp8." >&2; return 1 ;;
    esac
    python - "$manifest" "$mode" "$allow_partial" <<'PY' || return 1
from pathlib import PurePosixPath
import sys
from huggingface_hub import get_token
path = PurePosixPath(sys.argv[1])
if path.is_absolute() or '..' in path.parts or path.suffix != '.jsonl':
    raise SystemExit("Expected a relative bucket manifest path ending in .jsonl.")
if sys.argv[2] not in {'live-fill', 'replay'}:
    raise SystemExit("VERIFIER_MODE must be replay or live-fill.")
if sys.argv[3] not in {'0', '1'}:
    raise SystemExit("ALLOW_PARTIAL must be 0 or 1.")
if not get_token():
    raise SystemExit("Set HF_TOKEN or run hf auth login before submitting jobs.")
PY
    # Ship the current scoring code, including unpushed changes, into the grading image.
    payload=$(tar --exclude='__pycache__' --exclude='*.pyc' --exclude='normalizer/voice_arena_entity_maps' \
        -czf - -C "$SUBMIT_UTILS_REPO_ROOT" \
        normalizer scripts/score_voice_code_bench_job.py \
        requirements/requirements_voice_code_bench_scoring.txt | base64 | tr -d '\n')
    if [[ "$mode" == "live-fill" ]]; then
        image="${SCORING_IMAGE:-vllm/vllm-openai:v0.28.0-cu129}"; flavor="${SCORING_FLAVOR:-h200}"
    else
        image="${SCORING_IMAGE:-python:3.12-slim}"; flavor="${SCORING_FLAVOR:-cpu-basic}"
    fi
    record="${JOB_RECORD:-${SUBMIT_UTILS_REPO_ROOT}/nemo_asr/results/voice_code_bench/${manifest%.jsonl}.grading-job${tag}.json}"
    python "${SUBMIT_UTILS_REPO_ROOT}/scripts/run_voice_code_bench_job.py" \
        --image "$image" --flavor "$flavor" --timeout "${SCORING_TIMEOUT:-8h}" \
        --namespace "${ORG_NAME:-}" --bucket "$RESULTS_BUCKET" --stage grading \
        --record "$record" --secret HF_TOKEN \
        --env "MANIFEST_PATH=${manifest}" --env "VERIFIER_MODE=${mode}" \
        --env "ALLOW_PARTIAL=${allow_partial}" --env "RESULTS_BUCKET=${RESULTS_BUCKET}" \
        --env "VCB_JUDGE=${judge}" --env "CACHE_NAME=${cache_name}" --env "REPORT_NAME=${report_name}" \
        -- bash -ec "
        set -o pipefail
        mkdir -p /app
        echo '${payload}' | base64 -d | tar -xzf - -C /app
        cd /app
        python3 -m pip install -r requirements/requirements_voice_code_bench_scoring.txt
        extra_args=()
        [[ \"\$ALLOW_PARTIAL\" == 1 ]] && extra_args+=(--allow-partial)
        PYTHONPATH=/app python3 scripts/score_voice_code_bench_job.py \\
            --manifest \"/results/\$MANIFEST_PATH\" \\
            --output \"/results/\${MANIFEST_PATH%.jsonl}.\$REPORT_NAME\" \\
            --verifier-cache \"/results/\${MANIFEST_PATH%.jsonl}.\$CACHE_NAME\" \\
            --verifier-mode \"\$VERIFIER_MODE\" \"\${extra_args[@]}\"
    "
}

vcb_grade() {
    local entry model folder manifest pids=() i failed=0 publish_args
    (( ${#VCB_MODELS[@]} > 0 )) && [[ "$VCB_SCORING" == "1" ]] || return 0
    echo "████████████████████████████████████████████████████████████████████████████████"
    echo "  VoiceCodeBench: grading ${#VCB_MODELS[@]} model(s) with CTEM"
    echo "████████████████████████████████████████████████████████████████████████████████"
    for entry in "${VCB_MODELS[@]}"; do
        read -r model folder manifest <<< "$entry"
        (
            vcb_submit_grading "$manifest" 2>&1 \
                | sed -u "s|^|[${model}] |"
            exit "${PIPESTATUS[0]}"
        ) &
        pids+=("$!")
    done
    for i in "${!VCB_MODELS[@]}"; do
        read -r model folder manifest <<< "${VCB_MODELS[$i]}"
        if wait "${pids[$i]}"; then
            publish_args=()
            [[ "${PUBLISH_RESULTS:-1}" == "1" ]] && publish_args=(--publish-to "$folder")
            PYTHONPATH="${SUBMIT_UTILS_REPO_ROOT}" python "${SUBMIT_UTILS_REPO_ROOT}/scripts/summarize_voice_code_bench.py" \
                --bucket "$RESULTS_BUCKET" --manifest-path "$manifest" --model-id "$model" \
                --output-dir "${SUBMIT_UTILS_REPO_ROOT}/nemo_asr/results/voice_code_bench/${folder}" \
                ${publish_args[@]+"${publish_args[@]}"} || failed=1
        else
            echo "ERROR: VoiceCodeBench grading failed for ${model}; its transcripts are in hf://buckets/${RESULTS_BUCKET}/${manifest}"
            failed=1
        fi
    done
    return "$failed"
}
