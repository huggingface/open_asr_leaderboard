#!/usr/bin/env bash
# VoxNexus English streaming (0.96 s chunks). Run from a checkout of open_asr_leaderboard.
# Preview (no credentials, downloads or Jobs): bash voxnexus_streaming/submit_jobs.sh --dry-run
# Use Python 3.12+ on the host. Install dependencies with the following command.
# python -m pip install 'huggingface_hub>=1.27,<2' requests datasets==4.3.0 num2words==0.5.14 kaldialign==0.12.0 regex tqdm jsonschema
# Accept the model license, then use hf auth login or set HF_TOKEN. The bucket must exist.
# Paid: RESULTS_BUCKET=owner/bucket ORG_NAME=owner bash voxnexus_streaming/submit_jobs.sh
# Default: one H200 Job for nine splits, then one BF16 H200 grading Job.
# ONLY_DATASETS="ami_cleaned spgispeech" selects splits. VCB_SCORING=0 skips grading.
# Reuse VOXNEXUS_RUN_DIR for the same run. Use a fresh directory for a new run.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
source "$ROOT/scripts/submit_utils.sh"

MODEL_ID=voxnexusai/VoxNexus-ASR-en-24M-v1
REVISION=3cba5130733e322232590b03c31762eb635064a8
# https://huggingface.co/spaces/voxnexusai/open-asr-leaderboard-voxnexus-en-eval
IMAGE=registry.hf.space/voxnexusai-open-asr-leaderboard-voxnexus-en-eval@sha256:01eef37bab6d0ba33ec1f9b7341b2a081517d53bf963889cb70dce0a313034b4
DATASET_CONFIGS=(
    "ami_cleaned test hf-audio/open-asr-leaderboard"
    "earnings22_cleaned_aa_chunked test ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "gigaspeech_cleaned test hf-audio/open-asr-leaderboard"
    "spgispeech test hf-audio/open-asr-leaderboard"
    "urgent2024 test hf-audio/open-asr-leaderboard"
    "urgent2024_clean test hf-audio/open-asr-leaderboard"
    "monsoon_en_in test VoiceArena/Monsoon_en_IN_test"
    "voice_code_bench test besimple-ai/voice-code-bench"
    "voxpopuli_cleaned_aa test hf-audio/open-asr-leaderboard"
)
die() { echo "$*" >&2; exit 2; }
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    die "Usage: bash voxnexus_streaming/submit_jobs.sh [--dry-run]"
fi
[[ ${USE_LOCAL_SCRIPT:-1} == 1 ]] || die "This evaluation requires the PR's run_eval.py"
[[ ${VOXNEXUS_IMAGE:-$IMAGE} == "$IMAGE" ]] || die "Use the pinned Space image"
[[ ${VCB_JUDGE:-bf16} == bf16 && ${VERIFIER_MODE:-live-fill} == live-fill && ${ALLOW_PARTIAL:-0} == 0 ]] || die "Use full BF16 grading"
[[ ${SCORING_FLAVOR:-h200} == h200 && ${SCORING_IMAGE:-vllm/vllm-openai:v0.28.0-cu129} == vllm/vllm-openai:v0.28.0-cu129 ]] || die "Use the official H200 judge image"
[[ $VCB_SCORING == 0 || $VCB_SCORING == 1 ]] || die "VCB_SCORING must be 0 or 1"
# Reject mixed valid/unknown selections and duplicate names before requesting a GPU.
read -ra requested <<< "${ONLY_DATASETS:-}"
declare -A seen=()
for name in "${requested[@]}"; do
    [[ $name =~ ^[[:alnum:]_]+$ ]] || die "Invalid dataset name"
    [[ -z ${seen[$name]:-} ]] || die "Duplicate dataset: $name"
    seen[$name]=1
done
filter_only_datasets || exit 2
(( ${#requested[@]} == 0 || ${#requested[@]} == ${#DATASET_CONFIGS[@]} )) || die "Unknown dataset in ONLY_DATASETS"
vcb_init
inject=$(local_script_inject "$HERE" run_eval.py)
[[ -n $inject ]] || die "Missing runner"
# The image contains the evaluated normalizer at cea6c491. Only inject the reviewed runner.
job="$inject cd \"\$(mktemp -d)\" || exit 1"
echo "streaming | $MODEL_ID@$REVISION | batch 256 (fixed) | $IMAGE"
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r name split DATASET_PATH <<< "$cfg"
    DATASET_CONFIG=""
    if [[ $DATASET_PATH == hf-audio/open-asr-leaderboard ]]; then DATASET_CONFIG=$name; fi
    vcb_dataset_config
    printf -v command '%q ' python3 /app/run_eval.py --model_id "$MODEL_ID" --revision "$REVISION" \
        --dataset_path "$DATASET_PATH" --dataset "$DATASET_CONFIG" --split "$split" \
        --batch_size 256 --batch_policy fixed --mode streaming
    echo "$command"
    job+=$'\n'"$command"'--output_dir "/results/$PREFIX"'
done
job+=$'\n'"expected=${#DATASET_CONFIGS[@]}"
job+=$'\n''set -- results/*.jsonl
[[ $# == "$expected" && -f "$1" ]]
if [[ $expected == 9 ]]; then
    [[ $(cat "$@" | wc -l) == 71184 ]]
    python3 -c "from normalizer.eval_utils import score_results; score_results(\"results\", families=[\"public\", \"extra\"], num_workers=1)" | tee results/summary.md
    cp results/summary.md "/results/$PREFIX/"
fi'
grade=$((VCB_COUNT * VCB_SCORING))
echo "H200 Jobs: 1 ASR, $grade CTEM"
if [[ ${1:-} == --dry-run ]]; then
    bash -n -c "$job"
    echo "Dry run: 0 Jobs submitted."
    exit 0
fi

: "${RESULTS_BUCKET:?Set RESULTS_BUCKET to an existing writable owner/bucket}"
[[ $RESULTS_BUCKET =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || die "Expected owner/bucket"
work=${VOXNEXUS_RUN_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/open-asr/voxnexus_streaming}
mkdir -p "$work"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Validate host dependencies and bind the receipts to this exact run.
prefix=$(python - "$work" "$IMAGE" "$RESULTS_BUCKET" "${ORG_NAME:-}" "$job" "$MODEL_ID" "$REVISION" <<'PY'
import hashlib, pathlib, sys, uuid
from huggingface_hub import HfApi, Volume, get_token
from normalizer import data_utils, voice_code_bench_judge
if not get_token():
    raise SystemExit("Use hf auth login or set HF_TOKEN")
api = HfApi()
api.bucket_info(sys.argv[3])
api.model_info(sys.argv[6], revision=sys.argv[7])
path = pathlib.Path(sys.argv[1]) / "run.txt"
key = hashlib.sha256("\0".join(sys.argv[2:]).encode()).hexdigest()
if not path.exists():
    with path.open("x") as f:
        f.write(f"{key} voxnexus-streaming/{uuid.uuid4().hex}\n")
saved, prefix = path.read_text().split()
if key != saved:
    raise SystemExit("Different configuration: use a fresh VOXNEXUS_RUN_DIR")
print(prefix)
PY
)
echo "Receipts: $work | Results: hf://buckets/$RESULTS_BUCKET/$prefix"
# Never resubmit after ambiguous API failures. Inspect the saved receipt and HF Jobs first.
begin_stage() {
    export JOB_RECORD="$work/$1.json"
    if [[ -f $JOB_RECORD ]]; then
        python - "$JOB_RECORD" <<'PY'
import json, sys
from huggingface_hub import HfApi
record = json.load(open(sys.argv[1]))
job = HfApi().inspect_job(job_id=record["id"], namespace=record["namespace"])
if job.status.stage != "COMPLETED":
    raise SystemExit(f"Check existing job {record['url']} ({job.status.stage}) before continuing")
PY
        return
    fi
    (set -C; echo "$prefix" > "$work/$1.intent") || die "Check HF Jobs and $work before retrying"
}
begin_stage inference
if [[ ! -f $JOB_RECORD ]]; then
    python "$ROOT/scripts/run_voice_code_bench_job.py" --stage inference --record "$JOB_RECORD" \
        --namespace "${ORG_NAME:-}" --bucket "$RESULTS_BUCKET" --secret HF_TOKEN --env "PREFIX=$prefix" \
        --image "$IMAGE" --flavor h200 --timeout "${ASR_TIMEOUT:-8h}" -- bash -euo pipefail -c "$job"
fi
if (( grade )); then
    manifest="$prefix/MODEL_${MODEL_ID//\//-}_DATASET_besimple-ai-voice-code-bench_default_test.jsonl"
    begin_stage grading
    if [[ ! -f $JOB_RECORD ]]; then
        vcb_submit_grading "$manifest"
    fi
    python "$ROOT/scripts/summarize_voice_code_bench.py" --bucket "$RESULTS_BUCKET" \
        --manifest-path "$manifest" --model-id "$MODEL_ID" --output-dir "$work/ctem"
fi
