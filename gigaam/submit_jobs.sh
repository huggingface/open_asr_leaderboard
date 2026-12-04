#!/usr/bin/env bash
# Submit the English short-form benchmark and VoiceCodeBench.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
source "$REPO_ROOT/scripts/submit_utils.sh"

# HF Jobs configuration
DEFAULT_SPACE=hf-audio/open-asr-leaderboard-transformers
SPACE="${SPACE:-$DEFAULT_SPACE}"
if [[ $SPACE == "$DEFAULT_SPACE" ]]; then
    USE_LOCAL_SCRIPT=1  # The shared image ships the generic Transformers runner.
fi
: "${RESULTS_BUCKET:?Set RESULTS_BUCKET to a writable HF bucket}"
: "${HF_TOKEN:?Set HF_TOKEN to a token with HF Jobs and bucket access}"
FLAVOR="${FLAVOR:-h200}"
JOB_TIMEOUT="${JOB_TIMEOUT:-8h}"
MODEL_ID=ai-sage/GigaAM-Multilingual-v2
REVISION=c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8
MODEL_FOLDER=${MODEL_ID//\//-}
NAMESPACE_ARGS=()
if [[ -n ${ORG_NAME:-} ]]; then
    NAMESPACE_ARGS=(--namespace "$ORG_NAME")
fi

# As in transformers/submit_jobs_parakeet_ultra.sh, URGENT24-Clean is extra.
# Format: name split batch_size [dataset_path]
DATASET_CONFIGS=(
    "ami_cleaned test 128"
    "earnings22_cleaned_aa_chunked test 128 ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "gigaspeech_cleaned test 128"
    "spgispeech test 128"
    "urgent2024 test 128"
    "voxpopuli_cleaned_aa test 128"
    "monsoon_en_in test 128 VoiceArena/Monsoon_en_IN_test"
    "urgent2024_clean test 128"
    "voice_code_bench test 128 besimple-ai/voice-code-bench"
)
filter_only_datasets
vcb_init
LOCAL_SCRIPT_INJECT=$(local_script_inject "$SCRIPT_DIR" run_eval.py)
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)
JOB_COMMAND="$LOCAL_NORMALIZER_INJECT $LOCAL_SCRIPT_INJECT {
$(cat "$SCRIPT_DIR/run_job.sh")
}"
pids=()
expected=()
for config in "${DATASET_CONFIGS[@]}"; do
    read -r name split batch DATASET_PATH <<< "$config"
    DATASET_CONFIG=""
    case "$DATASET_PATH" in
        "")
            DATASET_PATH=hf-audio/open-asr-leaderboard
            DATASET_CONFIG=$name
            DATASET_REVISION=de79e57adf9983993bcc72586d7313460825f5eb ;;
        ArtificialAnalysis/*) DATASET_REVISION=27f7d0056d593231974a752ce03c1e965da69b3f ;;
        VoiceArena/*) DATASET_REVISION=bc1da7b42ef6e2853123c97bf6d22067e4802d11 ;;
        "$VCB_DATASET_PATH") DATASET_REVISION=bef2824f83ef1c796f3e79731a3b0741708730df ;;
    esac
    vcb_dataset_config
    expected+=("MODEL_${MODEL_FOLDER}_DATASET_${DATASET_PATH//\//-}_${DATASET_CONFIG}_${split}.jsonl")
    hf jobs run --flavor "$FLAVOR" --timeout "$JOB_TIMEOUT" --secrets HF_TOKEN "${NAMESPACE_ARGS[@]}" \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results:rw" \
        "hf.co/spaces/${SPACE}" \
        bash -euc "$JOB_COMMAND" bash run_eval.py "$MODEL_FOLDER" --model_id "$MODEL_ID" --revision "$REVISION" --dtype bfloat16 \
        --dataset_path "$DATASET_PATH" --dataset "$DATASET_CONFIG" --split "$split" \
        --dataset_revision "$DATASET_REVISION" --batch_size "${BATCH_SIZE:-$batch}" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
(( status == 0 )) || exit "$status"

RUN_RESULTS=$(python "$FETCH_RUN_RESULTS" --bucket "$RESULTS_BUCKET" --model-folder "$MODEL_FOLDER" \
    --local-dir "results/$MODEL_FOLDER" --since "$RUN_START" --expected "${#expected[@]}")
for file in "${expected[@]}"; do
    if [[ ! -s "$RUN_RESULTS/$file" ]]; then
        echo "Missing $file" >&2
        exit 1
    fi
done
PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" python - "$RUN_RESULTS" "$MODEL_ID" <<'PYTHON'
import sys
from normalizer.eval_utils import score_results
score_results(sys.argv[1], model_id=sys.argv[2], language="en")
PYTHON
vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
vcb_grade
