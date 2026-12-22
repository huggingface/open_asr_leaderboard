#!/usr/bin/env bash
# Submit the multilingual benchmark.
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
BATCH_SIZE="${BATCH_SIZE:-128}"
NAMESPACE_ARGS=()
if [[ -n ${ORG_NAME:-} ]]; then
    NAMESPACE_ARGS=(--namespace "$ORG_NAME")
fi

DATASET_CONFIGS=(
    "fleurs pl"
    "mls pl"
    "fleurs de" "mcv de"
    "fleurs es" "mcv es" "mls es"
    "fleurs fr" "mcv fr" "mls fr"
    "fleurs hy" "mcv hy"
    "fleurs it" "mcv it" "mls it"
    "fleurs nl" "mcv nl" "mls nl"
    "fleurs pt" "mls pt"
    "eslo-telephony fr" "accueil-ubs fr"
)
filter_only_datasets_languages

# Inject the checkout's script and normalizer, as in the upstream Transformers recipe.
LOCAL_SCRIPT_INJECT=$(local_script_inject "$SCRIPT_DIR" run_eval.py run_eval_ml.py)
LOCAL_NORMALIZER_INJECT=$(local_normalizer_inject)
JOB_COMMAND="$LOCAL_NORMALIZER_INJECT $LOCAL_SCRIPT_INJECT {
$(cat "$SCRIPT_DIR/run_job.sh")
}"
pids=()
for config in "${DATASET_CONFIGS[@]}"; do
    read -r corpus language <<< "$config"
    dataset=hf-audio/open-asr-leaderboard-multilingual-datasets
    DATASET_REVISION=2a6022fd57eea78ca23a54ec4325644fe248edd6
    if [[ $language == hy ]]; then
        dataset=Metric-AI/open-asr-leaderboard-multilingual-datasets
        DATASET_REVISION=3b8e656538d6058d89a92be45572c5939d1251ef
    fi
    JOB_DATASET="$dataset"
    set_ml_config "$corpus" "$language"
    config_name="$CONFIG_NAME"
    dataset="$JOB_DATASET"
    if [[ $dataset == google/fleurs ]]; then
        DATASET_REVISION=70bb2e84b976b7e960aa89f1c648e09c59f894dd
    fi
    if [[ $corpus == eslo-telephony || $corpus == accueil-ubs ]]; then
        # French telephony repos, "chunked" config (<= 30 s chunks, scored per call).
        config_name=chunked
        DATASET_REVISION=main
        if [[ $corpus == eslo-telephony ]]; then dataset=BrunoHays/eslo-telephony-fr; else dataset=BrunoHays/accueil-ubs-fr; fi
    fi
    hf jobs run --flavor "$FLAVOR" --timeout "$JOB_TIMEOUT" --secrets HF_TOKEN "${NAMESPACE_ARGS[@]}" \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results:rw" \
        "hf.co/spaces/${SPACE}" \
        bash -c "set -euo pipefail; $JOB_COMMAND" bash run_eval_ml.py "$MODEL_FOLDER" --model_id "$MODEL_ID" --revision "$REVISION" --dtype bfloat16 \
        --dataset "$dataset" --dataset_revision "$DATASET_REVISION" \
        --config_name "$config_name" --language "$language" --batch_size "$BATCH_SIZE" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
(( status == 0 )) || exit "$status"

RUN_RESULTS=$(python "$FETCH_RUN_RESULTS" --bucket "$RESULTS_BUCKET" --model-folder "$MODEL_FOLDER" \
    --local-dir "results/$MODEL_FOLDER" --since "$RUN_START" --expected "${#DATASET_CONFIGS[@]}")
for config in "${DATASET_CONFIGS[@]}"; do
    read -r corpus language <<< "$config"
    matches=("$RUN_RESULTS"/MODEL_"${MODEL_FOLDER}"_DATASET_*_"${corpus}_${language}"_test.jsonl)
    if [[ ${#matches[@]} -ne 1 || ! -s ${matches[0]} ]]; then
        echo "Missing or ambiguous manifest for ${corpus}_${language}" >&2
        exit 1
    fi
done
PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" python - "$RUN_RESULTS" "$MODEL_ID" "${DATASET_CONFIGS[@]}" <<'PYTHON'
import sys
from normalizer.eval_utils import score_results

run_dir, model_id, *configs = sys.argv[1:]
for language in sorted({config.split()[1] for config in configs}):
    score_results(run_dir, model_id=model_id, language=language, multilingual=True,
                  families=[f"ml_{language}"], csv_only=True)
PYTHON
echo "Results: $RUN_RESULTS"
