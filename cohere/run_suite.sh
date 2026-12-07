#!/usr/bin/env bash
# Run the selected suites for every configured model on the local GPU.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/config.sh"
PYTHON=${PYTHON:-python3}
SUITES=${SUITES:-public}
select_datasets

if [[ -e $RESULTS_ROOT ]]; then
    echo "Refusing to overwrite existing results: $RESULTS_ROOT" >&2
    exit 2
fi
mkdir -p "$RESULTS_ROOT" "$OASR_ROOT/tmp" "$OASR_ROOT/hf-home" "$OASR_ROOT/hf-datasets"
export TMPDIR="$OASR_ROOT/tmp"
export HF_HOME="$OASR_ROOT/hf-home"
export HF_DATASETS_CACHE="$OASR_ROOT/hf-datasets"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Only the NVIDIA driver libraries as mounted in GPU container images: an inherited
# LD_LIBRARY_PATH (e.g. an image's own torch) would shadow the environment's libraries.
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
if ! "$PYTHON" -c 'import fast_gpu_asr, datasets, kaldialign' >/dev/null; then
    echo "Missing runtime dependencies; run cohere/setup_env.sh first." >&2
    exit 2
fi

for model_label in "${MODEL_LABELS[@]}"; do
    model_args "$model_label"
    mkdir -p "$RESULTS_ROOT/$model_label"
    for entry in "${DATASETS[@]}"; do
        dataset_args "$entry"
        echo "=== $model_label | ${entry#*|} ==="
        (cd "$RESULTS_ROOT/$model_label" && "$PYTHON" "$SCRIPT_DIR/run_eval.py" "${MODEL_ARGS[@]}" "${DATASET_ARGS[@]}")
    done
done

"$PYTHON" "$SCRIPT_DIR/summarize_results.py" "$RESULTS_ROOT"
printf 'Completed suites: %s\nResults: %s\n' "$SUITES" "$RESULTS_ROOT"
