#!/usr/bin/env bash
# Executed inside the evaluation Space by both submit scripts.
set -euo pipefail
cd /app
runner=$1
folder=$2
shift 2

# Reuse the image's CUDA stack and install the model dependencies per job.
runtime=$(mktemp -d)
python -m venv --without-pip --system-site-packages "$runtime"
"$runtime/bin/python" -m pip install --disable-pip-version-check \
    transformers==4.57.1 huggingface-hub==0.36.0 tokenizers==0.22.2 \
    omegaconf==2.4.0 sentencepiece==0.2.3
"$runtime/bin/python" "$runner" "$@"
mkdir -p "/results/$folder"
cp results/*.jsonl "/results/$folder/"
