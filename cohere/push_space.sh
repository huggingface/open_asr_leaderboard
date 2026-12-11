#!/usr/bin/env bash
# Create or update the private Docker Space used as the HF Jobs image: cohere/space/,
# run_eval.py, normalizer/, the job requirements and the fast-gpu-asr source at
# FAST_GPU_ASR_COMMIT. HF builds the image when the Space is pushed.
# Usage: SPACE=<org>/<name> HF_TOKEN=hf_... bash cohere/push_space.sh
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/config.sh"
: "${SPACE:?Set SPACE=<org>/<name>, the private Docker Space to create or update.}"
PYTHON=${PYTHON:-python3}

fetch_fast_gpu_asr
staging="$OASR_ROOT/space/${SPACE//\//-}"
rm -rf "$staging"
mkdir -p "$staging"
cp "$SCRIPT_DIR/space/Dockerfile" "$SCRIPT_DIR/space/README.md" "$SCRIPT_DIR/run_eval.py" "$staging/"
cp "$REPO_ROOT/requirements/requirements_jobs.txt" "$staging/requirements.txt"
tar --exclude='__pycache__' --exclude='*.pyc' -cf - -C "$REPO_ROOT" normalizer | tar -xf - -C "$staging"
git -C "$FAST_GPU_ASR_SOURCE" archive --format=tar.gz -o "$staging/fast-gpu-asr.tar.gz" "$FAST_GPU_ASR_COMMIT"
echo "$FAST_GPU_ASR_COMMIT" > "$staging/FAST_GPU_ASR_COMMIT"

"$PYTHON" - "$SPACE" "$staging" <<'PY'
import os
import sys

from huggingface_hub import HfApi

space, folder = sys.argv[1:]
api = HfApi()
api.create_repo(space, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
api.upload_folder(
    repo_id=space,
    repo_type="space",
    folder_path=folder,
    delete_patterns=["normalizer/**"],
    commit_message=(
        f"open_asr_leaderboard {os.environ['LEADERBOARD_COMMIT']}, "
        f"fast-gpu-asr {os.environ['FAST_GPU_ASR_COMMIT']}"
    ),
)
print(f"Pushed https://huggingface.co/spaces/{space}; wait for its build to succeed before submitting jobs.")
PY
