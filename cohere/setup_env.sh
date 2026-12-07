#!/usr/bin/env bash
# Build an isolated Python 3.12 environment with fast-gpu-asr at FAST_GPU_ASR_COMMIT.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/config.sh"

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
# Only the NVIDIA driver libraries as mounted in GPU container images: an inherited
# LD_LIBRARY_PATH (e.g. an image's own torch) would shadow the environment's libraries.
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
command -v uv >/dev/null || { echo "uv installer completed but uv is not on PATH." >&2; exit 2; }
fetch_fast_gpu_asr
git -C "$FAST_GPU_ASR_SOURCE" checkout --detach "$FAST_GPU_ASR_COMMIT"

mkdir -p "$OASR_ROOT/tmp"
export TMPDIR="$OASR_ROOT/tmp"
cd "$FAST_GPU_ASR_SOURCE"
uv sync --frozen --extra benchmark
uv pip install --python .venv/bin/python -r "$REPO_ROOT/requirements/requirements_jobs.txt" librosa soundfile
uv pip install --python .venv/bin/python -e .
# The plugin build needs the TensorRT C++ headers matching the installed wheel.
TRT_VERSION=$(uv run --frozen python -c 'from importlib.metadata import version; print(version("tensorrt-cu13"))')
TRT_REL=$(echo "$TRT_VERSION" | cut -d. -f1-2)
TRT_HEADERS="$OASR_ROOT/trt-headers-$TRT_REL"
if [[ ! -f "$TRT_HEADERS/NvInfer.h" ]]; then
    mkdir -p "$TRT_HEADERS"
    curl -fsSL "https://codeload.github.com/NVIDIA/TensorRT/tar.gz/refs/tags/v$TRT_REL" \
        -o "$OASR_ROOT/tmp/tensorrt-$TRT_REL.tar.gz"
    tar -xzf "$OASR_ROOT/tmp/tensorrt-$TRT_REL.tar.gz" -C "$TRT_HEADERS" \
        --strip-components=2 "TensorRT-$TRT_REL/include"
fi
CPLUS_INCLUDE_PATH="$TRT_HEADERS" uv run --frozen python -m fast_gpu_asr.tensorrt_plugins.build
printf 'Environment ready. Use PYTHON=%s\n' "$FAST_GPU_ASR_SOURCE/.venv/bin/python"
