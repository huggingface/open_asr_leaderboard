FROM nvidia/cuda:13.3.1-base-ubuntu24.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    g++ \
    python3 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /usr/local/bin/uv

ENV PATH=/opt/venv/bin:${PATH} \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

# fast-gpu-asr at the pinned commit, bundled into the Space by push_space.sh.
WORKDIR /opt/fast-gpu-asr
COPY fast-gpu-asr.tar.gz /opt/
RUN tar -xzf /opt/fast-gpu-asr.tar.gz && rm /opt/fast-gpu-asr.tar.gz \
    && uv sync --frozen --extra benchmark
COPY requirements.txt /opt/
RUN uv pip install --python /opt/venv/bin/python -r /opt/requirements.txt librosa soundfile

# Compile the TensorRT plugins against the headers matching the installed TensorRT wheel.
# Engines are GPU-specific and are built on the job's GPU on first use.
RUN TRT_REL=$(python -c 'from importlib.metadata import version; print(".".join(version("tensorrt-cu13").split(".")[:2]))') \
    && mkdir -p /opt/trt-headers \
    && curl -fsSL "https://codeload.github.com/NVIDIA/TensorRT/tar.gz/refs/tags/v${TRT_REL}" \
        | tar -xzf - -C /opt/trt-headers --strip-components=2 "TensorRT-${TRT_REL}/include" \
    && CPLUS_INCLUDE_PATH=/opt/trt-headers python -m fast_gpu_asr.tensorrt_plugins.build \
    && rm -rf /opt/trt-headers

WORKDIR /app
COPY FAST_GPU_ASR_COMMIT run_eval.py ./
COPY normalizer/ ./normalizer/
RUN python run_eval.py --help

EXPOSE 7860
CMD ["python", "-m", "http.server", "7860"]
