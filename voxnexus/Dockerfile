FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04@sha256:17e2934e1fa96152b14f78078bfbafd0f00f391df995dc6c641a720fce1202bb

# Ubuntu's archive endpoints use their standard HTTP APT transport. APT still
# verifies signed Release metadata and package hashes; do not disable checks.
ARG UBUNTU_MIRROR=http://archive.ubuntu.com/ubuntu
ARG UBUNTU_SECURITY_MIRROR=http://security.ubuntu.com/ubuntu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 HF_HOME=/tmp/hf-cache \
    PYTHONPATH=/app OMP_NUM_THREADS=1

RUN sed -i -E \
       -e "s#https?://archive\.ubuntu\.com/ubuntu#${UBUNTU_MIRROR}#g" \
       -e "s#https?://security\.ubuntu\.com/ubuntu#${UBUNTU_SECURITY_MIRROR}#g" \
       /etc/apt/sources.list \
    && apt-get -o Acquire::ForceIPv4=true -o Acquire::Retries=3 -o APT::Update::Error-Mode=any update \
    && apt-get install -y --no-install-recommends \
       ca-certificates ffmpeg git libasound2 libgomp1 python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Torch is CPU-only: audio decoding needs it; ASR acceleration is in Sherpa's
# bundled CUDA ONNX Runtime. Do not install a separate CPU sherpa-onnx wheel.
RUN python3 -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0' \
    && python3 -m pip install \
       'torchcodec==0.7.0' 'datasets==4.3.0' 'huggingface-hub==1.25.0' \
       'numpy==2.2.6' 'onnx==1.20.0' 'num2words==0.5.14' \
       'kaldialign==0.12.0' 'opencc==1.4.2' 'wetext==0.1.8' 'regex==2026.9.29' \
    && python3 -m pip install \
       --find-links https://k2-fsa.github.io/sherpa/onnx/cuda.html \
       'sherpa-onnx==2.0.3+cuda12.cudnn9.onnxruntime1.28.2'

# Preserve the official loader, normalizer and scorer without local edits.
RUN git init -q /tmp/leaderboard \
    && git -C /tmp/leaderboard fetch --depth=1 \
       https://github.com/huggingface/open_asr_leaderboard.git cea6c491699709041dcc16da057133857c439ff9 \
    && git -C /tmp/leaderboard checkout --detach FETCH_HEAD \
    && mkdir -p /app /opt/space \
    && cp -r /tmp/leaderboard/normalizer /app/normalizer \
    && cp /tmp/leaderboard/LICENSE /app/normalizer-LICENSE \
    && git -C /tmp/leaderboard rev-parse HEAD > /app/normalizer-commit.txt \
    && rm -rf /tmp/leaderboard

WORKDIR /app
COPY runtime/long_and_vox/run_eval.py /app/run_eval.py
COPY runtime/long_and_vox/batch_geometry.py /app/batch_geometry.py
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app \
    && apt-get -o Acquire::Retries=3 update \
    && apt-get install -y --no-install-recommends libpython3.10 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -c 'import torch,torchcodec,datasets,onnx,sherpa_onnx; from normalizer import data_utils'
USER appuser
EXPOSE 7860
CMD ["python3", "-m", "http.server", "7860", "--bind", "0.0.0.0", "--directory", "/app"]
