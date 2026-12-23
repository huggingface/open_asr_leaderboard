FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV CUCKOO_SDK_DIR=/opt/cuckoo
ENV CUCKOO_LIB_PATH=/opt/cuckoo/lib/libsph_shared.so
ENV PYTHONPATH=/app:/opt/cuckoo/python

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    curl \
    ca-certificates \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

WORKDIR /app

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# Install prebuilt closed-binary Cuckoo Runtime v0.1.0 CUDA 12.6 SDK (sm_75;80;86;89;90 — T4, A100, L4, H100/H200)
# Zero C++/CUDA sources, zero nvcc/cmake required at container build time.
# License: Cuckoo Non-Commercial Research License v1.0 ("No patent license is granted for commercial use.")
ARG CUCKOO_SDK_URL=https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v0.1.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz
ARG CUCKOO_SDK_SHA256=60e749d98e40d4e92323285586f89a0823211655cdfc4cdbb1ab53be9bbc0fc1
RUN mkdir -p /opt/cuckoo \
    && curl -fsSL "${CUCKOO_SDK_URL}" -o /tmp/cuckoo-sdk.tar.gz \
    && echo "${CUCKOO_SDK_SHA256}  /tmp/cuckoo-sdk.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/cuckoo-sdk.tar.gz --strip-components=1 -C /opt/cuckoo \
    && rm -f /tmp/cuckoo-sdk.tar.gz \
    && test -f /opt/cuckoo/lib/libsph_shared.so \
    && test -f /opt/cuckoo/python/cuckoo_engine.py \
    && python3 -B -O /opt/cuckoo/python/cuckoo_engine.py --verify-abi-headers /opt/cuckoo/include/sph/sph_format.h

# Lightweight Open ASR Leaderboard evaluation dependencies (zero PyTorch required)
RUN pip install --no-cache-dir \
    "numpy>=1.26" \
    "scipy>=1.11" \
    "huggingface_hub>=0.26" \
    "datasets==3.6.0" \
    "evaluate>=0.4" \
    "soundfile" \
    "librosa" \
    "jiwer" \
    "num2words" \
    "kaldialign" \
    "voi_oiwer" \
    "opencc==1.4.2" \
    "wetext==0.1.8" \
    "regex" \
    "jsonschema" \
    "tqdm"

COPY normalizer /app/normalizer
COPY cuckoo_cohere/run_eval.py /app/run_eval.py

ENTRYPOINT ["bash"]
EXPOSE 7860
CMD ["-c", "python3 -m http.server 7860"]
