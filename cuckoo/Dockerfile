FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV CUCKOO_REPO_DIR=/app/whisper-large-v3-cuckoo
ENV PYTHONPATH=/app:/app/whisper-large-v3-cuckoo

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    cmake \
    g++ \
    git \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

WORKDIR /app

# Build Whisper-Large-v3 Cuckoo pure CUDA C++17 batched shared library (sm_75..sm_90 incl. T4, L4, A100, H100/H200)
# Pinned to immutable v1.4.0 release commit SHA
ARG CUCKOO_WHISPER_SHA=cab12abf32da6c97d46120fa3c5dcd12f771c0fa
RUN mkdir -p /app/whisper-large-v3-cuckoo \
    && git -C /app/whisper-large-v3-cuckoo init \
    && git -C /app/whisper-large-v3-cuckoo remote add origin https://github.com/Nondual-Observer/whisper-large-v3-cuckoo.git \
    && git -C /app/whisper-large-v3-cuckoo fetch --depth 1 origin "${CUCKOO_WHISPER_SHA}" \
    && git -C /app/whisper-large-v3-cuckoo checkout --detach FETCH_HEAD \
    && cmake -S /app/whisper-large-v3-cuckoo -B /app/whisper-large-v3-cuckoo/build \
       -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90" \
    && cmake --build /app/whisper-large-v3-cuckoo/build --parallel

# Lightweight Open ASR Leaderboard evaluation dependencies (zero PyTorch required for native CUDA C++17)
RUN pip install --no-cache-dir \
    "numpy>=1.26" \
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
    "tqdm" \
    "tiktoken"

COPY normalizer /app/normalizer
COPY cuckoo/run_eval.py /app/run_eval.py

ENTRYPOINT ["bash"]
EXPOSE 7860
CMD ["-c", "python3 -m http.server 7860"]
