FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV CUCKOO_REPO_DIR=/app/cohere-transcribe-2-cuckoo
ENV PYTHONPATH=/app:/app/cohere-transcribe-2-cuckoo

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

# Build Cohere Transcribe 2.0 Cuckoo native CUDA C++17 batched shared library (sm_75..sm_90 incl. T4, L4, A100, H100/H200)
# Pinned to immutable v1.1.0 release commit SHA
ARG CUCKOO_COHERE_SHA=c119a393cf468ae729aa8956c649e0b060c45391
RUN mkdir -p /app/cohere-transcribe-2-cuckoo \
    && git -C /app/cohere-transcribe-2-cuckoo init \
    && git -C /app/cohere-transcribe-2-cuckoo remote add origin https://github.com/Nondual-Observer/cohere-transcribe-2-cuckoo.git \
    && git -C /app/cohere-transcribe-2-cuckoo fetch --depth 1 origin "${CUCKOO_COHERE_SHA}" \
    && git -C /app/cohere-transcribe-2-cuckoo checkout --detach FETCH_HEAD \
    && cmake -S /app/cohere-transcribe-2-cuckoo -B /app/cohere-transcribe-2-cuckoo/build \
       -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90" \
    && cmake --build /app/cohere-transcribe-2-cuckoo/build --parallel

# Lightweight Open ASR Leaderboard evaluation dependencies (zero PyTorch required for native CUDA C++17)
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
