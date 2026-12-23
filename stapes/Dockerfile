# Image for the Stapes evaluation (d3xvn/stapes-nl), to be built into the Hugging Face Space that
# submit_jobs_ml.sh runs (SPACE, hf-audio/open-asr-leaderboard-stapes by default) with run_eval_ml.py and
# stapes_runtime.py next to it.
# The network runs in PyTorch on the GPU; the KenLM beam search (pyctcdecode) runs on CPU across processes.
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates libsndfile1 zlib1g-dev libbz2-dev liblzma-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# datasets 3.6 decodes audio with soundfile, so no torchcodec or FFmpeg is needed.
RUN pip install \
        "huggingface_hub[cli]==2.8.0" datasets==3.6.0 evaluate==0.4.6 jiwer==4.0.0 regex num2words==0.5.14 tqdm \
        librosa==0.11.0 soundfile==0.14.0 safetensors==0.8.0 \
        kaldialign==0.12.0 opencc==1.4.2 wetext==0.1.8 voi_oiwer \
        "kenlm @ https://github.com/kpu/kenlm/archive/38cf695980384b4981b6db552cbd616d79a75855.zip"
# pyctcdecode declares numpy<2 but runs fine on numpy 2, which pyarrow needs.
RUN pip install --no-deps pyctcdecode==0.5.0 && pip install "pygtrie>=2.1,<3" "hypothesis>=6.14,<7" "numpy>=2,<2.3"

WORKDIR /app
COPY . /app

# Keep-alive CMD so the Space stays healthy; HF Jobs and `docker run` override it.
ENTRYPOINT ["bash"]
EXPOSE 7860
CMD ["-c", "python3 -m http.server 7860"]
