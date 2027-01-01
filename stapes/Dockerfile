# Build the Dutch decoder separately so the evaluation image needs no compiler.
FROM python:3.12-slim-bookworm AS decoder
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates zlib1g-dev libbz2-dev liblzma-dev
RUN pip install --no-deps --target=/decoder \
        "kenlm @ https://github.com/kpu/kenlm/archive/38cf695980384b4981b6db552cbd616d79a75855.zip" \
        pyctcdecode==0.5.0 pygtrie==2.5.0 hypothesis==6.135.4 sortedcontainers==2.4.0 attrs==25.3.0

# submit_jobs_ml.sh injects the runner and shared normalizer from the checkout.
FROM cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222
COPY --from=decoder /decoder/ /usr/local/lib/python3.12/dist-packages/
