# Corvo and Corvo Mini

Run the ten English short-form datasets on HF Jobs with the existing
`cr.hf.co/hf-audio/open-asr-leaderboard-transformers:20261222` image. The launcher
ships the local adapter and normalizer and installs pinned dependencies in a
Python 3.12 environment with `uv`.

## Preview and run

From the leaderboard root, activate a Python 3.12 environment for the HF CLI
and local scoring. Preview each model without starting a job.

```bash
python -m pip install huggingface-hub==2.9.0 datasets==5.2.0 num2words==0.5.14 regex==2026.12.32 kaldialign==0.12.0 rapidfuzz==3.14.7
DRY_RUN=1 bash corvo/submit_jobs.sh --model_id argonrobotics-ai/corvo
DRY_RUN=1 bash corvo/submit_jobs.sh --model_id argonrobotics-ai/corvo-mini
```

For live H200 jobs, set `HF_TOKEN` in the environment and `RESULTS_BUCKET` to a
writable Hub bucket ID such as `your-org/your-bucket`. Live submission is the
default. Each command selects its own pinned revision. An explicit `--revision`
must be a full commit SHA and pass the same file integrity checks.

```bash
bash corvo/submit_jobs.sh --model_id argonrobotics-ai/corvo
bash corvo/submit_jobs.sh --model_id argonrobotics-ai/corvo-mini
```

Use `ONLY_DATASETS` for a space-separated subset. The launcher fetches this
run's raw manifests, calls `normalizer.eval_utils.score_results`, reports
Voice Arena Entity accuracy, and runs the official [VoiceCodeBench](../voice_code_bench.md)
CTEM grader when those datasets are included.

## Checkpoints

| Model | Hub revision | Parameters | model.bin (bytes) | gate.bin (bytes) |
|---|---|---:|---:|---:|
| [Corvo](https://huggingface.co/argonrobotics-ai/corvo) | `df075ab1317789011d03018ccc716f9d6badcdcb` | 2,122,551,808 | 948,529,299 | 248,848 |
| [Corvo Mini](https://huggingface.co/argonrobotics-ai/corvo-mini) | `b7b2753b9befd6e027eb07cc44bcec2a067ba538` | 437,784,576 | 98,225,156 | 248,848 |

The adapter verifies the recognition module before importing it. The reader
checks the SHA-256 digest of the release manifest and verifies the files
before loading the weights. The optional speech gate is disabled.

## Decoding and timing

Both models use FP16, greedy decoding, zero dither and up to 256 new tokens per
window. The prompt selects clean English on SPGISpeech and verbatim English on
the other nine datasets. Recordings longer than 35 seconds use consecutive
30-second windows. The reader joins the decoded windows in order.

Synthetic warmup uses batches of 4, 32 and 8 clips of 2, 6 and 35 seconds,
respectively. Timing covers windowing, feature extraction, synchronized
inference and text assembly. Audio decoding, resampling, warmup and scoring
are excluded.

H200 batch limits are configurable. To reproduce the batch limits used on
an A100-SXM4-40GB, set the following environment variables for the selected model.

| Variable | Corvo | Corvo Mini |
|---|---:|---:|
| `DEFAULT_BATCH_SIZE` | 64 | 128 |
| `BATCH_SIZE_earnings22_cleaned_aa_chunked` | 32 | 64 |
| `BATCH_SIZE_voice_code_bench` | 12 | 24 |
