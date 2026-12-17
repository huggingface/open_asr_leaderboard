# Milk Labs Skim 0.5

## Try a single recording

Try the [browser demo](https://huggingface.co/spaces/milk-labs/skim) or run [Skim 0.5.3](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/tree/v0.5.3) on a CPU with Python 3.12. The Python demo includes a synthetic recording. It downloads about 293 MB of model data on first use and prints a transcript with word timestamps. No Hugging Face account or Jobs setup is required.

```bash
python -m pip install "https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/resolve/v0.5.3/releases/milk_asr-0.5.3-py3-none-any.whl#sha256=050e427fa449afd5f57c4e10bc4f64e69848e49be5287085c1b53cd9d25034ed"
milk-asr --demo
```

For local audio, use `milk-asr recording.wav`. The [model card](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano#transformers-pipeline) also covers the custom Transformers pipeline and CPU-only installation.

The leaderboard entry uses the **original Skim 0.5 decoder** and excludes word alignment. The 0.5.3 demo adds a repetition guard. Its [separate regression replay](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/blob/v0.5.3/REGRESSION.md) changed two AMI transcripts. All WER, speed and entity scores submitted here use the original decoder.

## Reproduce the run

This wrapper evaluates the English short-form model [Skim 0.5](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/tree/f860f2ea60257aa0683044a9f89afa240162fa10) using Hugging Face Jobs. The checkpoint uses a custom reversible container. The wrapper verifies the pinned SHA-256 manifest and its files before importing Python code from the snapshot. Review that code before running it. The job needs read access to the model and a writable results bucket. Keep the raw benchmark outputs private.

Run the commands below from the leaderboard repository root in Bash with a fresh Python 3.12 environment. The client requirements include the HF CLI, scorer dependencies and the HTTP client for VoiceCodeBench grading. Supply HF_TOKEN through the environment. The token needs Jobs access and permission to write to the specified results bucket. Use a fresh bucket for each run. The public datasets and model need to be readable.

```bash
python -m pip install -r skim/requirements-client.txt
DRY_RUN=1 bash skim/submit_jobs.sh
```

The dry run lists the image, selected datasets, batch sizes and modes without credentials or GPU charges. By default the launcher injects the local runner and leaderboard normalizer into the [official Transformers evaluation Space](https://huggingface.co/spaces/hf-audio/open-asr-leaderboard-transformers). An isolated Python 3.12 environment supplies PyTorch 2.11.0 with CUDA 12.8 and the [runner dependencies](requirements.txt).

The following commands incur GPU charges. Run the first for a single split or the second for all nine plus VoiceCodeBench grading. The script invokes one H200 job at a time. Timeouts are per job. There is no shared budget limit on manual reruns.

```bash
ONLY_DATASETS=voxpopuli_cleaned_aa RESULTS_BUCKET=owner/smoke bash skim/submit_jobs.sh
RESULTS_BUCKET=owner/bucket bash skim/submit_jobs.sh
```

To use the original measurement image, `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`, prefix either command with `SPACE=""`. Leave `SPACE` unset for the official image. Set `SPACE=owner/name` for a custom image with the dependencies already installed.

For VoiceCodeBench, the standard helpers launch the pinned BF16 Qwen verifier using vLLM. Set VCB_SCORING=0 to defer that job. See [the protocol](../voice_code_bench.md). The entity metric is a separate evaluation of generated transcripts. The judge never participates in ASR inference.

### Reading the output

For a full run, use the **Average** row in the **Short-form** table. The earlier **Composite Results** section includes URGENT24 Clean and VoiceCodeBench. The [submitted run](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/blob/v0.5.3/h200.csv) gives 5.24% WER and 1,065.72× RTFx across all nine datasets, and **5.0788% WER and 1,116.82× RTFx** across the seven core splits. A filtered run summarizes only the selected splits.

The [H200 run on the official Space](https://huggingface.co/jobs/themilkman216/6b23f87fecc075d8acb9841b) reproduced all 628 archived VoxPopuli transcripts exactly (284 errors in 17,781 words, 1.5972% WER). Seven recordings triggered beam search. The check ran at 539.36× RTFx. The submitted speed measurements come from the original run.

## Method

- English only. One frozen R2a backbone, no adapter or teacher. Greedy decoding followed by four-beam decoding for an empty result or mean log probability at or below −0.08. The second result replaces the first on that recording. Both passes have a limit of 448 new tokens per processor chunk. No sampling, prompt hints or vocabulary lists.
- Verbatim except SPGISpeech, which uses clean transcription. The processor splits longer recordings, including VoiceCodeBench. The runner groups chunk predictions by input and makes one routing decision per recording.
- The official data utilities load audio references and write the raw manifests. SoundFile decodes audio, channels are averaged and soxr resamples to 16 kHz. Normalized empty references are excluded using the leaderboard filter. VoiceCodeBench retains all 300 rows. Earnings22 predictions are merged into calls by the scorer.
- Duration sorting within blocks of 2,000 original input rows reduces padding. Model loading and synthetic warmup are outside timing. The synchronized wall clock covers the processor, encoder, decoding, gating, any second pass and transcript conversion. File I/O, resampling, sorting, scoring and optional word alignment are excluded. Each input receives an equal share of its batch time. Saved rows return to source order.
- BF16 on H200, cached dense weight reconstructions and PyTorch SDPA with the cuDNN attention backend disabled. The reported parameter count uses the tied dense architecture before packing, including its alignment network. Quantization reduces bytes on disk. It does not imply four-bit matrix multiplication.
- Report the arithmetic mean of seven WER values and pooled audio seconds divided by pooled inference seconds. URGENT24 Clean and VoiceCodeBench are reported separately.

## Batch profiles

Use PROFILE=standard or PROFILE=wide to select a complete run. The two profiles share the 16-recording VoiceCodeBench and 128-recording URGENT24 Clean settings, each with up to 48 recordings per beam-search call. For the seven core splits, the standard profile uses batches of 96–192 with beam sub-batches of 48. The wide profile uses batches of 341–768 with beam sub-batches of 160. Both use four beams. The recorded jobs warmed the model once per worker with independent synthetic audio. The reproduction script starts a fresh worker per split. Dithering, padding, batching and hardware can change outputs and timing.
