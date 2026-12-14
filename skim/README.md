# Milk Labs Skim 0.5

## Try a single recording

Try the [browser demo](https://huggingface.co/spaces/milk-labs/skim) or run [Skim 0.5.2](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano) on a CPU with Python 3.12. The Python demo includes a synthetic recording. It downloads about 293 MB of model data on first use and prints a transcript with word timestamps. No Hugging Face account or Jobs setup is required.

```bash
python -m pip install "https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/resolve/v0.5.2/releases/milk_asr-0.5.2-py3-none-any.whl#sha256=6242738763a37f3b576ed17b3b1c20de2318021b50792e8e4c6314275a73a250"
milk-asr --demo
```

For local audio, use `milk-asr recording.wav`. The [model card](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano#transformers-pipeline) also covers the custom Transformers pipeline and CPU-only installation.

The [local package](https://github.com/milk-labs-ai/skim/tree/v0.5.2) is for individual recordings. The evaluation below stays pinned to the original 0.5 runner. The demo uses the same packed weights and decoding rule. The benchmark excludes word alignment and measures duration-sorted batches.

## Reproduce the run

This wrapper evaluates the English short-form model [Skim 0.5](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/tree/f860f2ea60257aa0683044a9f89afa240162fa10) using Hugging Face Jobs. The checkpoint uses a custom reversible container. The wrapper verifies the pinned SHA-256 manifest and its files before importing Python code from the snapshot. Review that code before running it. The job needs read access to the model and a writable results bucket. Keep the raw benchmark outputs private.

Run the commands below from the leaderboard repository root in Bash with a fresh Python 3.12 environment. The client requirements include the HF CLI, scorer dependencies and the HTTP client for VoiceCodeBench grading. Supply HF_TOKEN through the environment. The token needs Jobs access and permission to write to the specified results bucket. Use a fresh bucket for each run. The public datasets and model need to be readable.

```bash
python -m pip install -r skim/requirements-client.txt
export RESULTS_BUCKET=YOUR_ACCOUNT/YOUR_BUCKET
DRY_RUN=1 bash skim/submit_jobs.sh
```

The dry run lists the selected datasets, batch sizes and modes without launching jobs or testing credentials.

The following commands incur GPU charges. Run the first for a single split or the second for all nine plus VoiceCodeBench grading. The script invokes one H200 job at a time. Timeouts are per job. There is no shared budget limit on manual reruns.

```bash
ONLY_DATASETS=voxpopuli_cleaned_aa bash skim/submit_jobs.sh
bash skim/submit_jobs.sh
```

To launch from the leaderboard's existing Transformers Space, set `SPACE=hf-audio/open-asr-leaderboard-transformers` before the command. For example, the following runs one paid job.

```bash
SPACE=hf-audio/open-asr-leaderboard-transformers ONLY_DATASETS=voxpopuli_cleaned_aa bash skim/submit_jobs.sh
```

The default runtime is the measured PyTorch 2.11.0 CUDA 12.8 container with the local adapter and leaderboard normalizer injected by the shared helpers. To use a prebuilt Skim Docker Space instead, set SPACE to its owner/name. The default path avoids relying on a mutable Space image. Use the same leaderboard checkout for both runner injection and scoring.

For VoiceCodeBench, the standard helpers launch the pinned BF16 Qwen verifier using vLLM. Set VCB_SCORING=0 to defer that job. See [the protocol](../voice_code_bench.md). The entity metric is a separate evaluation of generated transcripts. The judge never participates in ASR inference.

## Method

- English only. One frozen R2a backbone, no adapter or teacher. Greedy decoding followed by four-beam decoding for an empty result or mean log probability at or below −0.08. The second result replaces the first on that recording. Both passes have a limit of 448 new tokens per processor chunk. No sampling, prompt hints or vocabulary lists.
- Verbatim except SPGISpeech, which uses clean transcription. The processor splits longer recordings, including VoiceCodeBench. The runner groups chunk predictions by input and makes one routing decision per recording.
- The official data utilities load audio references and write the raw manifests. SoundFile decodes audio, channels are averaged and soxr resamples to 16 kHz. Normalized empty references are excluded using the leaderboard filter. VoiceCodeBench retains all 300 rows. Earnings22 predictions are merged into calls by the scorer.
- Duration sorting within blocks of 2,000 original input rows reduces padding. Model loading and synthetic warmup are outside timing. The synchronized wall clock covers the processor, encoder, decoding, gating, any second pass and transcript conversion. File I/O, resampling, sorting, scoring and optional word alignment are excluded. Each input receives an equal share of its batch time. Saved rows return to source order.
- BF16 on H200, cached dense weight reconstructions and PyTorch SDPA with the cuDNN attention backend disabled. The reported parameter count uses the tied dense architecture before packing, including its alignment network. Quantization reduces bytes on disk. It does not imply four-bit matrix multiplication.
- Report the arithmetic mean of seven WER values and pooled audio seconds divided by pooled inference seconds. URGENT24 Clean and VoiceCodeBench are reported separately.

## Batch profiles

Use PROFILE=standard or PROFILE=wide to select a complete run. The two profiles share the 16-recording VoiceCodeBench and 128-recording URGENT24 Clean settings, each with up to 48 recordings per beam-search call. For the seven core splits, the standard profile uses batches of 96–192 with beam sub-batches of 48. The wide profile uses batches of 341–768 with beam sub-batches of 160. Both use four beams. The recorded jobs warmed the model once per worker with independent synthetic audio. The reproduction script starts a fresh worker per split. Dithering, padding, batching and hardware can change outputs and timing.
