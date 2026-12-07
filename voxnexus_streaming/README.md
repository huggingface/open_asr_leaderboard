# VoxNexus English 24M — Streaming

This configuration evaluates VoxNexus-ASR-en-24M-v1 using cached streaming FP32 ONNX with 0.96-second audio chunks.
The combined submission includes [offline](../voxnexus/README.md) and
[0.96-second streaming](../voxnexus_streaming/README.md) as separate entries.
Both use modified beam search with 4 active paths and blank penalty 0,
without an external language model or ensemble.

- Model: [VoxNexus-ASR-en-24M-v1](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1).
- Revision: `3cba5130733e322232590b03c31762eb635064a8`.
- Architecture: Zipformer2 encoder and RNN-T decoder; English only.
- Parameters: 24.3M total, 23.5M for inference.
- [Model license](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1/blob/main/LICENSE): VoxNexus ASR Community License 1.0, with auto-approved access gating.
- Evaluation code: Apache-2.0. Training data details are not publicly disclosed.

## Results

| Metric | Result |
|---|---:|
| Default 7-split macro WER | 9.00% |
| Default 7-split pooled RTFx | 156.21 |
| VoiceCodeBench WER | 8.79% |
| VoiceCodeBench RTFx | 145.06 |
| VoiceCodeBench CTEM (BF16 judge) | 70.04% (1038/1482) |

All nine public test splits are covered: 71,184 prepared rows, 101 official
filtered rows, and 0 errors. VoiceCodeBench contains 300 recordings. VoiceCodeBench
and URGENT2024-Clean are reported separately from the default seven-split average.
The [summaries](summaries/) directory contains the official-format tables and
VoiceCodeBench results, including per-entity-type and per-recording scores.

## Configuration

The cached `OnlineRecognizer` receives 15,360 samples per chunk at 16 kHz (0.96s)
and uses 1.5s final tail padding. Its encoder uses 48 output frames per step and
192 left-context frames at the highest-rate encoder stack (C48/L192). The graph
input has 109 feature frames and advances 96 frames per step. Requested batch
size is 256; final batches and native-ready subsets may be smaller. One inference
thread and one warmup batch are used. Warmup uses 3.2 seconds of synthetic
silence, independent of the test data, and is excluded from RTFx timing.

`protocol.json` pins the model, datasets, official evaluation sources, and runtime
files. The official loader, normalizer, scorer, and BF16 judge are unmodified.
The reported runs use batch 256 (an upper bound for offline subgroups); this is
not a claim that 256 is the maximum H200 batch size.

## Reproduction

Run these commands from the repository root. The two configurations share the
Dockerfile and launcher tools in `voxnexus/`; keep both directories in the checkout.
Use Python 3.12+ with `python` and `python3` in the same environment.

```bash
python3 -m pip install -r voxnexus/requirements.txt
hf auth login
bash voxnexus_streaming/submit_jobs.sh --dry-run
```

The public [HF evaluation Space](https://huggingface.co/spaces/voxnexusai/open-asr-leaderboard-voxnexus-en-eval) hosts the shared Docker build and both evaluation configurations. Its CPU app
only serves configuration files; evaluations run as separate H200 Jobs. The
launcher defaults to `hf.co/spaces/voxnexusai/open-asr-leaderboard-voxnexus-en-eval:latest`.
Both modes use the same dependency image; the launcher supplies the selected
mode's pinned protocol and runtime to the Job.

Accept the model terms using the account that will run the evaluation. For an
immutable image reference, pull the public Space image and capture its digest:

```bash
export SPACE_IMAGE=registry.hf.space/voxnexusai-open-asr-leaderboard-voxnexus-en-eval:latest
docker pull "$SPACE_IMAGE"
export VOXNEXUS_IMAGE="$(docker inspect --format='{{index .RepoDigests 0}}' "$SPACE_IMAGE")"
export ORG_NAME=YOUR_ORG
export RESULTS_BUCKET=YOUR_ORG/YOUR_BUCKET
export HF_TOKEN
bash voxnexus_streaming/submit_jobs.sh
```

The final command runs H200 inference, produces the official score tables, and
grades VoiceCodeBench with the BF16 judge. The results Bucket must already exist
and be writable. `--dry-run` checks the local payload; `--dry-run --check-online`
also checks Hub access metadata. Reuse the same run directory to observe a saved
Job instead of submitting another one. For an uncertain submission, inspect the
saved intent and reconcile the Job ID before resuming.

Alternatively, build the same image with `docker build -t YOUR_IMAGE voxnexus`,
push it to your registry, and set `VOXNEXUS_IMAGE` to its immutable digest.

Organization: [X](https://x.com/VoxNexusAI) · [LinkedIn](https://www.linkedin.com/company/voxnexus-ai/posts/).
