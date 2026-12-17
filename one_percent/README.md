# One Percent

Evaluate the English [One Percent checkpoint](https://huggingface.co/milk-labs/one-percent_cohere-transcribe-2.0/tree/5264c6ebb4b96401f6b918cfa4546b2a88e4648d) with Hugging Face Jobs. Only the packed SafeTensors option is needed for this run.

## Reproduce

From the leaderboard checkout, use Bash and a fresh Python 3.12 environment. Review the model code before running it. Preview the nine tasks without credentials or GPU charges.

```bash
python -m pip install -r one_percent/requirements-client.txt
DRY_RUN=1 bash one_percent/submit_jobs.sh
```

The launcher and runner pin Hub revision `5264c6ebb4b96401f6b918cfa4546b2a88e4648d`. Before importing any custom code, the runner verifies SHA-256 manifest `223796c2f573e5baab865f020840f705359589eac8450e7954338ac90f568881` and checks every required file.

The default image comes from the [official Transformers evaluation Space](https://huggingface.co/spaces/hf-audio/open-asr-leaderboard-transformers). The launcher injects this checkout’s runner and normalizer. It installs [the pinned dependencies](requirements.txt) in an isolated Python 3.12 environment to keep the Space’s system PyTorch extensions out of the run.

Both commands below incur H200 charges. Export `HF_TOKEN` with Jobs, dataset read and bucket write permissions. Use a fresh private bucket for each run. The first command runs only VoxPopuli (628 recordings). The second runs all nine splits in one ASR job, followed by the standard BF16 VoiceCodeBench grading job.

```bash
ONLY_DATASETS=voxpopuli_cleaned_aa RESULTS_BUCKET=owner/smoke bash one_percent/submit_jobs.sh
RESULTS_BUCKET=owner/bucket bash one_percent/submit_jobs.sh
```

To use the original measurement image, `ghcr.io/astral-sh/uv:python3.12-bookworm`, prefix either command with `SPACE=""`. Leave `SPACE` unset to use the official image.

### Reading the output

For a full run, use the **Average** row in the **Short-form** table. The earlier **Composite Results** section also counts URGENT24 Clean and VoiceCodeBench. On the submitted run this gives 4.58% WER and 942.99× RTFx. The leaderboard uses seven core splits, which give **4.3928% WER and 966.89× RTFx**. A filtered run summarizes only the selected splits.

### Verification

The [H200 run on the official Space](https://huggingface.co/jobs/themilkman216/6b23f8870b2303e8158fa062) reproduced all 628 archived VoxPopuli transcripts exactly (237 errors in 17,781 words, 1.3329% WER). It ran at 661.28× RTFx. All 630 chunks used greedy decoding. The [separate H200 format check](https://huggingface.co/jobs/themilkman216/6b22e60decc075d8acb61eac) exercised the MBR path and verified all 5,145 tensors for both downloads. The table below retains the original full-run timings.

## Protocol

- Use one checkpoint. Reconstruct the 664 NF4 matrices once in BF16 on the GPU. This trades inference memory for throughput. Keep the remaining model components at their saved precision.
- Set English and verbatim explicitly, with clean mode for SPGISpeech. The processor splits recordings at low-energy boundaries in windows of up to 35 seconds. Join the selected texts in order.
- Decode greedily, then sample 12 drafts at temperature 0.8 when there are at least four normalized words and mean token entropy reaches 0.24940256178379056. Use one vote per sample plus one for greedy. Minimize expected word error over normalized candidates and retain the selected raw string. The decoder reuses encoder states. Every generation has a 448-token cap. Seed 42 is reset per sampling call. Changes in batch composition or kernels may change sampled output.
- Warm up on four fixed batches of synthetic audio. Sort by duration within blocks of 2,000 input rows. In addition to per-split batch limits, cap a batch at an estimated 20,480 padded audio seconds. Sample up to 64 routed chunks per call, or 768 drafts.
- Time waveform processing from the prepared 16 kHz mono arrays, including feature extraction, all model passes, text decoding, voting and chunk joining. Synchronize CUDA on both sides of the timer. Exclude model loading and reconstruction, warmup, file decoding, resampling, sorting, results I/O and scoring. Word alignment is disabled.
- Use the repository’s English scorer, including compound merging and Earnings22 session assembly. Average WER equally across the seven core sets and pool audio and inference times over those same sets for RTFx. Report URGENT24 Clean and VoiceCodeBench separately.

## Private results

The results folder contains raw JSONL manifests in input order, aggregate metrics and compressed candidate files. Each candidate file is a gzip-compressed JSON array in manifest order. Each element contains one or more chunks with the greedy text, mean entropy, selected text (`original`) and a list of zero or twelve sampled strings. Set `SAVE_CANDIDATES=0` to omit this optional output. Keep the files and local downloads private.

For VoiceCodeBench the repository helpers also produce the entity-match report, judge cache and summary. The model receives no reference text, task context or hints about the dataset.

## Public H200 results

Across the seven core splits, One Percent scored **4.3928% mean WER** and **966.89× pooled RTFx**. WER is the arithmetic mean of the seven corpus error rates. RTFx is total audio duration divided by total timed inference. The last two rows are excluded from both measures.

VoiceCodeBench entity match (CTEM) was **87.85%** (1,302 of 1,482 entities on 300 recordings), graded with the leaderboard’s pinned BF16 Qwen3.8-27B judge.

| Split | WER (%) | RTFx |
| --- | ---: | ---: |
| AMI | 6.4859 | 498.87 |
| Earnings22 | 4.1764 | 650.55 |
| GigaSpeech | 7.1103 | 934.58 |
| SPGISpeech | 1.9959 | 1,126.53 |
| URGENT24 | 6.8860 | 478.15 |
| Monsoon | 2.7625 | 811.93 |
| VoxPopuli | 1.3329 | 550.50 |
| **Core** | **4.3928** | **966.89** |
| URGENT24 Clean (extra) | 3.8878 | 486.60 |
| VoiceCodeBench (extra) | 6.5874 | 692.92 |

We used [this revision of the scorer](https://github.com/huggingface/open_asr_leaderboard/tree/7696cace212dd1f0ae15122b43016a3df4370794). All splits used the same frozen weights and decoding policy. We ran the evaluation from a private stage before the public release. The public package renames the decoder module and the parameter-count attribute. The weight and decoder files are byte-identical to their evaluated counterparts. After an interruption, we evaluated the two remaining splits (SPGISpeech and Earnings22) and resumed entity grading from its saved cache. Replaying the recorded drafts reproduced all 71,628 chunk selections. The greedy first pass on the same seven core splits scored 4.4231% mean WER. MBR prevented 119 word errors in total.

These are public development results. We previously compared greedy decoding, the original MBR vote and an alternative vote on the seven core sets. We retained the original rule.
