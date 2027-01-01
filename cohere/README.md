# Cohere ASR (fast-gpu-asr)

Evaluates the Cohere ASR 0.5B and 2B checkpoints with
[fast-gpu-asr](https://github.com/SoundsGoodAI/fast-gpu-asr/pull/2): TensorRT encoders
and batched greedy decoding on the GPU.

| File | Purpose |
|---|---|
| `config.sh` | Model repositories and revisions, the pinned fast-gpu-asr commit, the image, batch sizes, transcript modes and dataset lists. |
| `run_eval.py` | Evaluates one model on one dataset and writes the manifest and a metadata sidecar. |
| `submit_jobs.sh` | Runs the evaluation as HF Jobs and scores the results. |
| `summarize_results.py` | Prints the leaderboard WER/RTFx summaries, with VoiceCodeBench WER/CTEM reported separately. |

The jobs run in the pinned container image
[`hf-audio/open-asr-leaderboard-cohere`](https://huggingface.co/containers/hf-audio/open-asr-leaderboard-cohere)
(`IMAGE` overrides it), which bundles fast-gpu-asr at the commit pinned in `config.sh` and compiles its TensorRT plugins at
build time; the TensorRT engines are built on the job's GPU on first use.

## Models

| Label | Checkpoint | Precision | Parameters |
|---|---|---|---|
| `0.5b` | `MODEL_ID_05B` @ `MODEL_REVISION_05B` | BF16 decoder, FP8-linear encoder | 0.46B |
| `2b` | `MODEL_ID_2B` @ `MODEL_REVISION_2B` | BF16 decoder, FP8-linear encoder | 2.15B |
| `thisthat-1226` (opt-in) | [ThisThat VDM Nano 1226](https://huggingface.co/createpjf/ThisThat-VDM-Nano-1226/tree/9513991a2d637d4a7ca26eb04a0556a3dd83a36a) | BF16 | 0.46B |

The repositories and revisions are set in [config.sh](config.sh). Results are
reported under the repository name. The two default models use the activation
scales shipped with the checkpoint (`fp8_scales.safetensors`), which keep each
Conformer layer's `pointwise_conv2` in BF16; `USE_FP8=0` runs BF16 throughout.

Decoding is greedy with the same settings on every dataset. The prompt language
is `auto` (the model detects it); `MODEL_LANGUAGE=<code>` forces a language.
References are always normalized with the dataset's language. The transcript
mode is `verbatim` except for SPGISpeech, which uses `clean`.

For ThisThat English short-form, the launcher fixes the language to `en` and uses
BF16 throughout. The pinned root checkpoint has no FP8 scales. On an engine cache
miss the runner strips the `model.` prefix in a temporary copy for fast-gpu-asr.
The MLX and Core ML variants are unused. Warmup uses seeded synthetic audio of
2, 5, 10, 20 and 35 seconds. Keep local runner and normalizer injection enabled.

## HF Jobs

**[HF Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) are paid.** You need
`HF_TOKEN` (a write token) with write access to `RESULTS_BUCKET` (a private one is created with
`hf buckets create <org>/<bucket> --private`) and pre-paid Jobs credits in the namespace that is
billed (`ORG_NAME`, else your account). The launcher's environment is
`pip install -r requirements/requirements_jobs.txt` (the `hf` CLI with Jobs and buckets, and the
scoring dependencies).

```bash
HF_TOKEN=hf_... bash cohere/submit_jobs.sh
```

To evaluate only ThisThat on the seven public English splits and VoiceCodeBench
with the default CTEM judge, export `HF_TOKEN` and `RESULTS_BUCKET` and run

```bash
MODELS=thisthat-1226 bash cohere/submit_jobs.sh
```

To also evaluate URGENT24 Clean in the same job, use the following selection.
The clean split is reported separately from the seven-set mean.

```bash
MODELS=thisthat-1226 SUITES=short \
  ONLY_DATASETS="ami_cleaned gigaspeech_cleaned voxpopuli_cleaned_aa earnings22_cleaned_aa_chunked spgispeech urgent2024 urgent2024_clean monsoon_en_in voice-code-bench" \
  bash cohere/submit_jobs.sh
```

One H200 job per model evaluates every selected dataset, the models in parallel. Each dataset's
manifest, metadata and log are copied to `hf://buckets/<RESULTS_BUCKET>/<model>/`. Afterwards the
launcher downloads this run's results to `cohere/results/<RUN_ID>/<label>/results/`, prints the
summaries and grades VoiceCodeBench CTEM with one more H200 job per model (see
`scripts/submit_utils.sh`); the CTEM report is written beside the manifest in the bucket and the
WER/CTEM summary to `nemo_asr/results/voice_code_bench/<model>/`. Job output is in
`cohere/results/<RUN_ID>/<label>/job.log`. On H200 a job takes about 15 / 20 minutes (0.5B / 2B)
for `public`, 12 / 18 for `multilingual` and 45 / 55 for `longform`, including the TensorRT engine
build; each CTEM grading job takes about 13 minutes.

- `SUITES=short,multilingual,longform` selects the English short-form,
  multilingual and long-form suites (default `public`: the shared English splits, including both URGENT variants,
  VoiceCodeBench and Voice Arena Entity). The multilingual suite is FLEURS / MCV / MLS in de, fr, it, es,
  pt and nl plus FLEURS and AISHELL-1 in zh (scored with CER). Each leaderboard
  has its own bucket, so submit one suite per run:
  `SUITES=multilingual RESULTS_BUCKET=hf-audio/asr_leaderboard_multilingual` and
  `SUITES=longform RESULTS_BUCKET=hf-audio/asr_leaderboard_longform`. Runs with
  different buckets can run at the same time; runs that share a bucket must not
  overlap, since a run collects every file uploaded to its model folders after it
  started.
- `ONLY_DATASETS="ami_cleaned voice-code-bench"` selects datasets by name or
  repository name; `MODELS=2b` selects a model.
- `RESULTS_BUCKET` (default `hf-audio/asr_leaderboard_h200`), `FLAVOR` (default
  `h200`), `TIMEOUT` (default `8h`) and `ORG_NAME` control the jobs.
- `run_eval.py` and `normalizer/` are injected from the local checkout by default;
  `USE_LOCAL_SCRIPT=0` / `USE_LOCAL_NORMALIZER=0` use the image's copies. A job
  fails if the image was built from a different fast-gpu-asr commit.

## Results

Each `MODEL_..._DATASET_...jsonl` manifest has the raw `text` and `pred_text`, and
its `.metadata.json` sidecar records the GPU, parameter count, batch sizes,
precision, model revision, fast-gpu-asr commit, audio and inference seconds, WER
and RTFx. Warm-up runs five untimed calls before the timed pass. Family WER is
the unweighted mean of the per-dataset WERs and RTFx is total audio duration over
total inference time, as in `normalizer/eval_utils.py`. CTEM is never averaged
with WER.
