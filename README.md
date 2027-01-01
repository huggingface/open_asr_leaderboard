# Open ASR Leaderboard

This repository contains the code for the Open ASR Leaderboard. The leaderboard is a Gradio Space that allows users to compare the accuracy of ASR models on a variety of datasets. The leaderboard is hosted at [hf-audio/open_asr_leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard).

# Datasets

The Open ASR Leaderboard evaluates models on a diverse set of publicly available ASR benchmarks hosted on the Hugging Face Hub. These datasets cover a wide range of domains, languages, and recording conditions to provide a fair and comprehensive comparison across models.

* **Main Test Sets (English, short-form):**
  The main benchmark datasets used for evaluation (short-form English) are available [here](https://huggingface.co/datasets/hf-audio/open-asr-leaderboard).

* **Chunked sets with session-level references:**
  [**Earnings22-Cleaned-AA-chunked**](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA-chunked) splits 6 earnings calls into 341 chunks, with one reference transcript per call in the parent [Earnings22-Cleaned-AA](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA) set. Models transcribe each chunk as usual; the scorer concatenates a call's chunk predictions before computing WER against the call-level reference. Run with `--dataset_path ArtificialAnalysis/Earnings22-Cleaned-AA-chunked --dataset earnings22_cleaned_aa_chunked --split test`.
  The French telephony sets are scored the same way: the `chunked` config of [**ESLO Telephony**](https://huggingface.co/datasets/BrunoHays/eslo-telephony-fr) (36 calls, 217 chunks) and of [**Accueil UBS**](https://huggingface.co/datasets/BrunoHays/accueil-ubs-fr) (41 calls, 118 chunks) cuts each call of the default config into as few chunks shorter than 30 s as possible, in pauses found by Silero VAD (silent stretches left out), with the audio in the config (`scripts/make_vad_chunked_dataset.py`). Run with `transformers/run_eval_ml.py --dataset BrunoHays/eslo-telephony-fr --config_name chunked --language fr --split test`.

* **David AI Conversational (optional, off by default):**
  The leaderboard uses the public v1 and v2 conversations from [DAI-ASR-I18N](https://huggingface.co/datasets/davidai-labs/DAI-ASR-I18N) for English short-form and 11 multilingual languages (`de`, `es`, `fr`, `hi`, `it`, `ko`, `pt`, `tl`, `tr`, `vi`, `zh`). The [preparation script](scripts/prepare_davidai_chunked.py) pins the source revision and supports all 21 source languages.

  We mix the two speakers into one mono recording and cut it into consecutive clips under 30 seconds. The script prefers pauses detected by Silero VAD and flags forced cuts. We join predictions in clip order and compare them with the combined transcript in segment order. Overlapping speech can make that order ambiguous. Our [normalization and scoring](normalizer/eval_utils.py) use CER for Chinese and Korean, Hindi OI-WER with one spelling per word, and WER elsewhere. We pool errors without a per-recording cap. These results are not directly comparable with the [David AI scoreboard](https://research.withdavid.ai/blog/dais), which also evaluates isolated speaker channels and speaker-aware transcription.

  Request access on the source dataset page and authenticate with `hf auth login`. Follow the [data use agreement](https://huggingface.co/datasets/davidai-labs/DAI-ASR-I18N/blob/main/LICENSE.md). Keep audio, transcripts, caches and result manifests private. Use the preparation dependencies listed in the script, then run the Transformers examples from the repository root in the evaluation environment.

  ```bash
  export DAI_DIR="$HOME/private/davidai"
  python scripts/prepare_davidai_chunked.py --output "$DAI_DIR" --languages en fr
  # Omit --languages to prepare all 21 languages in one run.
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  python transformers/run_eval.py --model_id openai/whisper-large-v3-turbo \
      --dataset_path "$DAI_DIR" --dataset davidai_en --split test
  python transformers/run_eval_ml.py --model_id openai/whisper-large-v3-turbo \
      --dataset "$DAI_DIR" --config_name davidai_fr --language fr --split test
  ```

  Each `davidai_<language>` configuration contains the audio clips. The loader joins each clip's `parent_id` to the matching `id` in `davidai_<language>_parents`. Keep `parent_id` and `chunk_index` in prediction manifests so the scorer can reconstruct complete conversations.

* **English, long-form:**
  The [**ASR Longform benchmark**](https://huggingface.co/datasets/hf-audio/asr-leaderboard-longform) dataset includes earnings21 and earnings22. We also evaluate on [CORAAL](https://huggingface.co/datasets/bezzam/coraal), but it is stored as a separate dataset since it has multiple splits.

* **Structured entity recovery:**
  [**VoiceCodeBench**](https://huggingface.co/datasets/besimple-ai/voice-code-bench) evaluates exact entity recovery on 300 English workplace recordings. Its CTEM (Canonical Token/Entity Match) score is higher-is-better and is reported separately from WER.
  The [**Voice Arena Entity Benchmark**](https://huggingface.co/datasets/VoiceArena/Entity_ASR_Dataset) has 931 recordings of 133 entity-dense English sentences (names, places, addresses, brands, technical terms, dates, amounts, digit sequences, codes, emails and URLs), each read in 7 accents. Its WER uses the written form of correctly recognized entities. Both entity benchmarks are excluded from default average WER and pooled RTFx. Its Entity Accuracy (the share of entities transcribed correctly) is higher-is-better and is reported separately (see [`normalizer/voice_arena_entity.py`](normalizer/voice_arena_entity.py)).

* **Multilingual Benchmark:**
  The [**ASR Multilingual benchmark**](https://huggingface.co/datasets/hf-audio/open-asr-leaderboard-multilingual-datasets) dataset includes FLEURS, MCV and MLS. For Hindi, data from [Voice Arena](https://huggingface.co/blog/open-asr-leaderboard-global-south) is used. The Armenian FLEURS and MCV test sets are hosted under [Metric-AI/open-asr-leaderboard-multilingual-datasets](https://huggingface.co/datasets/Metric-AI/open-asr-leaderboard-multilingual-datasets). Chinese (Mandarin) is evaluated on FLEURS and [AISHELL-1](https://www.openslr.org/33/) and scored with CER instead of WER. Filipino (`fil_ph`, language code `tl`), Korean (`ko_kr`), Nepali (`ne_np`), Polish (`pl_pl`), Turkish (`tr_tr`), and Urdu (`ur_pk`) use the original [FLEURS](https://huggingface.co/datasets/google/fleurs) test splits. Filipino, Korean, Nepali, Polish, and Turkish use `raw_transcription`, while Urdu uses `transcription`. We score Korean with CER and the other five languages with WER. Polish also uses [Multilingual LibriSpeech](https://www.openslr.org/94/) (`mls_pl`).


* **Private datasets:** 
  After submitting a model to the leaderboard, the maintainers will evaluate on private sets, as described [here](https://huggingface.co/blog/open-asr-leaderboard-private-data).


# Evaluate a model (as of 23 December 2026)

English short-form, English long-form, and multilingual evaluations use [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-overview) to guarantee reproducibility: every run executes a Docker image on the same hardware, to minimize environment and driver differences.

For API models see [here](api/README.md).

Jobs are launched on the following hardware ([flavor](https://huggingface.co/docs/hub/jobs-configuration#hardware-flavor) in HF Jobs terminology):
```
name             pretty name             cpu       ram      storage   accelerator               cost/min  cost/hour
h200             Nvidia H200             23 vCPU   256 GB   3000 GB   1x H200 (141 GB)          $0.0833   $5.00
```
Example costs and wall-clock times of a full run, with all the jobs of a track launched in parallel on `h200`. The cost is the run time of the jobs times $5.00/hour.

| Track | `parakeet-tdt-0.6b-v3` [cost / time] | `Qwen3-ASR-1.7B` [cost / time] |
| --- | --- | --- |
| English short-form | $2.97 / ~28 min | $4.98 / ~31 min |
| Multilingual | $2.09 / ~7 min | $6.15 / ~10 min |
| English long-form | $11.42 / ~11 min | not submitted |

English short-form includes 10 datasets including Voice Arena Entity and VoiceCodeBench, with its grading job, which runs after the transcription jobs and costs around $1 for any model. Multilingual is one job per dataset and language (18 jobs for `parakeet`, 22 for Qwen). English long-form is Earnings21, Earnings22 and the 8 CORAAL splits (10 jobs),

The multilingual costs depend on how many languages a model supports: `parakeet-tdt-0.6b-v3` covers 6 (de, es, fr, it, nl, pt) and `Qwen3-ASR-1.7B` covers 8 (those plus vi and zh). The time is an estimate for one track launched on its own: the queue wait and image pull (1-4 min) plus the longest job.

Note: Launching many jobs at once can fail some of them (`ErrImagePull`, timeout). The jobs that fail to pull the image never start, so they should not be billed, but a job that fails while running is. Resubmit only the failed jobs, for example with `ONLY_DATASETS` and `ONLY_LANGUAGES`, in a small batch. If you notice such failues, launch the tracks sequentially.

Each model family has its own Docker image with the necessary software requirements, published as a pinned container image in the [`hf-audio` container repos](https://huggingface.co/containers/hf-audio) (`cr.hf.co/hf-audio/open-asr-leaderboard-<family>:<tag>`). The submit scripts default to the current tag; set `IMAGE=<image>` to run another one.

**To launch an evaluation:**

1. **Hugging Face Hub setup**
   - Create an account at https://huggingface.co/ and add credits for HF Jobs: https://huggingface.co/settings/billing
   - Create a [WRITE token](https://huggingface.co/settings/tokens/new?tokenType=write) and copy it.
   - Create a Storage Bucket to store results: https://huggingface.co/new-bucket

2. **One-time local setup**

A local setup is needed to launch the evaluation and score with the repo's normalizer.
```bash
# Clone the repository
git clone git@github.com:huggingface/open_asr_leaderboard.git
cd open_asr_leaderboard

# Create a minimal conda environment (no GPU required locally)
conda create -n leaderboard_jobs python=3.10 -y
conda activate leaderboard_jobs
pip install -r requirements/requirements_jobs.txt
huggingface-cli login   # paste your WRITE token when prompted
```

3. **Launch an evaluation** 🚀
```bash
# Open the relevant submit_jobs script, uncomment the models/datasets you want, then run:
RESULTS_BUCKET="<your-bucket>" HF_TOKEN=hf_... bash transformers/submit_jobs_qwen3asr.sh

# Jobs are submitted in parallel (one per dataset). The script waits for all
# jobs to finish, syncs results from the bucket, and prints a CSV summary.

# Billing to org
ORG_NAME="<org-name>" RESULTS_BUCKET="<your-bucket>" HF_TOKEN=hf_... bash transformers/submit_jobs_qwen3asr.sh
```

**Selecting datasets.** The English short-form scripts share the default list `DEFAULT_ENGLISH_DATASET_CONFIGS` in [`scripts/submit_utils.sh`](scripts/submit_utils.sh). The multilingual scripts set `SUPPORTED_LANGUAGES` and take the matching datasets from `DEFAULT_MULTILINGUAL_DATASET_CONFIGS` in the same file, and the long-form scripts use `DEFAULT_LONGFORM_DATASET_CONFIGS`. `DEFAULT_ENGLISH_DATASET_PINS`, `DEFAULT_MULTILINGUAL_DATASET_PINS` and `DEFAULT_LONGFORM_DATASET_PINS` pin the commit of each dataset repo. With `USE_LOCAL_SCRIPT=0` the job runs the image's own runner, which may not take that argument, so the revision is left out and the datasets are read unpinned. Scripts that set batch sizes use `DEFAULT_BATCH_SIZE` plus `BATCH_SIZE_<dataset>` for the datasets that need another one; override either at run time, e.g. `BATCH_SIZE_voice_code_bench=32`.

To run a subset without editing the script, use `ONLY_DATASETS`:
```bash
ONLY_DATASETS="ami_cleaned spgispeech" RESULTS_BUCKET="<your-bucket>" HF_TOKEN=hf_... bash transformers/submit_jobs_qwen3asr.sh
```

For long-form evaluations (Earnings21, Earnings22, and the eight CORAAL subsets),
use the `submit_jobs_*_longform.sh` script of the model's family, e.g.:
```bash
RESULTS_BUCKET="<your-bucket>" HF_TOKEN=hf_... bash transformers/submit_jobs_whisper_longform.sh
```

VoiceCodeBench is part of the short-form submit scripts (`besimple-ai/voice-code-bench`). After transcription, one grading job per model estimates the Entity Match (CTEM) with the pinned Qwen3.8-27B judge, and stores the result next to the transcripts as `<manifest>.summary.json`. The code is in [`normalizer/voice_code_bench.py`](normalizer/voice_code_bench.py) (loading and scoring), [`normalizer/voice_code_bench_judge.py`](normalizer/voice_code_bench_judge.py) and its [prompt](normalizer/voice_code_bench_prompt.txt), launched by [`scripts/score_voice_code_bench_job.py`](scripts/score_voice_code_bench_job.py) through the `vcb_grade` helper of `scripts/submit_utils.sh`. See [`voice_code_bench.md`](voice_code_bench.md) for the protocol and its options.

The English short-form launchers include the public Voice Arena Entity test split by default. To run just this benchmark, use the launcher's default local script and normalizer injection so the pinned images pick up the audio and scoring changes.

```bash
ONLY_DATASETS=voicearena_entity bash transformers/submit_jobs_whisper.sh
# For Gladia Solaria 3, export GLADIA_API_KEY before running the EU endpoint.
RESULTS_BUCKET="<your-bucket>" ONLY_DATASETS=voicearena_entity MODEL="gladia/solaria-3 20" bash api/run_api.sh
```

Preserve the dataset clip ID in `audio_filepath` when adding a runner. The longest public clip is 45.24 seconds. Install `requirements/requirements_voice_arena_entity_scoring.txt` in the scoring environment and run `python -m normalizer.voice_arena_entity --manifest <manifest.jsonl>` to inspect strict and relaxed accuracy.

## Local evaluation

For contributors who want to test locally, the `requirements/` folder contains per-family dependency files. The [container images](https://huggingface.co/hf-audio/containers) are standard OCI images, so they can also be pulled and used as Docker images, e.g. with `docker pull cr.hf.co/hf-audio/open-asr-leaderboard-transformers:<tag>` or `hf containers pull cr.hf.co/hf-audio/open-asr-leaderboard-transformers:<tag>`.

Each model family has a `run_eval.py` entry point, launched on HF Jobs by a `submit_jobs*.sh` script (e.g. `transformers/submit_jobs_whisper.sh`). `run_eval.py` outputs a JSONL file with predictions and prints WER and RTFx after completion.

# Benchmark fitting

The `benchmark_fitting` folder contains scripts to measure whether a model overfits reference transcripts in the test sets. See
[`benchmark_fitting/README.md`](benchmark_fitting/README.md) for more information.

# Contributing a model or dataset

Please follow the [pull request template](./.github/PULL_REQUEST_TEMPLATE.md); it contains a submission checklist and guidelines.

# Miscellaneous

#### Normalizer changes

After a normalization change, existing JSONL manifests can be rescored without rerunning inference: manifests store the raw `text` and `pred_text`, and normalization is applied at scoring time.

```bash
# dry run over every row of every results file
python scripts/rescore_all.py

# some models / files only, keeping the updated CSVs locally for inspection
python scripts/rescore_all.py --models openai/whisper-large-v3 nvidia/canary-1b-v2 \
    --targets english multilingual --language de --out_dir /tmp/rescored

# re-use results already synced locally, and open the PRs
python scripts/rescore_all.py --skip_sync --open_pr
```

# Citation 


```bibtex
@misc{srivastav2025openasrleaderboardreproducible,
      title={Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation}, 
      author={Vaibhav Srivastav and Steven Zheng and Eric Bezzam and Eustache Le Bihan and Nithin Koluguri and Piotr Żelasko and Somshubra Majumdar and Adel Moumen and Sanchit Gandhi},
      year={2025},
      eprint={2510.06961},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2510.06961}, 
}
```
