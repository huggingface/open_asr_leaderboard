## Description

Please include a summary of your pull request and how to run/use it.

## Type of change
- [ ] New model
- [ ] New dataset
- [ ] Bug fix
- [ ] New feature
- [ ] Other

## New Model Checklist

To be considered for the English short-form track on the Open ASR Leaderboard, a model must meet **at least one** of the following quality criteria, and the access criterion for its type:

Quality (evidence from your evaluation on the default public English splits, or from the multilingual evals, must be in the PR):
- [ ] **Better than Parakeet TDT 0.6B v3:** the average WER on the default public English splits is lower than that of [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) on the current leaderboard (6.51% as of 22 December 2026).
- [ ] **On a Pareto front (open models):** the average WER is below 8% and the model is on the Pareto front of the open models on the current leaderboard for average WER vs. RTFx or average WER vs. checkpoint size (GB, i.e. the total size of the weights files on the Hub).
- [ ] **Multilingual:** the model is also submitted to the multilingual track, its average WER on the default public English splits is below 8%, and it is better than [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) on the multilingual evals (average WER over the languages the model supports).

Access:
- [ ] (Open weights) The weights are public on the Hugging Face Hub. A model that does not meet a quality criterion may still be included at the maintainers' discretion (e.g. 100K+ monthly downloads on the Hugging Face Hub).
- [ ] (Proprietary) The model is available through a self-serve API or product that serves the evaluated model. If it is only available in a product (no self-serve API), the submitter confirms that the product uses the evaluated model, and inclusion is at the maintainers' discretion (e.g. based on the product's user base).

- [ ] (Open weights and API models) Please provide an X and/or LinkedIn account that we can tag for potential communication.

### HF Jobs evaluation (open-source models)

Using [HF Jobs](https://huggingface.co/docs/hub/en/jobs-overview) makes it straightforward for maintainers to reproduce and verify your results. Jobs run from a container image. There are pinned images for multiple model libraries available [here](https://huggingface.co/hf-audio/containers).

- [ ] (If a custom image is needed) duplicate the closest existing image [here](https://huggingface.co/hf-audio/containers) into your own namespace as a public [container repo](https://huggingface.co/docs/hub/en/containers), e.g. with `hf containers create your-username/open-asr-leaderboard-mymodel` (the repo must exist first) followed by `hf containers copy cr.hf.co/hf-audio/open-asr-leaderboard-transformers:<tag> cr.hf.co/your-username/open-asr-leaderboard-mymodel:<tag>`.
    - [ ] Extend it with a `Dockerfile` that starts from your copy (`FROM cr.hf.co/your-username/open-asr-leaderboard-mymodel:<tag>`) and installs your model's dependencies, e.g. from a specific version/fork of Transformers, then build and push the result. Pin the package versions.
    - [ ] Adapt `run_eval.py` for your model — use the [Transformers one](https://github.com/huggingface/open_asr_leaderboard/blob/main/transformers/run_eval.py) as a starting point. There is no need to modify/update the normalizer files, as the `run_eval.py` script should save the raw (un-normalized) transcripts and model outptus, and the normalizer from the repo is locally score the model outputs.
    - [ ] For models that use `trust_remote_code=True`, please default to a `revision` tag and specify it in your bash script. 
- [ ] Pin the model `revision` (commit SHA or tag) in your script instead of defaulting to `main`, so that the evaluated checkpoint stays reproducible.
- [ ] Is the model an **ensemble** of several models, or does it use **multiple drafts** (e.g. several candidate transcripts or decoding passes that are combined)? If so, please say so in the description; ensemble models are flagged on the leaderboard.
- [ ] In this repo, create a folder for your model library and a `submit_jobs.sh` script (use any existing one in this repo as a template) pointing to your image (`IMAGE="${IMAGE:-cr.hf.co/...}"`) and a results bucket.
    - [ ] The script includes [VoiceCodeBench](https://github.com/huggingface/open_asr_leaderboard/blob/main/voice_code_bench.md) (the `voice_code_bench test besimple-ai/voice-code-bench` entry and the `vcb_*` helpers of `scripts/submit_utils.sh`, as in the existing scripts). Its 35-123 s recordings are longer than the input limit of many models: if yours has one, split the audio into windows and join the texts, and use a smaller batch size if memory requires it. The job's final step grades the Entity Match (CTEM) automatically.

A similar checklist applies for multilingual evaluation (with `run_eval_ml.py` and `submit_jobs_ml.sh`).

####  Key guidelines
- [ ] Use the **same decoding hyper-parameters** across all datasets for a given model.
    - [ ] Use the **maximum possible batch size** (can differ per dataset) on an H200 GPU.
    - [ ] **(Exception) transcription mode:** datasets follow different transcript conventions: verbatim vs. non-verbatim, for denoting quantities (e.g. "$2500" vs. "two thousand five hundred dollars"), for multilingual scripts (e.g. mixed Devanagari/Latin vs. romanized), etc. Models that support it may set the mode via a prompt or mode-switch. Apart from the mode instruction, the prompt must be **identical across datasets**, with no dataset names, domain hints, vocabulary lists, or other dataset-specific context. See the leaderboard [About section](https://hf-audio-open-asr-leaderboard.hf.space/?tab=about) for the transcription styles of each evaluation dataset.
    - [ ] Prompt(s) should be explicitly set in the script.
- [ ] If writing a new `run_eval.py`, it must support **batch processing** and use `normalizer/data_utils.py` for data loading and manifest writing. Make sure that the un-normalized model outputs are saved.
- [ ] Use `torch.compile` and/or relevant optimizations including warmup to maximize RTFx.
    - [ ] Warmup must **not use information from the test set**, as it would not be known in practice. For example, do not select warmup batches or compiled shapes from the evaluation audio's lengths. Instead, warm up on inputs independent of the dataset, e.g. dummy audio for every length bucket up to the maximum length your model supports, as a deployed system would at startup. Running a fixed number of batches (`--warmup_steps`) as most existing scripts do is fine.
    - [ ] Warmup is not timed. Any compilation not covered by the warmup happens in the timed loop and counts toward RTFx.
- [ ] Even if you're not using HF Jobs, prepare a container image like the [existing ones](https://huggingface.co/hf-audio/containers), such that the maintainers can reproduce your results on HF Jobs.
- [ ] Please report your results on the relevant public sets, as well as the RTFx. For VoiceCodeBench, report the WER and the Entity Match (CTEM).
- [ ] Be sure to count the **total number** of parameters. You can get the exact number by adding the following line in your `run_eval.py` script:
```python
print(f"Model size: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")
```
- [ ] Please provide the following model metadata (see [here](https://huggingface.co/datasets/hf-audio/open-asr-leaderboard-results/blob/main/english_short_latest.csv) for existing models).

License | Size (B) | # Languages | Encoder | Decoder | (Recommended) Link to training data disclosure on model card ([example](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#training-dataset))
-- | -- | -- | -- | -- | --
 x | x | x | x | x | x

- [ ] Does the license appear on your model card? 

### API models

- [ ] Please contact the maintainers (Eric Bezzam on [LinkedIn](https://www.linkedin.com/in/eric-bezzam/) or [X](https://x.com/EricBezzam)) to provide an API key.
- [ ] Add an `<API>_provider.py` file [here](https://github.com/huggingface/open_asr_leaderboard/tree/main/api/providers).
- [ ] Import your `<API>_provider.py` file [here](https://github.com/huggingface/open_asr_leaderboard/blob/4e4880b9fb203d60830ed2920c521e067026f269/api/providers/__init__.py#L48).
- [ ] In [api/run_api.sh](https://github.com/huggingface/open_asr_leaderboard/blob/main/api/run_api.sh) add:
    - a line in `MODEL_CONFIGS`
    - a line when calling `docker run` to pass the API key 
- [ ] Provide a link to your model's documentation that we can link on the leaderboard.
- [ ] The API is fast enough for a realistic evaluation: **RTFx > 1** (total audio duration over total request time) on a smoke test with `voxpopuli_cleaned_aa` (628 short clips, about 2 hours of audio). Please report the RTFx and the concurrency used.
    - [ ] On the final evaluation, the RTFx is above 1 on every split.
- [ ] The API handles audio recordings of up to 125 s.
- [ ] Can you guarantee to not train on, log, store, retain, or inspect the audio used for the Open ASR Leaderboard evaluations? This is important to ensure the held-out nature of the private sets.
- [ ] (If applicable) when was the last submission? If the last submission was too recent or if no new private audio has been added since then, we may decide to hold-off the submission for a later date.
- [ ] Please provide the following information. Note that the cost should represent the "entry-level" costs, e.g. when one first signs up to your platform.

Cost ($/hour) |  # Languages | Link to model announcement or API
 -- | -- | -- 
 x | x | x 

See [here](https://github.com/huggingface/open_asr_leaderboard/blob/main/api/README.md) for tips on evaluating API models.


## New Dataset Checklist
- [ ] Create a new Bash script with one of the existing models. For example, adapting the `submit_jobs.sh` script for Parakeet or Whisper to add a line for your dataset. 
- [ ] If the dataset is not on the Hugging Face Hub or if it's in a dataset with train and test splits, create a script like [this](https://github.com/huggingface/open_asr_leaderboard/blob/main/scripts/prepare_urgent2024.py) for adding **just the test set** to the [HF collection](https://huggingface.co/datasets/hf-audio/open-asr-leaderboard) of ASR leaderboard datasets. It should have an option for overwriting wrong transcripts, opening a PR, use similar [columns names](https://github.com/huggingface/open_asr_leaderboard/blob/25e0b9e143b07eeaf3b50366c2525ddf0c0c9a6b/scripts/prepare_urgent2024.py#L109-L115), etc.

## Related issues
Closes #
