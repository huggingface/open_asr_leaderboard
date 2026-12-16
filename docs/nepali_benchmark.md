# Nepali multilingual ASR benchmark (proposed)

This contribution registers `ne` as a multilingual scoring language. The first supported dataset is the **official, unmodified FLEURS Nepali (`ne_np`) test split** (726 examples), loaded directly from `google/fleurs`. It does not create a private subset and does not reuse any training data. The test split must be run in full for leaderboard reporting; `--limit` experiments are development checks only.

## Normalization policy

The same `NepaliTextNormalizer` is applied to references and predictions.
The policy normalizes Unicode to NFC, converts Devanagari numerals (`०-९`) to ASCII digits (`0-9`), strips Devanagari danda (`।`, `॥`) and general punctuation/symbols, preserves Devanagari vowel signs (matras), chandrabindu, anusvara, visarga, and halant (virama), and standardizes whitespace. It intentionally does not convert numbers to spoken words, as Nepali number verbalization is context-dependent.

## Source and benchmark naming

- Source dataset: `google/fleurs`, configuration `ne_np`, split `test`, license CC BY 4.0.
- Existing leaderboard manifests from `normalizer.write_manifest` will include the substring `google-fleurs_ne_np_test`. `ml_ne` detects `_ne_np_test`.
- Leaderboard language code: `ne` (`ml_ne`).

## Example HF Job

From the leaderboard checkout, with a valid HF token and an authorized results bucket, use the upstream runner:

```bash
HF_TOKEN=... RESULTS_BUCKET=YOURNAME/asr_leaderboard_multilingual \
ONLY_LANGUAGES=ne ONLY_DATASETS=fleurs \
USE_LOCAL_NORMALIZER=1 USE_LOCAL_SCRIPT=1 \
bash transformers/submit_jobs_whisper_ml.sh
```

Then score results:

```bash
python scripts/score_bucket_results.py \
    --bucket YOURNAME/asr_leaderboard_multilingual \
    --multilingual --language ne --recompute_scores
```

## Pre-merge checks

- `python -m pytest -q tests/test_nepali_normalizer.py`
- `python -m py_compile normalizer/nepali_normalizer.py normalizer/data_utils.py normalizer/eval_utils.py scripts/score_bucket_results.py transformers/run_eval_ml.py`
- `bash -n transformers/submit_jobs_whisper_ml.sh`
