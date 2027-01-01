"""Open ASR Leaderboard multilingual evaluation (FLEURS / MCV / MLS) for d3xvn/stapes-nl, a Dutch-only model.

The network runs in PyTorch (`stapes_runtime.py`, GPU if available) on each timed batch, then the KenLM beam
search runs on CPU across `--workers` processes. Same decoding settings on every dataset (those in the model's
config). Raw predictions are saved through `normalizer/data_utils.write_manifest`; the printed WER uses the
leaderboard's multilingual normaliser (scoring itself is `score_results`).
"""
import argparse
import os
import time

import evaluate
import numpy as np
from datasets import Audio
from tqdm import tqdm

from normalizer import data_utils
from normalizer.eval_utils import normalize_compound_pairs
from stapes_runtime import DEFAULT_REVISION, SAMPLING_RATE, Stapes, default_workers, warmup

wer_metric = evaluate.load("wer")


def reference_column(batch) -> str:
    """The transcript column, by the names `data_utils.get_text` accepts (FLEURS "transcription", MCV "sentence")."""
    for key in ("text", "sentence", "normalized_text", "transcript", "transcription"):
        if key in batch:
            return key
    raise ValueError(f"No transcript column in {sorted(batch)}")


def main(args):
    config_name = args.config_name or None
    language = args.language or (config_name.split("_", 1)[1] if config_name and "_" in config_name else "nl")
    if language != "nl":
        raise ValueError(f"stapes-nl only transcribes Dutch, got language {language!r}")

    asr = Stapes(revision=args.revision, workers=args.workers, beam=args.beam)
    print(f"Model size: {asr.params / 1e9:.4f}B parameters ({asr.params:,}), "
          f"plus a {asr.lm_bytes / 1e6:.1f} MB KenLM; revision {args.revision}")
    print(f"Device: {asr.device}, beam workers: {asr.workers}, beam: {asr.beam}")
    warmup(asr)

    print(f"Loading dataset: {args.dataset} with config: {config_name}")
    dataset = data_utils.load_multilingual_dataset(args, config_name, token=True)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        dataset = dataset.take(args.max_eval_samples) if args.streaming \
            else dataset.select(range(min(args.max_eval_samples, len(dataset))))

    def benchmark(batch):
        audios = [np.asarray(a["array"], dtype=np.float32) for a in batch["audio"]]
        n = len(audios)
        batch["audio_length_s"] = [len(a) / SAMPLING_RATE for a in audios]
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(batch, n)
        start = time.perf_counter()
        pred_text = asr.transcribe(audios)
        runtime = time.perf_counter() - start
        batch["transcription_time_s"] = n * [runtime / n]
        batch["predictions"] = pred_text                      # raw; normalisation at scoring time
        batch["references"] = list(batch[reference_column(batch)])
        return batch

    dataset = dataset.map(benchmark, batch_size=args.batch_size, batched=True, remove_columns=["audio"])

    references, predictions, lengths, times, filepaths = [], [], [], [], []
    for row in tqdm(iter(dataset), desc="Samples..."):
        if not data_utils.is_target_text_in_range(row["references"]):
            continue
        references.append(row["references"]); predictions.append(row["predictions"])
        lengths.append(row["audio_length_s"]); times.append(row["transcription_time_s"])
        filepaths.append(row["audio_filepath"])

    manifest_path = data_utils.write_manifest(
        references, predictions, args.model_id, args.dataset, config_name or "", args.split,
        audio_length=lengths, transcription_time=times, audio_filepaths=filepaths)
    print("Results saved at path:", os.path.abspath(manifest_path))

    rtfx = round(sum(lengths) / sum(times), 2)
    print(f"Dataset: {args.dataset}\nLanguage: {language}\nConfig: {config_name}\nModel: {args.model_id}")
    print(f"RTFX: {rtfx}")
    norm_refs = [data_utils.ml_normalizer(r, lang=language) for r in references]
    norm_preds = [data_utils.ml_normalizer(p, lang=language) for p in predictions]
    wer_refs, wer_preds = normalize_compound_pairs(norm_refs, norm_preds)
    wer = wer_metric.compute(references=wer_refs, predictions=wer_preds)
    print(f"WER: {round(100 * wer, 2)}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="d3xvn/stapes-nl")
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION, help="Revision of the d3xvn/stapes-nl Hub repo.")
    parser.add_argument("--dataset_revision", default=None, help="Hub commit of the evaluation dataset.")
    parser.add_argument("--dataset", type=str, default="hf-audio/open-asr-leaderboard-multilingual-datasets")
    parser.add_argument("--config_name", type=str, default="", help="<dataset>_nl: fleurs_nl, mcv_nl or mls_nl.")
    parser.add_argument("--language", type=str, default="nl")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch_size", type=int, default=256, help="Clips per timed batch.")
    parser.add_argument("--workers", type=int, default=default_workers(), help="Beam-search processes (default: the cores this process may use, at most 64).")
    parser.add_argument("--beam", type=int, default=0, help="Beam width (0: the model config's, 64).")
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    args = parser.parse_args()
    main(args)
