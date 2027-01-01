"""Open ASR Leaderboard multilingual evaluation (FLEURS / MCV / MLS / AISHELL-1 / Monsoon) for
TelegramMessenger/TinyASR.

Same engine as `run_eval.py` in this folder (the CPU library driven through ctypes, whole-file pass, `--workers`
clips at once); the pack is chosen from `--language` (see `tinyasr_runtime.LANGUAGE_PACKS`) and the language is given
to the model, not detected. Raw predictions are saved through `normalizer/data_utils.write_manifest`; the printed WER
uses the leaderboard's multilingual normaliser (scoring itself is `score_results`).
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import evaluate
import numpy as np
from datasets import Audio
from tqdm import tqdm

from normalizer import data_utils
from normalizer.eval_utils import CER_LANGUAGES, OIWER_LANGUAGES, normalize_compound_pairs, print_ml_cer, score_oiwer
from tinyasr_runtime import DEFAULT_REVISION, SAMPLING_RATE, TinyASR, default_workers, warmup

wer_metric = evaluate.load("wer")


def reference_column(batch) -> str:
    """The transcript column, by the names `data_utils.get_text` accepts (FLEURS "transcription", MCV "sentence")."""
    for key in ("text", "sentence", "normalized_text", "transcript", "transcription"):
        if key in batch:
            return key
    raise ValueError(f"No transcript column in {sorted(batch)}")


def main(args):
    config_name = args.config_name or None
    language = args.language or (config_name.split("_", 1)[1] if config_name and "_" in config_name else "en")
    print(f"Detected language: {language}")

    asr = TinyASR(language, pack=args.pack, revision=args.revision, beam=args.beam, threads=args.threads)
    print(f"Pack: {asr.pack} ({asr.model_bytes / 2**20:.1f} MiB, languages {asr.languages}), revision {args.revision}")
    print(f"Workers: {args.workers}, threads per call: {args.threads}, beam: {args.beam or 'default (4)'}")
    pool = ThreadPoolExecutor(max_workers=args.workers)
    warmup(asr, pool, args.workers)

    print(f"Loading dataset: {args.dataset} with config: {config_name}")
    dataset = data_utils.load_multilingual_dataset(args, config_name, token=True)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        dataset = dataset.take(args.max_eval_samples) if args.streaming \
            else dataset.select(range(min(args.max_eval_samples, len(dataset))))

    from normalizer.fleurs import reference_column as fleurs_column
    ref_column = fleurs_column(args.dataset, config_name) if args.dataset == "google/fleurs" else None

    def benchmark(batch):
        audios = [np.asarray(a["array"], dtype=np.float32) for a in batch["audio"]]
        n = len(audios)
        batch["audio_length_s"] = [len(a) / SAMPLING_RATE for a in audios]
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(batch, n)
        start = time.perf_counter()
        pred_text = list(pool.map(asr.transcribe, audios))
        runtime = time.perf_counter() - start
        batch["transcription_time_s"] = n * [runtime / n]
        batch["predictions"] = pred_text                      # raw; normalisation at scoring time
        if "lattice" in batch:
            # Lattice reference (VoiceArena Monsoon): stored JSON-encoded in the reference field;
            # scoring decodes it and uses voi_oiwer (see normalizer/eval_utils.py).
            batch["references"] = [json.dumps(lat, ensure_ascii=False) for lat in batch["lattice"]]
        else:
            batch["references"] = list(batch[ref_column or reference_column(batch)])
        return batch

    dataset = dataset.map(benchmark, batch_size=args.batch_size, batched=True, remove_columns=["audio"])
    if data_utils.is_davidai_config(args.config_name):
        return data_utils.finish_davidai_evaluation(dataset, args, language)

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
    if language in CER_LANGUAGES:
        print_ml_cer({"references": references, "predictions": predictions, "audio_length_s": lengths,
                      "transcription_time_s": times}, language)
        return
    if language in OIWER_LANGUAGES:
        # Orthography-aware lattice scoring (voi_oiwer applies its own normalisation).
        wer, *_ = score_oiwer([{"text": r, "pred_text": p} for r, p in zip(references, predictions)],
                              OIWER_LANGUAGES[language])
    else:
        if language == "en":
            norm_refs = [data_utils.normalizer(r) for r in references]
            norm_preds = [data_utils.normalizer(p) for p in predictions]
        else:
            norm_refs = [data_utils.ml_normalizer(r, lang=language) for r in references]
            norm_preds = [data_utils.ml_normalizer(p, lang=language) for p in predictions]
        wer_refs, wer_preds = normalize_compound_pairs(norm_refs, norm_preds)
        wer = wer_metric.compute(references=wer_refs, predictions=wer_preds)
    print(f"WER: {round(100 * wer, 2)}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="TelegramMessenger/TinyASR")
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION, help="Revision of the TinyASR Hub repo.")
    parser.add_argument("--pack", type=str, default=None, help="Pack file name without extension (default: by language).")
    parser.add_argument("--dataset", type=str, default="hf-audio/open-asr-leaderboard-multilingual-datasets")
    parser.add_argument("--dataset_revision", type=str, default=None, help="Dataset repo revision (commit sha) to load; default: the latest.")
    parser.add_argument("--config_name", type=str, default="",
                        help="<dataset>_<lang>, e.g. fleurs_de, mcv_fr, mls_es; empty for single-config repos (Monsoon).")
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch_size", type=int, default=64, help="Clips per timed batch.")
    parser.add_argument("--workers", type=int, default=default_workers(), help="Clips transcribed at once (default: the cores this process may use, at most 64).")
    parser.add_argument("--threads", type=int, default=1, help="Library threads inside one call (tinyasr_set_threads).")
    parser.add_argument("--beam", type=int, default=0, help="Beam width of the whole-file pass (0: the library's 4).")
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    args = parser.parse_args()
    main(args)
