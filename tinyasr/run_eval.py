"""Open ASR Leaderboard evaluation (English short-form) for TelegramMessenger/TinyASR.

TinyASR is a CPU library (Rust, C API) with INT4 models of ~30-38 MiB per language group, so there is no GPU or
`torch.compile` here. The English evaluation uses the `en-es-it-pt` pack in the library's whole-file mode (the
full-context second pass, beam 4). A "batch" is `--batch_size` clips transcribed at once by `--workers` threads, one
clip per thread (the library is single-threaded per call), and its wall time is shared out over its clips, as in the
other runners. Data loading and the manifest go through `normalizer/data_utils.py`; the raw model output is saved and
normalised at scoring time.
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import evaluate
import numpy as np
from tqdm import tqdm

from normalizer import data_utils, entity_audio
from normalizer import voice_code_bench
from tinyasr_runtime import DEFAULT_REVISION, SAMPLING_RATE, TinyASR, default_workers, warmup

wer_metric = evaluate.load("wer")


def main(args):
    asr = TinyASR(args.language, pack=args.pack, revision=args.revision, beam=args.beam, threads=args.threads)
    print(f"Pack: {asr.pack} ({asr.model_bytes / 2**20:.1f} MiB, languages {asr.languages}), revision {args.revision}")
    print(f"Workers: {args.workers}, threads per call: {args.threads}, beam: {args.beam or 'default (4)'}")
    pool = ThreadPoolExecutor(max_workers=args.workers)
    warmup(asr, pool, args.workers)

    def benchmark(batch):
        batch["audio"] = [entity_audio.decode(audio) for audio in batch["audio"]]
        audios = [np.asarray(audio["array"], dtype=np.float32) for audio in batch["audio"]]
        n = len(audios)
        batch["audio_length_s"] = [len(a) / SAMPLING_RATE for a in audios]
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(batch, n)
        start = time.perf_counter()
        pred_text = list(pool.map(asr.transcribe, audios))
        runtime = time.perf_counter() - start
        batch["transcription_time_s"] = n * [runtime / n]
        batch["predictions"] = pred_text            # raw; normalisation at scoring time
        batch["references"] = batch["original_text"]
        return batch

    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    dataset = data_utils.load_data(args)
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        dataset = dataset.take(args.max_eval_samples) if args.streaming \
            else dataset.select(range(min(args.max_eval_samples, len(dataset))))
    dataset = data_utils.prepare_data(dataset, sampling_rate=SAMPLING_RATE, normalize_text=not is_vcb)
    dataset = entity_audio.prepare(dataset, args.dataset_path)
    dataset = dataset.map(benchmark, batch_size=args.batch_size, batched=True, remove_columns=["audio"])

    # Chunked sets (Earnings-22 chunked) carry one reference per parent session: keep parent_id / chunk_index so
    # score_results can reassemble the chunks.
    is_chunked = data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args))
    metadata_keys = (
        voice_code_bench.MANIFEST_KEYS if is_vcb
        else data_utils.CHUNK_METADATA_KEYS if is_chunked else []
    )
    all_results = {"audio_length_s": [], "transcription_time_s": [], "predictions": [], "references": [],
                   "audio_filepath": []}
    all_results.update({key: [] for key in metadata_keys})
    for result in tqdm(iter(dataset), desc="Samples..."):
        for key in all_results:
            all_results[key].append(result[key])

    manifest_path = data_utils.write_manifest(
        all_results["references"], all_results["predictions"], args.model_id, args.dataset_path,
        args.dataset or "", args.split,
        audio_length=all_results["audio_length_s"], transcription_time=all_results["transcription_time_s"],
        audio_filepaths=all_results["audio_filepath"],
        extra_fields={key: all_results[key] for key in metadata_keys})
    print("Results saved at path:", os.path.abspath(manifest_path))
    rtfx = round(sum(all_results["audio_length_s"]) / sum(all_results["transcription_time_s"]), 2)
    if is_vcb:
        # The WER comes from score_results with the other datasets, the CTEM from the grading job.
        print("RTFx:", rtfx)
        return
    if data_utils.is_davidai_config(args.dataset):
        return data_utils.report_davidai_score(manifest_path, "en")
    if is_chunked:
        print("chunked dataset: per-chunk WER is not meaningful; WER comes from score_results after chunk merge.",
              "RTFx:", rtfx)
    else:
        norm_refs = [data_utils.normalizer(r) for r in all_results["references"]]
        norm_preds = [data_utils.normalizer(p) for p in all_results["predictions"]]
        wer = round(100 * wer_metric.compute(references=norm_refs, predictions=norm_preds), 2)
        print("WER:", wer, "%", "RTFx:", rtfx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="TelegramMessenger/TinyASR")
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION, help="Revision of the TinyASR Hub repo.")
    parser.add_argument("--pack", type=str, default=None, help="Pack file name without extension (default: by language).")
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--dataset_path", type=str, default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--dataset", type=str, default="", help="Dataset config name (empty for single-config repos).")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch_size", type=int, default=64, help="Clips per timed batch.")
    parser.add_argument("--workers", type=int, default=default_workers(), help="Clips transcribed at once (default: the cores this process may use, at most 64).")
    parser.add_argument("--threads", type=int, default=1, help="Library threads inside one call (tinyasr_set_threads).")
    parser.add_argument("--beam", type=int, default=0, help="Beam width of the whole-file pass (0: the library's 4).")
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--no-streaming", dest="streaming", action="store_false")
    parser.set_defaults(streaming=False)
    main(parser.parse_args())
