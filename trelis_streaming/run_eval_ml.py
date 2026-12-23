"""Multilingual evaluation script for Trelis/streaming-transcription-1 on the Open ASR Leaderboard.

The audio encoder uses its trained 480 ms block-causal sliding-window attention mask
(left_ctx=96 tokens = 7.68 s), while the leaderboard harness performs offline
full-utterance greedy autoregressive decoding per clip.
"""
import argparse
import json
import os
import re
import time

os.environ.setdefault("HF_AUDIO_DECODER_BACKEND", "soundfile")

import evaluate
import numpy as np
import torch
from datasets import Audio, IterableDataset, load_dataset
from tqdm import tqdm

from normalizer import data_utils
from normalizer.eval_utils import (
    CER_LANGUAGES,
    OIWER_LANGUAGES,
    normalize_compound_pairs,
    print_ml_cer,
    score_oiwer,
)
from trelis_streaming import SAMPLE_RATE, load

wer_metric = evaluate.load("wer")
PINNED_MODEL_REVISION = "5877b44b1217f7ec982df4780bd64cd96a9dbead"


def resolve_dataset_and_language(args):
    """Resolve (dataset_repo, config_name, lang_code) across multi-config and standalone repos."""
    if args.config_name:
        dataset_repo = args.dataset
        config_name = args.config_name
    elif "/" in args.dataset:
        # Standalone single-config dataset repo (e.g. VoiceArena/Monsoon_hi_test)
        dataset_repo = args.dataset
        config_name = None
    else:
        # Legacy (--dataset_path=<repo> --dataset=<cfg>) form
        dataset_repo = args.dataset_path
        config_name = args.dataset

    if args.language:
        lang_code = args.language
    else:
        source = config_name if config_name else os.path.basename(dataset_repo)
        lang_match = re.search(r"_([a-z]{2})(?:_test)?$", source)
        lang_code = lang_match.group(1) if lang_match else "auto"
    return dataset_repo, config_name, lang_code


def main(args):
    dataset_repo, config_name, lang_code = resolve_dataset_and_language(args)
    device = torch.device(f"cuda:{args.device}" if args.device >= 0 and torch.cuda.is_available() else "cpu")
    transcriber = load(
        args.model_id,
        device=device,
        dtype=torch.bfloat16,
        clean_mode=args.clean_mode,
        revision=args.model_revision,
        torch_compile=args.torch_compile,
        compile_mode=args.compile_mode,
    )
    print(
        f"Model size: {transcriber.num_parameters / 1e9:.2f}B parameters "
        f"(repo={dataset_repo}, config={config_name}, lang={lang_code}, torch_compile={transcriber.torch_compile})"
    )

    if args.warmup_steps is not None and args.warmup_steps > 0:
        t0 = time.perf_counter()
        transcriber.warmup(batch_size=args.batch_size, language=lang_code)
        print(f"Dataset-independent compile warmup finished in {time.perf_counter() - t0:.2f}s")

    # Chunked sets (e.g. BrunoHays/eslo-telephony-fr:chunked): each chunk carries its
    # parent's transcript and predictions are joined per parent before scoring.
    is_chunked = data_utils.is_chunked_dataset(dataset_repo, config_name)
    metadata_keys = data_utils.CHUNK_METADATA_KEYS if is_chunked else []
    if is_chunked:
        dataset = data_utils.load_chunked_data(
            argparse.Namespace(dataset_path=dataset_repo, split=args.split, dataset_revision=args.dataset_revision), config_name
        )
    else:
        dataset = load_dataset(
            dataset_repo, config_name, split=args.split, streaming=args.streaming, token=True,
            revision=args.dataset_revision,
        )
    if dataset_repo == "google/fleurs":
        from normalizer.fleurs import reference_column
        dataset = dataset.rename_column(reference_column(dataset_repo, config_name), "text")
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples!")
        if isinstance(dataset, IterableDataset):
            dataset = dataset.take(args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))

    def benchmark(batch):
        audios = [np.asarray(audio["array"], dtype=np.float32) for audio in batch["audio"]]
        batch["audio_length_s"] = [len(a) / SAMPLE_RATE for a in audios]
        minibatch_size = len(audios)
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(batch, minibatch_size)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        preds = transcriber.transcribe(
            audios,
            language=lang_code,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        batch["transcription_time_s"] = minibatch_size * [elapsed / minibatch_size]
        batch["predictions"] = preds
        if "lattice" in batch:
            # Lattice reference (e.g. VoiceArena/Monsoon_hi_test): JSON-encode so
            # scoring decodes it with voi_oiwer (see normalizer/eval_utils.py).
            batch["references"] = [json.dumps(lat, ensure_ascii=False) for lat in batch["lattice"]]
        elif "text" in batch:
            batch["references"] = [data_utils.get_text(s) if isinstance(s, dict) else s for s in batch["text"]]
        elif "sentence" in batch:
            batch["references"] = batch["sentence"]
        elif "transcription" in batch:
            batch["references"] = batch["transcription"]
        else:
            batch["references"] = batch["norm_text"]
        return batch

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    map_batch_size = max(args.batch_size, 4096)
    dataset = dataset.map(
        benchmark,
        batch_size=map_batch_size,
        batched=True,
        remove_columns=["audio"],
    )

    all_results = {
        "audio_length_s": [],
        "transcription_time_s": [],
        "predictions": [],
        "references": [],
        "audio_filepath": [],
    }
    all_results.update({key: [] for key in metadata_keys})

    for row in tqdm(iter(dataset), desc="Samples..."):
        for key in all_results:
            all_results[key].append(row[key])

    keys = list(all_results)
    filtered = [
        row for row in zip(*(all_results[key] for key in keys))
        if data_utils.is_target_text_in_range(row[keys.index("references")])
    ]
    if filtered:
        all_results = {key: list(values) for key, values in zip(keys, zip(*filtered))}

    manifest_path = data_utils.write_manifest(
        all_results["references"],
        all_results["predictions"],
        args.model_id,
        dataset_repo,
        config_name or "",
        args.split,
        audio_length=all_results["audio_length_s"],
        transcription_time=all_results["transcription_time_s"],
        audio_filepaths=all_results["audio_filepath"],
        extra_fields={key: all_results[key] for key in metadata_keys},
    )
    print("Results saved at path:", os.path.abspath(manifest_path))
    if device.type == "cuda":
        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024**2)
        print(f"Peak GPU memory: {peak_alloc_mib:.1f} MiB allocated, {peak_res_mib:.1f} MiB reserved")

    if is_chunked:
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        all_results["references"] = [session["text"] for session in sessions]
        all_results["predictions"] = [session["pred_text"] for session in sessions]

    if lang_code in CER_LANGUAGES:
        print_ml_cer(all_results, lang_code)
        return
    if lang_code in OIWER_LANGUAGES:
        manifest = [
            {"text": ref, "pred_text": pred}
            for ref, pred in zip(all_results["references"], all_results["predictions"])
        ]
        wer, _ins, _del, _sub = score_oiwer(manifest, OIWER_LANGUAGES[lang_code])
        wer = round(100 * wer, 2)
    elif lang_code == "en":
        norm_refs = [data_utils.normalizer(r) for r in all_results["references"]]
        norm_preds = [data_utils.normalizer(p) for p in all_results["predictions"]]
        wer_refs, wer_preds = normalize_compound_pairs(norm_refs, norm_preds)
        wer = round(100 * wer_metric.compute(references=wer_refs, predictions=wer_preds), 2)
    else:
        norm_refs = [data_utils.ml_normalizer(r, lang=lang_code) for r in all_results["references"]]
        norm_preds = [data_utils.ml_normalizer(p, lang=lang_code) for p in all_results["predictions"]]
        wer_refs, wer_preds = normalize_compound_pairs(norm_refs, norm_preds)
        wer = round(100 * wer_metric.compute(references=wer_refs, predictions=wer_preds), 2)
    rtfx = round(sum(all_results["audio_length_s"]) / sum(all_results["transcription_time_s"]), 2)
    print("WER:", wer, "%", "RTFx:", rtfx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Trelis/streaming-transcription-1")
    parser.add_argument(
        "--model_revision",
        type=str,
        default=PINNED_MODEL_REVISION,
        help="Pinned Hugging Face commit SHA for Trelis/streaming-transcription-1.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="hf-audio/open-asr-leaderboard-multilingual-datasets",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="hf-audio/open-asr-leaderboard-multilingual-datasets",
        help="Dataset repo (when --config_name is set) or config name (when --config_name is omitted).",
    )
    parser.add_argument(
        "--dataset_revision",
        type=str,
        default=None,
        help="Dataset repo revision (commit sha) to load; default: the latest.",
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=None,
        help="<dataset>_<lang>, e.g. fleurs_de, mcv_fr, mls_es.",
    )
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--clean_mode", action="store_true", help="Use mode=clean instead of mode=verbatim.")
    parser.add_argument("--torch_compile", action="store_true", default=True)
    parser.add_argument("--no-torch-compile", dest="torch_compile", action="store_false")
    parser.add_argument("--compile_mode", type=str, default="default")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--no-streaming", dest="streaming", action="store_false")
    parser.set_defaults(streaming=False)
    main(parser.parse_args())
