"""Multilingual evaluation script for Trelis/streaming-transcription-1 on the Open ASR Leaderboard.

The audio encoder uses its trained 480 ms block-causal sliding-window attention mask
(left_ctx=96 tokens = 7.68 s), while the leaderboard harness performs offline
full-utterance greedy autoregressive decoding per clip.
"""
import argparse
import os
import time

os.environ.setdefault("HF_AUDIO_DECODER_BACKEND", "soundfile")

import evaluate
import numpy as np
import torch
from datasets import Audio, IterableDataset, load_dataset
from tqdm import tqdm

from normalizer import data_utils
from normalizer.eval_utils import normalize_compound_pairs
from trelis_streaming import SAMPLE_RATE, load

wer_metric = evaluate.load("wer")
PINNED_MODEL_REVISION = "5877b44b1217f7ec982df4780bd64cd96a9dbead"


def main(args):
    # Support both (--dataset=<repo> --config_name=<cfg>) and (--dataset_path=<repo> --dataset=<cfg>)
    if args.config_name:
        dataset_repo = args.dataset
        config_name = args.config_name
    else:
        dataset_repo = args.dataset_path
        config_name = args.dataset

    lang_code = args.language or (config_name.split("_", 1)[1] if "_" in config_name else "auto")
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

    dataset = load_dataset(dataset_repo, config_name, split=args.split, streaming=args.streaming)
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
        if "text" in batch:
            batch["references"] = [data_utils.get_text(s) if isinstance(s, dict) else s for s in batch["text"]]
        elif "sentence" in batch:
            batch["references"] = batch["sentence"]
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

    references, predictions, lengths, times = [], [], [], []
    for row in tqdm(iter(dataset), desc="Samples..."):
        ref = row["references"]
        if not data_utils.is_target_text_in_range(ref):
            continue
        references.append(ref)
        predictions.append(row["predictions"])
        lengths.append(row["audio_length_s"])
        times.append(row["transcription_time_s"])

    manifest_path = data_utils.write_manifest(
        references,
        predictions,
        args.model_id,
        dataset_repo,
        config_name,
        args.split,
        audio_length=lengths,
        transcription_time=times,
    )
    print("Results saved at path:", os.path.abspath(manifest_path))
    if device.type == "cuda":
        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024**2)
        print(f"Peak GPU memory: {peak_alloc_mib:.1f} MiB allocated, {peak_res_mib:.1f} MiB reserved")

    if lang_code == "en":
        norm_refs = [data_utils.normalizer(r) for r in references]
        norm_preds = [data_utils.normalizer(p) for p in predictions]
    else:
        norm_refs = [data_utils.ml_normalizer(r, lang=lang_code) for r in references]
        norm_preds = [data_utils.ml_normalizer(p, lang=lang_code) for p in predictions]
    wer_refs, wer_preds = normalize_compound_pairs(norm_refs, norm_preds)
    wer = round(100 * wer_metric.compute(references=wer_refs, predictions=wer_preds), 2)
    rtfx = round(sum(lengths) / sum(times), 2)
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
