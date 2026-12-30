"""English evaluation script for Trelis/streaming-transcription-1 on the Open ASR Leaderboard.

The audio encoder uses its trained 480 ms block-causal sliding-window attention mask
(left_ctx=96 tokens = 7.68 s), while the leaderboard harness performs offline
full-utterance greedy autoregressive decoding per clip.
"""
import argparse
import os
import time

import evaluate
import numpy as np
import torch
from datasets import IterableDataset
from tqdm import tqdm

from normalizer import data_utils, entity_audio
from normalizer import voice_code_bench
from normalizer.eval_utils import align_manifests
from trelis_streaming import SAMPLE_RATE, load

wer_metric = evaluate.load("wer")
PINNED_MODEL_REVISION = "5877b44b1217f7ec982df4780bd64cd96a9dbead"


def main(args):
    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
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
    print(f"Model size: {transcriber.num_parameters / 1e9:.2f}B parameters (torch_compile={transcriber.torch_compile})")

    if args.warmup_steps is not None and args.warmup_steps > 0:
        t0 = time.perf_counter()
        transcriber.warmup(batch_size=args.batch_size, language="en")
        print(f"Dataset-independent compile warmup finished in {time.perf_counter() - t0:.2f}s")

    dataset = data_utils.load_data(args)
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples!")
        if isinstance(dataset, IterableDataset):
            dataset = dataset.take(args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))
    dataset = data_utils.prepare_data(dataset, sampling_rate=SAMPLE_RATE, normalize_text=not is_vcb)
    dataset = entity_audio.prepare(dataset, args.dataset_path)

    def benchmark(batch):
        audios = [entity_audio.decode(audio)["array"] for audio in batch["audio"]]
        batch["audio_length_s"] = [len(a) / SAMPLE_RATE for a in audios]
        minibatch_size = len(audios)
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(batch, minibatch_size)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        preds = transcriber.transcribe(
            audios,
            language="en",
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        batch["transcription_time_s"] = minibatch_size * [elapsed / minibatch_size]
        batch["predictions"] = preds
        batch["references"] = batch["original_text"]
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

    is_chunked = data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args))
    metadata_keys = (
        voice_code_bench.MANIFEST_KEYS
        if is_vcb
        else data_utils.CHUNK_METADATA_KEYS
        if is_chunked
        else []
    )
    all_results = {
        "audio_length_s": [],
        "transcription_time_s": [],
        "predictions": [],
        "references": [],
        "audio_filepath": [],
    }
    all_results.update({key: [] for key in metadata_keys})

    for result in tqdm(iter(dataset), desc="Samples..."):
        for key in all_results:
            all_results[key].append(result[key])

    manifest_path = data_utils.write_manifest(
        all_results["references"],
        all_results["predictions"],
        args.model_id,
        args.dataset_path,
        args.dataset or "",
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

    rtfx = round(sum(all_results["audio_length_s"]) / sum(all_results["transcription_time_s"]), 2)
    if is_vcb:
        print("RTFx:", rtfx)
        return
    if is_chunked:
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        refs = [session["text"] for session in sessions]
        preds = [session["pred_text"] for session in sessions]
    else:
        refs = all_results["references"]
        preds = all_results["predictions"]

    norm_refs = [data_utils.normalizer(r) for r in refs]
    norm_preds = [data_utils.normalizer(p) for p in preds]
    wer = round(100 * wer_metric.compute(references=norm_refs, predictions=norm_preds), 2)
    aligned = align_manifests([[{"text": r, "pred_text": p} for r, p in zip(refs, preds)]])[0]
    official_wer = round(100 * aligned["err_rate"], 2)
    print("WER:", wer, "%", "Official WER:", official_wer, "%", "RTFx:", rtfx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Trelis/streaming-transcription-1")
    parser.add_argument(
        "--model_revision",
        type=str,
        default=PINNED_MODEL_REVISION,
        help="Pinned Hugging Face commit SHA for Trelis/streaming-transcription-1.",
    )
    parser.add_argument("--dataset_path", type=str, default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--dataset", type=str, default="")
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
