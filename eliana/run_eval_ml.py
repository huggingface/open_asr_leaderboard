"""Multilingual ASR evaluation for Eliana-ASR (Vietnamese).

Eliana-ASR-2.0-vi (https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi) is a Vietnamese CTC model
(363M parameters, CC BY-NC-SA 4.0) installed from PyPI as `eliana-asr`. One set of weights serves
offline and 0.48 s streaming decoding; this script evaluates the offline mode.

Decoding is the model's default: greedy CTC with the blank penalty stored in the checkpoint's config,
no language model, no prompt. The model writes lowercase text without punctuation and spells numbers
out in words. Audio longer than 28 s is split at the quietest point before each 28 s limit by the
package itself (the longest clip in the Vietnamese sets is far shorter).

`--batch_size` is the number of clips handed to the model per call; inside a call the package groups
clips by length into forward passes of up to `--batch_seconds` seconds of audio.
"""

import argparse
import os
import time

import evaluate
import numpy as np
import torch
from datasets import Audio
from eliana_asr import ElianaASR
from tqdm import tqdm

from normalizer import data_utils
from normalizer.eval_utils import normalize_compound_pairs

wer_metric = evaluate.load("wer")

SAMPLING_RATE = 16_000
SUPPORTED_LANGUAGES = {"vi"}


def main(args):
    config_name = args.config_name
    language = args.language or (config_name.rsplit("_", 1)[-1] if config_name else "vi")
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Eliana-ASR supports {sorted(SUPPORTED_LANGUAGES)}, got '{language}'.")

    device = f"cuda:{args.device}" if args.device >= 0 else "cpu"
    asr = ElianaASR.from_pretrained(args.model_id, revision=args.revision, device=device)
    print(f"Model size: {sum(p.numel() for p in asr.model.parameters()) / 1e9:.2f}B parameters")

    def transcribe_batch(audios):
        return asr.transcribe(audios, sample_rate=SAMPLING_RATE, batch_seconds=args.batch_seconds)

    def benchmark(batch):
        audios = [np.asarray(audio["array"], dtype=np.float32) for audio in batch["audio"]]
        minibatch_size = len(audios)
        batch["audio_length_s"] = [len(audio["array"]) / audio["sampling_rate"] for audio in batch["audio"]]
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(batch, minibatch_size)

        on_cuda = device.startswith("cuda")
        if on_cuda:
            torch.cuda.synchronize(device=device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            start_time = time.perf_counter()

        pred_text = transcribe_batch(audios)

        if on_cuda:
            end_event.record()
            torch.cuda.synchronize(device=device)
            runtime = start_event.elapsed_time(end_event) / 1000.0
        else:
            runtime = time.perf_counter() - start_time

        batch["transcription_time_s"] = minibatch_size * [runtime / minibatch_size]
        batch["predictions"] = pred_text  # raw; normalization applied at scoring time
        batch["references"] = batch["text"]
        return batch

    if args.warmup_steps is not None and args.warmup_steps > 0:
        # Warm up on silence of every length bucket up to 30 s, so nothing about the test set is used.
        print(f"Running {args.warmup_steps} warmup steps...")
        for _ in range(args.warmup_steps):
            for seconds in (2, 5, 10, 20, 30):
                transcribe_batch([np.zeros(SAMPLING_RATE * seconds, dtype=np.float32)] * args.batch_size)

    print(f"Loading dataset: {args.dataset} with config: {config_name}")
    dataset = data_utils.load_multilingual_dataset(args, config_name)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        if args.streaming:
            dataset = dataset.take(args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))
    dataset = dataset.map(benchmark, batch_size=args.batch_size, batched=True, remove_columns=["audio"])
    if data_utils.is_davidai_config(args.config_name):
        return data_utils.finish_davidai_evaluation(dataset, args, language)

    all_results = {"audio_length_s": [], "transcription_time_s": [], "predictions": [], "references": [],
                   "audio_filepath": []}
    for result in tqdm(iter(dataset), desc="Samples..."):
        for key in all_results:
            all_results[key].append(result[key])

    # Filter empty references (consistent with English pipeline)
    filtered = [row for row in zip(all_results["references"], all_results["predictions"],
                                   all_results["audio_length_s"], all_results["transcription_time_s"],
                                   all_results["audio_filepath"])
                if data_utils.is_target_text_in_range(row[0])]
    if filtered:
        keys = ("references", "predictions", "audio_length_s", "transcription_time_s", "audio_filepath")
        all_results = {key: list(values) for key, values in zip(keys, zip(*filtered))}

    manifest_path = data_utils.write_manifest(
        all_results["references"],
        all_results["predictions"],
        args.model_id,
        args.dataset,
        config_name or "",
        args.split,
        audio_length=all_results["audio_length_s"],
        transcription_time=all_results["transcription_time_s"],
        audio_filepaths=all_results["audio_filepath"],
    )
    print("Results saved at path:", os.path.abspath(manifest_path))

    norm_refs = [data_utils.ml_normalizer(r, lang=language) for r in all_results["references"]]
    norm_preds = [data_utils.ml_normalizer(p, lang=language) for p in all_results["predictions"]]
    wer_refs, wer_preds = normalize_compound_pairs(norm_refs, norm_preds)
    wer = round(100 * wer_metric.compute(references=wer_refs, predictions=wer_preds), 2)
    rtfx = round(sum(all_results["audio_length_s"]) / sum(all_results["transcription_time_s"]), 2)
    print("WER:", wer, "%", "RTFx:", rtfx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="nhathoangdev/Eliana-ASR-2.0-vi")
    parser.add_argument("--revision", type=str, default="7215286ed2d112a70132a7aff0bbd10c60111d8b",
                        help="Model revision (commit SHA) to evaluate.")
    parser.add_argument("--dataset", type=str, default="hf-audio/open-asr-leaderboard-multilingual-datasets",
                        help="Dataset name, e.g. 'hf-audio/open-asr-leaderboard-multilingual-datasets'.")
    parser.add_argument("--dataset_revision", type=str, default=None, help="Dataset repo revision (commit sha) to load; default: the latest.")
    parser.add_argument("--config_name", type=str, default=None, help="Dataset config, e.g. 'fleurs_vi'.")
    parser.add_argument("--language", type=str, default=None, help="Language code ('vi').")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=int, default=-1, help="-1 for CPU, 0 for the first GPU and so on.")
    parser.add_argument("--batch_size", type=int, default=256, help="Clips per call to the model.")
    parser.add_argument("--batch_seconds", type=float, default=3000.0,
                        help="Seconds of audio per forward pass inside a call.")
    parser.add_argument("--max_eval_samples", type=int, default=None,
                        help="Number of samples to evaluate; e.g. 64 for a quick test.")
    parser.add_argument("--streaming", action="store_true",
                        help="Stream the dataset instead of downloading it before the evaluation.")
    parser.add_argument("--warmup_steps", type=int, default=2, help="Warmup passes on silence (not timed).")
    args = parser.parse_args()
    main(args)
