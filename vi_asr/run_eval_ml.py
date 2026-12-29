"""Multilingual ASR evaluation for nl1cs/vi-asr-2b (Vietnamese).

Evaluates the public ``nl1cs/vi-asr-2b`` Hugging Face Transformers
``CohereAsrV2ForConditionalGeneration`` checkpoint (2.15B parameters, BF16,
pure single-pass greedy decoding: ``num_beams=1``, ``do_sample=False``, with
``no_repeat_ngram_size=8`` loaded from the pinned ``generation_config.json``).

Decoding uses identical hyperparameters across all datasets:
- Prompt language: ``auto`` (passed as ``language=None`` to ``apply_transcription_request``)
  by default; references are always normalized with the dataset's true language (``vi``).
- Transcript mode: ``verbatim``.
- Pure greedy single-pass decoding (no ensemble, no multi-draft reranking).
- Parentheses are replaced with spaces via ``remove_brackets`` to match the repo's
  Cohere ASR evaluation convention (``cohere/run_eval.py`` and ``transformers/run_eval_ml.py``).
"""

import argparse
import io
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from normalizer import data_utils
from normalizer.eval_utils import align_manifests

SAMPLING_RATE = 16_000
SUPPORTED_LANGUAGES = {"vi"}
_WS_RE = re.compile(r"\s+")


def remove_brackets(text: str) -> str:
    """Separate parenthesized output and collapse whitespace."""
    return _WS_RE.sub(" ", text.replace("(", " ").replace(")", " ")).strip()


def decode_audio(audio: dict) -> np.ndarray:
    """Decode an encoded HF Audio entry to contiguous 16 kHz mono float32."""
    if audio.get("bytes") is not None:
        source = io.BytesIO(audio["bytes"])
    elif audio.get("path") is not None:
        source = audio["path"]
    else:
        raise ValueError("Audio row has neither bytes nor path.")
    waveform, rate = sf.read(source, dtype="float32")
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if waveform.ndim != 1 or waveform.size == 0 or rate <= 0:
        raise ValueError("Expected nonempty mono audio with positive sample rate.")
    if rate != SAMPLING_RATE:
        from librosa import resample

        waveform = resample(waveform, orig_sr=rate, target_sr=SAMPLING_RATE)
    return np.ascontiguousarray(waveform, dtype=np.float32)


def main(args: argparse.Namespace) -> None:
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    config_name = args.config_name
    norm_language = args.dataset_language or (
        config_name.rsplit("_", 1)[-1] if config_name else "vi"
    )
    if norm_language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"vi-asr supports {sorted(SUPPORTED_LANGUAGES)}, got dataset language '{norm_language}'."
        )
    prompt_language = None if args.language == "auto" else args.language

    device = f"cuda:{args.device}" if args.device >= 0 else "cpu"
    on_cuda = device.startswith("cuda")
    torch_dtype = getattr(torch, args.dtype)

    if on_cuda:
        torch.cuda.set_device(args.device)
        # Avoid cuDNN SDPA plan churn across incremental decoder lengths on Hopper.
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.set_float32_matmul_precision("high")

    processor = AutoProcessor.from_pretrained(args.model_id, revision=args.revision)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model_id,
        revision=args.revision,
        dtype=torch_dtype,
        attn_implementation=args.attn_implementation,
    )
    print(f"Model size: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")
    model.to(device)
    model.eval()

    @torch.inference_mode()
    def transcribe_batch(audios: list[np.ndarray]) -> list[str]:
        inputs = processor.apply_transcription_request(
            audios,
            language=prompt_language,
            transcript_mode=args.transcript_mode,
        )
        audio_chunk_index = inputs.pop("audio_chunk_index", None)
        inputs = {
            k: (v.to(device, dtype=torch_dtype) if v.is_floating_point() else v.to(device))
            for k, v in inputs.items()
        }
        if on_cuda:
            with torch.amp.autocast("cuda", dtype=torch_dtype):
                pred_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                    use_cache=True,
                )
        else:
            pred_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                num_beams=1,
                do_sample=False,
                use_cache=True,
            )
        decode_kwargs = {"skip_special_tokens": True}
        if audio_chunk_index is not None:
            decode_kwargs["audio_chunk_index"] = audio_chunk_index
        pred_text = processor.decode(pred_ids, **decode_kwargs)
        return [remove_brackets(t) for t in pred_text]

    if args.warmup_steps is not None and args.warmup_steps > 0:
        # Warm up on silence across fixed length buckets so nothing from the test set is used.
        print(f"Running {args.warmup_steps} synthetic warmup passes...")
        warmup_buckets = [
            (min(args.batch_size, 32), 2),
            (min(args.batch_size, 32), 6),
            (min(args.batch_size, 16), 15),
        ]
        for _ in range(args.warmup_steps):
            for count, seconds in warmup_buckets:
                dummy = [np.zeros(SAMPLING_RATE * seconds, dtype=np.float32)] * count
                transcribe_batch(dummy)
        if on_cuda:
            torch.cuda.synchronize(device=device)

    print(f"Loading dataset: {args.dataset} with config: {config_name}")
    dataset = load_dataset(
        args.dataset,
        config_name,
        split=args.split,
        streaming=args.streaming,
        revision=args.dataset_revision,
    )
    dataset = dataset.cast_column("audio", Audio(decode=False))
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        if args.streaming:
            dataset = dataset.take(args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))

    rows = []
    for sample in dataset:
        ref = data_utils.get_text(sample)
        if data_utils.is_target_text_in_range(ref):
            rows.append(
                (
                    ref,
                    sample["audio"],
                    data_utils.extract_audio_filepath_from_sample(sample),
                )
            )
    if not rows:
        raise ValueError(f"No evaluable samples found for {args.dataset}/{config_name}/{args.split}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        waves = list(pool.map(decode_audio, [r[1] for r in rows]))

    # Sort by duration to minimize padding waste within batches.
    order = sorted(range(len(waves)), key=lambda i: len(waves[i]))
    predictions = [""] * len(waves)
    durations = [len(w) / SAMPLING_RATE for w in waves]
    times = [0.0] * len(waves)

    for offset in range(0, len(order), args.batch_size):
        idxs = order[offset : offset + args.batch_size]
        batch_audios = [waves[i] for i in idxs]

        if on_cuda:
            torch.cuda.synchronize(device=device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            t0 = time.perf_counter()

        batch_preds = transcribe_batch(batch_audios)

        if on_cuda:
            end_event.record()
            torch.cuda.synchronize(device=device)
            elapsed = start_event.elapsed_time(end_event) / 1000.0
        else:
            elapsed = time.perf_counter() - t0

        per_sample_time = elapsed / len(idxs)
        for idx, pred in zip(idxs, batch_preds):
            predictions[idx] = pred
            times[idx] = per_sample_time

    references = [r[0] for r in rows]
    filepaths = [r[2] for r in rows]

    manifest_path = data_utils.write_manifest(
        references,
        predictions,
        args.model_id,
        args.dataset,
        config_name or "",
        args.split,
        audio_length=durations,
        transcription_time=times,
        audio_filepaths=filepaths,
    )
    print("Results saved at path:", os.path.abspath(manifest_path))

    manifest_data = data_utils.read_manifest(manifest_path)
    score = align_manifests([manifest_data], norm_language, multilingual=True, num_workers=1)[0]
    wer = round(100.0 * score["err_rate"], 2)
    rtfx = round(sum(durations) / sum(times), 2)
    print("WER:", wer, "%", "RTFx:", rtfx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="nl1cs/vi-asr-2b")
    parser.add_argument(
        "--revision",
        type=str,
        default="e6f662a6e7ff9bff835c4de2f4c59467ea0b7b27",
        help="Pinned model commit SHA.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="hf-audio/open-asr-leaderboard-multilingual-datasets",
    )
    parser.add_argument("--dataset_revision", type=str, default=None)
    parser.add_argument("--config_name", type=str, required=True, help="e.g. 'fleurs_vi' or 'mcv_vi'.")
    parser.add_argument(
        "--language",
        type=str,
        default="auto",
        help="Prompt language passed to the model ('auto' lets the model detect it).",
    )
    parser.add_argument(
        "--dataset_language",
        type=str,
        default="vi",
        help="Dataset reference normalization language ('vi').",
    )
    parser.add_argument("--transcript_mode", choices=("verbatim", "clean"), default="verbatim")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_eval_samples", type=int, default=-1)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--attn_implementation", type=str, default="sdpa")
    parser.add_argument("--warmup_steps", type=int, default=2)
    main(parser.parse_args())
