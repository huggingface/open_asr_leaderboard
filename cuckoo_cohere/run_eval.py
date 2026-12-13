#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official Hugging Face Open ASR Leaderboard evaluation runner for Cohere Transcribe 2.0 Cuckoo
(supports both 2.15B flagship and 456M Nano data-free 4-bit standalone .sph containers).

Uses pure native CUDA C++17 (`libcuckoo_cohere_cuda.so`, zero PyTorch overhead) on NVIDIA GPUs,
with automatic support for Apple Silicon MLX (`CuckooCohereMLX`) and pure CPU C++17 (`cuckoo_cohere`)
for local dry-runs.

Writes raw (un-normalized) transcripts via `normalizer/data_utils.py` (`write_manifest`) so
scoring, chunked Earnings-22 reassembly, and VoiceCodeBench CTEM grading follow leaderboard rules.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import evaluate
import numpy as np
from huggingface_hub import hf_hub_download
from normalizer import data_utils, voice_code_bench
from tqdm import tqdm

# Allow running both inside the HF Space (/app/cohere-transcribe-2-cuckoo) and locally
_CUCKOO_REPO = Path(os.environ.get("CUCKOO_REPO_DIR", "/app/cohere-transcribe-2-cuckoo"))
if _CUCKOO_REPO.exists() and str(_CUCKOO_REPO) not in sys.path:
    sys.path.insert(0, str(_CUCKOO_REPO))

from run_cohere import load_cohere  # noqa: E402

wer_metric = evaluate.load("wer")

# Pinned model metadata (exact base architecture total parameter counts)
MODEL_REGISTRY: dict[str, dict[str, object]] = {
    "Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo": {
        "sph_filename": "cohere_transcribe_2_cuckoo.sph",
        "default_revision": "09675512af4a81fa956a97d6127779d9f2f83c06",
        "params": 2_147_302_327,  # 2.15B (exact CohereLabs/cohere-transcribe-2.0 total parameters)
    },
    "Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo": {
        "sph_filename": "cohere_transcribe_2_nano_cuckoo.sph",
        "default_revision": "5359d0695316fecc636cd0fe873af50d98f4d30b",
        "params": 456_289_280,  # 0.46B (exact CohereLabs/cohere-transcribe-2.0-nano total parameters)
    },
}


def _resolve_model_meta(model_id: str, sph_override: str | None) -> tuple[str, str | None, int]:
    """Return (sph_filename, default_revision, exact_total_params) for the requested model."""
    if model_id in MODEL_REGISTRY:
        meta = MODEL_REGISTRY[model_id]
        return str(meta["sph_filename"]), str(meta["default_revision"]), int(meta["params"])
    hint = f"{model_id} {sph_override or ''}".lower()
    if "nano" in hint:
        return "cohere_transcribe_2_nano_cuckoo.sph", None, 456_289_280
    return "cohere_transcribe_2_cuckoo.sph", None, 2_147_302_327


def _resolve_transcript_mode(mode_arg: str, dataset_name: str, dataset_path: str) -> str:
    """Explicit transcript mode switch matching Cohere PR #325 and leaderboard conventions."""
    if mode_arg in ("clean", "verbatim"):
        return mode_arg
    ds = (dataset_name or "").strip().lower()
    dp = (dataset_path or "").strip().lower()
    # SPGISpeech references remove disfluencies (clean); all other default English sets use verbatim.
    if ds == "spgispeech" or dp.endswith("/spgispeech"):
        return "clean"
    return "verbatim"


def _warmup_independent(
    model,
    sampling_rate: int,
    language: str,
    mode: str,
    pnc: bool,
    max_new_tokens: int,
    n_steps: int,
) -> None:
    """Dataset-independent warmup on synthetic audio (never reads test set info)."""
    if n_steps <= 0:
        return
    rng = np.random.default_rng(0)
    durations_s = [3.0, 12.0]
    for i in range(n_steps):
        dur = durations_s[i % len(durations_s)]
        dummy = (0.005 * rng.standard_normal(int(dur * sampling_rate))).astype(np.float32)
        model.transcribe(
            dummy,
            language=language,
            mode=mode,
            pnc=pnc,
            max_new_tokens=max_new_tokens,
        )


def main(args: argparse.Namespace) -> None:
    sph_filename, default_revision, exact_params = _resolve_model_meta(args.model_id, args.sph)
    revision = args.revision or default_revision

    if args.sph:
        sph_path = Path(args.sph)
    else:
        sph_path = Path(
            hf_hub_download(
                repo_id=args.model_id,
                filename=sph_filename,
                revision=revision,
            )
        )

    backend = args.backend
    if backend == "auto":
        backend = "cuda" if args.device >= 0 else "mlx"

    model = load_cohere(
        sph_path,
        backend=backend,
        device=max(0, int(args.device)),
        threads=int(args.threads),
        cpu_bin=args.cpu_bin,
    )
    transcript_mode = _resolve_transcript_mode(args.mode, args.dataset, args.dataset_path)
    sampling_rate = 16000
    lang = args.language or "en"
    pnc = not args.no_pnc
    max_tok = args.max_new_tokens or 512

    print(f"Model size: {exact_params / 1e9:.2f}B parameters")
    print(
        f"Container: {sph_path.name} ({sph_path.stat().st_size / 1e9:.3f} GB) | "
        f"backend={backend} | device={args.device} | language={lang} | mode={transcript_mode} | pnc={pnc}"
    )

    # Dataset-independent warmup (untimed)
    _warmup_independent(model, sampling_rate, lang, transcript_mode, pnc, max_tok, args.warmup_steps)

    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    is_chunked = data_utils.is_chunked_dataset(args.dataset_path)

    dataset = data_utils.load_data(args)
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples!")
        if args.streaming:
            dataset = dataset.take(args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))

    dataset = data_utils.prepare_data(dataset, sampling_rate=sampling_rate, normalize_text=not is_vcb)

    def benchmark(batch: dict) -> dict:
        audios = [np.asarray(a["array"], dtype=np.float32) for a in batch["audio"]]
        minibatch_size = len(audios)
        batch["audio_length_s"] = [len(a) / float(sampling_rate) for a in audios]
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(batch, minibatch_size)

        preds: list[str] = []
        times_s: list[float] = []
        for wav in audios:
            t0 = time.perf_counter()
            res = model.transcribe(
                wav,
                language=lang,
                mode=transcript_mode,
                pnc=pnc,
                max_new_tokens=max_tok,
            )
            dt = time.perf_counter() - t0
            preds.append(str(res.get("text", "")).strip())
            times_s.append(dt)

        batch["transcription_time_s"] = times_s
        batch["predictions"] = preds  # raw; normalization applied at scoring time
        batch["references"] = batch["original_text"]  # raw; normalization applied at scoring time
        return batch

    dataset = dataset.map(
        benchmark,
        batch_size=args.batch_size,
        batched=True,
        remove_columns=["audio"],
    )

    metadata_keys = (
        voice_code_bench.MANIFEST_KEYS
        if is_vcb
        else data_utils.CHUNK_METADATA_KEYS
        if is_chunked
        else []
    )

    all_results: dict[str, list] = {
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
        args.dataset,
        args.split,
        audio_length=all_results["audio_length_s"],
        transcription_time=all_results["transcription_time_s"],
        audio_filepaths=all_results["audio_filepath"],
        extra_fields={key: all_results[key] for key in metadata_keys},
    )
    print("Results saved at path:", os.path.abspath(manifest_path))

    tot_audio = sum(all_results["audio_length_s"])
    tot_time = max(sum(all_results["transcription_time_s"]), 1e-9)
    rtfx = round(tot_audio / tot_time, 2)

    if is_vcb:
        print("RTFx:", rtfx)
        return

    if is_chunked:
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        references = [session["text"] for session in sessions]
        predictions = [session["pred_text"] for session in sessions]
    else:
        references = all_results["references"]
        predictions = all_results["predictions"]

    norm_refs = [data_utils.normalizer(r) for r in references]
    norm_preds = [data_utils.normalizer(p) for p in predictions]
    wer = round(100.0 * wer_metric.compute(references=norm_refs, predictions=norm_preds), 2)
    print(f"WER: {wer} % | RTFx: {rtfx}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open ASR Leaderboard evaluator for Cohere Transcribe 2.0 Cuckoo (2.15B & Nano 456M)")
    parser.add_argument(
        "--model_id",
        type=str,
        default="Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo",
        help="Model identifier on the Hugging Face Hub.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Pinned Hugging Face commit SHA (defaults to the model's pinned release SHA).",
    )
    parser.add_argument(
        "--sph",
        type=str,
        default=None,
        help="Optional local path to .sph container (overrides HF download).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mlx", "cpu"],
        help="Cuckoo inference backend (default: cuda on GPU, mlx on Apple Silicon).",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="hf-audio/open-asr-leaderboard",
        help="Dataset repository path.",
    )
    parser.add_argument(
        "--dataset_revision",
        type=str,
        default=None,
        help="Optional immutable dataset revision.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="",
        help="Dataset config name (empty string for single-config repos).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split (e.g. 'test').",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index (>=0) or -1 for local Apple Silicon MLX / CPU dry-run.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU thread count when --backend=cpu (0 = auto).",
    )
    parser.add_argument(
        "--cpu_bin",
        type=str,
        default=None,
        help="Optional path to compiled cuckoo_cohere CPU binary for local dry-runs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Dataset map batch size.",
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=None,
        help="Optional sample cap for smoke tests (None or -1 for full split).",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream dataset lazily (off by default for reproducible timings).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum decoded tokens per 35s energy-split window (Cohere Transcribe 2.0 native cap).",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=2,
        help="Number of dataset-independent synthetic warmup calls.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Cohere language code (default: en; supports 14 languages or 'auto').",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "clean", "verbatim"],
        help="Transcript mode ('auto': clean on SPGISpeech, verbatim elsewhere per Cohere PR #325).",
    )
    parser.add_argument(
        "--no_pnc",
        action="store_true",
        help="Disable punctuation and capitalization.",
    )
    args = parser.parse_args()
    main(args)
