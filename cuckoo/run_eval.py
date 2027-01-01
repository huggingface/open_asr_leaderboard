#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official Hugging Face Open ASR Leaderboard evaluation runner for Whisper-Large-v3 Cuckoo (v1.4.0).

Uses pure native CUDA C++17 batched GPU inference (`libcuckoo_whisper_cuda.so`, zero PyTorch overhead)
on NVIDIA GPUs, with fallback to single-clip API on Apple Silicon MLX / CPU.

Follows all Open ASR Leaderboard guidelines:
  - Dataset-independent synthetic warmup across length buckets up to max length (untimed).
  - Duration-sorted bounded call batches (`--call_size`, e.g. 4096 short-form, 64 VoiceCodeBench).
  - Single synchronized GPU batch call per bucket, amortized wall time `elapsed / len(audios)`.
  - Raw (un-normalized) predictions written via `normalizer/data_utils.py` (`write_manifest`).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import evaluate
import numpy as np
from huggingface_hub import hf_hub_download
from normalizer import data_utils, voice_code_bench
from tqdm import tqdm

_CUCKOO_REPO = Path(os.environ.get("CUCKOO_REPO_DIR", "/app/whisper-large-v3-cuckoo"))
if _CUCKOO_REPO.exists() and str(_CUCKOO_REPO) not in sys.path:
    sys.path.insert(0, str(_CUCKOO_REPO))

from run_whisper import load_whisper  # noqa: E402

wer_metric = evaluate.load("wer")

EXACT_WHISPER_LARGE_V3_PARAMS = 1_543_490_560  # 1.54B (exact openai/whisper-large-v3 parameter count)
SPH_FILENAME = "whisper_large_v3_cuckoo.sph"
SAMPLE_RATE = 16000


def _warmup_independent(
    model: Any,
    language: str,
    pi0: bool,
    max_tok: int,
    warmup_steps: int,
    warmup_batch_size: int,
    enc_batch_size: int,
    dec_batch_size: int,
    strict_gemv: bool,
) -> None:
    """Dataset-independent synthetic warmup across duration buckets (never inspects test data)."""
    if warmup_steps <= 0:
        return
    rng = np.random.default_rng(0)
    bucket_durs_s = [3.0, 12.0, 30.0]
    bs = max(1, int(warmup_batch_size))
    has_batch = hasattr(model, "transcribe_batch")
    for step in range(warmup_steps):
        dur = bucket_durs_s[step % len(bucket_durs_s)]
        n_samp = int(dur * SAMPLE_RATE)
        dummies = [(0.005 * rng.standard_normal(n_samp)).astype(np.float32) for _ in range(bs)]
        if has_batch:
            model.transcribe_batch(
                dummies,
                language=language,
                task="transcribe",
                pi0=pi0,
                max_tok=max_tok,
                enc_batch_size=enc_batch_size,
                dec_batch_size=dec_batch_size,
                strict_gemv=strict_gemv,
            )
        else:
            model.transcribe(dummies[0], language=language, task="transcribe", pi0=pi0, max_tok=max_tok)


def _iter_rows(dataset: Any, streaming: bool, call_size: int):
    """Yield source dataset rows in bounded buckets of size `call_size`."""
    if streaming:
        buf = []
        for row in dataset:
            buf.append(row)
            if len(buf) >= call_size:
                yield buf
                buf = []
        if buf:
            yield buf
        return
    total = len(dataset)
    for start in range(0, total, call_size):
        block = dataset[start : min(total, start + call_size)]
        n = len(block["audio"])
        yield [{key: vals[i] for key, vals in block.items()} for i in range(n)]


def _extract_vcb_meta(row: dict[str, Any], manifest_keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in manifest_keys:
        if key in row:
            out[key] = row[key]
        elif key == "audio_id" and "id" in row:
            out[key] = row["id"]
        else:
            out[key] = None
    return out


def main(args: argparse.Namespace) -> None:
    if args.call_size < 1:
        raise ValueError("--call_size must be >= 1")
    if args.max_eval_samples is not None and args.max_eval_samples == 0:
        raise ValueError("--max_eval_samples must be -1 (full split) or positive")
    if args.max_eval_samples is not None and args.max_eval_samples > 0 and data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args)):
        raise ValueError("Do not truncate a chunked dataset: WER requires complete parent sessions.")

    if args.sph:
        sph_path = Path(args.sph)
    else:
        sph_path = Path(
            hf_hub_download(
                repo_id=args.model_id,
                filename=SPH_FILENAME,
                revision=args.revision,
            )
        )

    device_str = f"cuda:{args.device}" if args.device >= 0 else None
    backend = args.backend
    if backend == "auto":
        backend = "cuda" if args.device >= 0 else "mlx"

    model = load_whisper(sph_path, backend=backend, device=device_str)
    print(f"Model size: {EXACT_WHISPER_LARGE_V3_PARAMS / 1e9:.2f}B parameters", flush=True)
    print(
        f"Container: {sph_path.name} ({sph_path.stat().st_size / 1e9:.2f} GB) | "
        f"backend={backend} | device={device_str or 'auto'} | "
        f"call_size={args.call_size} | enc_bs={args.enc_batch_size} | dec_bs={args.dec_batch_size} | strict_gemv={args.strict_gemv}",
        flush=True,
    )

    lang = args.language or "en"
    norm_lang = args.dataset_language or (lang if lang != "auto" else "en")
    pi0 = not args.no_pi0
    max_tok = args.max_new_tokens or 443

    # Dataset-independent synthetic warmup (untimed)
    _warmup_independent(
        model,
        language=lang,
        pi0=pi0,
        max_tok=max_tok,
        warmup_steps=args.warmup_steps,
        warmup_batch_size=args.warmup_batch_size,
        enc_batch_size=args.enc_batch_size,
        dec_batch_size=args.dec_batch_size,
        strict_gemv=args.strict_gemv,
    )

    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    is_chunked = data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args))

    dataset = data_utils.load_data(args)
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples!", flush=True)
        if args.streaming:
            dataset = dataset.take(args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))

    dataset = data_utils.prepare_data(dataset, sampling_rate=SAMPLE_RATE, normalize_text=not is_vcb)

    metadata_keys = (
        list(voice_code_bench.MANIFEST_KEYS)
        if is_vcb
        else list(data_utils.CHUNK_METADATA_KEYS)
        if is_chunked
        else []
    )

    all_results: dict[str, list[Any]] = {
        "audio_length_s": [],
        "transcription_time_s": [],
        "predictions": [],
        "references": [],
        "audio_filepath": [],
    }
    for key in metadata_keys:
        all_results[key] = []

    has_batch = hasattr(model, "transcribe_batch")
    count = 0

    for rows in tqdm(_iter_rows(dataset, args.streaming, args.call_size), desc="Batches..."):
        audios: list[np.ndarray] = []
        row_refs: list[str] = []
        row_paths: list[Any] = []
        row_meta: list[dict[str, Any]] = []

        for row in rows:
            wav = np.ascontiguousarray(row["audio"]["array"], dtype=np.float32)
            audios.append(wav)
            row_refs.append(row["original_text"])
            if hasattr(data_utils, "extract_audio_filepath_from_sample"):
                row_paths.append(data_utils.extract_audio_filepath_from_sample(row))
            else:
                row_paths.append(row["audio"].get("path"))
            if is_vcb:
                row_meta.append(_extract_vcb_meta(row, metadata_keys))
            elif is_chunked:
                row_meta.append({key: row.get(key) for key in metadata_keys})

        # Duration-sort descending within each bounded call_size bucket to minimize padding
        order = sorted(range(len(audios)), key=lambda i: (-len(audios[i]), str(row_paths[i] or i)))
        audios = [audios[i] for i in order]
        row_refs = [row_refs[i] for i in order]
        row_paths = [row_paths[i] for i in order]
        if metadata_keys:
            row_meta = [row_meta[i] for i in order]

        t0 = time.perf_counter()
        if has_batch:
            res_list = model.transcribe_batch(
                audios,
                language=lang,
                task="transcribe",
                pi0=pi0,
                max_tok=max_tok,
                enc_batch_size=args.enc_batch_size,
                dec_batch_size=args.dec_batch_size,
                strict_gemv=args.strict_gemv,
            )
            elapsed = time.perf_counter() - t0
            if len(res_list) != len(audios):
                raise RuntimeError(f"transcribe_batch returned {len(res_list)} items for {len(audios)} inputs")
            preds = [str(r.get("text", "")).strip() for r in res_list]
            share = elapsed / len(audios)
            times_s = [share] * len(audios)
        else:
            preds = []
            times_s = []
            for wav in audios:
                ts = time.perf_counter()
                r = model.transcribe(wav, language=lang, task="transcribe", pi0=pi0, max_tok=max_tok)
                times_s.append(time.perf_counter() - ts)
                preds.append(str(r.get("text", "")).strip())
            elapsed = sum(times_s)

        all_results["audio_length_s"].extend(len(w) / float(SAMPLE_RATE) for w in audios)
        all_results["transcription_time_s"].extend(times_s)
        all_results["predictions"].extend(preds)  # raw; normalization applied at scoring time
        all_results["references"].extend(row_refs)
        all_results["audio_filepath"].extend(row_paths)
        for key in metadata_keys:
            all_results[key].extend(m.get(key) for m in row_meta)

        count += len(audios)
        print(
            f"Processed {count} clips | batch={len(audios)} | wall={elapsed:.2f}s | "
            f"peak_vram={getattr(model, 'peak_cuda_gib', 0.0):.2f}GiB",
            flush=True,
        )

    if count == 0:
        raise ValueError("No evaluable samples found in dataset.")

    extra_fields = {
        key: all_results[key]
        for key in metadata_keys
        if any(v is not None for v in all_results[key])
    } or None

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
        extra_fields=extra_fields,
    )
    print("Results saved at path:", os.path.abspath(manifest_path), flush=True)

    tot_audio = sum(all_results["audio_length_s"])
    tot_time = max(sum(all_results["transcription_time_s"]), 1e-9)
    rtfx = round(tot_audio / tot_time, 2)

    if is_vcb:
        print("RTFx:", rtfx, flush=True)
        return

    if is_chunked:
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        references = [session["text"] for session in sessions]
        predictions = [session["pred_text"] for session in sessions]
    else:
        references = all_results["references"]
        predictions = all_results["predictions"]

    if norm_lang == "en":
        norm_refs = [data_utils.normalizer(r) for r in references]
        norm_preds = [data_utils.normalizer(p) for p in predictions]
    else:
        norm_refs = [data_utils.ml_normalizer(r, lang=norm_lang) for r in references]
        norm_preds = [data_utils.ml_normalizer(p, lang=norm_lang) for p in predictions]

    wer = round(100.0 * wer_metric.compute(references=norm_refs, predictions=norm_preds), 2)
    print(f"WER: {wer} % | RTFx: {rtfx}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open ASR Leaderboard evaluator for Whisper-Large-v3 Cuckoo (v1.4.0)")
    parser.add_argument(
        "--model_id",
        type=str,
        default="Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo",
        help="Model identifier on the Hugging Face Hub.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="5397437e61f054d620fa3ca5762ac7705dc95bfd",
        help="Pinned Hugging Face commit SHA for reproducible evaluation.",
    )
    parser.add_argument(
        "--sph",
        type=str,
        default=None,
        help="Optional local path to whisper_large_v3_cuckoo.sph (overrides HF download).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cuda_triton", "mlx"],
        help="Cuckoo inference backend (default: cuda on GPU, mlx on Apple Silicon).",
    )
    parser.add_argument("--dataset_path", type=str, default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--dataset_revision", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--call_size",
        "--batch_size",
        dest="call_size",
        type=int,
        default=4096,
        help="Bounded duration-sorted bucket size per transcribe_batch call (alias: --batch_size).",
    )
    parser.add_argument(
        "--enc_batch_size",
        type=int,
        default=0,
        help="CUDA encoder microbatch size (0 = dynamic VRAM auto-scaling up to 128).",
    )
    parser.add_argument(
        "--dec_batch_size",
        type=int,
        default=0,
        help="CUDA decoder batch size (0 = dynamic VRAM auto-scaling up to 256..512).",
    )
    parser.add_argument(
        "--strict_gemv",
        action="store_true",
        help="Use row-independent batched GEMV instead of cuBLAS TensorCore GEMM.",
    )
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=443)
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--warmup_batch_size", type=int, default=16)
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--dataset_language", type=str, default=None)
    parser.add_argument("--no_pi0", action="store_true")
    args = parser.parse_args()
    main(args)
