#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official Hugging Face Open ASR Leaderboard evaluation runner for Cohere Transcribe 2.0 Cuckoo (v1.1.0)
(supports both 2.15B flagship and 456M Nano data-free 4-bit standalone .sph containers).

Aligned 1-for-1 with upstream `cohere/run_eval.py` and @ebezzam Open ASR Leaderboard guidelines:
  - Dataset-independent synthetic warmup across length buckets up to 35s (untimed).
  - Bounded `call_size` (8192 short-form, 64 VoiceCodeBench) with descending duration sort.
  - Single synchronized GPU batched call (`model.transcribe_batch`, ENC=256 / DEC=1024 on H200).
  - `remove_brackets(text)` applied to predictions before manifest write (matches upstream Cohere).
  - `STANDALONE_DATASET_REPOS` manifest identity (Earnings22-Cleaned-AA-chunked, Monsoon_en_IN_test).
  - Supports `--language auto` + `--dataset_language` for multilingual WER/CER scoring.
  - Explicit `--mode clean` vs `--mode verbatim` (no hidden auto-override unless requested).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import evaluate
import numpy as np
from huggingface_hub import hf_hub_download
from normalizer import data_utils, voice_code_bench
from tqdm import tqdm

_CUCKOO_REPO = Path(os.environ.get("CUCKOO_REPO_DIR", "/app/cohere-transcribe-2-cuckoo"))
if _CUCKOO_REPO.exists() and str(_CUCKOO_REPO) not in sys.path:
    sys.path.insert(0, str(_CUCKOO_REPO))

from run_cohere import load_cohere  # noqa: E402

wer_metric = evaluate.load("wer")

SAMPLE_RATE = 16000
_WS_RE = re.compile(r"\s+")

STANDALONE_DATASET_REPOS = {
    "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked",
    "VoiceArena/Monsoon_en_IN_test",
}

MODEL_REGISTRY: dict[str, dict[str, object]] = {
    "Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo": {
        "sph_filename": "cohere_transcribe_2_cuckoo.sph",
        "default_revision": "09675512af4a81fa956a97d6127779d9f2f83c06",
        "params": 2_147_302_327,
    },
    "Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo": {
        "sph_filename": "cohere_transcribe_2_nano_cuckoo.sph",
        "default_revision": "5359d0695316fecc636cd0fe873af50d98f4d30b",
        "params": 456_289_280,
    },
}


def remove_brackets(text: str) -> str:
    """Match upstream cohere/run_eval.py: separate parenthesized output and collapse whitespace."""
    return _WS_RE.sub(" ", text.replace("(", " ").replace(")", " ")).strip()


def manifest_dataset_identity(args: argparse.Namespace) -> tuple[str, str]:
    """Use upstream repo-slug__split IDs for standalone HF dataset repos."""
    if args.dataset_path in STANDALONE_DATASET_REPOS:
        return Path(args.dataset_path).name, ""
    return args.dataset_path, args.dataset


def _resolve_model_meta(model_id: str, sph_override: str | None) -> tuple[str, str | None, int]:
    if model_id in MODEL_REGISTRY:
        meta = MODEL_REGISTRY[model_id]
        return str(meta["sph_filename"]), str(meta["default_revision"]), int(meta["params"])
    hint = f"{model_id} {sph_override or ''}".lower()
    if "nano" in hint:
        return "cohere_transcribe_2_nano_cuckoo.sph", None, 456_289_280
    return "cohere_transcribe_2_cuckoo.sph", None, 2_147_302_327


def _warmup_independent(
    model: Any,
    language: str,
    mode: str,
    pnc: bool,
    max_new_tokens: int,
    warmup_steps: int,
    warmup_batch_size: int,
    enc_batch_size: int,
    dec_batch_size: int,
    strict_gemv: bool,
) -> None:
    """Dataset-independent synthetic warmup across duration buckets up to 35s (untimed)."""
    if warmup_steps <= 0:
        return
    rng = np.random.default_rng(0)
    bucket_durs_s = [3.0, 12.0, 35.0]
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
                mode=mode,
                pnc=pnc,
                max_new_tokens=max_new_tokens,
                enc_batch_size=enc_batch_size,
                dec_batch_size=dec_batch_size,
                strict_gemv=strict_gemv,
            )
        else:
            model.transcribe(dummies[0], language=language, mode=mode, pnc=pnc, max_new_tokens=max_new_tokens)


def _iter_rows(dataset: Any, streaming: bool, call_size: int):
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
    if args.max_eval_samples is not None and args.max_eval_samples > 0 and data_utils.is_chunked_dataset(args.dataset_path):
        raise ValueError("Do not truncate a chunked dataset: WER requires complete parent sessions.")
    if args.language == "auto" and not args.dataset_language:
        raise ValueError("--dataset_language is required when --language is 'auto' for reference normalization.")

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
    transcript_mode = args.mode
    lang = args.language or "auto"
    norm_lang = args.dataset_language or lang
    pnc = not args.no_pnc
    max_tok = args.max_new_tokens or 512

    print(f"Model size: {exact_params / 1e9:.2f}B parameters", flush=True)
    print(
        f"Container: {sph_path.name} ({sph_path.stat().st_size / 1e9:.3f} GB) | "
        f"backend={backend} | device={args.device} | language={lang} (norm={norm_lang}) | "
        f"mode={transcript_mode} | pnc={pnc} | call_size={args.call_size} | "
        f"enc_bs={args.enc_batch_size} | dec_bs={args.dec_batch_size} | strict_gemv={args.strict_gemv}",
        flush=True,
    )

    # Dataset-independent synthetic warmup (untimed)
    _warmup_independent(
        model,
        language=lang,
        mode=transcript_mode,
        pnc=pnc,
        max_new_tokens=max_tok,
        warmup_steps=args.warmup_steps,
        warmup_batch_size=args.warmup_batch_size,
        enc_batch_size=args.enc_batch_size,
        dec_batch_size=args.dec_batch_size,
        strict_gemv=args.strict_gemv,
    )

    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    is_chunked = data_utils.is_chunked_dataset(args.dataset_path)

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

        # Duration-sort descending within each bounded call_size bucket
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
                mode=transcript_mode,
                pnc=pnc,
                max_new_tokens=max_tok,
                enc_batch_size=args.enc_batch_size,
                dec_batch_size=args.dec_batch_size,
                strict_gemv=args.strict_gemv,
            )
            elapsed = time.perf_counter() - t0
            if len(res_list) != len(audios):
                raise RuntimeError(f"transcribe_batch returned {len(res_list)} items for {len(audios)} inputs")
            preds = [remove_brackets(str(r.get("text", ""))) for r in res_list]
            share = elapsed / len(audios)
            times_s = [share] * len(audios)
        else:
            preds = []
            times_s = []
            for wav in audios:
                ts = time.perf_counter()
                r = model.transcribe(wav, language=lang, mode=transcript_mode, pnc=pnc, max_new_tokens=max_tok)
                times_s.append(time.perf_counter() - ts)
                preds.append(remove_brackets(str(r.get("text", ""))))
            elapsed = sum(times_s)

        all_results["audio_length_s"].extend(len(w) / float(SAMPLE_RATE) for w in audios)
        all_results["transcription_time_s"].extend(times_s)
        all_results["predictions"].extend(preds)
        all_results["references"].extend(row_refs)
        all_results["audio_filepath"].extend(row_paths)
        for key in metadata_keys:
            all_results[key].extend(m.get(key) for m in row_meta)

        count += len(audios)
        print(
            f"Processed {count} clips | batch={len(audios)} | wall={elapsed:.2f}s | "
            f"peak_vram={getattr(model, 'peak_vram_alloc_gib', 0.0):.2f}GiB",
            flush=True,
        )

    if count == 0:
        raise ValueError("No evaluable samples found in dataset.")

    extra_fields = {
        key: all_results[key]
        for key in metadata_keys
        if any(v is not None for v in all_results[key])
    } or None

    manifest_ds_path, manifest_ds = manifest_dataset_identity(args)
    manifest_path = data_utils.write_manifest(
        all_results["references"],
        all_results["predictions"],
        args.model_id,
        manifest_ds_path,
        manifest_ds,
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
    parser = argparse.ArgumentParser(description="Open ASR Leaderboard evaluator for Cohere Transcribe 2.0 Cuckoo (v1.1.0)")
    parser.add_argument("--model_id", type=str, default="Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--sph", type=str, default=None)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "mlx", "cpu"])
    parser.add_argument("--dataset_path", type=str, default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--dataset_revision", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--cpu_bin", type=str, default=None)
    parser.add_argument(
        "--call_size",
        "--batch_size",
        dest="call_size",
        type=int,
        default=8192,
        help="Bounded duration-sorted bucket size per transcribe_batch call (alias: --batch_size).",
    )
    parser.add_argument("--enc_batch_size", type=int, default=0, help="CUDA encoder microbatch size (0=auto up to 256).")
    parser.add_argument("--dec_batch_size", type=int, default=0, help="CUDA decoder batch size (0=auto up to 1024).")
    parser.add_argument("--strict_gemv", action="store_true", help="Use row-independent batched GEMV instead of cuBLAS GEMM.")
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--warmup_batch_size", type=int, default=16)
    parser.add_argument("--language", type=str, default="auto")
    parser.add_argument("--dataset_language", type=str, default="en")
    parser.add_argument("--mode", type=str, default="verbatim", choices=["verbatim", "clean"])
    parser.add_argument("--no_pnc", action="store_true")
    args = parser.parse_args()
    main(args)
