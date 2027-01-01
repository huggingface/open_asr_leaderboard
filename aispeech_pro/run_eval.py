"""Open ASR Leaderboard evaluation (English short-form) for AISpeech/aispeech-ASR-pro-1212-hf.

Loads the bundled single-process ensemble (`ProAW5PlusEngine`) from a pinned Hugging Face Hub
revision (or a local checkout directory) and runs per-utterance algorithmic routing with identical
hyperparameters across all datasets and dataset-independent synthetic warmup. Uses
`normalizer/data_utils.py` for dataset loading, raw un-normalized manifest writing, and official
compound-aligned scoring.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from tqdm import tqdm

from normalizer import data_utils, voice_code_bench
from normalizer.eval_utils import align_manifests

torch.set_float32_matmul_precision("high")
SAMPLING_RATE = 16_000


def _resolve_repo_root(model_id: str, revision: str | None) -> Path:
    local_path = Path(model_id)
    if local_path.is_dir():
        return local_path.resolve()
    cached = snapshot_download(repo_id=model_id, revision=revision)
    return Path(cached).resolve()


def _safe_audio_id(sample: dict) -> str:
    """Return a unique, privacy-safe relative audio identifier matching official manifest conventions."""
    raw = str((sample.get("audio") or {}).get("path") or "").strip()
    clean_path = os.path.basename(raw) if raw else ""

    sid = sample.get("id")
    if isinstance(sid, str):
        sid = sid.strip()
        if sid and "/" in sid and not os.path.isabs(sid) and (not clean_path or os.path.basename(sid) == clean_path):
            return sid
    if clean_path:
        return clean_path
    return sid if isinstance(sid, str) and sid and not os.path.isabs(sid) else ""


def _write_partial_manifest(
    basedir: str,
    references: list,
    transcriptions: list,
    model_id: str,
    dataset_path: str,
    dataset_name: str,
    split: str,
    audio_length: list,
    transcription_time: list,
    audio_filepaths: list,
    extra_fields: dict | None = None,
) -> str:
    os.makedirs(basedir, exist_ok=True)
    m_id = model_id.replace("/", "-")
    d_path = dataset_path.replace("/", "-")
    d_name = dataset_name.replace("/", "-")
    manifest_path = os.path.join(basedir, f"MODEL_{m_id}_DATASET_{d_path}_{d_name}_{split}.jsonl")
    extra_fields = extra_fields or {}
    with open(manifest_path, "w", encoding="utf-8") as f:
        for idx, (text, transcript, dur, tm, ap) in enumerate(
            zip(references, transcriptions, audio_length, transcription_time, audio_filepaths)
        ):
            datum = {
                "audio_filepath": ap if ap else f"sample_{idx}",
                "duration": dur,
                "time": tm,
                "text": text,
                "pred_text": transcript,
                **{name: values[idx] for name, values in extra_fields.items()},
            }
            f.write(f"{json.dumps(datum, ensure_ascii=False)}\n")
    return manifest_path


def main(args: argparse.Namespace) -> None:
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if args.device < 0:
        raise ValueError("AISpeech/aispeech-ASR-pro-1212-hf requires a CUDA GPU (set --device >= 0).")

    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    is_chunked = data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args))
    is_sliced_split = ("[" in args.split or "]" in args.split)
    if is_chunked and is_sliced_split:
        raise ValueError(
            f"Chunked datasets cannot be evaluated with split slice syntax ({args.split!r}) because slicing "
            "truncates call sessions against full-call references. Use --split test --max_eval_samples K to "
            "evaluate K complete sessions."
        )
    max_s = args.max_eval_samples if (args.max_eval_samples is not None and args.max_eval_samples > 0) else None
    is_partial = (max_s is not None) or is_sliced_split

    device = f"cuda:{args.device}"
    repo_root = _resolve_repo_root(args.model_id, args.revision)
    src_dir = repo_root / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Expected src/ directory inside model repository: {repo_root}")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from aispeech_pro import ProAW5PlusEngine

    engine = ProAW5PlusEngine(repo_root=repo_root, device=device, batch_size=args.batch_size)
    print(f"Model size: {engine.total_parameters() / 1e9:.2f}B parameters", flush=True)

    if args.warmup_steps is not None and args.warmup_steps > 0:
        warmup_s = engine.warmup()
        print(f"Dataset-independent synthetic warmup completed in {warmup_s:.2f}s", flush=True)

    dataset = data_utils.prepare_data(data_utils.load_data(args), sampling_rate=SAMPLING_RATE, normalize_text=not is_vcb)
    if max_s is not None and not is_chunked:
        if hasattr(dataset, "select"):
            dataset = dataset.select(range(min(max_s, len(dataset))))
        else:
            dataset = dataset.take(max_s)

    metadata_keys = (
        voice_code_bench.MANIFEST_KEYS if is_vcb else (data_utils.CHUNK_METADATA_KEYS if is_chunked else [])
    )
    all_results: dict[str, list] = {
        "audio_length_s": [],
        "transcription_time_s": [],
        "predictions": [],
        "references": [],
        "audio_filepath": [],
    }
    all_results.update({k: [] for k in metadata_keys})

    chunk_size = max(1, int(args.chunk_size))
    buf_audios: list[np.ndarray] = []
    buf_refs: list[str] = []
    buf_paths: list[str] = []
    buf_meta: dict[str, list] = {k: [] for k in metadata_keys}

    def flush_buffer() -> None:
        if not buf_audios:
            return
        n = len(buf_audios)
        lengths = [len(a) / SAMPLING_RATE for a in buf_audios]
        torch.cuda.synchronize(device=device)
        t0 = time.perf_counter()
        pred_text, _info = engine.transcribe(
            buf_audios, chunk_size=chunk_size, long_s=args.long_s, window_s=args.window_s
        )
        torch.cuda.synchronize(device=device)
        runtime = time.perf_counter() - t0
        all_results["audio_length_s"].extend(lengths)
        all_results["transcription_time_s"].extend(n * [runtime / n])
        all_results["predictions"].extend(pred_text)
        all_results["references"].extend(buf_refs)
        all_results["audio_filepath"].extend(buf_paths)
        for k in metadata_keys:
            all_results[k].extend(buf_meta[k])
            buf_meta[k].clear()
        buf_audios.clear()
        buf_refs.clear()
        buf_paths.clear()

    seen_parents: set = set()
    for sample in tqdm(iter(dataset), desc="Samples..."):
        if max_s is not None and is_chunked:
            pid = sample.get("parent_id")
            if pid not in seen_parents:
                if len(seen_parents) >= max_s:
                    continue
                seen_parents.add(pid)
        audio = sample["audio"]
        buf_audios.append(np.asarray(audio["array"], dtype=np.float32))
        buf_refs.append(sample["original_text"])
        buf_paths.append(_safe_audio_id(sample))
        for k in metadata_keys:
            buf_meta[k].append(sample[k])
        if len(buf_audios) >= chunk_size:
            flush_buffer()
    flush_buffer()

    if not all_results["references"]:
        raise RuntimeError(
            "No valid evaluation samples were produced after dataset filtering; refusing to write an empty manifest."
        )

    manifest_model_id = args.manifest_model_id or args.model_id
    if is_partial:
        safe_split = args.split.replace("[", "_").replace("]", "").replace(":", "-")
        if max_s is not None:
            safe_split = f"{safe_split}_max{max_s}"
        manifest_path = _write_partial_manifest(
            "./results_partial/",
            all_results["references"],
            all_results["predictions"],
            manifest_model_id,
            args.dataset_path,
            args.dataset or "",
            safe_split,
            audio_length=all_results["audio_length_s"],
            transcription_time=all_results["transcription_time_s"],
            audio_filepaths=all_results["audio_filepath"],
            extra_fields={k: all_results[k] for k in metadata_keys} or None,
        )
    else:
        manifest_path = data_utils.write_manifest(
            all_results["references"],
            all_results["predictions"],
            manifest_model_id,
            args.dataset_path,
            args.dataset or "",
            args.split,
            audio_length=all_results["audio_length_s"],
            transcription_time=all_results["transcription_time_s"],
            audio_filepaths=all_results["audio_filepath"],
            extra_fields={k: all_results[k] for k in metadata_keys} or None,
        )
    print("Results saved at path:", os.path.abspath(manifest_path), flush=True)

    rtfx = round(sum(all_results["audio_length_s"]) / max(sum(all_results["transcription_time_s"]), 1e-9), 2)
    peak_vram = round(torch.cuda.max_memory_allocated(device=device) / 2**30, 2)
    if is_vcb:
        print(f"RTFx: {rtfx} | Peak VRAM: {peak_vram} GiB", flush=True)
        return

    if is_chunked:
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        refs, preds = [s["text"] for s in sessions], [s["pred_text"] for s in sessions]
    else:
        refs, preds = all_results["references"], all_results["predictions"]

    counts = align_manifests([[{"text": r, "pred_text": p} for r, p in zip(refs, preds)]], num_workers=1)[0]
    print(
        f"Official WER (compound-aligned): {round(100.0 * counts['err_rate'], 2)} % | "
        f"RTFx: {rtfx} | Peak VRAM: {peak_vram} GiB",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        type=str,
        default="AISpeech/aispeech-ASR-pro-1212-hf",
        help="Hugging Face Hub model repo ID or local checkout directory.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Pinned Hub commit SHA or tag for --model_id.",
    )
    parser.add_argument(
        "--manifest_model_id",
        type=str,
        default=None,
        help="Model ID recorded in output manifest filename (defaults to --model_id).",
    )
    parser.add_argument("--dataset_path", type=str, default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--dataset_revision", type=str, default=None)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--chunk_size", type=int, default=1024)
    parser.add_argument("--long_s", type=int, default=40)
    parser.add_argument("--window_s", type=int, default=30)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=1)
    parser.add_argument("--streaming", action="store_true")
    main(parser.parse_args())
