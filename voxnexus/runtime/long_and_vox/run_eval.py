#!/usr/bin/env python3
"""VoxNexus ONNX: full-context offline or cached 0.96 s streaming.

OfflineRecognizer loads offline/; OnlineRecognizer loads onnx/.
Dataset loading, raw manifest writing and scoring use the pinned HF normalizer.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np
from batch_geometry import plan_groups, decode_groups, frontend_elements, attention_elements, MAX_CUDNN_ELEMENTS

MODEL_ID = "voxnexusai/VoxNexus-ASR-en-24M-v1"
MODEL_REVISION = "3cba5130733e322232590b03c31762eb635064a8"
LEADERBOARD_REVISION = "cea6c491699709041dcc16da057133857c439ff9"
ASSET_SHA256 = {
    "encoder.onnx": "24b57b5afa0eed26e5514aecf4ad6c8804b06cd4e62b9c7d3b1ccf3102a2fec5",
    "decoder.onnx": "0efa876c7abb5f57ab55d73fa9c47f178851166ad7a381e2cd65f00f2bb71681",
    "joiner.onnx": "74ec2672f1a2fb4c2fb3f8539dedeb6676c984a1d4d0597ab29a18896b3d20ef",
    "tokens.txt": "c3a1239dd3078f0fed1104c6cc51c2eccfcfec0a0b7db1bf5097cc30acdd889a",
}
SAMPLE_RATE = 16000
CHUNK_SECONDS = 0.96
CHUNK_SAMPLES = 15360
DECODE = {"decoding_method": "modified_beam_search", "max_active_paths": 4,
          "blank_penalty": 0.0}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["offline", "streaming"])
    p.add_argument("--model_id", default=MODEL_ID)
    p.add_argument("--revision", default=MODEL_REVISION)
    p.add_argument("--local_model_dir", type=Path,
                   help="Directory containing the four pinned FP32 assets")
    p.add_argument("--dataset_path", help="Official HF dataset repository")
    p.add_argument("--dataset", default="", help="HF config, or empty for own-repo sets")
    p.add_argument("--dataset_revision", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--provider", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--batch_size", type=int,
                   help="Required for dataset runs; select after H200 capacity validation")
    p.add_argument("--batch_policy", choices=["fixed", "length_safe"], default="fixed",
                   help="Explicit opt-in to ordered length-dependent offline CUDA batches; fixed fails before unsafe tensor allocation")
    p.add_argument("--num_threads", type=int, default=1)
    p.add_argument("--warmup_batches", type=int, default=1)
    p.add_argument("--max_eval_samples", type=int, default=-1,
                   help="Positive values mark a partial smoke test, never a full result")
    p.add_argument("--output_dir", type=Path, default=Path("outputs"))
    p.add_argument("--smoke_test", action="store_true",
                   help="Decode synthetic silence only; no dataset access or scoring")
    args = p.parse_args(argv)
    if args.model_id != MODEL_ID:
        p.error("This runner is for the pinned VoxNexus English model only")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        p.error("--revision must be a full model commit SHA, not main")
    if args.batch_size is not None and args.batch_size < 1:
        p.error("--batch_size must be positive")
    if args.num_threads < 1 or args.warmup_batches < 1:
        p.error("--num_threads and --warmup_batches must be positive")
    if args.max_eval_samples != -1 and args.max_eval_samples < 1:
        p.error("--max_eval_samples must be positive or -1")
    if args.smoke_test:
        if args.dataset_path:
            p.error("--smoke_test does not accept a dataset")
        args.batch_size = args.batch_size or 2
    elif not args.dataset_path or args.batch_size is None:
        p.error("Dataset runs require --dataset_path and --batch_size")
    # HF's dataset streaming flag is independent of ASR inference mode.
    args.streaming = False
    if args.batch_policy == "length_safe" and args.mode != "offline":
        p.error("length_safe is only implemented for the pinned offline CUDA encoder")
    return args


def verify_assets(model_dir, mode):
    observed = {}
    expected_hashes = dict(ASSET_SHA256)
    if mode == "offline":
        expected_hashes["encoder.onnx"] = "437e883e30bdbbcf47b72cb02e5eb6ab67ede859dd59a8426722bdef83d129cc"
    for name, expected in expected_hashes.items():
        digest = hashlib.sha256()
        with (model_dir / name).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        observed[name] = digest.hexdigest()
        if observed[name] != expected:
            raise ValueError(f"Model SHA256 mismatch: {name}")
    return observed


def capture_native_initialization(factory, provider):
    """Sherpa logs provider fallback through C stderr, not Python warnings."""
    with tempfile.TemporaryFile(mode="w+b") as log:
        saved = os.dup(2)
        try:
            sys.stderr.flush()
            os.dup2(log.fileno(), 2)
            recognizer = factory()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            log.seek(0)
            messages = log.read().decode("utf-8", errors="replace")
            if messages:
                sys.stderr.write(messages)
    if provider == "cuda" and re.search(
        r"fall\s*back\s+to\s+cpu|failed to (?:enable|create).*cuda|"
        r"CUDAExecutionProvider.*(?:failed|not available)", messages, re.I
    ):
        raise RuntimeError("Requested CUDA failed or fell back to CPU; see stderr")
    return recognizer


def load_model(args):
    import onnx
    import sherpa_onnx
    from huggingface_hub import snapshot_download

    model_dir = args.local_model_dir
    if model_dir is None:
        snapshot = snapshot_download(
            repo_id=args.model_id, revision=args.revision,
            allow_patterns=[f"{'offline' if args.mode == 'offline' else 'onnx'}/{name}" for name in ASSET_SHA256],
        )
        model_dir = Path(snapshot) / ("offline" if args.mode == "offline" else "onnx")
    hashes = verify_assets(model_dir, args.mode)
    model = onnx.load(model_dir / "encoder.onnx", load_external_data=False)
    meta = {x.key: x.value for x in model.metadata_props}
    shape = model.graph.input[0].type.tensor_type.shape.dim
    common = dict(
        tokens=str(model_dir / "tokens.txt"), encoder=str(model_dir / "encoder.onnx"),
        decoder=str(model_dir / "decoder.onnx"), joiner=str(model_dir / "joiner.onnx"),
        sample_rate=SAMPLE_RATE, feature_dim=80, num_threads=args.num_threads,
        provider=args.provider, **DECODE,
    )
    if args.mode == "offline":
        if (meta.get("comment") != "non-streaming zipformer2" or len(model.graph.input) != 2
                or shape[1].dim_param != "T" or shape[2].dim_value != 80):
            raise ValueError("Expected the validated full-context offline encoder")
        tail_seconds = 0.0
        factory = lambda: sherpa_onnx.OfflineRecognizer.from_transducer(**common)
    else:
        if (meta.get("decode_chunk_len") != "96" or meta.get("T") != "109"
                or [d.dim_value for d in shape[1:]] != [109, 80]):
            raise ValueError("Expected the audited C48/L192 cached 0.96 s encoder")
        tail_seconds = max(0.5, (int(meta["T"]) + 41) * 0.01)
        factory = lambda: sherpa_onnx.OnlineRecognizer.from_transducer(**common)
    del model
    recognizer = capture_native_initialization(factory, args.provider)
    return recognizer, hashes, meta, tail_seconds


def waveform(audio):
    if hasattr(audio, "get_all_samples"):
        samples = audio.get_all_samples()
        rate, array = samples.sample_rate, samples.data.numpy()
    else:
        rate, array = audio["sampling_rate"], audio["array"]
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 2:
        array = array.mean(axis=0, dtype=np.float32)
    if (rate != SAMPLE_RATE or array.ndim != 1 or not array.size
            or not np.isfinite(array).all()):
        raise ValueError("Expected finite nonempty 16 kHz mono audio after HF preprocessing")
    return np.ascontiguousarray(array)


def decode_batch(recognizer, audios, mode, tail_seconds):
    """Use the validated full-context or cached native Sherpa decoder."""
    if mode not in ("offline", "streaming") or not audios:
        raise ValueError("A supported mode and a nonempty batch are required")
    if mode == "offline":
        streams = [recognizer.create_stream() for _ in audios]
        for stream, audio in zip(streams, audios):
            # Same minimum duration as the accepted local pipeline.
            audio = np.pad(audio, (0, max(0, 8000 - len(audio))))
            stream.accept_waveform(SAMPLE_RATE, audio)
        recognizer.decode_streams(streams)
        return [stream.result.text for stream in streams]
    streams = [recognizer.create_stream() for _ in audios]

    def drain():
        while ready := [s for s in streams if recognizer.is_ready(s)]:
            recognizer.decode_streams(ready)

    if mode == "offline":
        for stream, audio in zip(streams, audios):
            stream.accept_waveform(SAMPLE_RATE, audio)
    else:
        for start in range(0, max(map(len, audios)), CHUNK_SAMPLES):
            for stream, audio in zip(streams, audios):
                if start < len(audio):
                    stream.accept_waveform(SAMPLE_RATE, audio[start:start + CHUNK_SAMPLES])
            drain()
    tail = np.zeros(round(tail_seconds * SAMPLE_RATE), dtype=np.float32)
    for stream in streams:
        stream.accept_waveform(SAMPLE_RATE, tail)
        stream.input_finished()
    drain()
    return [recognizer.get_result(s) for s in streams]


def new_output_dir(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(tempfile.mkdtemp(prefix=f"{args.mode}-{stamp}-", dir=args.output_dir)).resolve()


def hardware_info(provider):
    result = {"architecture": platform.machine(), "python": platform.python_version()}
    if provider == "cuda":
        try:
            p = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=True,
            )
            result["visible_gpu_inventory"] = p.stdout.strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            result["visible_gpu_inventory"] = "unavailable; obtain GPU identity from the HF Job receipt"
    return result


def evaluate(args, recognizer, dataset, tail_seconds, data_utils, output):
    from normalizer import voice_code_bench
    from normalizer.eval_utils import read_manifest, score_manifest

    references, predictions, durations, times, filenames = [], [], [], [], []
    extra_keys = []
    chunked = data_utils.is_chunked_dataset(args.dataset_path)
    if chunked:
        extra_keys += data_utils.CHUNK_METADATA_KEYS
    if voice_code_bench.is_voice_code_bench(args.dataset_path):
        extra_keys += voice_code_bench.MANIFEST_KEYS
    extra = {key: [] for key in extra_keys}
    for _ in range(args.warmup_batches):
        # Fixed synthetic warmup: no shapes or lengths derived from test data.
        decode_batch(recognizer, [np.zeros(51200, dtype=np.float32)] * args.batch_size,
                     args.mode, tail_seconds)
    for batch in dataset.iter(batch_size=args.batch_size):
        audios = [waveform(a) for a in batch["audio"]]
        started = time.perf_counter()
        if args.mode == "offline" and args.provider == "cuda":
            groups = plan_groups([len(a) for a in audios], args.batch_policy)
        else:
            groups = [list(range(len(audios)))]
        texts, successful_groups, memory_backoffs = decode_groups(
            [len(a) for a in audios], groups,
            lambda indices: decode_batch(recognizer, [audios[i] for i in indices], args.mode, tail_seconds),
            allow_memory_backoff=(args.mode == "offline" and args.provider == "cuda" and args.batch_policy == "length_safe"),
        )
        batch_records = []
        for indices in successful_groups:
            current = [audios[i] for i in indices]
            if args.mode == "offline":
                batch_records.append({"policy": args.batch_policy, "requested_batch": args.batch_size,
                    "actual_batch": len(current), "longest_audio_s": max(map(len, current)) / SAMPLE_RATE,
                    "frontend_elements_upper_bound": frontend_elements(len(current), max(map(len, current))),
                    "attention_elements_upper_bound": attention_elements(len(current), max(map(len, current))),
                    "descriptor_limit": MAX_CUDNN_ELEMENTS, "provider": args.provider})
        elapsed = time.perf_counter() - started
        if memory_backoffs:
            with (output / "MEMORY-BACKOFFS.jsonl").open("a") as receipt:
                for event in memory_backoffs:
                    receipt.write(json.dumps(event) + "\n")
        if batch_records:
            with (output / "BATCHES.jsonl").open("a") as receipt:
                for record in batch_records:
                    receipt.write(json.dumps(record) + "\n")
        if len(texts) != len(audios) or elapsed <= 0 or not math.isfinite(elapsed):
            raise RuntimeError("Invalid batch output count or inference duration")
        references.extend(batch["original_text"])
        predictions.extend(texts)
        durations.extend(len(a) / SAMPLE_RATE for a in audios)
        times.extend([elapsed / len(audios)] * len(audios))
        filenames.extend(data_utils.extract_audio_filepaths_from_batch(batch, len(audios)))
        for key in extra_keys:
            extra[key].extend(batch[key])
        print(f"PROGRESS {len(predictions)}/{len(dataset)}", flush=True)
    if not predictions or len(predictions) != len(dataset):
        raise RuntimeError(f"Incomplete evaluation: {len(predictions)}/{len(dataset)}")
    if chunked:
        parents = {}
        for parent, index, ref in zip(extra["parent_id"], extra["chunk_index"], references):
            indices, old_ref = parents.setdefault(parent, ([], ref))
            if ref != old_ref:
                raise ValueError("Inconsistent parent transcript in chunked dataset")
            indices.append(int(index))
        if any(sorted(indices) != list(range(len(indices))) for indices, _ in parents.values()):
            raise ValueError("Missing or duplicate session chunk indices")
    previous = Path.cwd()
    try:
        os.chdir(output)
        manifest = Path(data_utils.write_manifest(
            references, predictions, args.model_id, args.dataset_path, args.dataset,
            args.split, audio_length=durations, transcription_time=times,
            audio_filepaths=filenames, extra_fields=extra,
        )).resolve()
    finally:
        os.chdir(previous)
    score = score_manifest(read_manifest(str(manifest)), num_workers=args.num_threads)
    return manifest, score


def main(argv=None):
    args = parse_args(argv)
    recognizer, hashes, model_meta, tail_seconds = load_model(args)
    common = {
        "model_id": args.model_id, "model_revision": args.revision,
        "asset_sha256": hashes, "benchmark_code_revision": LEADERBOARD_REVISION,
        "mode": args.mode, "provider_requested": args.provider,
        "chunk_seconds": CHUNK_SECONDS if args.mode == "streaming" else None, "encoder_metadata": model_meta,
        "tail_padding_seconds": tail_seconds, "decoding": DECODE,
        "batch_size": args.batch_size, "batch_policy": args.batch_policy, "num_threads": args.num_threads,
        "warmup_batches": args.warmup_batches,
        "model_parameters": {"inference": 23505287, "checkpoint_total": 24281699},
        "hardware": hardware_info(args.provider),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {k: importlib.metadata.version(k) for k in
                     ["sherpa-onnx", "onnx", "numpy", "huggingface-hub"]},
        "semantics": "Full-context OfflineRecognizer" if args.mode == "offline" else "Cached C48/L192 OnlineRecognizer,0.96s chunks",
    }
    print(json.dumps({"effective_configuration": common}, ensure_ascii=False), flush=True)
    if args.smoke_test:
        texts = decode_batch(recognizer,
                             [np.zeros(n, dtype=np.float32) for n in [51200, 800]],
                             args.mode, tail_seconds)
        output = new_output_dir(args)
        receipt = {**common, "synthetic_smoke_only": True,
                   "input_samples": [51200, 800], "predictions": texts,
                   "dataset_evaluation_started": False}
        (output / "SMOKE.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"SYNTHETIC_SMOKE_PASS {output / 'SMOKE.json'}")
        return 0
    from normalizer import data_utils, voice_code_bench
    common["versions"].update({k: importlib.metadata.version(k) for k in
                              ["datasets", "torch", "torchcodec"]})
    commit_file = Path(__file__).parent / "normalizer-commit.txt"
    if not commit_file.is_file() or commit_file.read_text().strip() != LEADERBOARD_REVISION:
        raise RuntimeError("Missing or mismatched pinned official normalizer-commit.txt")
    if data_utils.is_chunked_dataset(args.dataset_path) and args.max_eval_samples != -1:
        raise ValueError("Chunked session scoring requires the complete split")
    if args.dataset_revision and (data_utils.is_chunked_dataset(args.dataset_path)
                                 or voice_code_bench.is_voice_code_bench(args.dataset_path)):
        raise ValueError("This upstream loader owns chunked/VoiceCodeBench revisions; do not supply an ignored override")
    dataset = data_utils.prepare_data(data_utils.load_data(args), sampling_rate=SAMPLE_RATE)
    complete_samples = len(dataset)
    if not complete_samples:
        raise ValueError("No valid samples after official preprocessing")
    if args.max_eval_samples != -1:
        dataset = dataset.select(range(min(len(dataset), args.max_eval_samples)))
    output = new_output_dir(args)
    manifest, score = evaluate(args, recognizer, dataset, tail_seconds, data_utils, output)
    metadata = {
        **common, "dataset_path": args.dataset_path, "dataset": args.dataset,
        "split": args.split, "dataset_revision_requested": args.dataset_revision,
        "dataset_fingerprint": dataset._fingerprint, "scored_rows": len(dataset),
        "preprocessed_split_rows": complete_samples,
        "partial_smoke": args.max_eval_samples != -1,
        "manifest": str(manifest.relative_to(output)), "score": score,
        "timing": "Feature extraction, stream setup, native batch decode, applicable streaming tail and text retrieval; excludes resampling and fixed synthetic warmup; no artificial real-time sleeps",
        "ctem": "Run the official separate VoiceCodeBench grading job; this image only produces raw transcripts and WER",
    }
    manifest.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    label = "PARTIAL_SMOKE" if metadata["partial_smoke"] else "COMPLETE_SPLIT"
    print(f"{label} mode={args.mode} WER={score['wer']:.2f}% RTFx={score['rtfx']} manifest={manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
