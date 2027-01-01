#!/usr/bin/env python3
"""VoxNexus English cached streaming, 0.96 s chunks evaluation.

In the pinned image, mount this PR directory at /review and use a fresh working directory:
    python3 /review/run_eval.py --dataset_path hf-audio/open-asr-leaderboard --dataset ami_cleaned
submit_jobs.sh injects this reviewed file into /app before running each split.
For direct use, keep the image's PYTHONPATH=/app and authenticate via HF_TOKEN.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

import numpy as np

try:
    from normalizer import entity_audio
except ImportError:  # The launcher injects the helper alongside the pinned runner.
    import entity_audio

MODE = "streaming"
BATCH_POLICY = "fixed"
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

# The Monsoon alias is part of the original manifest name.
ALIASES = {
    "VoiceArena/Monsoon_en_IN_test": "VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN"
}
REVISIONS = {
    "VoiceArena/Entity_ASR_Dataset": "7f6d570ae8d1650b6d4c68839416d6ec77711841",
    "hf-audio/open-asr-leaderboard": "de79e57adf9983993bcc72586d7313460825f5eb",
    "ArtificialAnalysis/Earnings22-Cleaned-AA": "5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276",
    "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked": "27f7d0056d593231974a752ce03c1e965da69b3f",
    "VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN": "bc1da7b42ef6e2853123c97bf6d22067e4802d11",
    "besimple-ai/voice-code-bench": "bef2824f83ef1c796f3e79731a3b0741708730df"
}
PUBLIC = "hf-audio/open-asr-leaderboard"
VCB = "besimple-ai/voice-code-bench"
# Each (repository, config) maps to the raw count and a digest of the ordered
# prepared IDs and references. No model predictions enter these checks.
SPLITS = {
    ("VoiceArena/Entity_ASR_Dataset", ""): (931, "67ed077d027b8fcf39cc0a3edfa5c7a69553e51eb5e3efa0d1178f86470179a1"),
    (PUBLIC, "ami_cleaned"): (7805,
        "529bc692ad778fb3698ce68b92e0e55ae8399333914bd2a090163e7c034b2f5f"),
    ("ArtificialAnalysis/Earnings22-Cleaned-AA-chunked", ""): (341,
        "d921f9fcecfcae5b93cd34fcff845ff9d986b73db7508aede66f04378e9542ac"),
    (PUBLIC, "gigaspeech_cleaned"): (18768,
        "8b60ffb2667b1e79fd0292b9d591774c2d07aec2dc88dcbc3bb2ef6cdbac0bd2"),
    (PUBLIC, "spgispeech"): (39341,
        "c25de8c1cf33e20e74a6ba79e2696605fdd421cd55acf9d1aa5099d307f917bc"),
    (PUBLIC, "urgent2024"): (1000,
        "e9d383f4da8141794939b5992fbc0f3c1450b96f8b1f5d76cf84c5a0d0b0cbb5"),
    (PUBLIC, "urgent2024_clean"): (1000,
        "e9d383f4da8141794939b5992fbc0f3c1450b96f8b1f5d76cf84c5a0d0b0cbb5"),
    ("VoiceArena/Monsoon_en_IN_test", ""): (2102,
        "2d95f2d51e6f3351748a4cac504413fabd66ff419fcfaf48cc85f1d168b6c191"),
    (VCB, "default"): (300,
        "1a114397191f6f65a4663beadf4956a6d61c6eaf90b5a0587386e44bf2154467"),
    (PUBLIC, "voxpopuli_cleaned_aa"): (628,
        "e561cb949c1a39639e78a0b02533a6f74d1ab1f354ebe1d3529d968a45fce003"),
}


# Same prepared IDs, parent transcripts and chunk order for any private copy.
DAVIDAI_EN = (436, "955444e7923c48c51cc3cd798243d9eeb58d7f8f070e4a51f2c4270e7fdb02eb")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model_id", default=MODEL_ID, choices=[MODEL_ID])
    p.add_argument("--revision", default=MODEL_REVISION, choices=[MODEL_REVISION])
    p.add_argument("--mode", default=MODE, choices=[MODE])
    p.add_argument("--dataset_path")
    p.add_argument("--dataset", default="")
    p.add_argument("--dataset_revision")
    p.add_argument("--output_dir", type=Path, help="Also copy each checked raw manifest here")
    p.add_argument("--split", default="test", choices=["test"])
    p.add_argument("--batch_size", type=int, default=256, choices=[256])
    p.add_argument("--batch_policy", default=BATCH_POLICY, choices=[BATCH_POLICY])
    p.set_defaults(num_threads=1, warmup_batches=1, provider="cuda", streaming=False)
    args = p.parse_args(argv)
    if args.dataset == "davidai_en":
        from normalizer import data_utils

        args.dataset_path = data_utils.resolve_dataset_path(args.dataset_path, args.dataset)
        return args
    for alias, repo in ALIASES.items():
        if args.dataset_path == repo:
            args.dataset_path = alias
    if args.dataset_path == VCB and not args.dataset:
        args.dataset = "default"
    key = (args.dataset_path, args.dataset)
    if key not in SPLITS:
        p.error("Expected a published test split from submit_jobs.sh")
    revision = REVISIONS[ALIASES.get(args.dataset_path, args.dataset_path)]
    if args.dataset_revision not in (None, revision):
        p.error("Dataset revision differs from the evaluated version")
    args.dataset_revision = revision
    return args


def load_split(args, data_utils, voice_code_bench):
    # Earnings22 loads the parent, chunks and audio snapshot separately.
    # Pin all three calls and resolve the Monsoon alias without editing the loader.
    load, snapshot = data_utils.load_dataset, data_utils.snapshot_download

    def pinned_load(path, *args, **kwargs):
        repo = ALIASES.get(path, path)
        if kwargs.get("revision") not in (None, REVISIONS[repo]):
            raise ValueError(f"Unexpected dataset revision for {repo}")
        kwargs["revision"] = REVISIONS[repo]
        return load(repo, *args, **kwargs)

    def pinned_snapshot(repo_id, **kwargs):
        if kwargs.get("revision") not in (None, REVISIONS[repo_id]):
            raise ValueError(f"Unexpected audio revision for {repo_id}")
        kwargs["revision"] = REVISIONS[repo_id]
        return snapshot(repo_id=repo_id, **kwargs)

    if args.dataset_path == VCB and voice_code_bench.DATASET_REVISION != REVISIONS[VCB]:
        raise RuntimeError("Unexpected VoiceCodeBench revision")
    if args.dataset == "davidai_en":
        # The shared loader pins the encrypted cache or resolves a private copy to a SHA.
        raw = data_utils.load_data(args)
        count, expected_digest = DAVIDAI_EN
    else:
        data_utils.load_dataset, data_utils.snapshot_download = pinned_load, pinned_snapshot
        try:
            raw = data_utils.load_data(args)
        finally:
            data_utils.load_dataset, data_utils.snapshot_download = load, snapshot
        count, expected_digest = SPLITS[args.dataset_path, args.dataset]
    if len(raw) != count:
        raise ValueError(f"Expected {count} raw rows, got {len(raw)}")
    dataset = data_utils.prepare_data(raw, sampling_rate=SAMPLE_RATE)
    if args.dataset == "davidai_en":
        from datasets import Audio

        dataset = dataset.cast_column("audio", Audio(decode=False))
    else:
        dataset = entity_audio.prepare(dataset, args.dataset_path)
    expected = []
    digest = hashlib.sha256()
    keys = ["parent_id", "chunk_index", "audio_id", "voice_code_bench_revision"]
    for i, row in enumerate(dataset.remove_columns("audio")):
        ref = {"audio_filepath": data_utils.extract_audio_filepath_from_sample(row) or f"sample_{i}",
               "text": row["original_text"], **{k: row[k] for k in keys if k in row}}
        expected.append(ref)
        digest.update((json.dumps(ref, ensure_ascii=False) + "\n").encode())
    if not expected or digest.hexdigest() != expected_digest:
        raise ValueError("Unexpected prepared IDs, references or row order")
    return dataset, expected


def check_manifest(path, expected):
    with path.open(encoding="utf-8") as rows:
        for i, (line, ref) in enumerate(zip(rows, expected, strict=True)):
            row = json.loads(line)
            if any(row.get(k) != v for k, v in ref.items()) or not isinstance(row["pred_text"], str):
                raise ValueError(f"Invalid raw manifest row {i}")
            if not all(math.isfinite(row[k]) and row[k] > 0 for k in ("time", "duration")):
                raise ValueError(f"Invalid timing for row {i}")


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

    folder = "onnx"
    snapshot = snapshot_download(
        repo_id=args.model_id, revision=args.revision,
        allow_patterns=[f"{folder}/{name}" for name in ASSET_SHA256],
    )
    model_dir = Path(snapshot) / folder
    for name, expected in ASSET_SHA256.items():
        if hashlib.sha256((model_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Model SHA256 mismatch: {name}")
    model = onnx.load(model_dir / "encoder.onnx", load_external_data=False)
    meta = {x.key: x.value for x in model.metadata_props}
    shape = model.graph.input[0].type.tensor_type.shape.dim
    common = dict(
        tokens=str(model_dir / "tokens.txt"), encoder=str(model_dir / "encoder.onnx"),
        decoder=str(model_dir / "decoder.onnx"), joiner=str(model_dir / "joiner.onnx"),
        sample_rate=SAMPLE_RATE, feature_dim=80, num_threads=args.num_threads,
        provider=args.provider, **DECODE,
    )
    if (meta.get("decode_chunk_len") != "96" or meta.get("T") != "109"
            or [d.dim_value for d in shape[1:]] != [109, 80]):
        raise ValueError("Expected the audited C48/L192 cached 0.96 s encoder")
    tail_seconds = max(0.5, (int(meta["T"]) + 41) * 0.01)
    def factory():
        return sherpa_onnx.OnlineRecognizer.from_transducer(**common)

    del model
    recognizer = capture_native_initialization(factory, args.provider)
    return recognizer, tail_seconds


def waveform(audio):
    audio = entity_audio.decode(audio)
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


def decode_batch(recognizer, audios, tail_seconds):
    streams = [recognizer.create_stream() for _ in audios]
    calls = 0

    def drain():
        nonlocal calls
        while ready := [s for s in streams if recognizer.is_ready(s)]:
            if len(ready) > 256:
                raise RuntimeError("Native streaming batch exceeds 256")
            recognizer.decode_streams(ready)
            calls += 1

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
    if not calls:
        raise RuntimeError("No cached decode occurred")
    return [recognizer.get_result(s) for s in streams]


def evaluate(args, recognizer, dataset, tail_seconds, data_utils, expected):
    from normalizer import voice_code_bench
    from normalizer.eval_utils import read_manifest, score_manifest

    references, predictions, durations, times, filenames = [], [], [], [], []
    extra_keys = []
    chunked = data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args))
    if chunked:
        extra_keys += data_utils.CHUNK_METADATA_KEYS
    if voice_code_bench.is_voice_code_bench(args.dataset_path):
        extra_keys += voice_code_bench.MANIFEST_KEYS
    extra = {key: [] for key in extra_keys}
    for _ in range(args.warmup_batches):
        # Fixed synthetic warmup: no shapes or lengths derived from test data.
        decode_batch(recognizer, [np.zeros(51200, dtype=np.float32)] * args.batch_size,
                     tail_seconds)
    for batch in dataset.iter(batch_size=args.batch_size):
        audios = [waveform(a) for a in batch["audio"]]
        started = time.perf_counter()
        texts = decode_batch(recognizer, audios, tail_seconds)
        elapsed = time.perf_counter() - started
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
    manifest = Path(data_utils.write_manifest(
        references, predictions, args.model_id, args.dataset_path, args.dataset,
        args.split, audio_length=durations, transcription_time=times,
        audio_filepaths=filenames, extra_fields=extra,
    )).resolve()
    check_manifest(manifest, expected)
    score = score_manifest(read_manifest(str(manifest)), num_workers=args.num_threads)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        target = args.output_dir / manifest.name
        if target.resolve() != manifest:
            shutil.copyfile(manifest, target)
            if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(manifest.read_bytes()).digest():
                raise RuntimeError("Bucket manifest differs from the verified local copy")
    print(f"{MODE} WER={score['wer']:.2f}% RTFx={score['rtfx']} manifest={manifest}", flush=True)


def main():
    args = parse_args()
    if os.environ.get("NVIDIA_TF32_OVERRIDE"):
        raise RuntimeError("Use the evaluated CUDA math settings")
    if args.dataset != "davidai_en" and Path("/app/normalizer-commit.txt").read_text().strip() != LEADERBOARD_REVISION:
        raise RuntimeError("Use the pinned image from submit_jobs.sh")
    from normalizer import data_utils, voice_code_bench

    recognizer, tail = load_model(args)
    dataset, expected = load_split(args, data_utils, voice_code_bench)
    evaluate(args, recognizer, dataset, tail, data_utils, expected)


if __name__ == "__main__":
    main()
