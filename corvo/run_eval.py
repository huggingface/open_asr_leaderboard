# SPDX-License-Identifier: Apache-2.0
"""Batched English evaluation following the Open ASR one_percent adapter."""

import argparse
import hashlib
import importlib.util
import io
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download

from normalizer import data_utils, voice_code_bench

MANIFESTS = {
    "argonrobotics-ai/corvo": "ca78cd770bcaf407d8085196b7362a8c63d7bc3080cdc5cd07a58b45da3050a0",
    "argonrobotics-ai/corvo-mini": "47b70f3b8796325308b313cf5b65f3d3c4dc93378cd3d370e72dad51a217861d",
}
READER = "3b8f97f09de1e682c21df30c9a4543dc9f8d0f085521d3d78a0ba43e52e2f1ec"


def load(args):
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        raise ValueError("Supply a full Hub commit SHA")
    root = Path(
        args.model_dir or snapshot_download(args.model_id, revision=args.revision)
    )
    source = root / "recognize.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != READER:
        raise ValueError("Unexpected recognition module")
    spec = importlib.util.spec_from_file_location("recognize", source)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    if args.device != "cpu":
        torch.cuda.set_device(args.device)
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model, processor = reader.load(
        root, args.device, torch.float16, manifest_sha256=MANIFESTS[args.model_id]
    )
    count = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {count} ({count / 1e9:.9f}B)")
    print(
        "Weight files in bytes", {p.name: p.stat().st_size for p in root.glob("*.bin")}
    )
    return reader, model, processor


def warmup(net):
    reader, model, proc = net
    rng = np.random.default_rng(42)
    for batch, seconds in [(4, 2), (32, 6), (8, 35)]:
        audio = [
            rng.normal(0, 0.02, reader.RATE * seconds).astype("float32")
            for _ in range(batch)
        ]
        reader.transcribe(model, proc, audio, batch_size=batch)
    if model.device.type == "cuda":
        torch.cuda.synchronize()


def benchmark(net, args):
    reader, model, proc = net
    vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    keys = (
        voice_code_bench.MANIFEST_KEYS
        if vcb
        else data_utils.CHUNK_METADATA_KEYS
        if data_utils.is_chunked_dataset(args.dataset_path, args.dataset)
        else []
    )
    modes = ("verbatim", "clean") if args.dataset == "spgispeech" else ("verbatim",)
    if args.mode not in modes or args.batch_size < 1:
        raise ValueError("Unexpected transcription mode or batch size")
    ds = data_utils.load_data(args).cast_column("audio", Audio(decode=False))
    if keys == data_utils.CHUNK_METADATA_KEYS:
        # The shared loader resolves the separate parent repo at its default
        # branch. Check every attached transcript against the pinned split.
        parent = load_dataset(
            "ArtificialAnalysis/Earnings22-Cleaned-AA",
            split=args.split,
            revision=args.earnings_parent_revision,
        )
        if "audio" in parent.column_names:
            parent = parent.remove_columns("audio")
        refs = {s["id"]: data_utils.get_text(s) for s in parent}
        if any(
            refs[s["parent_id"]] != s["text"]
            for s in ds.select_columns(["parent_id", "text"])
        ):
            raise ValueError("Earnings22 parent transcripts differ from the pin")
    n = len(ds) if args.max_eval_samples < 0 else min(args.max_eval_samples, len(ds))

    def decode(sample):
        obj = sample["audio"]
        return reader.read_audio(
            io.BytesIO(obj["bytes"]) if obj.get("bytes") is not None else obj["path"]
        )

    rows = []
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, n, 1024):
            block = [
                s
                for s in ds.select(range(start, min(start + 1024, n)))
                if vcb
                or data_utils.is_target_text_in_range(
                    data_utils.normalizer(data_utils.get_text(s))
                )
            ]
            audio = list(pool.map(decode, block))
            order = sorted(range(len(block)), key=lambda i: -len(audio[i]))
            results = [None] * len(block)
            for offset in range(0, len(order), args.batch_size):
                ids = order[offset : offset + args.batch_size]
                inputs = [audio[i] for i in ids]
                if model.device.type == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter()
                texts = reader.transcribe(
                    model,
                    proc,
                    inputs,
                    language="en",
                    mode=args.mode,
                    batch_size=args.batch_size,
                )
                if model.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t
                for i, text in zip(ids, texts, strict=True):
                    sample = block[i]
                    results[i] = (
                        data_utils.get_text(sample),
                        text,
                        len(audio[i]) / reader.RATE,
                        elapsed / len(ids),
                        data_utils.extract_audio_filepath_from_sample(sample),
                        {k: sample[k] for k in keys},
                    )
            rows.extend(results)
    if not rows:
        raise ValueError("No scorable rows")
    refs, texts, durations, times, paths, metadata = zip(*rows)
    path = Path(
        data_utils.write_manifest(
            list(refs),
            list(texts),
            args.model_id,
            args.dataset_path,
            args.dataset,
            args.split,
            audio_length=list(durations),
            transcription_time=list(times),
            audio_filepaths=list(paths),
            extra_fields={k: [m[k] for m in metadata] for k in keys},
        )
    )
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        dest = args.export / path.name
        if path.resolve() != dest.resolve():
            shutil.copyfile(path, dest)
    print(
        path.name, len(rows), args.mode, "RTFx", sum(durations) / sum(times), flush=True
    )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", choices=MANIFESTS, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--earnings_parent_revision", required=True)
    parser.add_argument("--model_dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--max_eval_samples", type=int, default=-1)
    parser.add_argument(
        "--task",
        action="append",
        nargs=6,
        required=True,
        metavar=("SOURCE", "CONFIG", "SPLIT", "BATCH", "MODE", "DATA_REVISION"),
    )
    args = parser.parse_args()
    net = load(args)
    warmup(net)
    for source, config, split, batch, mode, revision in args.task:
        print("Evaluating", source, config, split, batch, mode, revision, flush=True)
        benchmark(
            net,
            argparse.Namespace(
                **vars(args),
                dataset_path=source,
                dataset="" if config == "_" else config,
                split=split,
                batch_size=int(batch),
                mode=mode,
                dataset_revision=revision,
                streaming=False,
            ),
        )


if __name__ == "__main__":
    main()
