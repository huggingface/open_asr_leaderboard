"""Batched English ASR evaluation for the frozen Milk Labs One Percent release."""

import argparse
import gzip
import hashlib
import io
import json
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from datasets import Audio
from huggingface_hub import snapshot_download

from normalizer import data_utils, eval_utils, voice_code_bench

MODEL = "milk-labs/one-percent_cohere-transcribe-2.0"
REV = "5264c6ebb4b96401f6b918cfa4546b2a88e4648d"
MANIFEST = "223796c2f573e5baab865f020840f705359589eac8450e7954338ac90f568881"


def load(args):
    root = Path(args.model_dir or "one_percent_checkpoint").resolve()
    if args.model_id != MODEL or args.revision != REV:
        raise ValueError("This adapter requires the reviewed One Percent checkpoint")
    if not args.model_dir:
        snapshot_download(
            args.model_id,
            revision=args.revision,
            local_dir=root,
            ignore_patterns=["mini-w4.mini"],
        )
    manifest = (root / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Unexpected release manifest")
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ", 1)
        if name == "mini-w4.mini":
            continue
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
    sys.path.insert(0, str(root))
    import recognize
    from mbr_decode import decode as decode_batch

    torch.cuda.set_device(args.device)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    print("GPU", torch.cuda.get_device_name(), torch.__version__)
    model, proc = recognize.load(
        root / "model.safetensors", root / "processor", verify=True
    )
    print("Total parameters", model.dense_parameter_count)
    recognize.cache_weights(model)
    return model, proc, decode_batch


def transcribe(net, audio, mode, subbatch, keep=False):
    model, proc, decode_batch = net
    chunks, stats = decode_batch(
        model, proc, audio, mode, subbatch, keep_candidates=keep
    )
    texts = [" ".join(c["original"] for c in row if c["original"]) for row in chunks]
    return texts, stats, chunks


def decode(sample):
    data = sample["audio"]
    handle = (
        io.BytesIO(data["bytes"]) if data.get("bytes") is not None else data["path"]
    )
    x, sr = sf.read(handle, dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != 16000:
        x = soxr.resample(x, sr, 16000)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid audio")
    return x


def batches(order, audio, limit):
    # Keep headroom for the convolutional subsampler and the sampled decoder.
    # Long recordings expand into 35 s chunks with 5 s of boundary search.
    offset = 0
    while offset < len(order):
        longest = len(audio[order[offset]]) / 16000
        padded = longest if longest <= 35 else 35 * int(np.ceil(longest / 30))
        size = min(limit, max(1, int(20480 / padded)))
        yield order[offset : offset + size]
        offset += size


def benchmark(net, args):
    vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    mode = args.mode
    print("START", args.dataset_path, args.dataset, mode, args.batch_size, flush=True)
    ds = data_utils.load_data(args).cast_column("audio", Audio(decode=False))
    keys = (
        voice_code_bench.MANIFEST_KEYS
        if vcb
        else data_utils.CHUNK_METADATA_KEYS
        if data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args))
        else []
    )
    n = len(ds) if args.max_eval_samples < 0 else min(args.max_eval_samples, len(ds))
    largest = 0
    rows = []
    totals = Counter()
    candidates = []
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, n, 2000):
            block = []
            for sample in ds.select(range(start, min(start + 2000, n))):
                ref = data_utils.get_text(sample)
                if vcb or data_utils.is_target_text_in_range(
                    data_utils.normalizer(ref)
                ):
                    block.append(sample)
            audio = list(pool.map(decode, block))
            order = sorted(range(len(audio)), key=lambda i: -len(audio[i]))
            results = [None] * len(block)
            pools = [None] * len(block)
            for ids in batches(order, audio, args.batch_size):
                largest = max(largest, len(ids))
                torch.cuda.synchronize()
                t = time.perf_counter()
                texts, stats, chunks = transcribe(
                    net,
                    [audio[i] for i in ids],
                    mode,
                    args.sample_batch,
                    args.save_candidates,
                )
                torch.cuda.synchronize()
                seconds = time.perf_counter() - t
                totals.update(stats)
                for i, text, pool_rows in zip(ids, texts, chunks, strict=True):
                    if args.save_candidates:
                        pools[i] = pool_rows
                    s = block[i]
                    results[i] = (
                        data_utils.get_text(s),
                        text,
                        len(audio[i]) / 16000,
                        seconds / len(ids),
                        data_utils.extract_audio_filepath_from_sample(s),
                        {k: s[k] for k in keys},
                    )
            rows.extend(results)
            if args.save_candidates:
                candidates.extend(pools)
            print("PROGRESS", args.dataset, len(rows), dict(totals), flush=True)
    refs, texts, durations, times, paths, metas = zip(*rows)
    path = data_utils.write_manifest(
        list(refs),
        list(texts),
        args.model_id,
        args.dataset_path,
        args.dataset,
        args.split,
        audio_length=list(durations),
        transcription_time=list(times),
        audio_filepaths=list(paths),
        extra_fields={k: [m[k] for m in metas] for k in keys},
    )
    if args.export:
        shutil.copyfile(path, Path(args.export) / Path(path).name)
    if args.save_candidates:
        dest = Path(args.export or Path(path).parent) / (
            Path(path).stem + ".candidates.json.gz"
        )
        with gzip.open(dest, "wt", encoding="utf8") as f:
            json.dump(candidates, f, ensure_ascii=False)
    data = eval_utils.merge_chunked_manifest(eval_utils.read_manifest(path))
    score = eval_utils.align_manifests(
        [data], language="en", multilingual=False, num_workers=1
    )[0]
    score.update(
        dataset=args.dataset,
        source=args.dataset_path,
        n=len(rows),
        raw=n,
        **totals,
        sample_batch=args.sample_batch,
        seconds=sum(times),
        audio_s=sum(durations),
        speed=sum(durations) / sum(times),
        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        batch=args.batch_size,
        largest_batch=largest,
        mode=mode,
    )
    print("RESULT", json.dumps(score), flush=True)
    if args.export:
        (Path(args.export) / (Path(path).stem + ".metrics.json")).write_text(
            json.dumps(score)
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default=MODEL)
    p.add_argument("--revision", default=REV)
    p.add_argument("--model_dir")
    p.add_argument("--device", type=int, default=0)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dataset", dest="config")
    p.add_argument("--dataset_path", dest="repo", default="hf-audio/open-asr-leaderboard")
    p.add_argument("--split", dest="dataset_split", default="test")
    p.add_argument("--batch_size", dest="batch_limit", type=int, default=640)
    selection.add_argument(
        "--task",
        nargs=5,
        action="append",
        metavar=("DATASET_PATH", "CONFIG", "SPLIT", "BATCH", "MODE"),
    )
    p.add_argument("--sample_batch", type=int, default=64)
    p.add_argument("--save_candidates", action="store_true")
    p.add_argument("--max_eval_samples", type=int, default=-1)
    p.add_argument("--export", type=Path)
    p.set_defaults(streaming=False)
    args = p.parse_args()
    if args.task is None:
        mode = "clean" if args.config == "spgispeech" else "verbatim"
        args.task = [(args.repo, args.config, args.dataset_split, args.batch_limit, mode)]
    if args.export:
        args.export.mkdir(exist_ok=True, parents=True)
    net = load(args)
    # Fixed synthetic inputs. The warmup never reads evaluation audio or lengths.
    rng = np.random.default_rng(42)
    for size, seconds in [(4, 2), (128, 6), (512, 4), (32, 35)]:
        audio = [
            rng.normal(0, 0.02, 16000 * seconds).astype("float32") for _ in range(size)
        ]
        transcribe(net, audio, "verbatim", args.sample_batch)
    torch.cuda.synchronize()
    for source, config, split, batch, mode in args.task:
        torch.manual_seed(42)
        torch.cuda.empty_cache()
        task = argparse.Namespace(
            **vars(args),
            dataset_path=source,
            dataset="" if config == "_" else config,
            split=split,
            batch_size=int(batch),
            mode=mode,
        )
        benchmark(net, task)


if __name__ == "__main__":
    main()
