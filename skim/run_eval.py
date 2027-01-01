"""Batched English ASR evaluation for the frozen Milk Labs Skim 0.5 release."""

import argparse
import hashlib
import io
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from datasets import Audio
from huggingface_hub import snapshot_download

from normalizer import data_utils, eval_utils, voice_code_bench

MODEL = "milk-labs/skim-0.5_cohere-transcribe-2.0-nano"
REV = "f860f2ea60257aa0683044a9f89afa240162fa10"
MANIFEST = "c59ae746fc8c55d7945ffe5d0206608c3e497d008b97a84172a4a499b284f709"


def load(args):
    root = Path(args.model_dir or "skim_checkpoint").resolve()
    if args.model_id != MODEL or args.revision != REV:
        raise ValueError("This adapter requires the reviewed Skim checkpoint")
    if not args.model_dir:
        snapshot_download(args.model_id, revision=args.revision, local_dir=root)
    manifest = (root / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Unexpected release manifest")
    for line in manifest.decode().splitlines():
        with (root / line[66:]).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != line[:64]:
                raise ValueError(f"Checksum mismatch for {line[66:]}")
    sys.path.insert(0, str(root))
    from skim import Skim
    from transformers import AutoConfig, AutoModelForSpeechSeq2Seq

    cfg = AutoConfig.from_pretrained(root / "02_r2a_w4", local_files_only=True)
    with torch.device("meta"):
        skeleton = AutoModelForSpeechSeq2Seq.from_config(cfg)
    print(
        "Dense architecture parameters", sum(p.numel() for p in skeleton.parameters())
    )
    torch.cuda.set_device(args.device)
    # Avoid cuDNN plan creation for each incremental decoder length on Hopper.
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    print("GPU", torch.cuda.get_device_name(), torch.__version__)
    return Skim("cuda")


@torch.inference_mode()
def recognize(net, audio, mode, beams):
    import policy
    import reload_and_infer as rt

    first = rt.transcribe_batch(net.model, net.processor, audio, transcript_mode=mode)
    texts = [row["text"] for row in first]
    routed = [
        i
        for i, row in enumerate(first)
        if policy.route(row["text"], row["mean_logprob"])
    ]
    for offset in range(0, len(routed), beams):
        ids = routed[offset : offset + beams]
        second = policy.decode(
            net.model, net.processor, [audio[i] for i in ids], mode, policy.BEAMS
        )
        for i, text in zip(ids, second, strict=True):
            texts[i] = text
    return texts, len(routed)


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


def benchmark(net, args):
    vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    mode = args.mode or ("clean" if args.dataset == "spgispeech" else "verbatim")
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
    rows = []
    routed = 0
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
            for offset in range(0, len(order), args.batch_size):
                ids = order[offset : offset + args.batch_size]
                torch.cuda.synchronize()
                t = time.perf_counter()
                texts, count = recognize(
                    net, [audio[i] for i in ids], mode, args.beam_batch
                )
                torch.cuda.synchronize()
                seconds = time.perf_counter() - t
                routed += count
                for i, text in zip(ids, texts, strict=True):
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
            print("PROGRESS", args.dataset, len(rows), "routed", routed, flush=True)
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
    data = eval_utils.merge_chunked_manifest(eval_utils.read_manifest(path))
    score = eval_utils.align_manifests(
        [data], language="en", multilingual=False, num_workers=1
    )[0]
    score.update(
        dataset=args.dataset,
        source=args.dataset_path,
        n=len(rows),
        raw=n,
        routed=routed,
        seconds=sum(times),
        audio_s=sum(durations),
        speed=sum(durations) / sum(times),
        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        batch=args.batch_size,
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
    p.add_argument("--dataset_path", default="hf-audio/open-asr-leaderboard")
    p.add_argument("--dataset", default="ami_cleaned")
    p.add_argument("--split", default="test")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--beam_batch", type=int, default=48)
    p.add_argument("--mode", choices=["clean", "verbatim"])
    p.add_argument("--max_eval_samples", type=int, default=-1)
    p.add_argument("--export")
    p.set_defaults(streaming=False)
    args = p.parse_args()
    net = load(args)
    # Match the synthetic warmup to the selected batch profile.
    rng = np.random.default_rng(42)
    sizes = (4, 64, 192, 512) if args.beam_batch == 160 else (4, 32, 64, 128, 192)
    for size in sizes:
        audio = [rng.normal(0, 0.02, 32000).astype("float32") for _ in range(size)]
        recognize(net, audio, "verbatim", args.beam_batch)
    torch.cuda.synchronize()
    benchmark(net, args)


if __name__ == "__main__":
    main()
