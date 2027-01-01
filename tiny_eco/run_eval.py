"""Open ASR Leaderboard evaluation (English short-form) for n4ze3m/tiny-eco-v1.

tiny-eco is a 9.9M-parameter CTC recognizer whose reader is JavaScript on ONNX Runtime Web, one CPU thread per clip,
so there is no GPU or `torch.compile` here: like TinyASR, the runs use the host's CPU cores. The evaluated version is
the release as it is installed: the FP16 encoder, the label-context head, the word list and the word-context table,
with the settings stored in the model's `model.json`. A "batch" is `--batch_size` clips read by `--workers` Node
processes, one clip and one core per process, and its wall time is shared out over its clips, as in the other runners.
The raw model output is saved and normalised at scoring time.
"""
import argparse
import io
import json
import os
import queue
import shutil
import struct
import subprocess
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

from normalizer import data_utils, entity_audio, voice_code_bench
from normalizer.eval_utils import merge_chunked_manifest, read_manifest, score_manifest

MODEL_ID = "n4ze3m/tiny-eco-v1"
REVISION = "ac05235c9d66be3b1a54d5245736833aa17f5633"
READER_REPO = "n4ze3m/tiny-eco"   # GitHub: the JavaScript reader
READER_COMMIT = "9d499f0dcae6baa8b4cc1daad56de899dbe7735f"
MODEL_FILES = ["model.json", "tiny-eco.fp16.onnx", "head.bin", "words.tsv.gz", "context.bin"]
RATE = 16000


def usable_cores():
    """The cores this job may use. A container sees every core of its host, and its real share is in the cgroup limit."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        cores = min(cores, max(1, int(quota) // int(period)))
    except (OSError, ValueError):  # no cgroup v2, or no limit ("max")
        pass
    return cores


def install_reader(commit, folder):
    """The reader's source at one commit, with the ONNX Runtime Web version its package.json pins."""
    folder = Path(folder)
    if not (folder / "node_modules").is_dir():
        shutil.rmtree(folder, ignore_errors=True)
        url = f"https://github.com/{READER_REPO}/archive/{commit}.tar.gz"
        with urllib.request.urlopen(url) as response, tarfile.open(fileobj=io.BytesIO(response.read())) as archive:
            archive.extractall(folder.parent, filter="data")
        (folder.parent / f"{READER_REPO.split('/')[1]}-{commit}").rename(folder)
        subprocess.run(["npm", "install", "--omit=dev", "--no-audit", "--no-fund"], cwd=folder, check=True,
                       stdout=subprocess.DEVNULL)
    return folder


class Reader:
    """One Node process with the model loaded. It reads one clip at a time."""

    def __init__(self, reader_dir, model_dir):
        worker = Path(__file__).with_name("worker.mjs")
        self.process = subprocess.Popen(["node", str(worker), str(reader_dir), str(model_dir)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.params = self.answer()["params"]

    def answer(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"The tiny-eco reader stopped (exit code {self.process.wait()})")
        return json.loads(line)

    def transcribe(self, audio):
        audio = np.ascontiguousarray(audio, dtype="<f4")
        self.process.stdin.write(struct.pack("<I", len(audio)) + audio.tobytes())
        self.process.stdin.flush()
        result = self.answer()
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["text"]

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def main(args):
    reader_dir = install_reader(args.reader_commit, args.reader_dir)
    model_dir = Path(snapshot_download(args.model_id, revision=args.revision, allow_patterns=MODEL_FILES))
    size = sum((model_dir / name).stat().st_size for name in MODEL_FILES[1:])
    pool = ThreadPoolExecutor(args.workers)
    readers = list(pool.map(lambda _: Reader(reader_dir, model_dir), range(args.workers)))
    free = queue.SimpleQueue()
    for reader in readers:
        free.put(reader)
    print(f"{args.model_id} @ {args.revision}, reader {args.reader_commit[:7]}: {size / 1e6:.1f} MB with its word list "
          f"and word-context table")
    print(f"Model size: {readers[0].params / 1e9:.4f}B parameters ({readers[0].params:,})")
    print(f"{args.workers} workers, batch size {args.batch_size}")

    def transcribe(audio):
        reader = free.get()
        try:
            return reader.transcribe(audio)
        finally:
            free.put(reader)

    # Untimed warmup on noise of fixed lengths, so it uses nothing from the test sets.
    noise = 0.01 * np.random.default_rng(0).standard_normal(30 * RATE).astype(np.float32)
    list(pool.map(lambda seconds: transcribe(noise[:seconds * RATE]), [2, 8, 30] * args.workers))

    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    is_chunked = data_utils.is_chunked_dataset(args.dataset_path)
    dataset = data_utils.load_data(args)
    if args.max_eval_samples > 0:
        dataset = dataset.take(args.max_eval_samples)
    dataset = data_utils.prepare_data(dataset, sampling_rate=RATE, normalize_text=not is_vcb)
    dataset = entity_audio.prepare(dataset, args.dataset_path)

    references, predictions, lengths, times, names = [], [], [], [], []
    keys = voice_code_bench.MANIFEST_KEYS if is_vcb else data_utils.CHUNK_METADATA_KEYS if is_chunked else []
    extra = {key: [] for key in keys}
    for batch in dataset.iter(batch_size=args.batch_size):
        audios = [np.asarray(entity_audio.decode(audio)["array"], dtype=np.float32) for audio in batch["audio"]]
        start = time.perf_counter()
        # Longest first, so that no worker is left with a long clip at the end of the batch.
        order = sorted(range(len(audios)), key=lambda i: -len(audios[i]))
        texts = dict(zip(order, pool.map(lambda i: transcribe(audios[i]), order)))
        runtime = time.perf_counter() - start
        references += batch["original_text"]
        predictions += [texts[i] for i in range(len(audios))]
        lengths += [len(audio) / RATE for audio in audios]
        times += [runtime / len(audios)] * len(audios)
        names += data_utils.extract_audio_filepaths_from_batch(batch, len(audios))
        for key in keys:
            extra[key] += batch[key]
        print(f"{len(predictions)} clips, RTFx {sum(lengths) / sum(times):.1f}", flush=True)
    for reader in readers:
        reader.close()

    print("Empty transcripts:", sum(not text for text in predictions))
    manifest = data_utils.write_manifest(
        references, predictions, args.model_id, args.dataset_path, args.dataset, args.split,
        audio_length=lengths, transcription_time=times, audio_filepaths=names, extra_fields=extra)
    print("Results saved at path:", os.path.abspath(manifest))
    if is_vcb:
        # The WER comes from score_results with the other datasets, the CTEM from the grading job.
        print("RTFx:", round(sum(lengths) / sum(times), 2))
        return
    rows = read_manifest(manifest)
    print(score_manifest(merge_chunked_manifest(rows) if is_chunked else rows, num_workers=args.workers))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION, help="Commit of the model's Hub repo.")
    parser.add_argument("--reader_commit", default=READER_COMMIT, help=f"Commit of github.com/{READER_REPO}.")
    parser.add_argument("--reader_dir", default="tiny-eco-reader", help="Where the reader's source is installed.")
    parser.add_argument("--dataset_path", default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--dataset", default="", help="Dataset config name (empty for single-config repos).")
    parser.add_argument("--dataset_revision", default=None, help="Commit of the dataset repo.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch_size", type=int, default=1024, help="Clips per timed batch.")
    parser.add_argument("--workers", type=int, default=usable_cores(),
                        help="Clips read at once (default: every core this job may use).")
    parser.add_argument("--max_eval_samples", type=int, default=-1)
    parser.add_argument("--streaming", action="store_true", help="Read the dataset without saving it to disk.")
    main(parser.parse_args())
