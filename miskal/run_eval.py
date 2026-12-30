"""Open ASR Leaderboard evaluation (English short-form) for freyavoice/miskal-en with its language model (miskal-en-lm).

Miskal is a CPU library (Rust, installed with `pip install miskal`), so there is no GPU or `torch.compile` here: like
TinyASR, the runs use the host's CPU cores. The evaluated version is the 5.9 MB acoustic model plus its 1.9 MB external
language model, with the package's own decoding settings. A "batch" is `--batch_size` clips transcribed by `--workers`
threads, one clip and one core per thread, and its wall time is shared out over its clips, as in the other runners.
The raw model output is saved and normalised at scoring time.
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import miskal
import numpy as np
from huggingface_hub import snapshot_download

from normalizer import data_utils, entity_audio, voice_code_bench
from normalizer.eval_utils import merge_chunked_manifest, read_manifest, score_manifest

MODEL_ID = "freyavoice/miskal-en"
REVISION = "44eed05c0b7c4917732d62558785f8f7bef21139"  # tag v1, the revision the miskal package pins
VARIANT = "miskal-en-lm"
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


def load_model(model_id, revision):
    files = miskal.hub.files(VARIANT)
    folder = Path(snapshot_download(model_id, revision=revision, allow_patterns=files))
    size = sum((folder / f).stat().st_size for f in files if not f.startswith("spm"))
    print(f"{VARIANT} @ {revision}: {size / 1e6:.2f} MB of weights, miskal {miskal.__version__}, "
          f"engine {miskal.engine_version()}, decoding {miskal.MODELS[VARIANT]['options']}")
    return miskal.load(VARIANT, model_dir=folder, threads=1)


def main(args):
    model = load_model(args.model_id, args.revision)
    print(f"{args.workers} workers, batch size {args.batch_size}")
    pool = ThreadPoolExecutor(args.workers)

    # Untimed warmup on noise of fixed lengths, so it uses nothing from the test sets.
    noise = 0.01 * np.random.default_rng(0).standard_normal(30 * RATE).astype(np.float32)
    list(pool.map(lambda seconds: model.transcribe(noise[:seconds * RATE], RATE), [2, 8, 30] * args.workers))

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
        texts = dict(zip(order, pool.map(lambda i: model.transcribe(audios[i], RATE)["text"], order)))
        runtime = time.perf_counter() - start
        references += batch["original_text"]
        predictions += [texts[i] for i in range(len(audios))]
        lengths += [len(audio) / RATE for audio in audios]
        times += [runtime / len(audios)] * len(audios)
        names += data_utils.extract_audio_filepaths_from_batch(batch, len(audios))
        for key in keys:
            extra[key] += batch[key]
        print(f"{len(predictions)} clips, RTFx {sum(lengths) / sum(times):.1f}", flush=True)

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
    parser.add_argument("--dataset_path", default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--dataset", default="", help="Dataset config name (empty for single-config repos).")
    parser.add_argument("--dataset_revision", default=None, help="Commit of the dataset repo.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch_size", type=int, default=1024, help="Clips per timed batch.")
    parser.add_argument("--workers", type=int, default=usable_cores(),
                        help="Clips transcribed at once (default: every core this job may use).")
    parser.add_argument("--max_eval_samples", type=int, default=-1)
    parser.add_argument("--streaming", action="store_true", help="Read the dataset without saving it to disk.")
    main(parser.parse_args())
