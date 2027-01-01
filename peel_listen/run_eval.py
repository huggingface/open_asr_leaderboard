"""Open ASR Leaderboard evaluation (English short-form) for BananaPeelLabs/peel-listen-1.

Peel Listen 1 is a 65M-parameter Zipformer transducer. This evaluates its 71 MB version, stored in 8 bits, in
sherpa-onnx. ONNX Runtime only has CPU kernels for those 8-bit operators, so there is no GPU or `torch.compile` here:
like TinyASR, the runs use the host's CPU cores. A "batch" is `--batch_size` clips transcribed by `--workers` threads,
one clip and one core per thread, and its wall time is shared out over its clips, as in the other runners. Data loading
and the manifest go through `normalizer/`, and scoring normalises the model's own words.
"""
import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sherpa_onnx
from huggingface_hub import snapshot_download

from normalizer import data_utils, entity_audio, voice_code_bench
from normalizer.eval_utils import merge_chunked_manifest, read_manifest, score_manifest

MODEL_ID = "BananaPeelLabs/peel-listen-1"
REVISION = "53107e98fa259856a11193e615781767f2d0a968"
FOLDER = "71mb"
PARAMETERS = 65_551_059
RATE = 16000
LONGEST = 30  # seconds the model can take at once: past this it skips words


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
    folder = Path(snapshot_download(model_id, revision=revision, allow_patterns=[f"{FOLDER}/*"])) / FOLDER
    size = sum(f.stat().st_size for f in folder.glob("*.onnx"))
    print(f"Model size: {PARAMETERS / 1e9:.3f}B parameters, {size / 1e6:.1f} MB of weights")
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"),
        joiner=str(folder / "joiner.int8.onnx"),
        tokens=str(folder / "tokens.txt"),
        model_type="transducer",
        decoding_method="modified_beam_search",
        max_active_paths=4,
        num_threads=1,
        provider="cpu",
    )


def windows(audio):
    """Cut a clip longer than LONGEST at its quietest moment between 15 and 25 seconds, until the rest fits."""
    step = RATE // 5
    while len(audio) > LONGEST * RATE:
        middle = audio[15 * RATE:25 * RATE]
        energy = [np.square(middle[i:i + step]).mean() for i in range(0, len(middle) - step, step // 2)]
        cut = 15 * RATE + int(np.argmin(energy)) * (step // 2) + step // 2
        yield audio[:cut]
        audio = audio[cut:]
    yield audio


def apply_marks(text):
    """The model writes capitals and punctuation as marks: "hey <cap> peel <cap> <,>" becomes "Hey Peel,"."""
    words = []
    for w in re.sub(r"(<[^<> ]+>)", r" \1 ", text).split():
        if w == "<cap>" and words:
            words[-1] = re.sub(r"[a-z]", lambda m: m[0].upper(), words[-1], count=1)
        elif w == "<upp>" and words:
            words[-1] = words[-1].upper()
        elif w in ("<.>", "<,>", "<?>"):
            if words:
                words[-1] += w[1]
        elif w not in ("<unk>", "<cap>", "<upp>"):
            words.append(w)
    return " ".join(words)


def transcribe(model, audio):
    texts = []
    for part in windows(audio):
        part = np.pad(part, (0, max(0, RATE - len(part))))  # the model needs at least one second
        stream = model.create_stream()
        stream.accept_waveform(RATE, part)
        model.decode_stream(stream)
        texts.append(apply_marks(stream.result.text))
    return " ".join(t for t in texts if t)


def main(args):
    model = load_model(args.model_id, args.revision)
    print(f"sherpa-onnx {sherpa_onnx.__version__}, {args.workers} workers, batch size {args.batch_size}")
    pool = ThreadPoolExecutor(args.workers)

    # Untimed warmup on noise of fixed lengths, so it uses nothing from the test sets.
    noise = 0.01 * np.random.default_rng(0).standard_normal(LONGEST * RATE).astype(np.float32)
    list(pool.map(lambda seconds: transcribe(model, noise[:seconds * RATE]), [2, 8, LONGEST] * args.workers))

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
        texts = dict(zip(order, pool.map(lambda i: transcribe(model, audios[i]), order)))
        runtime = time.perf_counter() - start
        references += batch["original_text"]
        predictions += [texts[i] for i in range(len(audios))]
        lengths += [len(audio) / RATE for audio in audios]
        times += [runtime / len(audios)] * len(audios)
        names += data_utils.extract_audio_filepaths_from_batch(batch, len(audios))
        for key in keys:
            extra[key] += batch[key]
        print(f"{len(predictions)} clips, RTFx {sum(lengths) / sum(times):.1f}", flush=True)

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
