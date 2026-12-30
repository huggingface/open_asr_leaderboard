import argparse
import json
import os
import subprocess
import time

import evaluate
import numpy as np
from huggingface_hub import snapshot_download
from tqdm import tqdm

from normalizer import data_utils, entity_audio
from normalizer import voice_code_bench

SAMPLE_RATE = 16000
# Voz keeps every weight value of NVIDIA's Parakeet TDT 0.6B v3: this is the sum of that checkpoint's tensor sizes.
PARAMETERS = 627_057_286
# Warmup clip lengths in seconds: synthetic audio up to two of Voz's 15s windows, the same for every dataset.
WARMUP_SECONDS = (30, 15, 8, 4, 2, 1)

wer_metric = evaluate.load("wer")


class Voz:
    """vozbatch: Voz loaded once through the Desert Ant SDK, transcribing many recordings at once."""

    def __init__(self, model_dir, log_path):
        self.log = open(log_path, "w")
        self.process = subprocess.Popen(
            ["vozbatch", model_dir], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1
        )
        self.ready = self._reply()

    def _reply(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"vozbatch exited with status {self.process.wait()}; see {self.log.name}")
        return json.loads(line)

    def preload(self, audio_files):
        self.process.stdin.write(json.dumps({"cmd": "preload", "files": audio_files}) + "\n")
        self.process.stdin.flush()
        return self._reply()

    def transcribe_preloaded(self, in_flight, log=False):
        self.process.stdin.write(
            json.dumps({"cmd": "transcribe_preloaded", "inflight": in_flight, "log": log}) + "\n"
        )
        self.process.stdin.flush()
        return self._reply()["texts"]

    def close(self):
        self.process.stdin.close()
        self.process.wait()
        self.log.close()


def write_samples(path, samples):
    np.asarray(samples, dtype=np.float32).tofile(path)


def warmup_files(directory, count):
    """Synthetic clips, independent of the test set: tones over low noise, sorted longest first."""
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(0)
    entries = []
    for i in range(count):
        seconds = WARMUP_SECONDS[i % len(WARMUP_SECONDS)]
        path = os.path.join(directory, f"warmup_{count}_{i}_{seconds}s.f32")
        if not os.path.exists(path):
            t = np.arange(seconds * SAMPLE_RATE) / SAMPLE_RATE
            samples = 0.1 * np.sin(2 * np.pi * (180 + 20 * (i % 7)) * t) + 0.01 * rng.standard_normal(t.size)
            write_samples(path, samples)
        entries.append((seconds, i, path))
    entries.sort(key=lambda item: (-item[0], item[1]))
    return [path for _, _, path in entries]


def main(args):
    data_cache_root = args.data_cache_root if args.data_cache_root is not None else os.getcwd()
    cache_name = args.dataset if args.dataset else args.dataset_path.replace("/", "_")
    cache_dir = os.path.join(data_cache_root, "audio_cache", cache_name, args.split)
    os.makedirs(cache_dir, exist_ok=True)

    model_dir = snapshot_download(args.model_id, revision=args.model_revision)
    voz = Voz(model_dir, args.runner_log)
    print(f"Model revision: {args.model_revision or 'latest'}")
    print(f"Runner: vozbatch on the Desert Ant SDK, {voz.ready['cpus']}")
    print(f"Model size: {PARAMETERS / 1e9:.2f}B parameters")

    is_chunked = data_utils.is_chunked_dataset(args.dataset_path)
    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    metadata_keys = (
        voice_code_bench.MANIFEST_KEYS if is_vcb
        else data_utils.CHUNK_METADATA_KEYS if is_chunked else []
    )

    dataset = data_utils.load_data(args)

    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples !")
        dataset = dataset.take(args.max_eval_samples)

    dataset = data_utils.prepare_data(dataset, sampling_rate=SAMPLE_RATE, normalize_text=not is_vcb)
    dataset = entity_audio.prepare(dataset, args.dataset_path)
    sample_counter = [0]

    def cache_audio(batch):
        audio_paths = []
        original_audio_paths = []
        durations = []
        file_names = batch.get("file_name", [None] * len(batch["audio"]))

        if "id" in batch:
            ids = batch["id"]
        else:
            start_idx = sample_counter[0]
            sample_counter[0] += len(batch["audio"])
            ids = [f"sample_{start_idx + i}" for i in range(len(batch["audio"]))]

        for id, file_name, audio_sample in zip(ids, file_names, batch["audio"]):
            original_id = id
            # several datasets (earnings22) reuse file names across folders, so the path goes into the cache name
            id = str(id).replace("/", "_").removesuffix(".wav")
            audio_sample = entity_audio.decode(audio_sample)
            assert audio_sample["sampling_rate"] == SAMPLE_RATE, audio_sample["sampling_rate"]
            audio_path = os.path.join(cache_dir, f"{id}.f32")
            if not os.path.exists(audio_path):
                write_samples(audio_path, audio_sample["array"])

            audio_paths.append(audio_path)
            original_audio_paths.append(os.path.basename(str(file_name)) if file_name is not None else original_id)
            durations.append(len(audio_sample["array"]) / SAMPLE_RATE)

        batch["references"] = batch["original_text"]  # raw text; normalization applied at scoring time
        batch["audio_filepaths"] = audio_paths
        batch["original_audio_filepaths"] = original_audio_paths
        batch["durations"] = durations
        return batch

    dataset = dataset.map(cache_audio, batch_size=args.batch_size, batched=True, remove_columns=["audio"])

    all_data = {
        "audio_filepaths": [],
        "original_audio_filepaths": [],
        "durations": [],
        "references": [],
    }
    all_data.update({key: [] for key in metadata_keys})
    for data in tqdm(iter(dataset), desc="Caching samples"):
        for key in all_data:
            all_data[key].append(data[key])

    sorted_indices = sorted(range(len(all_data["durations"])), key=lambda k: all_data["durations"][k], reverse=True)
    for key, values in all_data.items():
        all_data[key] = [values[i] for i in sorted_indices]

    # Warmup on synthetic audio independent of the test set (untimed).
    warmup = warmup_files(os.path.join(data_cache_root, "audio_cache", "warmup"), args.batch_size)
    voz.preload(warmup)
    for step in range(args.warmup_steps):
        voz.transcribe_preloaded(args.batch_size, log=step == 0)

    # Materialize float32 audio in host RAM before timing, matching the other GPU leaderboard harnesses.
    preload_start = time.perf_counter()
    loaded = voz.preload(all_data["audio_filepaths"])
    preload_time = time.perf_counter() - preload_start
    print(f"Preloaded {loaded['loaded']} recordings ({loaded['samples'] / SAMPLE_RATE:.1f}s audio) in {preload_time:.2f}s")

    start_time = time.perf_counter()
    predictions = voz.transcribe_preloaded(args.batch_size)  # raw; normalized at scoring time
    total_time = time.perf_counter() - start_time
    voz.close()

    try:
        placements = {}
        with open(args.runner_log) as f:
            for line in f:
                s = line.strip()
                if "selection voz:" in s or "GPU," in s or "CPU," in s:
                    print(f"Backend: {s}")
                elif "windows encoded on:" in s:
                    backend = s.rsplit(" ", 1)[-1]
                    placements[backend] = placements.get(backend, 0) + 1
        if placements:
            summary = ", ".join(f"{k}={v}" for k, v in sorted(placements.items()))
            print(f"Backend warmup placements: {summary}")
    except OSError:
        pass

    avg_time = total_time / len(all_data["audio_filepaths"])

    manifest_path = data_utils.write_manifest(
        all_data["references"],
        predictions,
        args.model_id,
        args.dataset_path,
        args.dataset,
        args.split,
        audio_length=all_data["durations"],
        transcription_time=[avg_time] * len(all_data["audio_filepaths"]),
        audio_filepaths=all_data["original_audio_filepaths"],
        extra_fields={key: all_data[key] for key in metadata_keys},
    )
    print("Results saved at path:", os.path.abspath(manifest_path))

    audio_length = sum(all_data["durations"])
    rtfx = round(audio_length / total_time, 2)

    if is_vcb:
        # The WER comes from score_results with the other datasets, the CTEM from the grading job.
        print("RTFX:", rtfx)
        return

    if is_chunked:
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        references = [session["text"] for session in sessions]
        predictions = [session["pred_text"] for session in sessions]
    else:
        references = all_data["references"]

    norm_references = [data_utils.normalizer(r) for r in references]
    norm_predictions = [data_utils.normalizer(p) for p in predictions]
    wer = round(100 * wer_metric.compute(references=norm_references, predictions=norm_predictions), 2)

    print("RTFX:", rtfx)
    print("WER:", wer, "%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_id", type=str, required=True, help="Hub repo of the Voz model, e.g. desert-ant-labs/voz.")
    parser.add_argument(
        "--model_revision", type=str, default=None, help="Hub revision (commit sha) of the model repo. Default: latest."
    )
    parser.add_argument(
        "--dataset_path", type=str, default="hf-audio/open-asr-leaderboard",
        help="Dataset path. By default, it is `hf-audio/open-asr-leaderboard`",
    )
    parser.add_argument(
        "--dataset_revision", type=str, default=None,
        help="Dataset revision (commit sha or tag) on the Hub. Default: latest.",
    )
    parser.add_argument(
        "--data_cache_root", type=str, default=None,
        help="Root directory for audio cache. By default, it is the current working directory.",
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Dataset name, e.g. `ami_cleaned`. The full list is at `https://huggingface.co/datasets/hf-audio/open-asr-leaderboard`",
    )
    parser.add_argument("--split", type=str, default="test", help="Split of the dataset, e.g. `test`.")
    parser.add_argument(
        "--device", type=int, default=-1,
        help="Kept for the shared job scripts. Voz picks its own hardware: a GPU that passes its self-test, else the CPU.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1024,
        help="Recordings in flight at once. Voz gathers their windows into shared batches on the GPU.",
    )
    parser.add_argument(
        "--max_eval_samples", type=int, default=None,
        help="Number of samples to be evaluated. Put a lower number e.g. 64 for testing this script.",
    )
    parser.add_argument(
        "--streaming", action="store_true",
        help="Stream the dataset lazily over the network instead of downloading it in full before the evaluation.",
    )
    parser.add_argument("--warmup_steps", type=int, default=3, help="Untimed passes over the synthetic warmup clips.")
    parser.add_argument(
        "--runner_log", type=str, default="vozbatch.log", help="Where the runner's log goes, including where Voz ran."
    )
    args = parser.parse_args()

    main(args)
