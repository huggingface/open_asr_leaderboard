"""Evaluate one dataset with Cohere ASR on fast-gpu-asr's TensorRT runtime.

The checkpoint comes from an immutable Hugging Face Hub revision (or a local
directory); ``fast_gpu_asr.export.export_cohere`` builds the TensorRT bundle
for the local GPU on first use and caches it.

Audio is resampled and sorted by decreasing length before five warm-ups and
one measured pass over synchronized ``CohereASR`` calls; the transcript-only
``__call__`` returns joined text (long inputs are chunked by the model's
energy-split rule). Timings cover the queue wall time, which for a
transcript-only model is the whole transcription. RTFx divides real audio
duration by total measured inference time.

Raw transcripts are written under ``./results`` with an environment metadata
sidecar; the upstream English scorer normalizes, merges Earnings22 chunks,
and scores compounds. Use a separate working directory per configuration:
manifest filenames identify the model and dataset, not the export settings.
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from argparse import ArgumentParser, Namespace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
import soundfile as sf
from datasets import Audio
from datasets.utils.file_utils import xopen
from fast_gpu_asr import CohereASR
from filelock import FileLock
from huggingface_hub import HfApi, snapshot_download
from librosa import resample
from safetensors import safe_open

from normalizer import data_utils, voice_code_bench
from normalizer.eval_utils import CER_LANGUAGES, align_manifests, score_cer, score_manifest

SAMPLE_RATE = 16000
FP8_SCALES_FILE = "fp8_scales.safetensors"
THISTHAT_ID = "createpjf/ThisThat-VDM-Nano-1226"

# Match transformers/run_eval.py's Cohere-specific cleanup: parenthesized
# text is separated, not deleted by the normalizer.
_WS_RE = re.compile(r"\s+")


def remove_brackets(text: str) -> str:
    """Separate parenthesized output and collapse whitespace."""
    return _WS_RE.sub(" ", text.replace("(", " ").replace(")", " ")).strip()


STANDALONE_DATASET_REPOS = {
    "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked",
    "VoiceArena/Monsoon_en_IN_test",
    "VoiceArena/Entity_ASR_Dataset",
}


def manifest_dataset_identity(args: Namespace) -> tuple[str, str]:
    """Use upstream repo-slug__split IDs for standalone HF dataset repos."""
    if args.dataset_path in STANDALONE_DATASET_REPOS:
        return Path(args.dataset_path).name, ""
    return args.dataset_path, args.dataset


def parse_args() -> Namespace:
    """Parse evaluation settings without downloading data or selecting a GPU."""
    parser = ArgumentParser(
        description="Evaluate Cohere ASR with Fast GPU ASR; report WER and RTFx."
    )
    parser.add_argument("--model-dir", type=Path,
                        help="Local checkpoint directory; alternative to --model-id.")
    parser.add_argument("--model-id", help="Hugging Face Hub repository ID.")
    parser.add_argument("--model-revision", help="Immutable Hugging Face revision; required with --model-id.")
    parser.add_argument("--report-name", required=True,
                        help="Model name recorded in the manifests.")
    parser.add_argument("--dataset-revision", default=None)
    parser.add_argument("--dataset-path", "--dataset_path", default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--parent-dataset-revision", help="Revision of a separate parent transcript repo.")
    parser.add_argument("--dataset", required=True,
                        help="Stable leaderboard dataset label used for manifests.")
    parser.add_argument("--dataset-config",
                        help="Optional Hugging Face builder config; defaults to --dataset.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-size", type=int, required=True,
                        help="TensorRT encoder batch capacity.")
    parser.add_argument("--tail-batch-size", type=int)
    parser.add_argument("--decoder-batch-size", type=int)
    parser.add_argument("--fp8", action="store_true",
                        help="FP8-linear encoder from the checkpoint's shipped activation scales.")
    parser.add_argument("--language", default="auto",
                        help=("Language passed to the model prompt; 'auto' (the default) lets the "
                              "model detect the language. The dataset's true language may be "
                              "passed explicitly instead."))
    parser.add_argument("--dataset-language",
                        help=("True language of the dataset, used for reference normalization. "
                              "Defaults to --language; required when --language is 'auto'."))
    parser.add_argument("--transcript-mode", choices=("verbatim", "clean"), default="verbatim")
    parser.add_argument("--precision", choices=("fp16", "bf16"), required=True)
    parser.add_argument("--min-audio-seconds", type=float, default=0.1)
    parser.add_argument("--opt-audio-seconds", type=float, default=10.0)
    parser.add_argument("--max-audio-seconds", type=float, default=35.0)
    parser.add_argument("--optimization-level", type=int, choices=range(6), default=3)
    parser.add_argument("--engine-cache", type=Path, required=True)
    parser.add_argument("--call-size", type=int, default=4096,
                        help="Audio clips per CohereASR call; use a smaller value for long-form.")
    parser.add_argument("--max-eval-samples", type=int, default=-1)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--warmup-batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1 or args.call_size < 1 or args.warmup_batch_size < 1:
        parser.error("batch-size, call-size, and warmup-batch-size must be positive.")
    if args.max_eval_samples == 0 or args.max_eval_samples < -1:
        parser.error("max-eval-samples must be -1 or positive.")
    if not args.model_id and not args.model_dir:
        parser.error("model-id or model-dir is required.")
    if not args.model_id and args.model_revision:
        parser.error("model-revision requires model-id.")
    if args.model_id and not args.model_revision:
        parser.error("model-id requires the immutable model-revision pin.")
    if args.model_id and args.model_dir:
        parser.error("model-id and model-dir are mutually exclusive.")
    if args.max_audio_seconds <= 0 or not 0 < args.min_audio_seconds <= args.opt_audio_seconds <= args.max_audio_seconds:
        parser.error("Expected 0 < min <= opt <= max audio seconds.")
    if args.max_eval_samples > 0 and data_utils.is_chunked_dataset(
        args.dataset_path, args.dataset_config or args.dataset
    ):
        parser.error("Do not truncate a chunked dataset: WER requires complete parent sessions.")
    return args


def resolve_hub_snapshot(model_id: str, revision: str) -> Path:
    """Resolve and download the immutable HF snapshot; token is caller-provided."""
    resolved = HfApi().model_info(model_id, revision=revision).sha
    if not resolved:
        raise ValueError(f"No resolved commit for {model_id}")
    if resolved != revision:
        raise ValueError(f"Pinned revision mismatch for {model_id}: {resolved} != {revision}")
    # Only the root checkpoint is used. ThisThat also ships MLX and Core ML variants.
    files = None
    if model_id == THISTHAT_ID:
        files = ["model.safetensors", "config.json", "processor_config.json", "generation_config.json", "tokenizer.json"]
    return Path(snapshot_download(repo_id=model_id, revision=revision, allow_patterns=files))


def resolve_model_dir(args: Namespace) -> Path:
    """Return the local checkpoint directory, downloading the pinned HF snapshot if needed."""
    if args.model_id:
        return resolve_hub_snapshot(args.model_id, args.model_revision)
    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    return model_dir


def count_parameters(model_dir: Path) -> int:
    """Count the checkpoint's parameters from its safetensors headers, excluding buffers."""
    total = 0
    for path in model_dir.glob("*.safetensors"):
        if path.name != FP8_SCALES_FILE:
            with safe_open(path, framework="np") as weights:
                total += sum(
                    math.prod(weights.get_slice(name).get_shape())
                    for name in weights.keys()  # noqa: SIM118 (safe_open is not iterable)
                    if not name.endswith((".num_batches_tracked", ".running_mean", ".running_var"))
                )
    return total


def prepare_thisthat_checkpoint(source: Path, dest: Path) -> None:
    """Unwrap the Transformers backbone for fast-gpu-asr, preserving unprefixed aux_ctc keys."""
    from safetensors.torch import load_file, save_file

    weights = load_file(source / "model.safetensors")
    mapped = {key.removeprefix("model."): value for key, value in weights.items()}
    if len(mapped) != len(weights):
        raise ValueError("Duplicate tensor name after removing the model. prefix")
    dest.mkdir()
    for name in ("config.json", "processor_config.json", "generation_config.json", "tokenizer.json"):
        shutil.copyfile(source / name, dest / name)
    save_file(mapped, dest / "model.safetensors", metadata={"format": "pt"})


def export_bundle(args: Namespace, model_dir: Path, gpu: dict) -> tuple[Path, dict]:
    """Build the TensorRT bundle for this GPU on first use and reuse it afterwards."""
    if args.model_id:
        source_args = ["--model-id", args.model_id, "--revision", args.model_revision]
    else:
        source_args = ["--model-dir", str(model_dir)]
    export_args = [
        "--batch-size", str(args.batch_size), "--precision", args.precision,
        "--min-audio-seconds", str(args.min_audio_seconds),
        "--opt-audio-seconds", str(args.opt_audio_seconds),
        "--max-audio-seconds", str(args.max_audio_seconds),
        "--optimization-level", str(args.optimization_level),
    ]
    if args.tail_batch_size:
        export_args += ["--tail-batch-size", str(args.tail_batch_size)]
    if args.decoder_batch_size:
        export_args += ["--decoder-batch-size", str(args.decoder_batch_size)]
    fp8_scales_sha256 = None
    if args.fp8:
        scales = model_dir / FP8_SCALES_FILE
        if not scales.is_file():
            raise FileNotFoundError(f"--fp8 requires the checkpoint's FP8 activation scales: {scales}")
        fp8_scales_sha256 = sha256(scales.read_bytes()).hexdigest()
        export_args.append("--fp8")
    metadata = {"export_args": source_args + export_args, "fp8_scales_sha256": fp8_scales_sha256, "gpu": gpu}
    key = sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:20]
    args.engine_cache.mkdir(parents=True, exist_ok=True)
    bundle = args.engine_cache.resolve() / key
    with FileLock(f"{bundle}.lock"):
        if not bundle.exists():
            with tempfile.TemporaryDirectory(dir=args.engine_cache, prefix="build-") as tmp:
                output = Path(tmp) / "bundle"
                if args.model_id == THISTHAT_ID:
                    # Keep the original Hub ID and revision in the engine cache key.
                    checkpoint = Path(tmp) / "checkpoint"
                    prepare_thisthat_checkpoint(model_dir, checkpoint)
                    source_args = ["--model-dir", str(checkpoint)]
                subprocess.run(
                    [sys.executable, "-m", "fast_gpu_asr.export.export_cohere", "--output-dir", str(output),
                     *source_args, *export_args],
                    check=True,
                )
                (output / "oasr-export.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
                output.rename(bundle)
    return bundle, metadata


def decode_audio(audio: dict) -> tuple[np.ndarray, int]:
    """Read an encoded HF Audio feature as mono float32 and return its rate."""
    if audio.get("bytes") is None and audio.get("path") is None:
        raise ValueError("Audio row has neither bytes nor path")
    source = BytesIO(audio["bytes"]) if audio.get("bytes") is not None else xopen(audio["path"], "rb")
    with source:
        waveform, rate = sf.read(source, dtype="float32")
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if waveform.ndim != 1 or waveform.size == 0 or rate <= 0:
        raise ValueError("Expected nonempty mono audio with positive sample rate")
    if np.max(np.abs(waveform)) > 1.0:
        raise ValueError("Audio must be normalized to [-1, 1]")
    if rate != SAMPLE_RATE:
        waveform = resample(waveform, orig_sr=rate, target_sr=SAMPLE_RATE, res_type="soxr_hq")
    return np.ascontiguousarray(waveform, dtype=np.float32), rate


def iter_rows(dataset, streaming: bool, call_size: int):
    """Yield source rows in bounded batches; long-form uses streaming input."""
    if streaming:
        batch = []
        for row in dataset:
            batch.append(row)
            if len(batch) == call_size:
                yield batch
                batch = []
        if batch:
            yield batch
        return
    for start in range(0, len(dataset), call_size):
        block = dataset[start : start + call_size]
        size = len(block["audio"])
        yield [{key: values[i] for key, values in block.items()} for i in range(size)]


def benchmark_dataset(dataset, model: CohereASR, args: Namespace, dataset_info: dict) -> dict:
    """Run one dataset once, keeping decoded audio bounded by call-size."""
    # Reference normalization always uses the dataset's true language, even when
    # the model prompt is language=auto: auto only chooses the prompt token passed
    # to the model; the scorer still applies the dataset language's normalizer.
    norm_language = dataset_info["norm_language"]
    references, predictions, durations, times, paths, chunk_fields = [], [], [], [], [], {key: [] for key in data_utils.CHUNK_METADATA_KEYS}
    is_voice_code_bench = voice_code_bench.is_voice_code_bench(args.dataset_path)
    voice_code_bench_audio_ids, voice_code_bench_revisions = [], []
    count = 0
    warmed = False
    start_all = perf_counter()
    for rows in iter_rows(dataset, dataset_info["streaming"], args.call_size):
        if args.max_eval_samples > 0:
            rows = rows[: max(0, args.max_eval_samples - count)]
            if not rows:
                break
        audios, row_refs, row_paths, row_chunks = [], [], [], []
        row_voice_code_bench = []
        for row in rows:
            audio, _ = decode_audio(row["audio"])
            audios.append(audio)
            row_refs.append(row["original_text"])
            row_paths.append(data_utils.extract_audio_filepath_from_sample(row))
            row_chunks.append({key: row[key] for key in data_utils.CHUNK_METADATA_KEYS if key in row})
            if is_voice_code_bench:
                row_voice_code_bench.append((row["id"], row["voice_code_bench_revision"]))
        # Duration-sort each API call, matching SoundsGoodAI's preparation pattern.
        order = sorted(range(len(audios)), key=lambda i: (-len(audios[i]), str(row_paths[i] or i)))
        audios = [audios[i] for i in order]
        row_refs = [row_refs[i] for i in order]
        row_paths = [row_paths[i] for i in order]
        row_chunks = [row_chunks[i] for i in order]
        if is_voice_code_bench:
            row_voice_code_bench = [row_voice_code_bench[i] for i in order]
        if not warmed:
            if args.model_id == THISTHAT_ID:
                rng = np.random.default_rng(1226)
                lengths = (2, 5, 10, 20, 35)
                warm_audios = [
                    rng.normal(0, 0.01, SAMPLE_RATE * lengths[i % len(lengths)]).astype(np.float32)
                    for i in range(args.warmup_batch_size)
                ]
            else:
                warm_audios = audios[: min(len(audios), args.warmup_batch_size)]
            for _ in range(args.warmup_steps):
                model(warm_audios, language=args.language, transcript_mode=args.transcript_mode)
                model.stream.synchronize()
            warmed = True
        call_start = perf_counter()
        row_preds = model(audios, language=args.language, transcript_mode=args.transcript_mode)
        model.stream.synchronize()
        elapsed = perf_counter() - call_start
        if len(row_preds) != len(audios):
            raise RuntimeError(f"CohereASR returned {len(row_preds)} transcripts for {len(audios)} inputs")
        row_preds = [remove_brackets(text) for text in row_preds]
        share = elapsed / len(audios)
        references.extend(row_refs)
        predictions.extend(row_preds)
        durations.extend(len(audio) / SAMPLE_RATE for audio in audios)
        times.extend([share] * len(audios))
        paths.extend(row_paths)
        for key in data_utils.CHUNK_METADATA_KEYS:
            chunk_fields[key].extend([item.get(key) for item in row_chunks])
        if is_voice_code_bench:
            voice_code_bench_audio_ids.extend(audio_id for audio_id, _ in row_voice_code_bench)
            voice_code_bench_revisions.extend(revision for _, revision in row_voice_code_bench)
        count += len(audios)
        print(f"{dataset_info['label']}: {count} clips, call={elapsed:.2f}s", flush=True)
    elapsed_total = perf_counter() - start_all
    if count == 0:
        raise ValueError(f"No evaluable samples found for {dataset_info['label']}")
    extra_fields = chunk_fields if all(any(value is not None for value in values) for values in chunk_fields.values()) else {}
    if is_voice_code_bench:
        extra_fields.update({
            "audio_id": voice_code_bench_audio_ids,
            "voice_code_bench_revision": voice_code_bench_revisions,
        })
    manifest_dataset_path, manifest_dataset = manifest_dataset_identity(args)
    manifest = Path(data_utils.write_manifest(
        references, predictions, args.report_name, manifest_dataset_path, manifest_dataset, args.split,
        audio_length=durations, transcription_time=times, audio_filepaths=paths,
        extra_fields=extra_fields or None,
    ))
    manifest_data = data_utils.read_manifest(manifest)
    sessions = data_utils.merge_chunked_manifest(manifest_data)
    wer_scored_samples = count
    if is_voice_code_bench:
        wer_sessions = [
            row for row in sessions
            if data_utils.is_target_text_in_range(data_utils.normalizer(row["text"]))
        ]
        wer_scored_samples = len(wer_sessions)
        wer_score = score_manifest(wer_sessions)
        wer = wer_score["wer"]
        rtfx = wer_score["rtfx"]
    elif norm_language in CER_LANGUAGES:
        wer = score_cer([row["text"] for row in sessions], [row["pred_text"] for row in sessions], norm_language)[0] * 100
        rtfx = sum(durations) / sum(times)
    else:
        wer = align_manifests([sessions], norm_language, multilingual=norm_language != "en")[0]["err_rate"] * 100
        rtfx = sum(durations) / sum(times)
    metadata = {
        **dataset_info,
        "model": args.report_name,
        "model_id": args.model_id,
        "model_revision": args.model_revision if args.model_id else None,
        "model_dir": None if args.model_id else str(args.model_dir.resolve()),
        "dataset_path": args.dataset_path,
        "dataset_revision": args.dataset_revision,
        "parent_dataset_revision": args.parent_dataset_revision,
        "dataset": args.dataset,
        "split": args.split,
        "transcript_mode": args.transcript_mode,
        "prompt_language": args.language,
        "norm_language": norm_language,
        "samples": count,
        "wer_scored_samples": wer_scored_samples,
        "wer_excluded_samples": count - wer_scored_samples,
        "rtfx_population": "nonempty_normalized_references" if is_voice_code_bench else "all_evaluated_rows",
        "audio_seconds": sum(durations),
        "inference_seconds": sum(times),
        "elapsed_seconds_including_prepare_and_score": elapsed_total,
        "metric": "cer" if norm_language in CER_LANGUAGES else "wer",
        "wer_percent": wer,
        "rtfx": rtfx,
        "gpu": dataset_info.get("gpu"),
        "precision": args.precision,
        "encoder_batch_size": args.batch_size,
        "tail_batch_size": args.tail_batch_size,
        "decoder_batch_size": args.decoder_batch_size or args.batch_size,
        "leaderboard_commit": os.environ.get("LEADERBOARD_COMMIT"),
        "fast_gpu_asr_commit": os.environ.get("FAST_GPU_ASR_COMMIT"),
        "manifest": str(manifest),
    }
    manifest.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def load_dataset_for_eval(args: Namespace):
    """Load normalized metadata; stream recordings in long-form to bound RAM."""
    longform = args.dataset_path == "hf-audio/asr-leaderboard-longform" or args.dataset_path == "bezzam/coraal"
    args.streaming = longform
    data_args = Namespace(**vars(args))
    if args.dataset_config:
        data_args.dataset = args.dataset_config
    dataset = data_utils.load_data(data_args).cast_column("audio", Audio(decode=False))
    if args.norm_language == "en":
        dataset = dataset.map(data_utils.normalize)
    else:
        def normalize_multilingual(row):
            row["original_text"] = data_utils.get_text(row)
            row["norm_text"] = data_utils.ml_normalizer(row["original_text"], lang=args.norm_language)
            return row
        dataset = dataset.map(normalize_multilingual)
    if not voice_code_bench.is_voice_code_bench(args.dataset_path):
        dataset = dataset.filter(data_utils.is_target_text_in_range, input_columns=["norm_text"])
    return dataset, longform


def main() -> None:
    args = parse_args()
    if args.language == "auto" and not args.dataset_language:
        sys.exit("--dataset-language is required when --language is auto: "
                 "it records the dataset's true language for reference normalization.")
    args.norm_language = args.dataset_language or args.language
    model_dir = resolve_model_dir(args)
    parameters = count_parameters(model_dir)
    print(f"Model size: {parameters / 1e9:.2f}B parameters")
    with cp.cuda.Device(args.device):
        props = cp.cuda.runtime.getDeviceProperties(args.device)
        gpu = {
            "name": props["name"].decode(),
            "compute_capability": [props["major"], props["minor"]],
            "vram_bytes": props["totalGlobalMem"],
            "cuda_driver_api": cp.cuda.runtime.driverGetVersion(),
            "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        }
        bundle, export_metadata = export_bundle(args, model_dir, gpu)
        asr = CohereASR(bundle, device_id=args.device)
        dataset, streaming = load_dataset_for_eval(args)
        info = {
            "label": f"{args.dataset_path}/{args.dataset}/{args.split}",
            "streaming": streaming,
            "gpu": gpu,
            "export": export_metadata,
            "norm_language": args.norm_language,
            "parameters": parameters,
        }
        result = benchmark_dataset(dataset, asr, args, info)
    print(f"Results: {result['manifest']}\n{result['metric'].upper()}: {result['wer_percent']:.2f}%  RTFx: {result['rtfx']:.2f}")


if __name__ == "__main__":
    main()
