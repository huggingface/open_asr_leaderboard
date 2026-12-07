#!/usr/bin/env python
"""Split a long-audio dataset into VAD chunks of at most 30 s, as a "chunked" config of
the same dataset repo, scored like ArtificialAnalysis/Earnings22-Cleaned-AA-chunked.

Each parent recording is cut in pauses found by Silero VAD, into contiguous chunks
that cover the whole recording (no audio is dropped), each at most --max_seconds
long. A stretch of speech longer than that with no pause is cut at its quietest
frame. The chunks carry no transcript: at scoring time their predictions are joined
per parent and scored against the parent's transcript (see CHUNKED_DATASETS in
normalizer/data_utils.py).

Output, to upload into the parent dataset repo next to its default config:
    <out_dir>/chunked/test-00000-of-00001.parquet
        one row per chunk: id, parent_id, chunk_index, chunk_start_seconds,
        chunk_end_seconds, duration, language, file_name (parquet, like the default
        config: `datasets` reads every config of a repo with one format)
    <out_dir>/chunked/audio/*.wav
        one 16-bit WAV per chunk, at the parent's sample rate
The `configs:` block and the card section to add to the parent's README.md are printed.

Usage:
    python scripts/make_vad_chunked_dataset.py \
        --parent BrunoHays/eslo-telephony-fr --language fr --out_dir eslo-telephony-fr
"""

import argparse
import io
import os

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, Dataset, load_dataset
from silero_vad import get_speech_timestamps, load_silero_vad

# Whisper's input window; Earnings22-Cleaned-AA-chunked uses the same bound.
DEFAULT_MAX_SECONDS = 30.0
# Silero VAD runs at 16 kHz or 8 kHz only.
VAD_SAMPLE_RATES = (16000, 8000)
# Frame used to find the quietest point of a pause-less stretch.
QUIET_FRAME_SECONDS = 0.1
# Config (and folder) of the chunks in the parent repo.
CONFIG_NAME = "chunked"
METADATA_FILE = "test-00000-of-00001.parquet"


def greedy_cuts(candidates, num_samples, max_samples, quietest):
    """Chunk boundaries (sample indices, 0 and num_samples included).

    Takes the furthest candidate cut (the middle of a pause) that keeps the chunk
    under max_samples, and falls back to quietest(lo, hi) when there is none.
    """
    cuts = [0]
    while num_samples - cuts[-1] > max_samples:
        start = cuts[-1]
        reachable = [c for c in candidates if start < c <= start + max_samples]
        if reachable:
            cuts.append(reachable[-1])
        else:
            cuts.append(quietest(start, start + max_samples))
    cuts.append(num_samples)
    return cuts


def quietest_point(audio, sample_rate, lo, hi):
    """Start of the lowest-energy frame in the second half of [lo, hi)."""
    frame = max(1, int(QUIET_FRAME_SECONDS * sample_rate))
    lo = lo + (hi - lo) // 2
    best, best_energy = hi, None
    for pos in range(lo, hi - frame + 1, frame):
        energy = float(np.mean(audio[pos:pos + frame] ** 2))
        if best_energy is None or energy < best_energy:
            best, best_energy = pos, energy
    return best


def chunk_recording(audio, sample_rate, vad_model, max_seconds):
    if sample_rate not in VAD_SAMPLE_RATES:
        raise ValueError(f"Silero VAD needs 16 or 8 kHz audio, got {sample_rate} Hz")
    speech = get_speech_timestamps(
        torch.from_numpy(audio), vad_model, sampling_rate=sample_rate
    )
    max_samples = int(max_seconds * sample_rate)
    candidates = [(a["end"] + b["start"]) // 2 for a, b in zip(speech, speech[1:])]
    candidates.append(len(audio))
    cuts = greedy_cuts(
        candidates, len(audio), max_samples,
        quietest=lambda lo, hi: quietest_point(audio, sample_rate, lo, hi),
    )
    return list(zip(cuts, cuts[1:]))


def load_parent(parent):
    if os.path.exists(parent):
        return load_dataset("parquet", data_files=parent, split="train")
    return load_dataset(parent, split="test", token=True)


def card_additions(rows, max_seconds):
    """The `configs:` block and the card section that declare the chunked config."""
    durations = [r["duration"] for r in rows]
    parents = sorted({r["parent_id"] for r in rows})
    configs = f"""configs:
  - config_name: default
    default: true
    data_files:
      - split: test
        path: data/test-*
  - config_name: {CONFIG_NAME}
    data_files:
      - split: test
        path: {CONFIG_NAME}/test-*"""
    section = f"""## `{CONFIG_NAME}` config

The calls of the default config cut into chunks of at most {max_seconds:g} s, for
models limited to {max_seconds:g} s of audio, built like
[Earnings22-Cleaned-AA-chunked](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA-chunked).
Each call is cut in pauses found by Silero VAD into contiguous chunks that cover
the whole call. Chunks have no transcript: the chunk predictions are joined per
`parent_id` (in `chunk_index` order) and scored against the call's transcript in
the default config. Audio is under `{CONFIG_NAME}/audio/{{file_name}}`.

| Property | Value |
| --- | --- |
| Calls | {len(parents)} |
| Chunks | {len(rows)} |
| Chunk duration range | {min(durations):.2f}-{max(durations):.2f} s |
| Total duration | {sum(durations) / 60:.1f} min |"""
    return configs, section


def main(args):
    vad_model = load_silero_vad()
    # Decoded with soundfile rather than datasets' decoder, which needs torchcodec.
    dataset = load_parent(args.parent).cast_column("audio", Audio(decode=False))
    config_dir = os.path.join(args.out_dir, CONFIG_NAME)
    os.makedirs(os.path.join(config_dir, "audio"), exist_ok=True)

    rows = []
    for sample in dataset:
        audio, sample_rate = sf.read(io.BytesIO(sample["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        parent_id = sample["id"]
        for index, (start, end) in enumerate(
            chunk_recording(audio, sample_rate, vad_model, args.max_seconds)
        ):
            file_name = f"{parent_id}_chunk_{index}.wav"
            sf.write(
                os.path.join(config_dir, "audio", file_name),
                audio[start:end], sample_rate, subtype="PCM_16",
            )
            rows.append({
                "id": f"{parent_id}_chunk_{index}",
                "parent_id": parent_id,
                "chunk_index": index,
                "chunk_start_seconds": round(start / sample_rate, 3),
                "chunk_end_seconds": round(end / sample_rate, 3),
                "duration": round((end - start) / sample_rate, 3),
                "language": args.language,
                "file_name": file_name,
            })

    Dataset.from_list(rows).to_parquet(os.path.join(config_dir, METADATA_FILE))
    configs, section = card_additions(rows, args.max_seconds)
    print(f"Add to the YAML header of the parent's README.md:\n\n{configs}\n")
    print(f"Add to the body of the parent's README.md:\n\n{section}\n")
    print(f"{len(rows)} chunks from {len({r['parent_id'] for r in rows})} recordings, "
          f"max {max(r['duration'] for r in rows):.2f} s -> {args.out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parent", required=True, help="Parent dataset repo (test split) or a local parquet file.")
    parser.add_argument("--language", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_seconds", type=float, default=DEFAULT_MAX_SECONDS)
    main(parser.parse_args())
