#!/usr/bin/env python
"""Split a long-audio dataset into chunks shorter than 30 s, as a "chunked" config of
the same dataset repo, scored like ArtificialAnalysis/Earnings22-Cleaned-AA-chunked.

Each parent recording is cut into contiguous chunks that cover it whole (no audio is
dropped). The cuts are placed in pauses found by Silero VAD, at the quietest point of
the pause (the one nearest its middle, among those within 1 dB of the quietest: a long
pause can hold a ring or a noise in its middle), chosen by
dynamic programming: as few chunks as possible, each shorter than --max_seconds, and
among those, the longest total pause at the cuts. When Silero's default pauses (at
least 100 ms) cannot cut a recording that way, its shorter pauses (at least 30 ms,
segments not padded) are added as candidates for that recording; with none, the
script stops with an error rather than cut inside speech.

The chunks carry no transcript: at scoring time their predictions are joined per
parent and scored against the parent's transcript (see CHUNKED_DATASETS in
normalizer/data_utils.py).

Output, to upload into the parent dataset repo next to its default config:
    <out_dir>/chunked/test-00000-of-00001.parquet
        one row per chunk: id, parent_id, chunk_index, chunk_start_seconds,
        chunk_end_seconds, duration, pause_at_end_seconds, language, audio (FLAC
        at the parent's sample rate, in the parquet like the default config)
The `configs:` block and the card section to add to the parent's README.md are
printed, with a check of every cut: the sound level around it against the level
of speech in the same recording.

Usage:
    python scripts/make_vad_chunked_dataset.py \\
        --parent BrunoHays/eslo-telephony-fr --language fr --out_dir eslo-telephony-fr
"""

import argparse
import io
import os

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, Dataset, Features, Value, load_dataset
from silero_vad import get_speech_timestamps, load_silero_vad

# Whisper's input window; Earnings22-Cleaned-AA-chunked uses the same bound.
DEFAULT_MAX_SECONDS = 30.0
# Silero VAD runs at 16 kHz or 8 kHz only.
VAD_SAMPLE_RATES = (16000, 8000)
# Silero settings of the shorter pauses, used only for a recording whose default
# pauses leave a stretch longer than --max_seconds.
SHORT_PAUSES = {"min_silence_duration_ms": 30, "speech_pad_ms": 0}
# Window of the sound level measured around each cut, and in speech.
LEVEL_WINDOW_SECONDS = 0.1
# Step of the search for the quietest point of a pause, and how close to the
# quietest level a point nearer the middle of the pause may be.
QUIET_STEP_SECONDS = 0.025
QUIET_TOLERANCE_DB = 1.0
# A pause longer than this also offers a cut in each stretch of this length, so that
# a silence longer than --max_seconds can be cut more than once.
LONG_PAUSE_SECONDS = 10.0
# A cut whose level is less than this far below the recording's median speech
# level is reported as suspicious.
MIN_LEVEL_DROP_DB = 10.0
# Floor of the level measure, so digital silence does not give -inf.
LEVEL_FLOOR = 1e-10
# Config (and folder) of the chunks in the parent repo.
CONFIG_NAME = "chunked"
DATA_FILE = "test-00000-of-00001.parquet"
FEATURES = Features({
    "id": Value("string"),
    "parent_id": Value("string"),
    "chunk_index": Value("int32"),
    "chunk_start_seconds": Value("float64"),
    "chunk_end_seconds": Value("float64"),
    "duration": Value("float64"),
    "pause_at_end_seconds": Value("float64"),
    "language": Value("string"),
    # FLAC bytes, cast to Audio() once the table is built: building it from Audio()
    # would re-encode them (and need torchcodec).
    "audio": {"bytes": Value("binary"), "path": Value("string")},
})


def quiet_point(audio, lo, hi, window, step):
    """The quietest point of [lo, hi): the centre of its quietest window, or among the
    windows within QUIET_TOLERANCE_DB of it, the one nearest the middle."""
    middle = (lo + hi) // 2
    centers = list(range(lo + window // 2, hi - window // 2 + 1, step)) or [middle]
    levels = np.array([level_db(audio, c, window) for c in centers])
    quiet = [c for c, l in zip(centers, levels) if l <= levels.min() + QUIET_TOLERANCE_DB]
    return min(quiet, key=lambda c: abs(c - middle))


def pauses(speech, audio, sample_rate):
    """(cut, pause length) candidates for every pause between two speech segments, in
    samples: the quietest point of the pause, and of each LONG_PAUSE_SECONDS stretch
    of a longer pause."""
    window = int(LEVEL_WINDOW_SECONDS * sample_rate)
    step = int(QUIET_STEP_SECONDS * sample_rate)
    stretch = int(LONG_PAUSE_SECONDS * sample_rate)
    candidates = set()
    for a, b in zip(speech, speech[1:]):
        lo, hi = a["end"], b["start"]
        pause = hi - lo
        candidates.add((quiet_point(audio, lo, hi, window, step), pause))
        if pause > stretch:
            for start in range(lo, hi, stretch):
                end = min(start + stretch, hi)
                candidates.add((quiet_point(audio, start, end, window, step), pause))
    return sorted((c, pause) for c, pause in candidates if 0 < c < len(audio))


def best_cuts(candidates, num_samples, max_samples):
    """Chunk boundaries (0 and num_samples included) through the candidate cuts.

    candidates: (position, pause length) sorted by position. Minimizes the number of
    chunks, each strictly shorter than max_samples, then maximizes the total pause
    length at the cuts. Returns [(position, pause length)] or None when no such
    cutting exists.
    """
    points = [(0, 0)] + list(candidates) + [(num_samples, 0)]
    # best[j] = (chunks, -total pause, previous point) of the best cutting of
    # [0, points[j]] that ends with a cut at points[j].
    best = [None] * len(points)
    best[0] = (0, 0, None)
    for j in range(1, len(points)):
        position, pause = points[j]
        for i in range(j - 1, -1, -1):
            if position - points[i][0] >= max_samples:
                break
            if best[i] is None:
                continue
            score = (best[i][0] + 1, best[i][1] - pause, i)
            if best[j] is None or score[:2] < best[j][:2]:
                best[j] = score
    if best[-1] is None:
        return None
    cuts, j = [], len(points) - 1
    while j is not None:
        cuts.append(j)
        j = best[j][2]
    return [points[j] for j in reversed(cuts)]


def level_db(audio, center, window):
    lo = max(0, center - window // 2)
    frame = audio[lo:lo + window]
    return 10 * np.log10(max(float(np.mean(frame ** 2)), LEVEL_FLOOR))


def speech_level_db(audio, speech, window):
    """Median level of the speech frames of a recording."""
    levels = [
        level_db(audio, pos + window // 2, window)
        for segment in speech
        for pos in range(segment["start"], segment["end"] - window + 1, window)
    ]
    return float(np.median(levels))


def chunk_recording(audio, sample_rate, vad_model, max_seconds):
    """[(start, end, pause at the end)] in samples, the speech segments, and whether
    the shorter pauses were needed."""
    if sample_rate not in VAD_SAMPLE_RATES:
        raise ValueError(f"Silero VAD needs 16 or 8 kHz audio, got {sample_rate} Hz")
    samples = torch.from_numpy(audio)
    max_samples = int(max_seconds * sample_rate)
    speech = get_speech_timestamps(samples, vad_model, sampling_rate=sample_rate)
    candidates = pauses(speech, audio, sample_rate)
    cuts = best_cuts(candidates, len(audio), max_samples)
    short_pauses = cuts is None
    if short_pauses:
        fine = get_speech_timestamps(samples, vad_model, sampling_rate=sample_rate, **SHORT_PAUSES)
        candidates = sorted(set(candidates) | set(pauses(fine, audio, sample_rate)))
        cuts = best_cuts(candidates, len(audio), max_samples)
    if cuts is None:
        raise ValueError(
            f"A stretch of speech longer than {max_seconds:g} s has no pause to cut in"
        )
    chunks = [(a, b, pause_b) for (a, _), (b, pause_b) in zip(cuts, cuts[1:])]
    return chunks, speech, short_pauses


def load_parent(parent):
    if os.path.exists(parent):
        return load_dataset("parquet", data_files=parent, split="train")
    return load_dataset(parent, split="test", token=True)


def flac_bytes(audio, sample_rate):
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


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

The calls of the default config cut into chunks shorter than {max_seconds:g} s, for
models limited to {max_seconds:g} s of audio, scored like
[Earnings22-Cleaned-AA-chunked](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA-chunked).
Each call is cut into as few contiguous chunks as possible, covering the whole
call, with every cut in the middle of a pause found by Silero VAD (the longest
pauses when there is a choice). Chunks have no transcript: the chunk predictions
are joined per `parent_id` (in `chunk_index` order) and scored against the call's
transcript in the default config.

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
    os.makedirs(config_dir, exist_ok=True)

    rows, drops = [], []
    for sample in dataset:
        audio, sample_rate = sf.read(io.BytesIO(sample["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        parent_id = sample["id"]
        chunks, speech, short_pauses = chunk_recording(audio, sample_rate, vad_model, args.max_seconds)
        if short_pauses:
            print(f"{parent_id}: cut with the shorter pauses")
        window = int(LEVEL_WINDOW_SECONDS * sample_rate)
        speech_db = speech_level_db(audio, speech, window)
        for index, (start, end, pause) in enumerate(chunks):
            if end < len(audio):
                drop = speech_db - level_db(audio, end, window)
                drops.append((drop, parent_id, end / sample_rate))
            rows.append({
                "id": f"{parent_id}_chunk_{index}",
                "parent_id": parent_id,
                "chunk_index": index,
                "chunk_start_seconds": round(start / sample_rate, 3),
                "chunk_end_seconds": round(end / sample_rate, 3),
                "duration": round((end - start) / sample_rate, 3),
                "pause_at_end_seconds": round(pause / sample_rate, 3),
                "language": args.language,
                "audio": {
                    "bytes": flac_bytes(audio[start:end], sample_rate),
                    "path": f"{parent_id}_chunk_{index}.flac",
                },
            })

    chunks = Dataset.from_list(rows, features=FEATURES).cast_column("audio", Audio())
    chunks.to_parquet(os.path.join(config_dir, DATA_FILE))
    configs, section = card_additions(rows, args.max_seconds)
    print(f"Add to the YAML header of the parent's README.md:\n\n{configs}\n")
    print(f"Add to the body of the parent's README.md:\n\n{section}\n")
    print(f"{len(rows)} chunks from {len({r['parent_id'] for r in rows})} recordings, "
          f"max {max(r['duration'] for r in rows):.2f} s -> {args.out_dir}")
    if drops:
        values = np.array([d for d, _, _ in drops])
        pause_values = np.array([r["pause_at_end_seconds"] for r in rows if r["pause_at_end_seconds"]])
        print(f"{len(drops)} cuts: level below speech median {values.min():.1f} dB at least, "
              f"{np.median(values):.1f} dB median; pause at the cut "
              f"{pause_values.min():.2f} s at least, {np.median(pause_values):.2f} s median")
        for drop, parent_id, seconds in sorted(drops)[:5]:
            flag = "  <- under the threshold" if drop < MIN_LEVEL_DROP_DB else ""
            print(f"  {parent_id} at {seconds:.2f} s: {drop:.1f} dB below speech{flag}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parent", required=True, help="Parent dataset repo (test split) or a local parquet file.")
    parser.add_argument("--language", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_seconds", type=float, default=DEFAULT_MAX_SECONDS)
    main(parser.parse_args())
