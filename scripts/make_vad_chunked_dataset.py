#!/usr/bin/env python
"""Split a long-audio dataset into chunks shorter than 30 s, as a "chunked" config of
the same dataset repo, scored like ArtificialAnalysis/Earnings22-Cleaned-AA-chunked.

Each parent recording is cut in pauses found by Silero VAD, chosen by dynamic
programming: as few chunks as possible, each shorter than --max_seconds; among
those, no chunk shorter than MIN_CHUNK_SECONDS where it can be helped; then the
longest pauses at the cuts. Only one cut per pause. Each cut is at the quietest
point of its pause (the one nearest its middle, among those within 1 dB of the
quietest: a long pause can hold a ring or a noise in its middle). The stretches of
silence are left out of the chunks: in a pause, its longest run (at least 1 s, at
least 0.25 s from the speech) at the background level of the line; Silero misses
quiet speech, so the rest of a pause is kept. The silence at the start and end of a
recording is left out the same way. When Silero's default pauses (at least 100 ms)
cannot cut a recording that way, its shorter pauses (at least 30 ms, segments not
padded) are added as candidates for that recording; with none, the script stops
with an error rather than cut inside speech.

The chunks carry no transcript: at scoring time their predictions are joined per
parent and scored against the parent's transcript (see CHUNKED_DATASETS in
normalizer/data_utils.py).

Output, to upload into the parent dataset repo next to its default config:
    <out_dir>/chunked/test-00000-of-00001.parquet
        one row per chunk: id, parent_id, chunk_index, chunk_start_seconds,
        chunk_end_seconds, duration, pause_at_end_seconds, language, audio (FLAC
        at the parent's sample rate, in the parquet like the default config)
The `configs:` block and the card section to add to the parent's README.md are
printed, with a check of every chunk edge inside the recording: the sound level
around it against the level of speech in the same recording.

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
# Silero misses quiet speech (the far end of a call), so a pause is left out of the
# chunks only where the sound stays at the line's background level: within
# QUIET_ABOVE_BACKGROUND_DB of the recording's BACKGROUND_PERCENTILE level, for at
# least LEFT_OUT_MIN_SECONDS in a row, and at least EDGE_MARGIN_SECONDS from the
# speech (for the soft ends of words). The rest of a pause stays in the chunks.
QUIET_ABOVE_BACKGROUND_DB = 6.0
BACKGROUND_PERCENTILE = 10
LEFT_OUT_MIN_SECONDS = 1.0
EDGE_MARGIN_SECONDS = 0.25
# A chunk shorter than this (a few words cut off at the start or end of a call) is
# avoided when the same number of chunks allows it.
MIN_CHUNK_SECONDS = 5.0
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


def quiet_frames(audio, sample_rate):
    """Whether each QUIET_STEP_SECONDS frame of the recording is at the background
    level, and the frame step in samples."""
    window = int(LEVEL_WINDOW_SECONDS * sample_rate)
    step = int(QUIET_STEP_SECONDS * sample_rate)
    levels = np.array([level_db(audio, c, window) for c in range(step // 2, len(audio), step)])
    background = np.percentile(levels, BACKGROUND_PERCENTILE)
    return levels <= background + QUIET_ABOVE_BACKGROUND_DB, step


def longest_quiet_run(quiet, step, lo, hi):
    """The longest run of quiet frames inside [lo, hi), in samples, or None."""
    best, run_start = None, None
    first, last = -(-lo // step), hi // step
    for k in range(first, last + 1):
        if k < last and quiet[k]:
            run_start = k if run_start is None else run_start
        elif run_start is not None:
            if best is None or k - run_start > best[1] - best[0]:
                best = (run_start, k)
            run_start = None
    # The centers of its first and last frames, where the level is quiet.
    return None if best is None else (best[0] * step + step // 2, (best[1] - 1) * step + step // 2)


def edges(speech, audio, sample_rate):
    """Candidate chunk edges of a recording, in samples, as (end, start, pause): the
    chunk before a cut ends at `end`, the chunk after it starts at `start` (equal
    when the pause is cut once at its quietest point, apart when its quiet part is
    left out), `pause` is the pause length. The first item only gives the start of
    the first chunk, the last one only the end of the last chunk (both with a pause
    of 0)."""
    window = int(LEVEL_WINDOW_SECONDS * sample_rate)
    step = int(QUIET_STEP_SECONDS * sample_rate)
    margin = int(EDGE_MARGIN_SECONDS * sample_rate)
    left_out_min = int(LEFT_OUT_MIN_SECONDS * sample_rate)
    quiet, frame = quiet_frames(audio, sample_rate)

    def left_out(lo, hi):  # the quiet part of [lo, hi) to leave out, or None
        run = longest_quiet_run(quiet, frame, lo, hi)
        return run if run is not None and run[1] - run[0] >= left_out_min else None

    first, last = speech[0]["start"], speech[-1]["end"]
    head = left_out(0, first - margin)
    head = head[1] if head is not None and head[0] < frame else 0
    tail = left_out(last + margin, len(audio))
    tail = tail[0] if tail is not None and tail[1] >= len(audio) - 2 * frame else len(audio)
    candidates = [(head, head, 0)]
    for a, b in zip(speech, speech[1:]):
        lo, hi = a["end"], b["start"]
        run = left_out(lo + margin, hi - margin)
        if run is not None:
            end, start = run
        else:
            end = start = quiet_point(audio, lo, hi, window, step)
        candidates.append((end, start, hi - lo))
    candidates.append((tail, tail, 0))
    return candidates


def best_cuts(candidates, max_samples, min_samples):
    """The chunks [(start, end, pause at the end)] through the candidate edges.

    candidates: (end, start, pause) sorted by position, as edges() gives them; a
    chunk runs from the `start` of one to the `end` of a later one. Minimizes the
    number of chunks, each strictly shorter than max_samples, then the number of
    chunks shorter than min_samples, then maximizes the sum of the log pause
    lengths at the cuts (so every cut is pushed to a long pause, rather than one
    very long pause making up for short ones). Returns None when no such cutting
    exists.
    """
    # best[j] = (chunks, short chunks, -sum of log pauses, previous candidate) of the
    # best cutting of the recording up to a cut at candidates[j].
    best = [None] * len(candidates)
    best[0] = (0, 0, 0.0, None)
    for j in range(1, len(candidates)):
        end, _, pause = candidates[j]
        gain = np.log(pause) if j < len(candidates) - 1 else 0.0
        for i in range(j - 1, -1, -1):
            length = end - candidates[i][1]
            if length >= max_samples:
                break
            if best[i] is None:
                continue
            score = (best[i][0] + 1, best[i][1] + (length < min_samples), best[i][2] - gain, i)
            if best[j] is None or score[:3] < best[j][:3]:
                best[j] = score
    if best[-1] is None:
        return None
    path, j = [], len(candidates) - 1
    while j is not None:
        path.append(j)
        j = best[j][3]
    path.reverse()
    return [
        (candidates[i][1], candidates[j][0], candidates[j][2] if j < len(candidates) - 1 else 0)
        for i, j in zip(path, path[1:])
    ]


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
    min_samples = int(MIN_CHUNK_SECONDS * sample_rate)
    speech = get_speech_timestamps(samples, vad_model, sampling_rate=sample_rate)
    if not speech:
        raise ValueError("No speech found")
    chunks = best_cuts(edges(speech, audio, sample_rate), max_samples, min_samples)
    short_pauses = chunks is None
    if short_pauses:
        # The finer segmentation replaces the default one: its pauses include the
        # default ones (it merges less), and its segments are the ones cut around.
        speech = get_speech_timestamps(samples, vad_model, sampling_rate=sample_rate, **SHORT_PAUSES)
        chunks = best_cuts(edges(speech, audio, sample_rate), max_samples, min_samples)
    if chunks is None:
        raise ValueError(
            f"A stretch of speech longer than {max_seconds:g} s has no pause to cut in"
        )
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
Each call is cut into as few chunks as possible, every cut in a pause found by
Silero VAD: one cut per pause, the longest pauses when there is a choice, and no
chunk shorter than {MIN_CHUNK_SECONDS:g} s where it can be helped. A pause is
cut at its quietest point, unless it holds at least {LEFT_OUT_MIN_SECONDS:g} s of
silence at the background level of the line (at least {EDGE_MARGIN_SECONDS:g} s
from the speech): then that silence is left out, as is the silence at the start and
end of a call. Chunks have no transcript: the chunk predictions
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

    rows, drops, parent_seconds = [], [], 0.0
    for sample in dataset:
        audio, sample_rate = sf.read(io.BytesIO(sample["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        parent_id = sample["id"]
        parent_seconds += len(audio) / sample_rate
        chunks, speech, short_pauses = chunk_recording(audio, sample_rate, vad_model, args.max_seconds)
        if short_pauses:
            print(f"{parent_id}: cut with the shorter pauses")
        window = int(LEVEL_WINDOW_SECONDS * sample_rate)
        speech_db = speech_level_db(audio, speech, window)
        previous_end = None
        for index, (start, end, pause) in enumerate(chunks):
            for edge in (start, end):
                if 0 < edge < len(audio) and edge != previous_end:
                    if any(seg["start"] < edge < seg["end"] for seg in speech):
                        raise AssertionError(f"{parent_id}: chunk edge in speech at {edge / sample_rate:.2f} s")
                    drop = speech_db - level_db(audio, edge, window)
                    drops.append((drop, parent_id, edge / sample_rate))
            previous_end = end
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
    kept = sum(r["duration"] for r in rows)
    short = sum(r["duration"] < MIN_CHUNK_SECONDS for r in rows)
    print(f"{kept / 60:.1f} of {parent_seconds / 60:.1f} min kept; "
          f"{short} chunks shorter than {MIN_CHUNK_SECONDS:g} s")
    if drops:
        values = np.array([d for d, _, _ in drops])
        pause_values = np.array([r["pause_at_end_seconds"] for r in rows if r["pause_at_end_seconds"]])
        print(f"{len(drops)} chunk edges: level below speech median {values.min():.1f} dB at least, "
              f"{np.median(values):.1f} dB median; pause at the cut "
              f"{pause_values.min():.2f} s at least, {np.median(pause_values):.2f} s median")
        print(f"  {int(np.sum(values < MIN_LEVEL_DROP_DB))} under {MIN_LEVEL_DROP_DB:g} dB below speech:")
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
