"""Prepare DavidAI's public v1 + v2 recordings for short-form ASR evaluation.

Requires individual access to davidai-labs/DAI-ASR-I18N. Keep outputs private.
Run on Linux with Python 3.11, torch/torchaudio 2.8.0, silero-vad 6.2.0,
datasets 4.4.1, librosa 0.11.0, soundfile 0.14.0 and onnxruntime 1.32.0.

    python scripts/prepare_davidai_chunked.py --output $HOME/private/davidai --languages en hi
    python scripts/prepare_davidai_chunked.py --output $HOME/private/davidai  # all 21

Load a language with load_dataset(output, "davidai_en"). Concatenate the test
hypotheses in chunk_index order for each parent_id, then score once against
the matching id in the davidai_en_parents config. Never score against word alignments.
"""

import argparse
import io
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import yaml
from datasets import Audio, Dataset
from huggingface_hub import hf_hub_download
from make_vad_chunked_dataset import SHORT_PAUSES, best_cuts, flac_bytes, quiet_point
from silero_vad import get_speech_timestamps, load_silero_vad

SOURCE = "davidai-labs/DAI-ASR-I18N"
REVISION = "336d75eea2df897dbdb2644b7769f824e61ed3bc"
LANGUAGES = [
    "ar",
    "bn",
    "de",
    "en",
    "es",
    "fr",
    "hi",
    "id",
    "it",
    "ja",
    "ko",
    "mr",
    "pt",
    "ru",
    "ta",
    "te",
    "th",
    "tl",
    "tr",
    "vi",
    "zh",
]
RATE = 16000
LIMIT = 30 * RATE
VAD = None


def fetch(path):
    return hf_hub_download(SOURCE, path, repo_type="dataset", revision=REVISION, token=True)


def mix(paths):
    # mono-mix-v1, withdavid-ai/dai-asr-i18n @ 8b142ae2115a8f70785efc42d492034170a578f5
    channels = []
    for path in paths:
        x, sr = sf.read(path, dtype="float32")
        if x.ndim != 1 or not np.isfinite(x).all() or not len(x):
            raise ValueError("Expected a nonempty, finite mono channel")
        channels.append(librosa.resample(x, orig_sr=sr, target_sr=RATE, res_type="soxr_hq"))
    length = max(map(len, channels))
    a, b = (np.pad(x, (0, length - len(x))) for x in channels)
    summed = a + b
    summed /= max(1.0, np.abs(summed).max())
    buf = io.BytesIO()
    sf.write(buf, summed, RATE, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return sf.read(buf, dtype="float32")[0]


def boundaries(audio, speech, allow_fallback=False):
    # Keep silence, including leading and trailing samples. No overlap or gaps.
    candidates = [(0, 0, 0)]
    for left, right in itertools.pairwise(speech):
        lo, hi = left["end"], right["start"]
        if hi > lo:
            point = quiet_point(audio, lo, hi, RATE // 10, RATE // 40)
            candidates.append((point, point, hi - lo))
    candidates.append((len(audio), len(audio), 0))
    forced = set()
    if allow_fallback:
        # Continuous speech or overlap can leave no valid pause. Only add
        # quiet cuts inside those spans, well away from the previous cut.
        expanded = []
        for a, b in itertools.pairwise(candidates):
            expanded.append(a)
            start = a[0]
            while b[0] - start >= LIMIT:
                middle = start + (b[0] - start) // ((b[0] - start) // LIMIT + 1)
                start = quiet_point(
                    audio, middle - 3 * RATE, min(middle + 3 * RATE, start + LIMIT - 1), RATE // 20, RATE // 100
                )
                forced.add(start)
                expanded.append((start, start, 1))
        candidates = expanded + [candidates[-1]]
    return best_cuts(candidates, LIMIT, 5 * RATE), forced


def prepare(row):
    global VAD
    if VAD is None:
        torch.set_num_threads(1)
        VAD = load_silero_vad(onnx=True)
    parent = row["sample_id"]
    audio = mix([fetch(f"audio/{parent}/ch{i}.flac") for i in (1, 2)])
    if abs(len(audio) / RATE - row["duration_s"]) > 0.1:
        raise ValueError(f"Unexpected recording duration for {parent}")
    for options in ({}, SHORT_PAUSES):
        speech = get_speech_timestamps(torch.from_numpy(audio), VAD, sampling_rate=RATE, **options)
        if not speech:
            raise ValueError(f"No speech for {parent}")
        cuts, forced = boundaries(audio, speech, bool(options))
        if cuts:
            break
    if not cuts or cuts[0][0] != 0 or cuts[-1][1] != len(audio):
        raise ValueError(f"Incomplete segmentation for {parent}")
    result = []
    for i, (start, end, pause) in enumerate(cuts):
        if not 0 < end - start < LIMIT or (i and start != cuts[i - 1][1]):
            raise ValueError(f"Invalid cut in {parent}")
        key = f"{parent}_{i:04d}"
        encoded = flac_bytes(audio[start:end], RATE)
        decoded, sr = sf.read(io.BytesIO(encoded), dtype="float32")
        if sr != RATE or not np.array_equal(decoded, audio[start:end]):
            raise ValueError(f"Lossy chunk {key}")
        result.append(
            {
                "id": key,
                "parent_id": parent,
                "chunk_index": i,
                "language": row["language"],
                "version": row["version"],
                "chunk_start_seconds": start / RATE,
                "chunk_end_seconds": end / RATE,
                "duration": (end - start) / RATE,
                "pause_at_end_seconds": 0.0 if end in forced else pause / RATE,
                "forced_cut": end in forced,
                "audio": {"bytes": encoded, "path": key + ".flac"},
            }
        )
    return result


def build(lang, output, pool):
    cols = ["sample_id", "version", "duration_s", "language", "locale", "transcript", "benchmark_set"]
    rows = pq.read_table(fetch(f"data/{lang}/{lang}.parquet"), columns=cols).to_pylist()
    parents = []
    seen = set()
    for row in rows:
        key = row["sample_id"]
        text = " ".join(seg["text"].strip() for seg in row["transcript"]).strip()
        if not text or key in seen or row["language"] != lang or row["benchmark_set"] != "public":
            raise ValueError(f"Unexpected metadata for {key}")
        seen.add(key)
        parents.append(
            {
                "id": key,
                "text": text,
                "language": lang,
                "locale": row["locale"],
                "version": row["version"],
                "duration": row["duration_s"],
            }
        )
    if {r["version"] for r in rows} != {"v1", "v2"}:
        raise ValueError(f"Expected both releases in {lang}")
    chunks = [chunk for group in pool.map(prepare, rows) for chunk in group]
    folder = output / f"davidai_{lang}"
    folder.mkdir(parents=True, exist_ok=True)
    ds = Dataset.from_list(chunks).cast_column("audio", Audio(sampling_rate=RATE))
    ds.to_parquet(str(folder / "test.parquet"))
    Dataset.from_list(parents).to_parquet(str(folder / "parents.parquet"))
    print(lang, len(rows), len(chunks), sum(x["forced_cut"] for x in chunks), flush=True)


def write_card(output, languages):
    configs = []
    for lang in languages:
        name = f"davidai_{lang}"
        # Separate configs because the reference and audio tables have different schemas.
        for suffix, file in [("", "test"), ("_parents", "parents")]:
            configs.append(
                {"config_name": name + suffix, "data_files": [{"split": "test", "path": f"{name}/{file}.parquet"}]}
            )
    metadata = yaml.safe_dump({"license": "other", "language": languages, "configs": configs}, sort_keys=False)
    (output / "README.md").write_text(
        f"---\n{metadata}---\n# DavidAI conversational ASR, short-form evaluation\n\n"
        f"Source [{SOURCE}](https://huggingface.co/datasets/{SOURCE}/tree/{REVISION}), v1 and v2. "
        "Private evaluation only. Do not redistribute or train on these data. "
        "Follow the source data use agreement, attribution and withdrawal requirements.\n\n"
        "Group test chunks by parent_id, order by chunk_index and join predictions before scoring "
        "against the corresponding id in the matching _parents config. A forced_cut flags a quiet boundary without a VAD pause.\n"
        + "\nDavid AI (2026). [DAI-ASR-I18N-Scoreboard-2 (DAIS-2): Benchmarking Multilingual Conversational ASR](https://research.withdavid.ai/blog/dais).\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for lang in args.languages:
            build(lang, args.output, pool)
    write_card(args.output, args.languages)
