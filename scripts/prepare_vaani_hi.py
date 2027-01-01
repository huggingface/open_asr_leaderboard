# /// script
# dependencies = [
#   "datasets==3.6.0",
#   "soundfile==0.13.1",
# ]
# ///
"""Rebuild the Vaani Hindi test split with Fonada OI-WER lattices.

For evaluation, use the published vaani_hi config directly. To rebuild it,
accept the ARTPARK-IISc/Vaani-Benchmark-V1.0 terms and log in to the Hub.
Download vaani_hi.jsonl from the pinned Fonada source linked under Vaani Hindi:
https://huggingface.co/datasets/hf-audio/open-asr-leaderboard-multilingual-datasets#vaani-hindi

    uv run scripts/prepare_vaani_hi.py --annotations vaani_hi.jsonl --output_dir hindi
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, Dataset, Features, Sequence, Value
from huggingface_hub import hf_hub_download


ANNOTATIONS_SHA256 = "213aefb7c636175799a9fca5484040e20fa5be0acc673838747ee4587ee22587"
VAANI_REPO_ID = "ARTPARK-IISc/Vaani-Benchmark-V1.0"
VAANI_REVISION = "716314fa00dd92574290e050b6f0d1c5d5434f3c"


FEATURES = Features({
    "dataset": Value("string"),
    "audio": Audio(),
    "lattice": Sequence(Sequence(Value("string"))),
    "id": Value("string"),
    "source": Value("string"),
    "audio_length_s": Value("float32"),
})


def pcm_sha256(audio_bytes):
    """Hash of the decoded samples, preceded by "<sampling rate>:<channels>:"."""
    samples, rate = sf.read(io.BytesIO(audio_bytes), dtype="int16", always_2d=True)
    digest = hashlib.sha256(f"{rate}:{samples.shape[1]}:".encode())
    digest.update(samples.astype("<i2", copy=False).tobytes())
    return digest.hexdigest()


def vaani_audio(rows, args):
    """Yield (row, audio bytes) from the parquet shards of the gated benchmark."""
    for shard in sorted({row["file"] for row in rows}):
        if args.vaani_dir:
            path = args.vaani_dir / shard
        else:
            path = hf_hub_download(VAANI_REPO_ID, shard, repo_type="dataset", revision=VAANI_REVISION)
        by_position = {row["row"]: row for row in rows if row["file"] == shard}
        position = 0
        for batch in pq.ParquetFile(path).iter_batches(64, columns=["audio"]):
            for item in batch.to_pylist():
                if position in by_position:
                    yield by_position[position], item["audio"]["bytes"]
                position += 1


def build(args):
    if hashlib.sha256(args.annotations.read_bytes()).hexdigest() != ANNOTATIONS_SHA256:
        raise ValueError("Expected the pinned Fonada vaani_hi.jsonl annotations")
    with args.annotations.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    examples = []
    for row, audio_bytes in vaani_audio(rows, args):
        if pcm_sha256(audio_bytes) != row["pcm_sha256"]:
            raise ValueError(f"vaani_hi: audio of {row['id']} ({row['file']}) differs from the annotated clip")
        examples.append({
            "dataset": "vaani",
            "audio": {"bytes": audio_bytes, "path": f"{row['id']}.wav"},
            "lattice": row["lattice"],
            "id": row["id"],
            "source": row["source"],
            "audio_length_s": row["audio_length_s"],
        })
    if len(examples) != len(rows):
        raise ValueError(f"vaani_hi: found {len(examples)} of {len(rows)} clips")

    # Audio is already encoded. Build Arrow chunks without re-encoding the clips
    # or exceeding the 2 GiB limit of a single binary array.
    schema = FEATURES.arrow_schema
    batches = [pa.RecordBatch.from_pylist(examples[i:i + 128], schema=schema)
               for i in range(0, len(examples), 128)]
    dataset = Dataset(pa.Table.from_batches(batches, schema=schema))
    return dataset.sort("audio_length_s", reverse=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path, required=True, help="Fonada vaani_hi.jsonl")
    parser.add_argument("--vaani_dir", type=Path, help="local Vaani snapshot containing data/hindi/")
    parser.add_argument("--output_dir", type=Path, required=True, help="write vaani_hi/test.parquet here")
    args = parser.parse_args()
    dataset = build(args)
    print(f"vaani_hi: {len(dataset)} clips, {sum(dataset['audio_length_s']) / 3600:.2f} h")
    output = args.output_dir / "vaani_hi"
    output.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(str(output / "test.parquet"))
