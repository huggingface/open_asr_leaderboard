# /// script
# dependencies = [
#   "datasets==3.6.0",
#   "soundfile==0.13.1",
# ]
# ///
"""Rebuild a Vaani test split with Fonada OI-WER lattices.

For evaluation, use the published vaani_<language> config directly. To rebuild it,
accept the ARTPARK-IISc/Vaani-Benchmark-V1.0 terms and log in to the Hub.
Download vaani_hi.jsonl from the pinned Fonada source linked under Vaani Hindi:
https://huggingface.co/datasets/hf-audio/open-asr-leaderboard-multilingual-datasets#vaani-hindi

For the other languages use references/vaani/vaani_<language>.jsonl from
hf-audio/open-asr-leaderboard-multilingual-datasets. The file hash selects
the language, so the original Hindi command still works.

    uv run scripts/prepare_vaani_hi.py --annotations vaani_hi.jsonl --output_dir hindi
    uv run scripts/prepare_vaani_hi.py --annotations vaani_bn.jsonl --output_dir bengali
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


ANNOTATIONS_SHA256 = {
    "vaani_hi": "213aefb7c636175799a9fca5484040e20fa5be0acc673838747ee4587ee22587",
    "vaani_bn": "4353b0dd169e9bf57297a628b578a7a16387623882585fc691b0560d7b65629c",
    "vaani_gu": "95020eecd357fe0459355dcab98bbf0692ae7731eb791f4439f154906f1e403f",
    "vaani_kn": "12d6a63b77b6a3326cef760193bbc02524984fe57363159153609a89dcc8d529",
    "vaani_ml": "28f7124e1a6e5f9ed69b90709118e298b6b03cbaf6f1e0d28adcc28f09a1068b",
    "vaani_mr": "e7f50deeb34df686c338b3b5af2c48e131bdbfaec0bd2527ce030d8187d41d21",
    "vaani_or": "b8b067b8e70436867b7a26086d2f6a33d1fe63c02a259b41f2a4298b7d9ef277",
    "vaani_pa": "df898bcc0872753318333d765c0aded45eb9c27460300f8689d669a10c30e169",
    "vaani_ta": "4df6c8e006908fc4d36882b45e0d4875015fae4ec69b4d542a68b35863e153cf",
    "vaani_te": "88199a46693c1ce932c949212f3e51dc4edda5ed7fc98bfcb1e53acd48953da6",
}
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
    raw = args.annotations.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    config = next((name for name, sha in ANNOTATIONS_SHA256.items() if sha == digest), None)
    if config is None:
        raise ValueError("Expected a pinned Fonada Vaani annotation file")
    rows = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line]

    examples = []
    for row, audio_bytes in vaani_audio(rows, args):
        if pcm_sha256(audio_bytes) != row["pcm_sha256"]:
            raise ValueError(f"{config}: audio of {row['id']} ({row['file']}) differs from the annotated clip")
        examples.append({
            "dataset": "vaani",
            "audio": {"bytes": audio_bytes, "path": f"{row['id']}.wav"},
            "lattice": row["lattice"],
            "id": row["id"],
            "source": row["source"],
            "audio_length_s": row["audio_length_s"],
        })
    if len(examples) != len(rows):
        raise ValueError(f"{config}: found {len(examples)} of {len(rows)} clips")

    # Audio is already encoded. Build Arrow chunks without re-encoding the clips
    # or exceeding the 2 GiB limit of a single binary array.
    schema = FEATURES.arrow_schema
    batches = [pa.RecordBatch.from_pylist(examples[i:i + 128], schema=schema)
               for i in range(0, len(examples), 128)]
    dataset = Dataset(pa.Table.from_batches(batches, schema=schema))
    return config, dataset.sort("audio_length_s", reverse=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path, required=True, help="Fonada vaani_<language>.jsonl")
    parser.add_argument("--vaani_dir", type=Path, help="local Vaani snapshot containing data/<language>/")
    parser.add_argument("--output_dir", type=Path, required=True, help="write vaani_<language>/test.parquet here")
    args = parser.parse_args()
    config, dataset = build(args)
    print(f"{config}: {len(dataset)} clips, {sum(dataset['audio_length_s']) / 3600:.2f} h")
    output = args.output_dir / config
    output.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(str(output / "test.parquet"))
