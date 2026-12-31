# /// script
# dependencies = [
#   "datasets==3.6.0",
#   "requests",
#   "soundfile==0.13.1",
# ]
# ///
"""Build the Hindi `vistaar_hi` and `vaani_hi` configs of the multilingual datasets repo.

Audio comes from the original benchmarks and is embedded unchanged:
  - Vistaar (AI4Bharat): the Hindi part of the six benchmark archives listed in
    https://github.com/AI4Bharat/vistaar (about 15 GB to download)
  - Vaani Benchmark V1.0 (ARTPARK-IISc): a gated Hub dataset, so accept its terms and log in first

References come from the annotation dataset ANNOTATIONS_REPO_ID: one `lattice` per clip, i.e. a list of slots, each a
list of accepted variants, as in VoiceArena/Monsoon_hi_test. They are scored with voi_oiwer. Every clip is matched by
the SHA-256 of its decoded audio, so a changed upstream file is an error.

    python scripts/prepare_vistaar_vaani_hi.py --output_dir hindi
    python scripts/prepare_vistaar_vaani_hi.py --configs vistaar_hi --push-private user/repo
    python scripts/prepare_vistaar_vaani_hi.py --configs vaani_hi --output_dir hindi
"""

import argparse
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests
import soundfile as sf
from datasets import Audio, Dataset, Features, Sequence, Value
from huggingface_hub import HfApi, hf_hub_download


ANNOTATIONS_REPO_ID = "fonada/vistaar-vaani-hindi-oiwer"
VISTAAR_URL = "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/{source}.zip"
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


def download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=60) as response, open(partial, "wb") as f:
            response.raise_for_status()
            shutil.copyfileobj(response.raw, f, 1 << 20)
        partial.rename(path)
    return path


def vistaar_audio(rows, args):
    """Yield (row, audio bytes) from extracted benchmark folders, or from the archives."""
    for source in sorted({row["source"] for row in rows}):
        selected = [row for row in rows if row["source"] == source]
        if args.vistaar_dir:
            for row in selected:
                yield row, (args.vistaar_dir / row["file"]).read_bytes()
        else:
            path = download(VISTAAR_URL.format(source=source), args.cache_dir / f"{source}.zip")
            with zipfile.ZipFile(path) as archive:
                for row in selected:
                    yield row, archive.read(row["file"])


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


def build(name, get_audio, args):
    if args.annotations_dir:
        path = args.annotations_dir / f"{name}.jsonl"
    else:
        path = hf_hub_download(
            ANNOTATIONS_REPO_ID, f"{name}.jsonl", repo_type="dataset", revision=args.annotations_revision
        )
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    examples = []
    for row, audio_bytes in get_audio(rows, args):
        if pcm_sha256(audio_bytes) != row["pcm_sha256"]:
            raise ValueError(f"{name}: audio of {row['id']} ({row['file']}) differs from the annotated clip")
        examples.append({
            "dataset": name.rsplit("_", 1)[0],
            "audio": {"bytes": audio_bytes, "path": f"{row['id']}.wav"},
            "lattice": row["lattice"],
            "id": row["id"],
            "source": row["source"],
            "audio_length_s": row["audio_length_s"],
        })
    if len(examples) != len(rows):
        raise ValueError(f"{name}: found {len(examples)} of {len(rows)} clips")

    # Audio is already encoded. Build Arrow chunks without re-encoding the clips
    # or exceeding the 2 GiB limit of a single binary array.
    schema = FEATURES.arrow_schema
    batches = [pa.RecordBatch.from_pylist(examples[i:i + 128], schema=schema)
               for i in range(0, len(examples), 128)]
    dataset = Dataset(pa.Table.from_batches(batches, schema=schema))
    return dataset.sort("audio_length_s", reverse=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=["vistaar_hi", "vaani_hi"], choices=["vistaar_hi", "vaani_hi"])
    parser.add_argument("--annotations_dir", type=Path, help="local copy of the annotation files")
    parser.add_argument("--annotations_revision", default="1169d2dfc1205cd4dd6a49ff10158d84cefc38d3")
    parser.add_argument("--vistaar_dir", type=Path, help="extracted Vistaar benchmarks (<source>/hindi/wavs/...)")
    parser.add_argument("--vaani_dir", type=Path, help="local snapshot of the Vaani benchmark (data/hindi/...)")
    parser.add_argument("--cache_dir", type=Path, default=Path("vistaar_vaani_cache"))
    parser.add_argument("--output_dir", type=Path, help="write <config>/test.parquet here")
    parser.add_argument("--push-private", metavar="USER/REPO", help="create a private dataset for the selected configs")
    args = parser.parse_args()
    if args.push_private:
        api = HfApi()
        api.create_repo(args.push_private, repo_type="dataset", private=True)
    for name in args.configs:
        dataset = build(name, vistaar_audio if name == "vistaar_hi" else vaani_audio, args)
        print(f"{name}: {len(dataset)} clips, {sum(dataset['audio_length_s']) / 3600:.2f} h")
        if args.output_dir:
            (args.output_dir / name).mkdir(parents=True, exist_ok=True)
            dataset.to_parquet(str(args.output_dir / name / "test.parquet"))
        if args.push_private:
            info = dataset.push_to_hub(args.push_private, config_name=name, split="test", private=True)
    if args.push_private and "vistaar_hi" in args.configs:
        print(f"export HINDI_OIWER_REPO={args.push_private}")
        print(f"export HINDI_OIWER_REVISION={info.oid}")
