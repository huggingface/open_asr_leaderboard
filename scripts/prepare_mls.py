# /// script
# requires-python = ">=3.10"
# dependencies = ["datasets==3.6.0", "soundfile>=0.13", "pyarrow", "pyyaml", "huggingface_hub"]
# ///
"""Build the six official MLS test splits for the multilingual leaderboard.

Run 'uv run scripts/prepare_mls.py OUTPUT_DIR' to build locally (about 5 GB
plus the Hub cache). Use a new directory and add --create-pr to propose all
six replacements together on the dataset Hub. Existing predictions cover
only a subset of these clips and will need to be regenerated.
"""

import argparse
import io
import tarfile
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import yaml
from datasets import Audio, Features, Value
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

SOURCE = "facebook/multilingual_librispeech"
REVISION = "2e83e61823b4c47dcbcb1980bb88601274127609"
TARGET = "hf-audio/open-asr-leaderboard-multilingual-datasets"
SPLITS = {
    "es": ("spanish", 2385),
    "fr": ("french", 2426),
    "it": ("italian", 1262),
    "nl": ("dutch", 3075),
    "pl": ("polish", 520),
    "pt": ("portuguese", 871),
}
SCHEMA = Features(
    {
        "file_name": Value("string"),
        "audio": Audio(sampling_rate=16000),
        "duration": Value("float32"),
        "source_lang": Value("string"),
        "target_lang": Value("string"),
        "text": Value("string"),
    }
).arrow_schema


def download(language, name):
    return Path(
        hf_hub_download(
            SOURCE,
            f"data/mls_{language}/test/{name}",
            repo_type="dataset",
            revision=REVISION,
        )
    )


def rows(lang, language, expected):
    transcripts = {}
    for line in (
        download(language, "transcripts.txt").read_text(encoding="utf-8").splitlines()
    ):
        uid, text = line.split("\t", 1)
        if uid in transcripts or not text.strip():
            raise ValueError(f"Duplicate or empty transcript: {uid}")
        transcripts[uid] = text
    if len(transcripts) != expected:
        raise ValueError(
            f"{lang}: expected {expected} transcripts, got {len(transcripts)}"
        )

    for name in download(language, "audio_filenames.txt").read_text().splitlines():
        with tarfile.open(download(language, f"audio/{name}"), "r|gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".flac"):
                    continue
                uid = Path(member.name).stem
                if uid not in transcripts:
                    raise ValueError(f"Duplicate or unexpected audio: {uid}")
                speaker, book, _ = uid.split("_")
                samples, rate = sf.read(
                    io.BytesIO(archive.extractfile(member).read()), dtype="int16"
                )
                if rate != 16000 or samples.ndim != 1 or not len(samples):
                    raise ValueError(f"Expected nonempty mono 16 kHz audio: {uid}")
                wav = io.BytesIO()
                sf.write(wav, samples, rate, format="WAV", subtype="PCM_16")
                yield {
                    "file_name": f"{lang}/test/audio/{speaker}/{book}/{uid}.wav",
                    "audio": {"path": f"{uid}.wav", "bytes": wav.getvalue()},
                    "duration": len(samples) / rate,
                    "source_lang": lang,
                    "target_lang": lang,
                    "text": transcripts.pop(uid),
                }
    if transcripts:
        raise ValueError(f"{lang}: missing audio for {len(transcripts)} transcripts")


def write_split(path, records):
    # Bound memory even for splits larger than 1 GB.
    size = 0
    with pq.ParquetWriter(path, SCHEMA, compression="snappy") as writer:
        while batch := list(islice(records, 64)):
            table = pa.Table.from_pylist(batch, schema=SCHEMA)
            writer.write_table(table)
            size += table.nbytes
    return size


def update_card(card, sizes):
    # Patch only the numeric scalars so comments and unrelated configs survive.
    header, body = card.removeprefix("---\n").split("\n---\n", 1)
    metadata = yaml.safe_load(header)
    configs = {c["config_name"]: c["data_files"] for c in metadata["configs"]}
    changes = []
    info = next(v for k, v in yaml.compose(header).value if k.value == "dataset_info")
    for item in info.value:
        fields = {k.value: v for k, v in item.value}
        config = fields["config_name"].value
        lang = config.removeprefix("mls_")
        if lang not in sizes or config != f"mls_{lang}":
            continue
        if configs[config] != [
            {"path": f"data/mls/{lang}_test.parquet", "split": "test"}
        ]:
            raise ValueError(f"Unexpected file layout for {config}")
        (split,) = fields["splits"].value
        stats = {k.value: v for k, v in split.value}
        if stats["name"].value != "test":
            raise ValueError(f"Unexpected split for {config}")
        for key, value in (
            ("num_examples", SPLITS[lang][1]),
            ("num_bytes", sizes[lang]),
        ):
            node = stats[key]
            changes.append((node.start_mark.index, node.end_mark.index, str(value)))
    if len(changes) != 2 * len(sizes):
        raise ValueError("Incomplete MLS dataset metadata")
    for start, end, value in sorted(changes, reverse=True):
        header = header[:start] + value + header[end:]
    return f"---\n{header}\n---\n{body}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--create-pr", action="store_true", help="Open a dataset PR on Hugging Face"
    )
    args = parser.parse_args()
    api = HfApi()
    parent = api.dataset_info(TARGET).sha
    card = Path(
        hf_hub_download(TARGET, "README.md", repo_type="dataset", revision=parent)
    )
    folder = args.output / "data/mls"
    folder.mkdir(parents=True)
    sizes = {}
    paths = []
    for lang, (language, expected) in SPLITS.items():
        path = folder / f"{lang}_test.parquet"
        sizes[lang] = write_split(path, rows(lang, language, expected))
        paths.append(path)
        print(f"{path}: {expected} clips", flush=True)
    readme = args.output / "README.md"
    readme.write_text(
        update_card(card.read_text(encoding="utf-8"), sizes), encoding="utf-8"
    )
    if args.create_pr:
        result = api.create_commit(
            repo_id=TARGET,
            repo_type="dataset",
            create_pr=True,
            parent_commit=parent,
            commit_message="Use complete official MLS test splits and transcripts",
            operations=[
                CommitOperationAdd(p.relative_to(args.output).as_posix(), p)
                for p in [*paths, readme]
            ],
        )
        print(result.pr_url)


if __name__ == "__main__":
    main()
