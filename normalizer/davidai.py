"""Load the two tables produced by scripts/prepare_davidai_chunked.py."""

import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO = "hf-audio/DAI-ASR-I18N-chunked"
REVISION = "9db7f97d9fb6b7a4e87bf00f924801909da549b9"
_UNPACK_SHA256 = "d7bf9fae545491c2936b0bbc000e85361a55a2f87e4deef2fcf8ea31e60a8e54"


def is_config(name):
    return bool(re.fullmatch(r"davidai_[a-z]{2}", name or ""))


def _read(root, config):
    # Keep the tables in memory so the private temporary directory can be removed.
    folder = Path(root) / config
    return Dataset(pq.read_table(folder / "parents.parquet")), Dataset(pq.read_table(folder / "test.parquet"))


def load_tables(config, path=None, revision=None):
    if not is_config(config):
        raise ValueError(f"Expected davidai_<language>, got {config!r}")
    if path is not None and str(path) != REPO:
        if Path(path).is_dir():
            return _read(path, config)
        info = HfApi(token=True).dataset_info(str(path), revision=revision)
        if not info.private:
            raise ValueError("Expected a private David AI dataset")
        root = snapshot_download(
            str(path), repo_type="dataset", revision=info.sha, token=True,
            allow_patterns=[f"{config}/parents.parquet", f"{config}/test.parquet"],
        )
        return _read(root, config)
    if revision not in (None, REVISION):
        raise ValueError(f"The private David AI cache is pinned to {REVISION}")

    # The private repo's helper checks source access and obtains the key separately.
    # Run only the reviewed bytes, never an unpacker from a user-supplied path.
    helper = hf_hub_download(REPO, "unpack.py", repo_type="dataset", revision=REVISION, token=True)
    source = Path(helper).read_bytes()
    if hashlib.sha256(source).hexdigest() != _UNPACK_SHA256:
        raise ValueError("Unexpected David AI unpacker checksum")
    with tempfile.TemporaryDirectory() as root:
        subprocess.run(
            [sys.executable, "-I", "-c", source.decode(), "--output", root,
             "--revision", REVISION, "--languages", config.removeprefix("davidai_")],
            check=True,
        )
        return _read(root, config)
