"""Exercise local chunk loading and whole-conversation scoring without gated data."""

import argparse

import pytest
from datasets import Audio, Dataset

from normalizer import data_utils
from normalizer.eval_utils import score_manifest


@pytest.mark.parametrize("language", ["en", "fr"])
def test_local_davidai(tmp_path, language):
    config = f"davidai_{language}"
    root = tmp_path / config
    root.mkdir()
    (tmp_path / "README.md").write_text(
        f"""---
configs:
- config_name: {config}
  data_files:
  - split: test
    path: {config}/test.parquet
- config_name: {config}_parents
  data_files:
  - split: test
    path: {config}/parents.parquet
---
"""
    )
    Dataset.from_dict({"id": ["a"], "text": ["bonjour monde"]}).to_parquet(str(root / "parents.parquet"))
    chunks = Dataset.from_dict(
        {"parent_id": ["a", "a"], "chunk_index": [1, 0], "audio": [None, None]},
    ).cast_column("audio", Audio())
    chunks.to_parquet(str(root / "test.parquet"))
    args = argparse.Namespace(dataset_path=str(tmp_path), dataset=config, split="test")
    assert data_utils.is_chunked_dataset(args.dataset_path, config)
    assert not data_utils.is_chunked_dataset(args.dataset_path, config + "_parents")
    dataset = data_utils.load_chunked_data(args, config).remove_columns("audio")
    rows = [dict(row, pred_text=word, time=None, duration=1) for row, word in zip(dataset, ["monde", "bonjour"])]
    assert len(rows) == 2
    assert score_manifest(rows, language, language != "en", 1)["wer"] == 0
