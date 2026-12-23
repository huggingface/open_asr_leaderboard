"""Run with uv run --with pytest --with datasets==3.6.0 --with soundfile pytest scripts/test_prepare_mls.py."""

import io
import tarfile

import prepare_mls as m
import pyarrow.parquet as pq
import pytest
import soundfile as sf


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "download", lambda language, name: tmp_path / name)
    (tmp_path / "transcripts.txt").write_text("1_2_000001\tvirtù\n", encoding="utf-8")
    (tmp_path / "audio_filenames.txt").write_text("test.tar.gz\n")
    (tmp_path / "audio").mkdir()
    data = io.BytesIO()
    sf.write(data, [0.0] * 1600, 16000, format="FLAC")
    with tarfile.open(tmp_path / "audio/test.tar.gz", "w:gz") as archive:
        member = tarfile.TarInfo("1_2_000001.flac")
        member.size = len(data.getvalue())
        data.seek(0)
        archive.addfile(member, data)
    return tmp_path


def test_official_reference_and_audio(source):
    path = source / "it_test.parquet"
    m.write_split(path, m.rows("it", "italian", 1))
    (row,) = pq.read_table(path).to_pylist()
    assert row["text"] == "virtù"
    assert row["file_name"] == "it/test/audio/1/2/1_2_000001.wav"
    assert row["source_lang"] == row["target_lang"] == "it"
    assert row["duration"] == pytest.approx(0.1)
    assert sf.info(io.BytesIO(row["audio"]["bytes"])).frames == 1600


def test_missing_audio(source):
    (source / "audio_filenames.txt").write_text("")
    with pytest.raises(ValueError, match="missing audio"):
        list(m.rows("it", "italian", 1))


def test_duplicate_audio(source):
    (source / "audio_filenames.txt").write_text("test.tar.gz\ntest.tar.gz\n")
    with pytest.raises(ValueError, match="Duplicate"):
        list(m.rows("it", "italian", 1))


def test_card_preserves_comments_and_other_configs():
    card = """---
dataset_info:
# --- MLS dataset_info ---
- config_name: mls_it
  splits:
  - name: test
    num_bytes: 123
    num_examples: 657
- config_name: other
  splits:
  - name: test
    num_examples: 657
configs:
- config_name: mls_it
  data_files:
  - path: data/mls/it_test.parquet
    split: test
---
Example
"""
    expected = card.replace("123", "456").replace("657", "1262", 1)
    assert m.update_card(card, {"it": 456}) == expected
