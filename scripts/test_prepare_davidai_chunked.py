"""Synthetic checks for DavidAI preprocessing. No gated data required."""

import prepare_davidai_chunked as dai
import numpy as np
import soundfile as sf
import yaml


def test_mix_preserves_relative_levels_and_pads(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(a, [0.75, 0.5, 0.25], dai.RATE)
    sf.write(b, [0.5, -0.5], dai.RATE)
    np.testing.assert_allclose(dai.mix([a, b]), [1, 0, 0.2], atol=1 / 32768)


def test_pause_keeps_all_samples():
    audio = np.zeros(40 * dai.RATE, dtype=np.float32)
    speech = [{"start": 0, "end": 19 * dai.RATE}, {"start": 21 * dai.RATE, "end": len(audio)}]
    chunks, forced = dai.boundaries(audio, speech)
    assert len(chunks) == 2 and not forced
    assert chunks[0][1] == chunks[1][0] == 20 * dai.RATE
    assert sum(b - a for a, b, _ in chunks) == len(audio)


def test_no_pause_never_drops_or_repeats_audio():
    for seconds in (30, 60, 97):
        audio = np.zeros(seconds * dai.RATE, dtype=np.float32)
        speech = [{"start": 0, "end": len(audio)}]
        assert dai.boundaries(audio, speech)[0] is None
        cuts, forced = dai.boundaries(audio, speech, True)
        assert forced == {end for _, end, _ in cuts[:-1]}
        start = 0
        for a, b, _ in cuts:
            assert a == start and 0 < b - a < dai.LIMIT
            start = b
        assert start == len(audio)


def test_language_configs(tmp_path):
    dai.write_card(tmp_path, dai.LANGUAGES)
    meta = yaml.safe_load((tmp_path / "README.md").read_text().split("---")[1])
    names = {x["config_name"] for x in meta["configs"]}
    assert len(names) == 42
    for lang in dai.LANGUAGES:
        assert {f"davidai_{lang}", f"davidai_{lang}_parents"} <= names


def test_private_upload(monkeypatch):
    from unittest.mock import Mock

    import pytest

    api = Mock()
    api.whoami.return_value = {"name": "alice"}
    monkeypatch.setattr(dai, "HfApi", lambda token: api)
    monkeypatch.setattr(dai, "prepare", lambda output, languages, workers: dai.write_card(output, languages))
    with pytest.raises(ValueError, match="personal"):
        dai.prepare_private_repo("org/davidai", ["en"], 1)
    api.create_repo.assert_not_called()
    api.dataset_info.return_value.private = False
    with pytest.raises(ValueError, match="public"):
        dai.prepare_private_repo("alice/davidai", ["en"], 1)
    api.upload_folder.assert_not_called()
    api.dataset_info.return_value.private = True
    dai.prepare_private_repo("alice/davidai", ["en"], 1)
    api.create_repo.assert_called_with("alice/davidai", repo_type="dataset", private=True)
    api.upload_folder.assert_called_once()
