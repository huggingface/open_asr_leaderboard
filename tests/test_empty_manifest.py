import pytest

from normalizer.eval_utils import (
    score_manifest,
    score_results,
    write_manifest,
    write_score_file,
)


def test_cannot_score_empty_manifest():
    with pytest.raises(ValueError, match="empty manifest"):
        score_manifest([])


def test_no_nonempty_manifests(tmp_path):
    (tmp_path / "MODEL_org-model_DATASET_example_test.jsonl").touch()
    with pytest.raises(ValueError, match="No non-empty"):
        score_results(str(tmp_path), use_cache=True)
    assert not list(tmp_path.glob("*.score.json"))


@pytest.mark.parametrize("cached", [False, True])
def test_skip_empty_manifest_but_count_empty_prediction(
    tmp_path, monkeypatch, capsys, cached
):
    monkeypatch.chdir(tmp_path)
    dataset = "hf-audio/open-asr-leaderboard"
    write_manifest(["hello"], [""], "org/model", dataset, "ami_cleaned", "test")
    empty = write_manifest([], [], "org/model", dataset, "spgispeech", "test")
    if cached:
        # A previous run may already have stored a perfect score for the empty file.
        write_score_file(
            empty,
            {
                "wer": 0,
                "ins": 0,
                "sub": 0,
                "del": 0,
                "rtfx": None,
                "audio_length": None,
                "inference_time": None,
            },
        )

    _, results = score_results("./results", use_cache=True, num_workers=1)
    assert len(results) == 1
    score = next(iter(results.values()))
    assert score["wer"] == 100 and score["del"] == 1
    assert empty.replace("\\", "/") in capsys.readouterr().err.replace("\\", "/")
