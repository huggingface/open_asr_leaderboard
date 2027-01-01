import csv

import pytest

from normalizer.eval_utils import score_results, write_manifest


@pytest.mark.parametrize("untimed", ["ami_cleaned", "spgispeech", None])
def test_pooled_rtfx_requires_timing_for_every_run(tmp_path, monkeypatch, capsys, untimed):
    monkeypatch.chdir(tmp_path)
    for name, prediction, duration, elapsed in (
        ("ami_cleaned", "wrong", 30.0, 10.0),
        ("spgispeech", "hello", 10.0, 1.0),
    ):
        timing = {} if name == untimed else dict(audio_length=[duration], transcription_time=[elapsed])
        write_manifest(
            ["hello"], [prediction], "org/model", "hf-audio/open-asr-leaderboard", name, "test", **timing
        )
    # Empty manifests never contribute to WER or invalidate complete timing.
    write_manifest([], [], "org/model", "hf-audio/open-asr-leaderboard", "gigaspeech_cleaned", "test")

    # Score once from the transcripts and once from the cached scores.
    _, results = score_results("./results", use_cache=True, num_workers=1, summary_format="csv")
    output = capsys.readouterr().out
    assert len(results) == 2
    assert "org/model: WER = 50.00 %" in output
    if untimed:
        assert "org/model: RTFx =" not in output
    else:
        assert "org/model: RTFx = 3.64" in output

    lines = output.splitlines()
    header = next(line for line in lines if line.startswith("model,avg,RTFx,"))
    row = next(csv.DictReader([header, lines[lines.index(header) + 1]]))
    assert float(row["avg"]) == 50
    assert row["RTFx"] == ("" if untimed else "3.64")
    assert row["AMI-Cleaned RTFx"] == ("" if untimed == "ami_cleaned" else "3.0")
    assert row["SPGISpeech RTFx"] == ("" if untimed == "spgispeech" else "10.0")

    _, cached = score_results("./results", use_cache=True, num_workers=1, summary_format="markdown")
    assert cached == results
    average = next(line for line in capsys.readouterr().out.splitlines() if "**Average**" in line)
    assert [cell.strip() for cell in average.split("|")[2:4]] == ["50.00", "-" if untimed else "3.64"]
