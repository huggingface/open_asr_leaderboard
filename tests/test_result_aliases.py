"""A dataset with both current and legacy manifests contributes one set of timings."""

from normalizer.eval_utils import score_results, write_score_file


def test_summary_pools_only_the_displayed_dataset_runs(tmp_path, capsys):
    def add_manifest(dataset, wer, duration, time):
        path = tmp_path / f"MODEL_org-example_DATASET_{dataset}.jsonl"
        path.write_text("{}\n", encoding="utf-8")
        score = {
            "wer": wer, "ins": 0, "del": 0, "sub": 0,
            "audio_length": duration, "inference_time": time, "rtfx": duration / time,
        }
        write_score_file(str(path), score)
        return path

    def summary(fmt):
        score_results(str(tmp_path), families=["public"], use_cache=True, csv_only=True, summary_format=fmt)
        return capsys.readouterr().out

    current = add_manifest("ArtificialAnalysis-Earnings22-Cleaned-AA-chunked__test", 10, 10, 5)
    add_manifest("hf-audio-open-asr-leaderboard_voxpopuli_cleaned_aa_test", 30, 20, 5)
    expected_csv = summary("csv")
    expected_markdown = summary("markdown")
    assert "org/example,20.0,3.0," in expected_csv

    # This older name refers to the same Earnings22 column, not another split.
    add_manifest("ArtificialAnalysis-Earnings22-Cleaned-AA-chunked_earnings22_cleaned_aa_chunked_test", 40, 10, 15)
    assert summary("csv") == expected_csv
    assert summary("markdown") == expected_markdown

    # A folder with only the legacy name must still use it.
    current.unlink()
    assert "org/example,35.0,1.5," in summary("csv")
