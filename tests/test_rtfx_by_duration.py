"""Local segment-duration diagnostics on the JSONL format produced by write_manifest."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


def run(tmp_path, samples, *args):
    manifest = tmp_path / "short form.jsonl"
    with manifest.open("w", encoding="utf-8") as out:
        for duration, time in samples:
            print(json.dumps({"duration": duration, "time": time}), file=out)
    script = Path(__file__).resolve().parents[1] / "scripts" / "rtfx_by_duration.py"
    return subprocess.run(
        [sys.executable, str(script), str(manifest), *args], capture_output=True, text=True
    )


def test_bucket_edges_and_pooled_time(tmp_path):
    result = run(tmp_path, [(2, 1), (5, 0.25), (5.1, 1), (10, 1), (31, 3)], "--bounds", "5", "10")
    assert result.returncode == 0, result.stderr
    assert "| (0, 5] | 2 | 2 | 7.00 | 5.60 |" in result.stdout
    assert "| (5, 10] | 2 | 2 | 15.10 | 7.55 |" in result.stdout
    assert "| > 10 | 1 | 1 | 31.00 | 10.33 |" in result.stdout
    assert "| All | 5 | 5 | 53.10 | 8.50 |" in result.stdout


@pytest.mark.parametrize("bad", [None, 0, -1, True, "1", float("inf"), float("nan")])
def test_incomplete_coverage_is_visible_and_does_not_bias_rates(tmp_path, bad):
    result = run(tmp_path, [(2, 1), (4, bad), (bad, 1), (30, 2)])
    assert result.returncode == 0, result.stderr
    assert "| (0, 5] | 2 | 1 | 6.00 | - |" in result.stdout
    assert "| (15, 30] | 1 | 1 | 30.00 | 15.00 |" in result.stdout
    assert "| Unknown | 1 | 0 | - | - |" in result.stdout
    assert "| All | 4 | 2 | - | - |" in result.stdout


@pytest.mark.parametrize("bounds", [("0",), ("nan",), ("inf",), ("5", "5"), ("30", "5")])
def test_reject_invalid_bounds(tmp_path, bounds):
    result = run(tmp_path, [(2, 1)], "--bounds", *bounds)
    assert result.returncode != 0
    assert "increasing" in result.stderr


def test_empty_manifest(tmp_path):
    result = run(tmp_path, [])
    assert result.returncode != 0
    assert "empty" in result.stderr.lower()


def test_malformed_manifest_does_not_print_a_partial_summary(tmp_path):
    manifest = tmp_path / "partial.jsonl"
    manifest.write_text('{"duration":10,"time":1}\n{"time":', encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "rtfx_by_duration.py"
    result = subprocess.run([sys.executable, str(script), str(manifest)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "line 2" in result.stderr
    assert not result.stdout
