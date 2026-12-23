import subprocess
from pathlib import Path

import pytest

from normalizer import eval_utils
from normalizer.fleurs import reference_column
from scripts.score_bucket_results import ML_TABLE_DATASETS, _language_row


@pytest.mark.parametrize("lang,config,column", [
    ("ne", "ne_np", "raw_transcription"),
    ("ur", "ur_pk", "transcription"),
])
def test_direct_routing(lang, config, column):
    output = subprocess.check_output(
        ["bash", "-ec", """
        source scripts/submit_utils.sh
        JOB_DATASET=mirror
        set_ml_config fleurs "$1"
        echo "$JOB_DATASET $CONFIG_NAME"
        JOB_DATASET=mirror
        set_ml_config mls nl
        echo "$JOB_DATASET $CONFIG_NAME"
        """, "bash", lang],
        cwd=Path(__file__).resolve().parents[1], text=True,
    )
    assert output.splitlines() == [f"google/fleurs {config}", "mirror mls_nl"]
    assert reference_column("google/fleurs", config) == column
    assert reference_column("mirror", "mls_nl") == "text"


@pytest.mark.parametrize("lang,configs,expected", [
    ("ne", ["ne_np"], [0, None, None]),
    ("ur", ["ur_pk"], [0, None, None]),
])
def test_manifest_scoring(monkeypatch, capsys, lang, configs, expected):
    files = [f"MODEL_org-model_DATASET_google-fleurs_{c}_test.jsonl" for c in configs]
    files.append("MODEL_org-model_DATASET_other_fleurs_de_test.jsonl")
    monkeypatch.setattr(eval_utils.glob, "glob", lambda *a, **kw: files)
    monkeypatch.setattr(eval_utils, "read_manifest", lambda path: [
        {"text": "test", "pred_text": "test", "duration": 2, "time": 1}
    ])
    _, results = eval_utils.score_results(
        ".", language=lang, families=[f"ml_{lang}"], multilingual=True,
        num_workers=1, csv_only=True, summary_format="csv",
    )
    assert len(results) == len(configs)
    assert "FLEURS WER" in capsys.readouterr().out
    assert _language_row(results, lang, ML_TABLE_DATASETS) == (expected, 0, 2)


def test_default_datasets_and_pins():
    output = subprocess.check_output(
        ["bash", "-ec", """
        source scripts/submit_utils.sh
        USE_LOCAL_SCRIPT=1
        SUPPORTED_LANGUAGES=ne
        use_default_multilingual_datasets
        for cfg in "${DATASET_CONFIGS[@]}"; do
            read -r dataset language <<< "$cfg"
            JOB_DATASET="$DATASET_PATH"
            set_ml_config "$dataset" "$language"
            echo "$JOB_DATASET $CONFIG_NAME $(dataset_revision_arg "$JOB_DATASET")"
        done
        """],
        cwd=Path(__file__).resolve().parents[1], text=True,
    )
    assert output.splitlines() == [
        "google/fleurs ne_np --dataset_revision=70bb2e84b976b7e960aa89f1c648e09c59f894dd",
    ]
