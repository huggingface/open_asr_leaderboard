import subprocess
from pathlib import Path

import pytest

from normalizer import eval_utils
from normalizer.fleurs import reference_column
from scripts.score_bucket_results import ML_TABLE_DATASETS, _language_row


@pytest.mark.parametrize("lang,config,column", [
    ("ko", "ko_kr", "raw_transcription"),
    ("ne", "ne_np", "raw_transcription"),
    ("pl", "pl_pl", "raw_transcription"),
    ("tl", "fil_ph", "raw_transcription"),
    ("tr", "tr_tr", "raw_transcription"),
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
        set_ml_config mls pl
        echo "$JOB_DATASET $CONFIG_NAME"
        """, "bash", lang],
        cwd=Path(__file__).resolve().parents[1], text=True,
    )
    assert output.splitlines() == [f"google/fleurs {config}", "mirror mls_nl", "mirror mls_pl"]
    assert reference_column("google/fleurs", config) == column
    assert reference_column("mirror", "mls_nl") == "text"
    assert reference_column("mirror", "mls_pl") == "text"


@pytest.mark.parametrize("lang,configs,expected", [
    ("pl", ["pl_pl"], [0, None, None]),
    ("pl", ["mls_pl"], [None, None, 0]),
    ("pl", ["pl_pl", "mls_pl"], [0, None, 0]),
    ("ko", ["ko_kr"], [0, None, None]),
    ("ne", ["ne_np"], [0, None, None]),
    ("tl", ["fil_ph"], [0, None, None]),
    ("tr", ["tr_tr"], [0, None, None]),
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
    assert ("FLEURS CER" if lang == "ko" else "FLEURS WER") in capsys.readouterr().out
    assert _language_row(results, lang, ML_TABLE_DATASETS) == (expected, 0, 2)


def test_korean_uses_raw_reference_and_keeps_parenthesized_words(monkeypatch):
    from datasets import Dataset
    from types import SimpleNamespace
    from normalizer import data_utils

    raw = "깁슨(Gibson)은 3명"
    sample = Dataset.from_dict({"raw_transcription": [raw], "transcription": ["깁슨은"]})
    monkeypatch.setattr(data_utils, "load_dataset", lambda *a, **kw: sample)
    args = SimpleNamespace(dataset_path="google/fleurs", dataset="ko_kr", split="test", streaming=False)
    row = data_utils.load_data(args)[0]
    assert data_utils.get_text(row) == raw
    assert data_utils.ml_normalizer(raw, lang="ko") == "깁슨gibson은세명"


def test_nepali_uses_raw_reference(monkeypatch):
    from datasets import Dataset
    from types import SimpleNamespace
    from normalizer import data_utils

    raw = "आज ३ जना आए।"
    sample = Dataset.from_dict({"raw_transcription": [raw], "transcription": ["आज तीन जना आए"]})
    monkeypatch.setattr(data_utils, "load_dataset", lambda *a, **kw: sample)
    args = SimpleNamespace(dataset_path="google/fleurs", dataset="ne_np", split="test", streaming=False)
    assert data_utils.get_text(data_utils.load_data(args)[0]) == raw


def test_filipino_uses_raw_reference_and_keeps_digits(monkeypatch):
    from datasets import Dataset
    from types import SimpleNamespace
    from normalizer import data_utils

    raw = "Dumating sila noong 1987, alas-7 ng gabi."
    sample = Dataset.from_dict({"raw_transcription": [raw], "transcription": ["dumating sila"]})
    monkeypatch.setattr(data_utils, "load_dataset", lambda *a, **kw: sample)
    args = SimpleNamespace(dataset_path="google/fleurs", dataset="fil_ph", split="test", streaming=False)
    assert data_utils.get_text(data_utils.load_data(args)[0]) == raw
    # num2words has no Filipino; under the code "fil" it would write Finnish numbers.
    assert data_utils.ml_normalizer(raw, lang="tl") == "dumating sila noong 1987 alas 7 ng gabi"


def test_default_datasets_and_pins():
    output = subprocess.check_output(
        ["bash", "-ec", """
        source scripts/submit_utils.sh
        USE_LOCAL_SCRIPT=1
        SUPPORTED_LANGUAGES="ko ne pl tl tr"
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
        "google/fleurs ko_kr --dataset_revision=70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "google/fleurs ne_np --dataset_revision=70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "google/fleurs pl_pl --dataset_revision=70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "google/fleurs tr_tr --dataset_revision=70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "google/fleurs fil_ph --dataset_revision=70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "hf-audio/open-asr-leaderboard-multilingual-datasets mls_pl "
        "--dataset_revision=fe1a37252229ee76ae742d62657bd13be1671ad3",
    ]
