import json
import subprocess
from pathlib import Path

import pytest

from normalizer import eval_utils
from scripts.score_bucket_results import ML_LANGUAGES, ML_SEPARATE_LANGUAGES, _language_row

CODES = "bn gu hi kn ml mr or pa ta te".split()


def test_vaani_launchers():
    output = subprocess.check_output(
        ["bash", "-ec", """
        source scripts/submit_utils.sh
        SUPPORTED_LANGUAGES="$1"
        use_default_multilingual_datasets
        ONLY_DATASETS=vaani
        filter_only_datasets_languages >/dev/null
        for cfg in "${DATASET_CONFIGS[@]}"; do
            read -r dataset language <<< "$cfg"
            JOB_DATASET=mirror
            set_ml_config "$dataset" "$language"
            echo "$JOB_DATASET $CONFIG_NAME"
        done
        """, "bash", " ".join(CODES)],
        cwd=Path(__file__).resolve().parents[1], text=True,
    )
    assert sorted(output.splitlines()) == [f"mirror vaani_{code}" for code in CODES]


@pytest.mark.parametrize("code", CODES)
def test_vaani_lattice_and_results(tmp_path, code):
    assert code in ML_LANGUAGES
    assert code in eval_utils.OIWER_LANGUAGES
    columns = ML_SEPARATE_LANGUAGES[code]
    assert columns == ([("Monsoon", "Monsoon")] if code == "hi" else []) + [("Vaani", "vaani")]
    for lang in CODES:
        manifest = tmp_path / f"MODEL_org-model_DATASET_mirror_vaani_{lang}_test.jsonl"
        row = {"text": json.dumps([["bus", "coach"]]), "pred_text": "coach", "time": 1, "duration": 2}
        manifest.write_text(json.dumps(row) + "\n")
    _, results = eval_utils.score_results(
        str(tmp_path), language=code, families=[f"ml_{code}"], multilingual=True,
        num_workers=1, csv_only=True, summary_format="csv",
    )
    assert len(results) == 1
    assert _language_row(results, code, columns) == ([None, 0] if code == "hi" else [0], 0, 2)
