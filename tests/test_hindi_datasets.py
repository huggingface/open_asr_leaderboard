import json
import subprocess

from normalizer.eval_utils import score_results
from scripts.score_bucket_results import ML_SEPARATE_LANGUAGES, _language_row


def test_hindi_lattice_scores_are_separate(tmp_path, capsys):
    for config in ("Monsoon_hi_test_", "vistaar_hi", "vaani_hi"):
        name = f"MODEL_org-model_DATASET_org-{config}_test.jsonl"
        row = {"text": json.dumps([["एक", "1"]]), "pred_text": "एक", "duration": 2, "time": 1}
        (tmp_path / name).write_text(json.dumps(row) + "\n")
    _, scores = score_results(str(tmp_path), language="hi", multilingual=True, families=["ml_hi"],
                              num_workers=1, csv_only=True, summary_format="csv")
    assert len(scores) == 3
    assert "Monsoon WER,Vistaar WER,Vaani WER" in capsys.readouterr().out
    assert _language_row(scores, "hi", ML_SEPARATE_LANGUAGES["hi"]) == ([0, 0, 0], 0, 2)


def test_hindi_private_dataset_routing():
    output = subprocess.check_output(["bash", "-ec", """
        unset HINDI_OIWER_REPO HINDI_OIWER_REVISION
        source scripts/submit_utils.sh
        SUPPORTED_LANGUAGES=hi
        use_default_multilingual_datasets
        [[ " ${DATASET_CONFIGS[*]} " != *" vistaar hi "* ]]
        [[ " ${DATASET_CONFIGS[*]} " != *" vaani hi "* ]]
        HINDI_OIWER_REPO=org/private
        HINDI_OIWER_REVISION=0123456789012345678901234567890123456789
        source scripts/submit_utils.sh
        use_default_multilingual_datasets
        for name in vistaar vaani; do
            [[ " ${DATASET_CONFIGS[*]} " == *" $name hi "* ]]
            set_ml_config "$name" hi
            [[ "$JOB_DATASET" == org/private ]]
            [[ "$(dataset_revision_arg "$JOB_DATASET")" == "--dataset_revision=$HINDI_OIWER_REVISION" ]]
            echo "$CONFIG_NAME"
        done
    """], text=True)
    assert output.splitlines() == ["vistaar_hi", "vaani_hi"]
