import json

import pytest

from normalizer import voice_arena_entity as arena
from normalizer.eval_utils import AVG_EXCLUDED_COLUMNS
from scripts.open_results_pr import build_targets, collect_row, upsert


def test_entity_backfill_preserves_ctem_and_excludes_entity_wer():
    target = build_targets()["english"]
    for name in ("Voice Arena Entity", "VoiceCodeBench"):
        assert {name, f"{name} WER"} <= AVG_EXCLUDED_COLUMNS
        assert f"{name} WER" not in target.averages["avg"]

    assert not target.entity
    assert build_targets()["entity"].filename == "english_entity_latest.csv"


def test_voice_code_bench_summary(tmp_path):
    target = build_targets()["entity"]
    path = tmp_path / "MODEL_org-model_DATASET_besimple-ai-voice-code-bench_default_test.summary.json"
    summary = {"ctem": {"percent": 84.125}, "wer": {"percent": 5}, "rtfx": None, "complete_test_split": False}
    path.write_text(json.dumps(summary))
    assert collect_row(target, str(tmp_path), "other/model") == {}
    with pytest.raises(ValueError, match="Incomplete VoiceCodeBench"):
        collect_row(target, str(tmp_path), "org/model")
    summary["complete_test_split"] = True
    path.write_text(json.dumps(summary))
    assert collect_row(target, str(tmp_path), "org/model") == {
        "VoiceCodeBench CTEM": "84.12", "VoiceCodeBench WER": "5.00", "VoiceCodeBench RTFx": ""
    }


def test_english_does_not_publish_entity_columns(monkeypatch):
    row = {"model": "m", "VoiceCodeBench WER": "5", "Voice Arena Entity RTFx": "100"}
    monkeypatch.setattr("scripts.open_results_pr.score_one", lambda *args: {"m": row})
    target = build_targets()["english"]
    assert collect_row(target, ".", "m") == {}
    row["AMI-Cleaned WER"] = "7"
    assert collect_row(target, ".", "m") == {"AMI-Cleaned WER": "7"}


def test_publish_requires_every_sentence_and_accent(tmp_path, monkeypatch):
    target = build_targets()["entity"]
    path = tmp_path / "MODEL_org-model_DATASET_VoiceArena-Entity_ASR_Dataset__test.jsonl"
    monkeypatch.setattr(arena, "ACCENTS", ["us", "indian"])
    maps = arena.load_maps(arena.MAPS_DIR)
    monkeypatch.setattr(arena, "load_maps", lambda folder: {"S0013": maps["S0013"]})
    text = "osteopetrosis Pearland, TX S92.144G"

    def publish(accents):
        path.write_text("".join(json.dumps(dict(audio_filepath=f"S0013_{accent}", text=text,
                                                pred_text=text, duration=1, time=1)) + "\n"
                                for accent in accents))
        return collect_row(target, str(tmp_path), "org/model", num_workers=1)

    with pytest.raises(ValueError, match="Incomplete"):
        publish(["us"])
    with pytest.raises(ValueError, match="Incomplete"):
        publish(["us", "unexpected"])
    with pytest.raises(ValueError, match="Duplicate"):
        publish(["us", "us"])
    values = publish(["indian", "us"])
    header = ["model", "VoiceCodeBench CTEM", "Voice Arena Entity Accuracy", "Voice Arena Entity WER",
              "Voice Arena Entity RTFx", "Voice Arena Entity Accuracy (relaxed)"]
    rows, _, _, _ = upsert(header, [["org/model", "82"]], "org/model", values, {}, False)
    assert rows == [["org/model", "82", "100.0", "0.00", "1.00", "100.0"]]
    # Cohere emits the repo slug without the organization prefix.
    path = path.rename(tmp_path / "MODEL_org-model_DATASET_Entity_ASR_Dataset__test.jsonl")
    assert publish(["us", "indian"])["Voice Arena Entity Accuracy"] == "100.0"


def test_legacy_voice_code_bench_fields_survive_english_overwrite():
    header = ["model", "VoiceCodeBench CTEM", "VoiceCodeBench WER", "VoiceCodeBench RTFx", "AMI-Cleaned WER"]
    old = [["m", "82", "5", "120", "7"]]
    rows, _, _, _ = upsert(header, old, "m", {}, {}, False, overwrite=True, preserve=header[1:4])
    assert rows == [["m", "82", "5", "120", ""]]


def test_private_entity_publishes_only_aggregates(tmp_path, monkeypatch):
    targets = build_targets()
    target = targets["voicearena_entity"]
    assert target.repo_id == "hf-audio/open_asr_private_data_results"
    assert target.filename == "english_entity_latest.csv"
    path = tmp_path / "MODEL_org-model_DATASET_hf-audio-Entity_ASR_Private_Dataset__test.jsonl"
    path.write_text(json.dumps({"text": "synthetic reference", "pred_text": "synthetic prediction"}) + "\n")

    def score(manifest, maps, num_workers=None):
        assert maps == arena.MAPS_DIR / "private"
        return dict(complete_test_split=True, entity_accuracy=80, entity_accuracy_relaxed=90,
                    wer=5, rtfx=12, clips=manifest)

    monkeypatch.setattr(arena, "score_manifest", score)
    assert collect_row(target, str(tmp_path), "org/model") == {
        "Voice Arena Entity Private Accuracy": "80",
        "Voice Arena Entity Private Accuracy (relaxed)": "90",
        "Voice Arena Entity Private WER": "5.00",
        "Voice Arena Entity Private RTFx": "12.00",
    }
    assert collect_row(targets["entity"], str(tmp_path), "org/model") == {}
