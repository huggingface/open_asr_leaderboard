import json

import pytest

from normalizer import voice_arena_entity as arena
from normalizer.eval_utils import AVG_EXCLUDED_COLUMNS
from scripts.open_results_pr import add_entity_columns, build_targets, entity_accuracy, upsert


def test_entity_backfill_preserves_ctem_and_excludes_entity_wer():
    target = build_targets()["english"]
    for name in ("Voice Arena Entity", "VoiceCodeBench"):
        assert {name, f"{name} WER"} <= AVG_EXCLUDED_COLUMNS
        assert f"{name} WER" not in target.averages["avg"]

    header = ["model", "VoiceCodeBench CTEM"]
    rows = [["model-one", "82"], ["model-two", "91"]]
    values = {"Voice Arena Entity WER": "5", "Voice Arena Entity Accuracy": "87",
              "Voice Arena Entity Accuracy (relaxed)": "89"}
    add_entity_columns(target, header, rows, {})
    assert len(header) == 2
    add_entity_columns(target, header, rows, values)
    add_entity_columns(target, header, rows, values)
    rows, _, _, _ = upsert(header, rows, "model-one", values, {}, False)
    assert rows == [["model-one", "82", "5", "87", "89"], ["model-two", "91", "", "", ""]]


def test_publish_requires_every_sentence_and_accent(tmp_path, monkeypatch):
    monkeypatch.setattr("normalizer.eval_utils.available_cpus", lambda: 1)
    target = build_targets()["english"]
    path = tmp_path / "MODEL_org-model_DATASET_VoiceArena-Entity_ASR_Dataset__test.jsonl"
    monkeypatch.setattr(arena, "ACCENTS", ["us", "indian"])
    maps = arena.load_maps(arena.MAPS_DIR)
    monkeypatch.setattr(arena, "load_maps", lambda folder: {"S0013": maps["S0013"]})
    text = "osteopetrosis Pearland, TX S92.144G"

    def publish(accents):
        path.write_text("".join(json.dumps(dict(audio_filepath=f"S0013_{accent}", text=text,
                                                pred_text=text, duration=1, time=1)) + "\n"
                                for accent in accents))
        return entity_accuracy(target, str(tmp_path), "org/model")

    with pytest.raises(ValueError, match="Incomplete"):
        publish(["us"])
    with pytest.raises(ValueError, match="Incomplete"):
        publish(["us", "unexpected"])
    with pytest.raises(ValueError, match="Duplicate"):
        publish(["us", "us"])
    assert publish(["indian", "us"])["Voice Arena Entity Accuracy"] == "100.0"
    # Cohere emits the repo slug without the organization prefix.
    path = path.rename(tmp_path / "MODEL_org-model_DATASET_Entity_ASR_Dataset__test.jsonl")
    assert publish(["us", "indian"])["Voice Arena Entity Accuracy"] == "100.0"
