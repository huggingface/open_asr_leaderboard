"""Regression coverage for the CER scoring entry point."""

import pytest

from normalizer.eval_utils import score_cer


@pytest.mark.parametrize(
    "references,predictions",
    [
        (["안녕", "세계"], ["안녕"]),
        (["안녕"], ["안녕", "세계"]),
        (["안녕"], []),
        ([], ["안녕"]),
    ],
)
def test_score_cer_rejects_mismatched_samples(references, predictions):
    with pytest.raises(ValueError, match="same number of samples"):
        score_cer(references, predictions, "ko")


def test_score_cer_rejects_empty_corpus():
    with pytest.raises(ValueError, match="empty"):
        score_cer([], [], "ko")


def test_score_cer_scores_all_aligned_samples():
    # Three correct characters and one substitution, plus two deletions.
    rate, ins, dele, sub = score_cer(["안녕 세계", "하루"], ["안녕 세상", ""], "ko")
    assert rate == pytest.approx(3 / 6)
    assert (ins, dele, sub) == (0, 2, 1)


def test_score_cer_keeps_empty_prediction_as_deletions():
    assert score_cer(["안녕"], [""], "ko") == (1.0, 0, 2, 0)
