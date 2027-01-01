"""Regression cases for the English scoring normalizer."""
import pytest

from normalizer.normalizer import EnglishTextNormalizer


@pytest.mark.parametrize(
    "written",
    ["so I was...", "so I was…", "so I was..", "so I was ...", "so… I was", "so... I was", "…so I was", "so I was…?"],
)
def test_ellipsis_is_not_scored_as_a_word(written):
    n = EnglishTextNormalizer()
    assert n(written).split() == n("so I was").split()


def test_ellipsis_does_not_hide_a_number_word():
    n = EnglishTextNormalizer()
    assert n("we sold twenty five… maybe thirty…") == n("we sold twenty five, maybe thirty")


def test_decimal_points_are_kept():
    n = EnglishTextNormalizer()
    assert n("it grew 3.5% to $2.50") == "it grew 3.5% to $2.50"
    assert n("it grew .5 points") == "it grew .5 points"


def test_two_periods_before_a_digit_are_left_alone():
    # Not an ellipsis: removing them would turn a mistyped 2.5 into 25.
    n = EnglishTextNormalizer()
    assert n("it grew 2..5 points") == "it grew 2 .5 points"
