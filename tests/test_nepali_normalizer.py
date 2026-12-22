"""Regression cases for the Nepali benchmark scoring normalizer."""

from normalizer.nepali_normalizer import NepaliTextNormalizer


def test_nepali_punctuation_and_danda():
    n = NepaliTextNormalizer()
    assert n("नमस्ते, कस्तो छ?") == "नमस्ते कस्तो छ"
    assert n("काठमाडौँ नेपालको राजधानी हो।") == "काठमाडौँ नेपालको राजधानी हो"
    assert n("इति समाप्तम्॥") == "इति समाप्तम्"


def test_nepali_preserves_diacritics_and_conjuncts():
    n = NepaliTextNormalizer()
    assert n("काठमाडौँमा स्वागत छ।") == "काठमाडौँमा स्वागत छ"
    assert n("विज्ञान र प्रविधि") == "विज्ञान र प्रविधि"


def test_nepali_digit_scripts_and_empty():
    n = NepaliTextNormalizer()
    assert n("सन् २०८२ र 2026") == "सन् 2082 र 2026"
    assert n("") == ""
    assert n(None) == ""


def test_nepali_idempotent_and_script_preservation():
    n = NepaliTextNormalizer()
    value = "काठमाडौँ: ५०० रुपैयाँ र 20 USD!"
    assert n(n(value)) == n(value)
    assert n(value) == "काठमाडौँ 500 रुपैयाँ र 20 usd"


def test_nepali_preserves_negative_and_decimal_numbers():
    n = NepaliTextNormalizer()
    assert n("-५") == "-5"
    assert n("३.५") == "3.5"
    assert n("-३.५") == "-3.5"
    assert n("३-५") == "3 5"  # Range tokenization
