"""Polish fixes in the multilingual normalizer: one reference/hypothesis pair per fix.

Each pair is the same speech written two ways. The references come from the FLEURS pl_pl test split.

  pip install num2words regex datasets pytest && python -m pytest tests/test_polish_normalizer.py
"""

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from normalizer.data_utils import LANGUAGE_PRENORMALIZERS, ml_normalizer  # noqa: E402
from normalizer.polish_normalizer import polish_prenormalize  # noqa: E402

PAIRS = {
    # the reference keeps the sign, the model writes the word the speaker says
    "percent sign": (
        "Amazonia odpowiada za 20% wód z rzek zasilających oceany na Ziemi.",
        "Amazonia odpowiada za dwadzieścia procent wód z rzek zasilających oceany na Ziemi.",
    ),
    # the reference uses a decimal comma, the model writes the number in words
    "decimal comma": (
        "Norma funkcjonuje na obu częstotliwościach: 2,4 Ghz i 5,0 Ghz.",
        "Norma funkcjonuje na obu częstotliwościach dwa przecinek cztery Ghz i pięć przecinek zero Ghz",
    ),
}


@contextmanager
def polish_fix_removed():
    """Run the normalizer as it was before this change."""
    fix = LANGUAGE_PRENORMALIZERS.pop("pl")
    try:
        yield
    finally:
        LANGUAGE_PRENORMALIZERS["pl"] = fix


@pytest.mark.parametrize("fix", PAIRS)
def test_each_fix_makes_the_pair_match(fix):
    ref, hyp = PAIRS[fix]
    assert ml_normalizer(ref, lang="pl") == ml_normalizer(hyp, lang="pl")


@pytest.mark.parametrize("fix", PAIRS)
def test_without_the_fix_the_pair_does_not_match(fix):
    # guards the test above: if the generic path already matched these pairs, it would prove nothing
    ref, hyp = PAIRS[fix]
    with polish_fix_removed():
        assert ml_normalizer(ref, lang="pl") != ml_normalizer(hyp, lang="pl")


def test_both_sides_with_the_symbol_still_match():
    text = "Amazonia odpowiada za 20% wód, a 29,75 to wymiar."
    assert ml_normalizer(text, lang="pl") == ml_normalizer(text.replace("20%", "20 %"), lang="pl")


def test_percent_and_decimal_are_written_out():
    assert ml_normalizer("20%", lang="pl") == "dwadzieścia procent"
    assert ml_normalizer("0,9", lang="pl") == "zero przecinek dziewięć"
    assert ml_normalizer("2,5%", lang="pl") == "dwa przecinek pięć procent"


def test_a_thousands_comma_is_left_to_the_generic_path():
    # "1,400" is an English thousands separator; the generic path reads it as one number
    assert polish_prenormalize("1,400 osób") == "1,400 osób"
    assert ml_normalizer("1,400 osób", lang="pl") == "tysiąc czterysta osób"


def test_a_list_with_spaces_and_a_lone_sign_are_left_alone():
    assert polish_prenormalize("1, 2, 3") == "1, 2, 3"
    assert polish_prenormalize("znak % w tekście") == "znak % w tekście"


def test_other_languages_are_unchanged():
    texts = {"fr": "20% de l'eau", "de": "2,4 GHz und 5,0 GHz", "nl": "De 20e eeuw"}
    with_fix = {lang: ml_normalizer(text, lang=lang) for lang, text in texts.items()}
    with polish_fix_removed():
        without_fix = {lang: ml_normalizer(text, lang=lang) for lang, text in texts.items()}
    assert with_fix == without_fix
