"""Turkish fixes in the multilingual normalizer: one reference/hypothesis pair per fix (#279).

Each pair is the same speech written two ways, a format the official path scored as an error.

  pip install num2words regex datasets pytest && python -m pytest tests/test_turkish_normalizer.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from normalizer.data_utils import (  # noqa: E402
    LANGUAGE_PRENORMALIZERS,
    BasicMultilingualTextNormalizer,
    ml_normalizer,
)
from normalizer.turkish_normalizer import turkish_prenormalize  # noqa: E402

PAIRS = {
    # reference "İki", model "iki"; reference "Işık" lowercased to "işık", model "ışık"
    "casing": ("İki Işık", "iki ışık"),
    # the model writes the ordinal as a digit with a dot
    "ordinal dot": ("Yirminci yüzyılda", "20. yüzyılda"),
    # the model writes the sign first, as Turkish does; the reference spells it
    "percent sign first": ("yüzde 20'si", "%20'si"),
    # the model leaves out the suffix apostrophe; the official path splits the reference into two words
    "apostrophe joined": ("Türkiye'nin başkenti", "Türkiyenin başkenti"),
}


@pytest.mark.parametrize("fix", PAIRS)
def test_each_fix_makes_the_pair_match(fix):
    ref, hyp = PAIRS[fix]
    assert ml_normalizer(ref, lang="tr") == ml_normalizer(hyp, lang="tr")


def test_apostrophe_is_joined_not_split():
    assert ml_normalizer("Türkiye'nin", lang="tr") == "türkiyenin"


def test_num2words_still_runs_for_turkish():
    assert ml_normalizer("12 kişi", lang="tr") == "oniki kişi"


def test_a_year_before_a_new_sentence_is_not_an_ordinal():
    assert "ikibinyirmi" in ml_normalizer("Yıl 2020. Sonra geldi.", lang="tr").split()


def test_a_digit_group_after_a_thousands_dot_decimal_comma_or_letter_is_not_an_ordinal():
    assert turkish_prenormalize("1.000. yıl dönümü") == "1.000. yıl dönümü"
    assert turkish_prenormalize("3,5. derece") == "3,5. derece"
    assert turkish_prenormalize("B2. seviye") == "B2. seviye"


def test_an_ordinal_too_large_for_num2words_does_not_crash():
    assert ml_normalizer("1" * 30 + ". yüzyıl", lang="tr").endswith("yüzyıl")


def test_other_languages_are_unchanged():
    base = BasicMultilingualTextNormalizer(remove_diacritics=False)
    assert LANGUAGE_PRENORMALIZERS["tr"] is turkish_prenormalize
    for text in ("İstanbul'da %20 arttı.", "De 20. eeuw", "l'école"):
        assert ml_normalizer(text) == base(text)
    assert ml_normalizer("l'école", lang="fr") == "l école"  # the apostrophe join is Turkish only
    assert ml_normalizer("De 20. eeuw", lang="nl") == "de twintig eeuw"  # so is the ordinal dot
