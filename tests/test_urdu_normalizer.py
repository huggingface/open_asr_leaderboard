"""Regression cases for the Urdu benchmark scoring normalizer."""
from normalizer.urdu_normalizer import UrduTextNormalizer


def test_urdu_arabic_letter_variants():
    n = UrduTextNormalizer()
    assert n("كتاب میں یہ كيا ہے؟") == "کتاب میں یہ کیا ہے"
    assert n("كراچي اور کراچی") == "کراچی اور کراچی"


def test_urdu_diacritics_punctuation_and_whitespace():
    n = UrduTextNormalizer()
    assert n("  کِتاب،   حُسَین!\n") == "کتاب حسین"
    assert n("سَلامـ! دنیا۔") == "سلام دنیا"


def test_urdu_preserves_distinct_letters():
    n = UrduTextNormalizer()
    assert n("یہ رہے ہیں") == "یہ رہے ہیں"
    assert n("گھر میں گئے") == "گھر میں گئے"
    assert n("آئے، آئی") == "آئے آئی"


def test_urdu_digit_scripts_and_empty():
    n = UrduTextNormalizer()
    assert n("سن ۲۰۲۶، ٢٠٢٦ اور 2026") == "سن 2026 2026 اور 2026"
    assert n("") == ""
    assert n(None) == ""


def test_urdu_idempotent_and_script_preservation():
    n = UrduTextNormalizer()
    value = "  اسلام‌آباد: ۳۰۰ روپے اور 20 USD!  "
    assert n(n(value)) == n(value)
    assert n(value) == "اسلام آباد 300 روپے اور 20 usd"


def test_urdu_retains_hamza_and_distinguishes_bari_yeh():
    n = UrduTextNormalizer()
    assert n("مسئلہ اور گئے") == "مسئلہ اور گئے"


def test_urdu_preserves_the_sign_of_a_negative_number():
    n = UrduTextNormalizer()
    assert n("−۵") == "-5"
    assert n("۵") == "5"
    assert n("درجہ (-۵)") == "درجہ -5"
    assert n("-5") == "-5"


def test_urdu_preserves_decimal_separators_between_digits():
    n = UrduTextNormalizer()
    assert n("۳٫۵") == n("3.5") == "3.5"
    assert n("3 5") == "3 5"
    assert n("−۳٫۵٪") == "-3.5"


def test_urdu_keeps_range_and_ordinal_tokenization():
    n = UrduTextNormalizer()
    assert n("3-5") == "3 5"
    assert n("11ویں") == "11ویں"
    assert n("درجہ -") == "درجہ"
