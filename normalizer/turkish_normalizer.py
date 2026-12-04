"""Turkish fixes on the raw text, applied by MultilingualNormalizer before its generic path when lang="tr".

They run ahead of the generic lower(), so the generic path, its num2words step and filler removal stay unchanged
(registering a separate normalizer in _language_normalizers would skip num2words; see #279):

- percent sign first: Turkish writes and reads the sign before the number ("%20" is "yüzde 20")
- ordinal dot: a number followed by a dot and a lowercase word is an ordinal ("20. yüzyıl" is "yirminci yüzyıl");
  the generic path would drop the dot and read "yirmi"
- apostrophe joined: the suffix apostrophe in "Türkiye'nin" is deleted, so the word stays one word on both sides
- Turkish casing: "İ" -> "i" and "I" -> "ı" (str.lower() gives "i" + U+0307 and "i")
"""

import re

import num2words

_PERCENT = re.compile(r"%\s*(?=\d)")
# before the casing step, so a capitalised next word (a new sentence after a year) is not read as an ordinal;
# the lookbehind leaves a digit group after a thousands dot or a decimal comma alone ("1.000. yıl", "3,5. derece"),
# and the word boundary one after a letter ("B2. seviye")
_ORDINAL = re.compile(r"\b(?<![.,])(\d+)\.(?=\s+[a-zçğıöşü])")
_APOSTROPHE = re.compile(r"(?<=\w)['’‘`´](?=\w)")


def _ordinal(m):
    try:
        return num2words.num2words(int(m.group(1)), lang="tr", to="ordinal")
    except Exception:  # too large for num2words or int(); leave it as the generic path would
        return m.group()


def turkish_prenormalize(s: str) -> str:
    s = _PERCENT.sub(" yüzde ", s)
    s = _ORDINAL.sub(_ordinal, s)
    s = _APOSTROPHE.sub("", s)
    return s.replace("İ", "i").replace("I", "ı")
