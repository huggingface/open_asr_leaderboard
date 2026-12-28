"""Conservative Nepali (Devanagari) orthographic normalizer for ASR WER scoring.

Decisions deliberately avoid lexical rewriting, aggressive character folding,
or converting numeric values into guesses about their spoken forms.
The identical transform must be applied to references and hypotheses.
"""

import re
import unicodedata

_CONTROL_AS_SPACE = ("\u200b", "\u2060")
_IGNORE_CHARS = ("\u200d", "\ufeff")
_DEVANAGARI_PUNCT = ("\u0964", "\u0965", "\u0970")  # ।, ॥, ॰


class NepaliTextNormalizer:
    """Return normalized, whitespace-separated Nepali text for word-level WER."""

    def __call__(self, value: str) -> str:
        if value is None:
            return ""
        text = unicodedata.normalize("NFC", str(value)).lower()
        result = []
        for index, char in enumerate(text):
            if char in _IGNORE_CHARS:
                continue
            if char in _CONTROL_AS_SPACE or char in _DEVANAGARI_PUNCT:
                result.append(" ")
                continue

            # Preserve numeric signs and decimal separators (TasmeerJamali review)
            if char in ("-", "\u2212", ".") and text[index + 1 : index + 2].isdigit():
                if char in ("-", "\u2212"):
                    if not result or result[-1].isspace():
                        result.append("-")
                        continue
                elif index > 0 and text[index - 1].isdigit():
                    result.append(".")
                    continue

            category = unicodedata.category(char)
            if category.startswith("P") or category.startswith("S") or category.startswith("C"):
                result.append(" ")
                continue

            if char.isdecimal():
                result.append(str(unicodedata.decimal(char)))
            else:
                result.append(char)
        return re.sub(r"\s+", " ", "".join(result)).strip()
