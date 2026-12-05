"""Polish fixes on the raw text, applied by MultilingualNormalizer before its generic path when lang="pl".

The generic path turns punctuation and symbols into spaces before num2words runs. Two Polish number
formats then lose a word that the speaker says:

- percent sign: "20%" is read "dwadzieścia procent"; the generic path drops "%" and keeps "dwadzieścia"
- decimal comma: "2,4" is read "dwa przecinek cztery"; the generic path splits it into "dwa cztery"

Each fix writes out the word the speaker says, so a reference and a hypothesis match whether they use
the symbol or the word. When both use the symbol, both get the word, so nothing changes for them.

"procent" is used after every number. After a decimal, careful speech uses the genitive "procenta"
("2,5 procenta"), but "procent" is also common, and choosing one form per pair is a morphology question
that this fix does not try to answer.
"""

import re

# A digit, an optional space, then the sign: "20%" and "20 %" both occur in model outputs.
_PERCENT = re.compile(r"(?<=\d)\s*%")

# A comma between digits, with no space, is a decimal comma in Polish ("2,4", "29,75").
# A comma before exactly three digits is left alone: that is an English thousands separator
# ("1,400"), which the generic path already reads as one number ("tysiąc czterysta").
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)(?!\d{3}(?!\d))")


def polish_prenormalize(s: str) -> str:
    s = _PERCENT.sub(" procent", s)
    s = _DECIMAL_COMMA.sub(" przecinek ", s)
    return s
