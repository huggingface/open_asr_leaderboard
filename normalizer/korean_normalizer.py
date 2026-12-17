import re
import unicodedata

DIGITS = "영일이삼사오육칠팔구"
NATIVE_ONES = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
ORDINALS = ["", "첫", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉"]
# Two neighbouring numbers with a native counter: "3~4명" is read "서너 명"
NATIVE_PAIRS = ["", "한두", "두세", "서너", "네다섯", "대여섯", "예닐곱", "일고여덟", "여덟아홉"]

# Counters read with native numerals ("3명" -> "세 명"); every other number is read
# with Sino-Korean numerals ("3년" -> "삼 년"). "번" is native as "times" but
# Sino-Korean as a label ("3번 출구", exit no. 3), which is only recognised before
# the nouns listed here.
NATIVE_COUNTER = (
    r"(?:번째|번(?!지|호|길|\s*(?:버스|출구|국도|타자|홀|문제|문항|트랙|채널|레인|게이트))|"
    r"시간|시(?!즌|리즈|그마|오|다|위)|개(?!월|년|국|소|사|조|항|막)|배(?!럴|터)|건(?!물|성)|달(?!러)|"
    r"명|살|가지|곳|군데|마리|사람|권|잔|병|송이|그루|켤레|벌|척|통|줄|채|자루|그릇|골|작품|차례|경기(?!도|장|력))"
)

# "%" is read both "퍼센트" and "프로". "퍼센트" is mapped to "프로" because it has no
# other meaning, while "프로" is also the "Pro" of product names.
UNITS = {
    "%p": "프로포인트", "%": "프로", "°c": "도", "°": "도",
    "km": "킬로미터", "cm": "센티미터", "mm": "밀리미터", "m": "미터", "mi": "마일",
    "kg": "킬로그램", "mg": "밀리그램", "g": "그램", "ml": "밀리리터", "l": "리터",
    "kw": "킬로와트", "w": "와트", "mah": "밀리암페어", "gb": "기가바이트", "mb": "메가바이트",
}
# Applied before lower-casing: "5G" and "3M" are names, "5g" and "3m" are quantities.
# "802.11g" is a Wi-Fi standard, "0W20" an engine oil grade.
UNIT_RE = re.compile(
    r"(?<!802\.11)(?<=[\d천백만억조])\s*(%p|%|°C|°|(?i:km|cm|mm|mi|kg|mg|ml|kw|mah|gb|mb)|[mglLwW])(?![A-Za-z/²³]|(?<!m)\d)"
)
AREA_RE = re.compile(r"([kc]?m)([²³])|(?<=\d)([kc]?m)([23])(?![\dA-Za-z])")
SPEED_RE = re.compile(r"(?:(?:시속|초속)\s*)?(?<!\d)(?<!\d\.)(\d+(?:\.\d+)?)\s*(km/h|m/s)(?![A-Za-z])", re.I)
CURRENCY = {"$": "달러", "€": "유로", "£": "파운드", "¥": "엔", "₩": "원"}
CURRENCY_RE = re.compile(
    r"([$€£¥₩])\s*(\d+(?:\.\d+)?(?:\s*[천백만억조]+(?:\s*\d+(?=\s*[천백만억조])|\d+)?)*)(?:\s*(?:원|달러|유로|엔|파운드))?"
)
CURRENCY_AFTER_RE = re.compile(r"(?<=[\d천백만억조])\s*([$€£¥₩])")

NUM = r"\d+(?:\.\d+)?"
BRACKETS_RE = re.compile(r"[<\[][^<>\[\]]*[>\]]")
VULGAR_FRACTION_RE = re.compile(r"(\d?)([¼-¾⅐-⅞])")
THOUSANDS_RE = re.compile(r"(?<!\d)(?<!\d[.,])\d{1,3}(?:,\d{3})+(?!\d)")
DATE_RE = re.compile(r"(?<!\d)((?:1[5-9]|20)\d\d)([-./])\s?(0?[1-9]|1[0-2])\2\s?(0?[1-9]|[12]\d|3[01])(?!\d)")
# Events named after their date are read digit by digit: "6·25", "12.3 비상계엄"
EVENT_RE = re.compile(
    r"(?<![\d.])(1[0-2]|[1-9])(?:[·ㆍ・](\d{1,2})(?![\d·ㆍ・])|"
    r"\.(\d{1,2})(?=\s*(?:전쟁|참전|사변|절|운동|혁명|민주|의거|광복|비상|계엄|내란|항쟁|쿠데타|만세|사건|사태|후퇴|테러|공동성명)))"
)
CLOCK_RE = re.compile(r"(?<![\d:.])([01]?\d|2[0-4]):([0-5]\d)(?![\d:])")
PHONE_RE = re.compile(r"(?<![\d.-])0\d{1,2}([- ])\d{3,4}\1\d{4}(?![\d-])|(?<![\d.-])\d{2,4}-\d{3,4}-\d{4}(?![\d-])")
ZERO_PADDED_RE = re.compile(r"(?<![\d.:])0(?=[1-9]\s*(?:월|일|시|분|초))")
SIGN_RE = re.compile(rf"(?<![\w.,%)])(?<!\d\s)([-−+])(?={NUM}(\s*도)?)")
FRACTION_RE = re.compile(r"(?:(?<![\d.,])(\d+)\s+)?(?<![\d/.])(\d{1,3})/(\d{1,3})(?![\d/])")
RANGE_RE = re.compile(rf"(?<![\d.])({NUM})\s*([-~–—∼〜]|,(?=\s?\d\s*{NATIVE_COUNTER}))\s*({NUM})(?!\d|\.\d)(?:\s*({NATIVE_COUNTER}))?")
# Labels, not counts: "참가번호 6번", "제3번"
LABEL = r"(?:(?<!비밀)번호|(?<![가-힣])제)\s?"
LABEL_RE = re.compile(rf"({LABEL})(\d+)(?=\s*번(?!째))")
LABEL_BEFORE_RE = re.compile(LABEL + "$")
COUNTER_RE = re.compile(NATIVE_COUNTER)
NUMBER_RE = re.compile(rf"({NUM})(?:\s*({NATIVE_COUNTER}))?")
# "이십 명" and "스무 명" are two readings of "20명", so Sino-Korean 11-99 before a native
# counter is mapped to the native numeral. "십" alone is left out.
# "일만 년" and "만 년" are two readings of "1만 년": the "일" is dropped where a number follows
# or a unit does ("일만 하고" only work, "오십 일 만에" after fifty days are kept).
ONE_UNIT = r"(?:년|명|원|개|달러|킬로|미터|톤|대|건|가구|평|여\s?(?:년|명|원|개|대|건|곳))"
LEADING_ONE_RE = re.compile(
    rf"(?<![가-힣])일\s?(?=만\s?(?:[일이삼사오육칠팔구십백천억]|{ONE_UNIT})|[천백]\s?(?:[일이삼사오육칠팔구십만억]|{ONE_UNIT}))"
)
SINO_TENS_RE = re.compile(
    rf"(?<![일이삼사오육칠팔구])(?:([이삼사오육칠팔구])십\s?([일이삼사오육칠팔구])?|십([일이삼사오육칠팔구]))\s*(?={NATIVE_COUNTER})"
)


def digit_by_digit(s: str, zero: str = "공") -> str:
    return "".join(zero if c == "0" else DIGITS[int(c)] for c in s if c.isdigit())


def sino_korean(n: int) -> str:
    """0 <= n < 10**16 as Sino-Korean numerals: 12345 -> "만이천삼백사십오"."""
    if n == 0:
        return DIGITS[0]
    words = ""
    for scale, name in ((10**12, "조"), (10**8, "억"), (10**4, "만"), (1, "")):
        group, n = divmod(n, scale)
        part = ""
        for place, place_name in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
            digit, group = divmod(group, place)
            if digit:
                # "일" is not read before 천/백/십 (1100 -> "천백")
                part += ("" if digit == 1 and place_name else DIGITS[digit]) + place_name
        if part:
            words += ("" if part == "일" and name == "만" else part) + name
    return words


def native_korean(n: int) -> str:
    """1 <= n <= 99 as native numerals before a counter: 23 -> "스물세"."""
    return "스무" if n == 20 else NATIVE_TENS[n // 10] + NATIVE_ONES[n % 10]


def _is_native(n: int, counter) -> bool:
    if not counter or n % 100 == 0:
        return False
    # Hours and durations beyond these are read "십삼 시", "이십사 시간"
    return n <= {"시": 12, "시간": 19}.get(counter, n)


def read_number(number: str, counter=None) -> str:
    whole, _, fraction = number.partition(".")
    if len(whole) > 16 or (len(whole) > 1 and whole[0] == "0"):
        words = digit_by_digit(whole)
    elif not fraction and counter == "번째" and int(whole) == 1:
        words = "첫"
    elif not fraction and _is_native(int(whole), counter):
        hundreds, rest = divmod(int(whole), 100)
        words = (sino_korean(hundreds * 100) if hundreds else "") + native_korean(rest)
    else:
        words = sino_korean(int(whole))
    return words + ("점" + digit_by_digit(fraction, zero="영") if fraction else "")


def _read_event(match):
    month, day = match.group(1), match.group(2) or match.group(3)
    return sino_korean(int(month)) + (sino_korean(int(day)) if day in ("10", "12") else digit_by_digit(day))


def _read_clock(match):
    if "비율" in match.string[max(0, match.start() - 4) : match.end() + 3]:
        return match.group()  # "비율 1:10" is a ratio
    minutes = int(match.group(2))
    return f"{int(match.group(1))}시" + (f"{minutes}분" if minutes else "")


def _read_fraction(match):
    whole, numerator, denominator = match.groups()
    words = read_number(denominator) + "분의" + read_number(numerator)
    if not whole:
        return words
    whole = read_number(whole)
    return whole + ("과" if (ord(whole[-1]) - 0xAC00) % 28 else "와") + words


def _read_range(match):
    first, mark, last, counter = match.groups()
    tail = counter or ""
    if (first, last) == ("1", "2") or re.fullmatch("[2-8]", first) and re.fullmatch(rf"{int(first) + 1}0{{0,8}}", last):
        if len(last) == 1 and _is_native(int(last), counter):
            return NATIVE_PAIRS[int(first)] + tail  # "3~4명" -> "서너 명"
        return DIGITS[int(first)] + sino_korean(int(last)) + tail  # "3~400명" -> "삼사백 명"
    if mark == ",":
        return match.group()
    after = match.string[match.end() : match.end() + 4]
    if mark == "-" and float(first) >= float(last):
        # "3-1" is a score, "20-3번지", "3-1번" and "123-4" are addresses or labels
        label = len(first) > 2 or counter == "번" or re.match(r"\s*(?:번|호)", after)
        return read_number(first) + ("다시" if label else "대") + read_number(last, None if label else counter) + tail
    if re.match(r"\s*월(?!드)", after):
        return f"{first}월에서 {last}"  # read below: "5~10월" -> "오월에서 시월"
    # Native numerals need their counter: "1~3마리" -> "한 마리에서 세 마리", but "25~30년" -> "이십오에서 삼십 년"
    repeated = tail if first.isdigit() and len(first) < 17 and _is_native(int(first), counter) else ""
    return read_number(first, counter) + repeated + "에서" + read_number(last, counter) + tail


def _read_sino_tens(match):
    tens, ones, teen = match.groups()
    counter = COUNTER_RE.match(match.string, match.end()).group()
    if counter == "번" and LABEL_BEFORE_RE.search(match.string[max(0, match.start() - 6) : match.start()]):
        return match.group()  # "참가번호 십육 번"
    n = 10 * DIGITS.index(tens) + (DIGITS.index(ones) if ones else 0) if tens else 10 + DIGITS.index(teen)
    return native_korean(n) if _is_native(n, counter) else match.group()


class KoreanTextNormalizer:
    """Korean normalizer, applied to references and predictions alike.

    Korean is scored with CER (see CER_LANGUAGES in eval_utils.py), because word
    spacing varies between transcribers. Steps:
      1. NFKC; remove words between [] and <>
      2. spell out units, currencies, signs, dates, times, fractions and ranges
         around Arabic numbers ("3km" -> "삼킬로미터", "-5도" -> "영하오도")
      3. Arabic numbers -> their Korean reading, which depends on the counter
         ("3명" -> "세명", "3년" -> "삼년", "3.5" -> "삼점오")
      4. lower case, replace symbols and punctuation with a space, remove spaces
         next to Hangul

    Numbers are converted to Hangul, not the other way round: Sino-Korean digits
    are also everyday words ("이" this, "만" only, "일" work). Words already written
    in Hangul are kept, with three exceptions where one written number has two common
    readings: "이십 명" -> "스무명" (both "20명"), "5퍼센트" -> "오프로" (both "5%") and
    "일만 년" -> "만년" (both "1만 년").
    """

    def __call__(self, s: str) -> str:
        s = unicodedata.normalize("NFC", s or "").replace("㎡", "m²").replace("㎢", "km²").replace("㎥", "m³")
        s = re.sub(r"\s+", " ", re.sub("[\u200b\ufeff]", "", s))
        s = AREA_RE.sub(lambda m: ("제곱" if (m.group(2) or m.group(4)) in "²2" else "세제곱") + UNITS[m.group(1) or m.group(3)], s)
        s = EVENT_RE.sub(_read_event, s)
        s = VULGAR_FRACTION_RE.sub(lambda m: m.group(1) + " " + unicodedata.normalize("NFKC", m.group(2)), s)
        s = unicodedata.normalize("NFKC", s).replace("⁄", "/")
        s = BRACKETS_RE.sub(" ", s)
        s = SINO_TENS_RE.sub(_read_sino_tens, s)
        s = THOUSANDS_RE.sub(lambda m: m.group().replace(",", ""), s)
        s = DATE_RE.sub(lambda m: f"{m.group(1)}년{int(m.group(3))}월{int(m.group(4))}일", s)
        s = CLOCK_RE.sub(_read_clock, s)
        s = PHONE_RE.sub(lambda m: digit_by_digit(m.group()), s)
        s = ZERO_PADDED_RE.sub("", s)
        s = SPEED_RE.sub(lambda m: ("시속" if m.group(2)[0] in "kK" else "초속") + m.group(1) + ("킬로미터" if m.group(2)[0] in "kK" else "미터"), s)
        s = CURRENCY_RE.sub(lambda m: m.group(2) + CURRENCY[m.group(1)], s)
        s = CURRENCY_AFTER_RE.sub(lambda m: CURRENCY[m.group(1)], s)
        s = UNIT_RE.sub(lambda m: UNITS[m.group(1).lower()], s)
        s = SIGN_RE.sub(lambda m: "플러스" if m.group(1) == "+" else "영하" if m.group(2) else "마이너스", s)
        s = re.sub(r"(?<=\d)\s?\+\s?(?=\d)", "플러스", s)
        s = FRACTION_RE.sub(_read_fraction, s)
        s = RANGE_RE.sub(_read_range, s)
        s = re.sub(r"(?<=\d)\s*:\s*(?=\d)", "대", s)  # ratios and scores
        s = re.sub(r"(?<![\d.])(6|10)(?=\s*월(?!드))", lambda m: "유" if m.group() == "6" else "시", s)
        s = re.sub(r"(?<![\d.])([1-9])(?=째)", lambda m: ORDINALS[int(m.group())], s)
        s = re.sub(r"(?<![\d.])1(?=천|백(?!신)|만(?!큼))", "", s)  # "1만" is read "만"
        s = LABEL_RE.sub(lambda m: m.group(1) + read_number(m.group(2)), s)
        s = NUMBER_RE.sub(lambda m: read_number(m.group(1), m.group(2)) + (m.group(2) or ""), s)
        s = LEADING_ONE_RE.sub("", s)
        s = re.sub(r"(?<=[영공일이삼사오육칠팔구십백천만억조몇수])(\s*)퍼센트", r"\1프로", s)
        s = "".join(" " if unicodedata.category(c)[0] in "PSZ" else c for c in s.lower())
        s = re.sub(r"\s+", " ", s)
        return re.sub(r"(?<=[가-힣]) | (?=[가-힣])", "", s).strip()
