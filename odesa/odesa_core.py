#!/usr/bin/env python3
"""Self-contained Odesa-1 Pro audio preprocessing, prompt builders, WCN-ROVER fusion,
cased projection, and multilingual/long-form helpers for HF Open ASR Leaderboard evaluation.

All checkpoint revisions are pinned to immutable Hugging Face Hub commit SHAs for
reproducibility.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import jiwer
except ImportError:
    jiwer = None

try:
    from whisper_normalizer.english import EnglishTextNormalizer as _WhisperETN

    _NORM_OBJ = _WhisperETN()
except Exception:
    try:
        from normalizer import EnglishTextNormalizer as _RepoETN

        _NORM_OBJ = _RepoETN()
    except Exception:
        _NORM_OBJ = None

try:
    from opencc import OpenCC as _OpenCC

    _T2S = _OpenCC("t2s")
except Exception:
    _T2S = None


# ── Pinned Hugging Face Hub revisions (immutable SHAs) ───────────────────────
PRO_MODEL_ID = "SperoAI/odesa-1-pro"
PRO_MODEL_REVISION = "60e09ead0dfc3aece23e8dfef9c9a7cdb41de1cf"

PINNED_REVISIONS: Dict[str, str] = {
    "SperoAI/odesa-1-pro": PRO_MODEL_REVISION,
    "SperoAI/odesa-1-fast": "8fb38e0b0135a1f42e670a4498c3804eb406cd54",
    "SperoAI/odesa-1-mini": "ccc89bf1a71db2c3f97f521a0a2b59862a6b71a7",
    "TheStageAI/thewhisper-large-v3-turbo": "f5f385d02ac1286276a8a545d54eb98caf6acf4b",
    "FluidVoice-Labs/fluid-speech-pro": "46027a3bffc5817ce8f9b29add0a062610134a90",
    "nvidia/canary-qwen-2.5b": "b1469e1bba1cfe140205529c79c434ca47180960",
    "ibm-granite/granite-speech-5.0-2b": "cf467f6cc2698739019113bc71739c4663b81d80",
    "ibm-granite/granite-speech-5.0-470m-turboctc": "b8e0718e5b6d70b2e079add8a07c7689c95b89f1",
    "oruk/orukqwen-asr-1.7b": "2c150c1c228192051150392ed52893c67484fa62",
    "nvidia/canary-1b-v2": "d455706339a6b32e1aa40f82c713a482a0c938e2",
    "nvidia/parakeet-tdt-0.6b-v3": "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
}


@dataclass(frozen=True)
class StreamSpec:
    name: str
    stage_key: str
    model_id: str
    revision: str
    weight: float
    slot: int
    family: str
    subfolder: str = ""


ENGLISH_STREAMS: Tuple[StreamSpec, ...] = (
    StreamSpec("sov-stage1b-ft", "en_odesa_fast", "SperoAI/odesa-1-fast", PINNED_REVISIONS["SperoAI/odesa-1-fast"], 0.95, 1, "gemma"),
    StreamSpec("odesa-1-mini-v2", "en_odesa_mini", "SperoAI/odesa-1-mini", PINNED_REVISIONS["SperoAI/odesa-1-mini"], 1.15, 2, "qwen"),
    StreamSpec("thewhisper-v3-turbo", "en_whisper", "TheStageAI/thewhisper-large-v3-turbo", PINNED_REVISIONS["TheStageAI/thewhisper-large-v3-turbo"], 1.10, 3, "whisper"),
    StreamSpec("fluid-speech-pro", "en_fluid", "FluidVoice-Labs/fluid-speech-pro", PINNED_REVISIONS["FluidVoice-Labs/fluid-speech-pro"], 0.90, 4, "fluid"),
    StreamSpec("canary-qwen-2.5b", "en_canary_qwen", "nvidia/canary-qwen-2.5b", PINNED_REVISIONS["nvidia/canary-qwen-2.5b"], 0.75, 5, "canary"),
    StreamSpec("granite-5.0-2b", "en_granite_2b", "ibm-granite/granite-speech-5.0-2b", PINNED_REVISIONS["ibm-granite/granite-speech-5.0-2b"], 0.85, 6, "granite"),
    StreamSpec("granite-5.0-470m-ctc", "en_granite_ctc", "ibm-granite/granite-speech-5.0-470m-turboctc", PINNED_REVISIONS["ibm-granite/granite-speech-5.0-470m-turboctc"], 0.70, 7, "granite_ctc"),
    StreamSpec("orukqwen-1.7b", "en_orukqwen", "oruk/orukqwen-asr-1.7b", PINNED_REVISIONS["oruk/orukqwen-asr-1.7b"], 0.95, 8, "qwen"),
    StreamSpec("nemotron-3.5-30b-fp8", "en_nemo35", PRO_MODEL_ID, PRO_MODEL_REVISION, 1.35, 9, "nemo", subfolder="arbiters/nemo35-arbiter"),
)

MULTILINGUAL_STREAMS: Tuple[StreamSpec, ...] = (
    StreamSpec("qwen3_asr_1.7b", "ml_orukqwen", "oruk/orukqwen-asr-1.7b", PINNED_REVISIONS["oruk/orukqwen-asr-1.7b"], 1.35, 1, "qwen"),
    StreamSpec("canary_1b_v2", "ml_canary_v2", "nvidia/canary-1b-v2", PINNED_REVISIONS["nvidia/canary-1b-v2"], 1.45, 2, "canary"),
    StreamSpec("parakeet_v3", "ml_parakeet_v3", "nvidia/parakeet-tdt-0.6b-v3", PINNED_REVISIONS["nvidia/parakeet-tdt-0.6b-v3"], 1.35, 3, "parakeet"),
    StreamSpec("whisper_v3", "ml_whisper", "TheStageAI/thewhisper-large-v3-turbo", PINNED_REVISIONS["TheStageAI/thewhisper-large-v3-turbo"], 1.10, 4, "whisper"),
)


# ── Production prompts (identical across datasets except transcription mode) ─
UNIVERSAL_ARBITER_PROMPT_HEAD_V2 = (
    "Listen carefully to the audio and produce the single most accurate verbatim transcript. "
    "Use the reference drafts below only as hints, resolving all disagreements strictly by what is spoken in the audio "
    "without fixing non-native grammar or inventing unsupported words.\n"
)

UNIVERSAL_ARBITER_PROMPT_HEAD_CLEAN = (
    "Listen carefully to the audio and produce the single most accurate, properly cased and punctuated clean transcript, "
    "omitting fillers and accidental repetitions while preserving all meaningful spoken words. "
    "Use the reference drafts below only as hints, resolving all disagreements by listening directly to the audio "
    "without inventing unsupported words. Output only the final transcript.\n"
)

UNIVERSAL_ARBITER_PROMPT_HEAD_LATIN = (
    "Listen carefully to the audio and produce the single most accurate, properly cased and punctuated transcript. "
    "Use Latin script only. Use the reference drafts below only as hints, resolving all disagreements by listening directly "
    "to the audio without inventing unsupported words. Output only the final transcript.\n"
)

QWEN_ARBITER_SYS_HEAD = (
    "Listen carefully to the audio and produce the single most accurate verbatim transcript. "
    "Use the reference drafts below only as hints, resolving all disagreements strictly by what is spoken in the audio "
    "without fixing non-native grammar or inventing unsupported words.\n"
)

NEMO_SOLO_PROMPT = (
    "Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions. "
    "Formatting: punctuation and capitalization. Output: transcript only."
)

PROMPT_STYLES = ("verbatim", "clean", "verbatim_latin")


# ── Formatting hygiene & normalization ───────────────────────────────────────
EPS = "<eps>"
THINK_RE = re.compile(r"<think>.*?</think>", re.S)

_BOUND_PREFIX_COMPOUNDS = [
    (r"\bmulti[-\s]+(billion|million|thousand|trillion|year|years|level|levels|national|nationals|cultural|lingual|modal|purpose|tasking|faceted)\b", r"multi\1"),
    (r"\bsub[-\s]+(billion|million|thousand|par|optimal|category|categories|sector|sectors|division|divisions)\b", r"sub\1"),
    (r"\bnon[-\s]+(residential|profit|profits|stop|existent|violent|verbal|linear|native|trivial|essential)\b", r"non\1"),
    (r"\banti[-\s]+(semitism|semitic|biotics?|bodies?|body|trust|virus|depressants?|oxidants?)\b", r"anti\1"),
    (r"\bmacro[-\s]+(financial|economic|economics)\b", r"macro\1"),
    (r"\binter[-\s]+(regional|national|net|personal|governmental|departmental)\b", r"inter\1"),
    (r"\bde[-\s]+(alcoholized|carbonization|carbonisation|escalation|regulation|centralized)\b", r"de\1"),
    (r"\bhyper[-\s]+(connected|scale|inflation|active|link|links|text)\b", r"hyper\1"),
]

_HYPHEN_ONLY_COMPOUNDS = [
    (r"\bhard-working\b", "hardworking"),
    (r"\bpolicy-making\b", "policymaking"),
    (r"\bpolicy-maker(s?)\b", r"policymaker\1"),
    (r"\bup-front\b", "upfront"),
    (r"\bstand-alone\b", "standalone"),
    (r"\bend-point(s?)\b", r"endpoint\1"),
    (r"\bco-ed(s?)\b", r"coed\1"),
    (r"\bdown-time\b", "downtime"),
    (r"\bgame-changing\b", "gamechanging"),
    (r"\be-mail(s?)\b", r"email\1"),
    (r"\bt-shirt(s?)\b", r"tshirt\1"),
    (r"\bwork-flow(s?)\b", r"workflow\1"),
    (r"\bdata-set(s?)\b", r"dataset\1"),
    (r"\bdata-base(s?)\b", r"database\1"),
    (r"\bweb-site(s?)\b", r"website\1"),
    (r"\bon-line\b", "online"),
    (r"\boff-line\b", "offline"),
]

_SCALE_MAP = {
    "k": "thousand",
    "m": "million",
    "mn": "million",
    "b": "billion",
    "bn": "billion",
    "t": "trillion",
    "tn": "trillion",
}

_FILLER_RE = re.compile(
    r"(?i)(?:^|(?<=[\s,;—\-]))(?:uh+|ugh+|um+|er+|erm+|hmm+|mm-?hmm|uh-?huh)(?:[,;]|\b)"
)
_STUTTER_RE = re.compile(
    r"(?i)\b(the|a|an|to|of|in|for|and|that|it|is|was|we|i|you|they|so|but|or|on|at|with|as|be|are|this|have|from|by)\s+\1\b"
)
_COMMON_CAP_STOP = {
    "I", "The", "This", "That", "These", "Those", "We", "You", "They", "He", "She", "It",
    "And", "But", "Or", "So", "If", "In", "On", "At", "To", "For", "Of", "With", "As",
    "Well", "Yes", "No", "Yeah", "Okay", "Ok", "Thank", "Thanks", "Now", "Just", "What",
    "When", "Where", "Why", "How", "Here", "There", "Our", "Your", "Their", "My", "His", "Her",
    "Good", "Morning", "Afternoon", "Evening", "Hello", "First", "Second", "Third", "Next",
    "Please", "Also", "However", "Actually", "Really", "Very", "All", "Some", "Any", "One",
}
_POSSESSIVE_PRONOUNS = frozenset({
    "it", "he", "she", "what", "that", "who", "here", "there", "how", "when", "where", "why", "this", "let",
})
_POSSESSIVE_S_RE = re.compile(r"\b([A-Za-z0-9]+)['\u2018\u2019\u201b\u02bc]s\b(?!\s+(?:been|gone|got)\b)", re.IGNORECASE)
_POSS_REATTACH_SKIP = frozenset({
    "section", "plan", "type", "class", "series", "tier", "option", "group",
    "part", "grade", "model", "vitamin", "category", "appendix", "schedule",
    "exhibit", "form", "article", "paragraph", "clause", "item", "letter",
    "spelled", "pronounce", "pronounced", "called", "named", "with", "an", "a",
})


def _preserve_case(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def universal_format_hygiene(txt: str) -> str:
    if not txt:
        return ""
    s = re.sub(r"[\u2018\u2019\u201b\u02bc]", "'", txt)
    s = re.sub(r"\b([A-Za-z]+)n'\s+t\b", r"\1n't", s)
    s = re.sub(r"(?<!\d)(?<![-\d])(\d{1,3})\s+(000)(?!\s*\d)\b", r"\1,\2", s)
    s = re.sub(r"\b(\d{1,3}),\s+(\d{3})\b", r"\1,\2", s)
    s = re.sub(
        r"(?<!\d)\.(\d+)\s+(thousand|million|billion|trillion|percent|%)\b",
        r"0.\1 \2",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"([\$£€])(\d+(?:\.\d+)?)\s*(bn|mn|tn|[kmbt])(?![A-Za-z])",
        lambda m: f"{m.group(1)}{m.group(2)} {_SCALE_MAP[m.group(3).lower()]}",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)\s*(%|percent\b)",
        lambda m: f"{m.group(1)} to {m.group(2)}{'%' if m.group(3) == '%' else ' ' + m.group(3)}",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b([A-Za-z]{3,})isation(s?)\b",
        lambda m: m.group(1) + _preserve_case(m.group(0)[len(m.group(1)):], f"ization{m.group(2)}"),
        s,
        flags=re.IGNORECASE,
    )
    for pat, repl in _BOUND_PREFIX_COMPOUNDS:
        s = re.sub(pat, lambda m, _r=repl: _preserve_case(m.group(0), m.expand(_r)), s, flags=re.IGNORECASE)
    for pat, repl in _HYPHEN_ONLY_COMPOUNDS:
        s = re.sub(pat, lambda m, _r=repl: _preserve_case(m.group(0), m.expand(_r)), s, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", s).strip()


def _collapse_acronyms(s: str) -> str:
    words = s.split()
    if len(words) < 2:
        return s
    result = []
    i, n = 0, len(words)
    while i < n:
        if len(words[i]) == 1 and words[i].isalnum():
            j = i + 1
            while j < n and len(words[j]) == 1 and words[j].isalnum():
                j += 1
            run = words[i:j]
            min_run = 3 if any(c in ("a", "i") for c in run) else 2
            if len(run) >= min_run and not (len(run) == 2 and run[1] == "s"):
                result.append("".join(run))
            else:
                result.extend(run)
            i = j
        else:
            result.append(words[i])
            i += 1
    return " ".join(result)


def norm_en(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    s = _POSSESSIVE_S_RE.sub(
        lambda m: m.group(0) if m.group(1).lower() in _POSSESSIVE_PRONOUNS else f"{m.group(1)} s",
        s,
    )
    if _NORM_OBJ is not None:
        return _collapse_acronyms(_NORM_OBJ(s).strip())
    s = re.sub(r"[\u2018\u2019\u201b\u02bc]", "'", s.lower())
    s = re.sub(r"[^a-z0-9'\s]+", " ", s)
    return _collapse_acronyms(re.sub(r"\s+", " ", s).strip())


def strip_runaway_loops_v2(txt: str) -> str:
    if not txt:
        return ""
    txt = re.sub(
        r"(\b[\w']+(?:[.,!?;:\-\s]+[\w']+){0,7})(?:[.,!?;:\-\s]+\1){4,}",
        r"\1",
        txt,
        flags=re.IGNORECASE,
    )
    txt = re.sub(
        r"(\b[\w']+(?:[.,!?;:\-\s]+[\w']+){4,16})(?:[.,!?;:\-\s]+\1){2,}",
        r"\1",
        txt,
        flags=re.IGNORECASE,
    )
    return txt.strip()


def clean_llm_transcript(t: str, preserve_multiline: bool = False) -> str:
    if not t:
        return ""
    t = THINK_RE.sub("", t)
    if "</think>" in t:
        t = t.split("</think>", 1)[1]
    t = re.sub(r"<\|[^|]+\|>", "", t)
    if "<asr_text>" in t:
        t = t.split("<asr_text>", 1)[1]
    t = re.sub(r"</?transcript>", "", t, flags=re.I)
    if preserve_multiline:
        return t.strip()
    t = re.sub(r"^(?:Final\s+transcript|Transcript|Output)\s*:\s*", "", t.strip(), flags=re.I)
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) > 1:
        clean_lines = [
            ln for ln in lines if not re.match(r"^\[?(?:Draft|Option|Candidate)\s*\d+\]?\s*:", ln, re.I)
        ]
        t = clean_lines[0] if clean_lines else lines[0]
    elif lines:
        t = lines[0]
    else:
        t = ""
    if len(t) >= 2 and ((t[0] == '"' and t[-1] == '"') or (t[0] == "'" and t[-1] == "'")) and t.count(t[0]) == 2:
        t = t[1:-1].strip()
    return universal_format_hygiene(strip_runaway_loops_v2(" ".join(t.split())))


def clean_non_verbatim_text(txt: str) -> str:
    if not txt:
        return ""
    s = _FILLER_RE.sub(" ", txt)
    for _ in range(2):
        s = _STUTTER_RE.sub(r"\1", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"^[\s,;]+", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if not s or re.fullmatch(r"[\s,.;:!?—\-]+", s):
        return ""
    if s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def looks_looped_v2(txt: str, duration_s: float) -> Optional[str]:
    if not txt:
        return None
    units = [u for u in re.split(r"[\s\-_.,;:!?()\[\]\"\u2010-\u2015]+", txt.lower()) if u]
    if duration_s >= 1.0 and len(units) / duration_s > 6.5 and len(units) >= 18:
        return "rate"
    if len(units) >= 16 and len(set(units)) <= 0.28 * len(units):
        return "diversity"
    for n in range(1, 21):
        reps = 6 if n == 1 else (4 if n <= 3 else 3)
        lim = len(units) - n * reps + 1
        if lim <= 0:
            continue
        for s in range(lim):
            piece = units[s : s + n]
            if all(units[s + k * n : s + (k + 1) * n] == piece for k in range(1, reps)):
                return f"repeat_{n}"
    return None


def de_echo_guard(
    pred: str,
    fallback: str,
    max_ratio: float = 1.16,
    min_ratio: float = 0.80,
) -> Tuple[str, bool]:
    pred = (pred or "").strip()
    fallback = (fallback or "").strip()
    if not pred:
        return fallback, True
    fb_w = len(norm_en(fallback).split())
    pr_w = len(norm_en(pred).split())
    if fb_w == 0:
        return pred, False
    if pr_w > int(fb_w * max_ratio) + 8:
        toks = pred.split()
        if len(toks) > 10:
            anchor = " ".join(norm_en(" ".join(toks[:5])).split()[:4])
            lo = max(6, int(fb_w * 0.78))
            hi = min(len(toks) - 4, int(fb_w * max_ratio) + 10)
            for idx in range(lo, hi):
                cand = " ".join(norm_en(" ".join(toks[idx : idx + 5])).split()[:4])
                if anchor and cand == anchor:
                    cut = " ".join(toks[:idx]).strip()
                    if len(norm_en(cut).split()) >= max(3, int(fb_w * min_ratio)):
                        return cut, True
        return fallback, True
    if fb_w >= 8 and pr_w < max(3, int(fb_w * min_ratio) - 3):
        return fallback, True
    return pred, False


def dedup_drafts(drafts: Sequence[str], max_unique: int = 5) -> List[str]:
    out: List[str] = []
    seen = set()
    for d in drafts:
        d = (d or "").strip()
        if not d:
            continue
        nd = norm_en(d)
        if not nd or nd in seen:
            continue
        seen.add(nd)
        out.append(d)
        if len(out) >= max_unique:
            break
    return out


# ── Audio prep & energy-valley chunking ──────────────────────────────────────
def normalize_ultra_quiet(
    wav: np.ndarray,
    threshold_db: float = -33.0,
    target_db: float = -22.0,
    max_gain_db: float = 18.0,
    peak_cap: float = 0.95,
) -> np.ndarray:
    if len(wav) == 0:
        return wav
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-9))
    if rms_db >= threshold_db:
        return wav
    gain_db = min(max_gain_db, target_db - rms_db)
    out = wav * float(10.0 ** (gain_db / 20.0))
    pk = float(np.max(np.abs(out)) + 1e-9)
    return out * (peak_cap / pk) if pk > peak_cap else out


def is_silent_chunk(raw_wav: np.ndarray, rms_thresh_db: float = -54.0, p99_thresh: float = 0.005) -> bool:
    if raw_wav is None or len(raw_wav) == 0:
        return True
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(raw_wav.astype(np.float64) ** 2)) + 1e-12))
    if rms_db >= rms_thresh_db:
        return False
    p99 = float(np.percentile(np.abs(raw_wav), 99))
    return p99 < p99_thresh


def add_dither_cushion(wav: np.ndarray, sr: int = 16000, pad_s: float = 0.25) -> np.ndarray:
    if pad_s <= 0:
        return wav.astype(np.float32, copy=False)
    n_pad = int(pad_s * sr)
    rng = np.random.default_rng(42)
    noise_l = rng.normal(0.0, 5e-4, size=n_pad).astype(np.float32)
    noise_r = rng.normal(0.0, 5e-4, size=n_pad).astype(np.float32)
    return np.concatenate([noise_l, wav.astype(np.float32, copy=False), noise_r])


def chunk_long_audio_overlap_v2(
    wav: np.ndarray,
    sr: int = 16000,
    long_threshold_s: float = 29.5,
    target_s: float = 21.0,
    min_s: float = 15.0,
    max_s: float = 24.5,
    overlap_s: float = 2.0,
    pad_s: float = 0.25,
) -> List[Tuple[int, int, np.ndarray]]:
    n = len(wav)
    if n <= int(long_threshold_s * sr):
        return [(0, n, wav.astype(np.float32, copy=False))]

    win = int(0.10 * sr)
    hop = int(0.05 * sr)
    n_frames = max(1, (n - win) // hop + 1)
    sq = np.cumsum(np.insert(wav.astype(np.float64) ** 2, 0, 0.0))
    starts = np.arange(n_frames) * hop
    rms = np.sqrt(np.maximum(0.0, (sq[starts + win] - sq[starts]) / win))

    chunks: List[Tuple[int, int, np.ndarray]] = []
    cur = 0
    ov_samp = int(overlap_s * sr)
    while cur < n:
        rem = n - cur
        if rem <= int(max_s * sr):
            chunks.append((cur, n, add_dither_cushion(wav[cur:n], sr, pad_s)))
            break
        lo = cur + int(min_s * sr)
        hi = min(n, cur + int(max_s * sr))
        f_lo = min(n_frames - 1, lo // hop)
        f_hi = min(n_frames - 1, hi // hop)
        if f_hi > f_lo:
            sub_rms = rms[f_lo : f_hi + 1]
            t_frame = int((cur + target_s * sr) // hop) - f_lo
            dist_pen = 0.002 * np.abs(np.arange(len(sub_rms)) - t_frame) / max(1, len(sub_rms))
            best_f = f_lo + int(np.argmin(sub_rms + dist_pen))
            cut = min(n, best_f * hop + win // 2)
        else:
            cut = min(n, cur + int(target_s * sr))
        chunks.append((cur, cut, add_dither_cushion(wav[cur:cut], sr, pad_s)))
        next_cur = max(cur + int(min_s * sr * 0.5), cut - ov_samp)
        if next_cur <= cur:
            break
        cur = next_cur
    return chunks


# ── Pairwise disagreement, stitching, WCN-ROVER & cased projection ───────────
def _word_wer(ref_words: List[str], hyp_words: List[str]) -> float:
    if not ref_words:
        return 0.0 if not hyp_words else 1.5
    m, n = len(ref_words), len(hyp_words)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        rw = ref_words[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if rw == hyp_words[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n] / float(m)


def compute_pairwise_disagreement(hyps: Sequence[str]) -> float:
    clean = [norm_en(h) for h in hyps]
    clean = [h for h in clean if h]
    if len(clean) < 2:
        return 0.0
    tot, cnt = 0.0, 0
    for i in range(len(clean)):
        for j in range(i + 1, len(clean)):
            w = float(jiwer.wer(clean[i], clean[j])) if jiwer is not None else _word_wer(clean[i].split(), clean[j].split())
            tot += min(w, 1.5)
            cnt += 1
    return tot / max(cnt, 1)


def extract_same_call_entities(all_chunk_drafts: List[List[str]], max_terms: int = 16) -> str:
    counts: Counter = Counter()
    for drafts in all_chunk_drafts:
        seen_chunk = set()
        for txt in drafts:
            toks = re.findall(r"[A-Za-z][A-Za-z0-9'\-]{1,}", txt or "")
            for idx, t in enumerate(toks):
                is_acr = len(t) >= 2 and t.isupper() and t != "I"
                is_prop = idx > 0 and t[0].isupper() and any(c.islower() for c in t[1:]) and t not in _COMMON_CAP_STOP
                if is_acr or is_prop:
                    seen_chunk.add(t)
        for t in seen_chunk:
            counts[t] += 1
    terms = [t for t, c in counts.most_common(max_terms * 2) if c >= 2][:max_terms]
    return ", ".join(terms)


def build_arbiter_prompt(
    drafts_by_slot: Dict[int, str],
    context_terms: str = "",
    transcription_mode: str = "verbatim",
) -> str:
    max_slot = max(drafts_by_slot.keys()) if drafts_by_slot else 0
    lines = []
    for s in range(1, max_slot + 1):
        txt = strip_runaway_loops_v2((drafts_by_slot.get(s) or "").strip())[:2000]
        lines.append(f"[Draft {s}]: {txt}")
    if context_terms:
        lines.append(f"[Context terms]: {context_terms[:300]}")
    if transcription_mode == "clean":
        head = UNIVERSAL_ARBITER_PROMPT_HEAD_CLEAN
    elif transcription_mode == "verbatim_latin":
        head = UNIVERSAL_ARBITER_PROMPT_HEAD_LATIN
    else:
        head = UNIVERSAL_ARBITER_PROMPT_HEAD_V2
    return head + "\n".join(lines)


def build_qwen_arbiter_prompt(drafts_by_slot: Dict[int, str], context_terms: str = "") -> str:
    qwen_lines = [
        f"[Draft {k}]: {strip_runaway_loops_v2((drafts_by_slot.get(k) or '').strip())[:600]}"
        for k in range(1, 10)
        if (drafts_by_slot.get(k) or "").strip()
    ]
    if context_terms:
        qwen_lines.append(f"[Context terms]: {context_terms[:300]}")
    return QWEN_ARBITER_SYS_HEAD + "\n".join(qwen_lines)


def build_nemo_chunk_arbiter_prompt(drafts: Sequence[str], context_terms: str = "") -> Tuple[str, str]:
    fb = next((d for d in drafts if d), "")
    if not fb:
        return "", ""
    uniq = dedup_drafts(drafts, max_unique=5)
    if len(uniq) <= 1:
        return "", fb
    lines = [f"Candidate {k + 1}: {d}" for k, d in enumerate(uniq)]
    ctx_block = (
        f"\nVerified context terms (use exact spelling ONLY if clearly spoken): {context_terms}\n"
        if context_terms
        else "\n"
    )
    pr = (
        "Audio transcription. Listen directly to the audio and produce the single most accurate verbatim English transcript "
        "(preserve exact spoken wording without adding unvoiced articles or smoothing non-native grammar, and keep closed compounds intact). "
        "Use the unique candidate drafts below only as reference hints to resolve disagreements."
        + ctx_block
        + "\n".join(lines)
        + "\n\nOutput ONLY the single final transcript on one line."
    )
    return pr, fb


def build_nemo_lf_prompt(sc_name: str, cands_raw: Sequence[str]) -> Tuple[str, str, str]:
    """Return (prompt, guard_ref, trivial_shortcut_text)."""
    fb = next((c for c in cands_raw if c), "")
    nemo_ref = (cands_raw[1] if len(cands_raw) > 1 and cands_raw[1] else "") or fb
    guard_ref = nemo_ref if len(nemo_ref.split()) > len(fb.split()) else fb
    uniq = dedup_drafts(cands_raw, max_unique=4)
    if not uniq:
        return "", "", ""
    if len(uniq) == 1 and sc_name != "lf_120s":
        return "", guard_ref, uniq[0]
    if sc_name == "lf_120s":
        return NEMO_SOLO_PROMPT, guard_ref, ""
    clines = "\n".join(f"Candidate {k + 1}: {d}" for k, d in enumerate(uniq))
    pr = (
        "Audio transcription. Listen carefully to the continuous audio and produce the single most accurate verbatim "
        "English transcript (preserving exact spoken words, non-native grammar without adding unvoiced articles, "
        "spoken repetitions, and proper compound/brand spellings). "
        "Use the candidate transcripts below only as reference hints and resolve all disagreements by listening directly to the audio.\n"
        + clines
        + "\n\nOutput ONLY the single final transcript on one line."
    )
    return pr, guard_ref, ""


def norm_stitch_overlap_pair(left_text: str, right_text: str, max_window: int = 18) -> str:
    lw = norm_en(left_text).split()
    rw = norm_en(right_text).split()
    if not lw:
        return " ".join(rw)
    if not rw:
        return " ".join(lw)
    if len(rw[0]) >= 2 and len(lw[-1]) > len(rw[0]) and lw[-1].endswith(rw[0]):
        return " ".join(lw + rw[1:]).strip()
    if len(lw[-1]) >= 2 and len(rw[0]) > len(lw[-1]) and rw[0].startswith(lw[-1]):
        return " ".join(lw[:-1] + rw).strip()

    tail_start = max(0, len(lw) - max_window)
    A = lw[tail_start:]
    B = rw[: min(len(rw), max_window)]
    m, n = len(A), len(B)

    NEG = -1e9
    dp = np.full((m + 1, n + 1), NEG, dtype=np.float32)
    bt = np.zeros((m + 1, n + 1), dtype=np.int8)
    for i in range(m + 1):
        dp[i, 0] = 0.0
    for j in range(1, n + 1):
        dp[0, j] = -1.35 * j
        bt[0, j] = 3

    best_eff, best_pos = 0.0, (0, 0)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            a_tok, b_tok = A[i - 1], B[j - 1]
            if a_tok == b_tok:
                match_sc = 2.4
            else:
                sim = SequenceMatcher(None, a_tok, b_tok).ratio()
                match_sc = 2.0 if sim >= 0.85 else (0.9 if sim >= 0.70 else -1.5)
            sc_diag = dp[i - 1, j - 1] + match_sc
            sc_up = dp[i - 1, j] - 1.35
            sc_left = dp[i, j - 1] - 1.35
            if sc_diag >= sc_up and sc_diag >= sc_left:
                dp[i, j], bt[i, j] = sc_diag, 1
            elif sc_up >= sc_left:
                dp[i, j], bt[i, j] = sc_up, 2
            else:
                dp[i, j], bt[i, j] = sc_left, 3
            rem_a = m - i
            if rem_a <= 3:
                eff = float(dp[i, j]) - 1.35 * rem_a
                if eff > best_eff:
                    best_eff, best_pos = eff, (i, j)

    if best_eff < 2.5:
        if A[-1] == B[0] and len(A[-1]) >= 2:
            return " ".join(lw + rw[1:]).strip()
        if len(A) >= 2 and A[-2] == B[0] and SequenceMatcher(None, A[-1], B[min(1, n - 1)]).ratio() >= 0.75:
            return " ".join(lw[:-1] + rw).strip()
        return " ".join(lw + rw).strip()

    path = []
    i, j = best_pos
    while i > 0 and j > 0:
        b = bt[i, j]
        if b == 1:
            path.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif b == 2:
            i -= 1
        elif b == 3:
            j -= 1
        else:
            break
    path.reverse()
    if not path or path[0][1] > 3:
        return " ".join(lw + rw).strip()

    mid_a, mid_b = path[len(path) // 2]
    return " ".join(lw[: tail_start + mid_a] + rw[mid_b:]).strip()


def norm_stitch_all(chunk_texts: Sequence[str]) -> str:
    acc = ""
    for nxt in chunk_texts:
        s = (nxt or "").strip()
        if not s:
            continue
        acc = norm_stitch_overlap_pair(acc, s) if acc else norm_en(s)
    return acc


def norm_subadd_wcn(
    hyps_fams_ws: Sequence[Tuple[str, str, float]],
    null_scale: float = 0.95,
    rho: float = 0.25,
) -> str:
    items = []
    for h, fam, w in hyps_fams_ws:
        if not h or w <= 0:
            continue
        hn = norm_en(universal_format_hygiene(strip_runaway_loops_v2(h)))
        if not hn:
            continue
        items.append((hn, hn.split(), fam, float(w)))
    if not items:
        return ""
    if len(items) == 1 or jiwer is None:
        return items[0][0]
    if len({x[0] for x in items}) == 1:
        return items[0][0]

    lens = sorted(len(x[1]) for x in items)
    med = lens[len(lens) // 2]
    filt = [
        (h, t, fam, w * (0.12 if (med >= 4 and len(t) > med * 1.65 + 6) else 1.0))
        for h, t, fam, w in items
    ]

    best_i, best_c = 0, 1e9
    for i, (hi, _, _, _) in enumerate(filt):
        c = sum(wj * min(float(jiwer.wer(hi, hj)), 1.5) for j, (hj, _, _, wj) in enumerate(filt) if i != j)
        if c < best_c - 1e-6:
            best_c, best_i = c, i

    piv_h, piv_t, piv_fam, piv_w = filt[best_i]
    n = len(piv_t)
    slots = [defaultdict(lambda: defaultdict(list)) for _ in range(2 * n + 1)]
    for i, tw in enumerate(piv_t):
        slots[2 * i + 1][tw][piv_fam].append(piv_w)
    for k in range(0, 2 * n + 1, 2):
        slots[k][EPS][piv_fam].append(piv_w)

    for j, (hj, tj, fam_j, wj) in enumerate(filt):
        if j == best_i:
            continue
        m = jiwer.process_words(piv_h, hj)
        ins_seen = set()
        for ch in m.alignments[0]:
            ct = ch.type
            if ct == "equal":
                for ri, hi in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                    if ri < n and hi < len(tj):
                        slots[2 * ri + 1][tj[hi]][fam_j].append(wj)
            elif ct == "delete":
                for ri in range(ch.ref_start_idx, ch.ref_end_idx):
                    if ri < n:
                        slots[2 * ri + 1][EPS][fam_j].append(wj)
            elif ct == "insert":
                si = 2 * min(n, ch.ref_start_idx)
                slots[si][" ".join(tj[ch.hyp_start_idx : ch.hyp_end_idx])][fam_j].append(wj)
                ins_seen.add(si)
            elif ct == "substitute":
                rs = list(range(ch.ref_start_idx, ch.ref_end_idx))
                hs = list(range(ch.hyp_start_idx, ch.hyp_end_idx))
                L = min(len(rs), len(hs))
                for ki in range(L):
                    if rs[ki] < n and hs[ki] < len(tj):
                        slots[2 * rs[ki] + 1][tj[hs[ki]]][fam_j].append(wj)
                for ki in range(L, len(rs)):
                    if rs[ki] < n:
                        slots[2 * rs[ki] + 1][EPS][fam_j].append(wj)
                if len(hs) > L:
                    si = 2 * min(n, rs[-1] + 1)
                    slots[si][" ".join(tj[hs[L] : hs[-1] + 1])][fam_j].append(wj)
                    ins_seen.add(si)
        for k in range(0, 2 * n + 1, 2):
            if k not in ins_seen:
                slots[k][EPS][fam_j].append(wj)

    out = []
    for votes in slots:
        bt, bs = EPS, -1.0
        for tok, fm in votes.items():
            sc = sum(max(ws) + rho * (sum(ws) - max(ws)) for ws in fm.values())
            eff = sc * null_scale if tok == EPS else sc
            if eff > bs:
                bs, bt = eff, tok
        if bt != EPS:
            out.append(bt)
    return " ".join(out).strip()


def _build_norm_spans(raw_text: str) -> Tuple[List[Tuple[int, int, str]], List[str]]:
    raw_toks = (raw_text or "").strip().split()
    norm_toks = norm_en(raw_text).split()
    if not raw_toks or not norm_toks:
        return [], norm_toks
    spans: List[Tuple[int, int, str]] = []
    r, a = 0, 0
    nr, na = len(raw_toks), len(norm_toks)
    while r < nr and a < na:
        matched = False
        for w in range(1, min(5, nr - r + 1)):
            piece = " ".join(raw_toks[r : r + w])
            pn = norm_en(piece).split()
            if not pn:
                if w == 1:
                    if spans:
                        ps, pe, pt = spans[-1]
                        spans[-1] = (ps, pe, pt + " " + piece)
                    r += 1
                    matched = True
                    break
                continue
            if a + len(pn) <= na and norm_toks[a : a + len(pn)] == pn:
                spans.append((a, a + len(pn), piece))
                r += w
                a += len(pn)
                matched = True
                break
        if not matched:
            resynced = False
            for dr in range(1, min(4, nr - r)):
                nxt_pn = norm_en(raw_toks[r + dr]).split()
                if not nxt_pn:
                    continue
                for da in range(1, min(10, na - a - len(nxt_pn) + 1)):
                    if norm_toks[a + da : a + da + len(nxt_pn)] == nxt_pn:
                        spans.append((a, a + da, " ".join(raw_toks[r : r + dr])))
                        r += dr
                        a += da
                        resynced = True
                        break
                if resynced:
                    break
            if not resynced:
                step_a = max(1, len(norm_en(raw_toks[r]).split()))
                spans.append((a, min(na, a + step_a), raw_toks[r]))
                r += 1
                a = min(na, a + step_a)
    return spans, norm_toks


def _build_surface_lexicon(cased_pool: Sequence[Tuple[str, float]]) -> Dict[str, str]:
    counts: Dict[str, Counter] = {}
    for txt, wt in cased_pool:
        if not txt or wt <= 0:
            continue
        toks = txt.split()
        for idx, rw in enumerate(toks):
            core = rw.strip(".,!?;:\"'()[]")
            if not core:
                continue
            nw = norm_en(core)
            if not nw or " " in nw:
                continue
            is_sent_start = idx == 0 or toks[idx - 1][-1:] in ".?!"
            bonus = 1.0
            if any(c.isupper() for c in core[1:]):
                bonus = 2.2
            elif core[0].isupper() and not is_sent_start:
                bonus = 1.6
            elif core[0].isupper() and is_sent_start and nw != "i":
                bonus = 0.55
            if nw not in counts:
                counts[nw] = Counter()
            counts[nw][core] += wt * bonus
    return {nw: cnt.most_common(1)[0][0] for nw, cnt in counts.items()}


def restore_case_hygiene(txt: str) -> str:
    txt = universal_format_hygiene(txt)
    if not txt:
        return ""
    txt = re.sub(
        r"\b([A-Za-z]{2,})\s+s\b(?!\s+[a-z]\b)",
        lambda m: m.group(0) if m.group(1).lower() in _POSS_REATTACH_SKIP else f"{m.group(1)}'s",
        txt,
    )
    txt = re.sub(r"\bi\b", "I", txt)
    txt = re.sub(r"\bi('(m|ve|ll|d))\b", r"I\1", txt)
    txt = txt[0].upper() + txt[1:]
    txt = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), txt)
    if len(txt.split()) >= 4 and txt[-1] not in ".!?\"'":
        txt += "."
    return txt


def project_norm_to_cased(norm_text: str, cased_pool: Sequence[Tuple[str, float]]) -> str:
    norm_text = norm_en(norm_text)
    if not norm_text:
        return ""
    lex = _build_surface_lexicon(cased_pool)

    def _safe_lex_fallback() -> str:
        ws = norm_text.split()
        out_fb = [lex.get(w, w) for w in ws]
        cand = restore_case_hygiene(" ".join(out_fb))
        return cand if norm_en(cand) == norm_text else restore_case_hygiene(norm_text)

    if jiwer is None:
        return _safe_lex_fallback()

    tgt = norm_text.split()
    best_anc, best_key = "", (-1, -1e9)
    for txt, wt in cased_pool:
        hc = universal_format_hygiene(strip_runaway_loops_v2(txt or ""))
        if not hc or wt <= 0:
            continue
        hn = norm_en(hc)
        if not hn:
            continue
        hlen = len(hn.split())
        if len(tgt) >= 12 and (hlen > len(tgt) * 1.35 + 15 or hlen < len(tgt) * 0.65 - 15):
            continue
        has_case = any(c.isupper() for c in hc)
        has_punct = any(c in ".,?!" for c in hc)
        has_mid_punct = any(c in ",;:?!" for c in hc) or ("." in hc[:-1])
        werr = min(float(jiwer.wer(norm_text, hn)), 1.0)
        if has_case and has_mid_punct and werr <= 0.30:
            tier = 3
        elif has_case and has_punct and werr <= 0.30:
            tier = 2
        elif has_case and werr <= 0.30:
            tier = 1
        else:
            tier = 0
        sc = float(wt) * (1.0 - 0.85 * werr)
        key = (tier, sc)
        if key > best_key:
            best_key, best_anc = key, hc
    if not best_anc:
        return _safe_lex_fallback()

    spans, anc_norm = _build_norm_spans(best_anc)
    anc_norm_str = " ".join(anc_norm)
    if not anc_norm_str:
        return _safe_lex_fallback()
    if anc_norm_str == norm_text:
        cand = restore_case_hygiene(best_anc)
        return cand if norm_en(cand) == norm_text else _safe_lex_fallback()

    idx_to_span = {}
    for sp in spans:
        if sp[1] > sp[0] and norm_en(sp[2]).split() == anc_norm[sp[0] : sp[1]]:
            for k in range(sp[0], sp[1]):
                idx_to_span[k] = sp

    m = jiwer.process_words(anc_norm_str, norm_text)
    out: List[str] = []
    emitted_spans = set()
    for ch in m.alignments[0]:
        ct = ch.type
        if ct == "equal":
            ri, hi = ch.ref_start_idx, ch.hyp_start_idx
            while ri < ch.ref_end_idx:
                sp = idx_to_span.get(ri)
                if sp is not None and sp[0] == ri and sp[1] <= ch.ref_end_idx and sp not in emitted_spans:
                    out.append(sp[2])
                    emitted_spans.add(sp)
                    step = sp[1] - ri
                    ri += step
                    hi += step
                else:
                    w = tgt[hi]
                    out.append(lex.get(w, w))
                    ri += 1
                    hi += 1
        elif ct == "substitute":
            trail_p = ""
            end_sp = idx_to_span.get(ch.ref_end_idx - 1)
            if end_sp is not None:
                mp = re.search(r"([.,!?;:]+)$", end_sp[2])
                if mp:
                    trail_p = mp.group(1)
            start_sp = idx_to_span.get(ch.ref_start_idx)
            prev_sp = idx_to_span.get(ch.ref_start_idx - 1)
            lead_cap = bool(
                start_sp
                and start_sp[2][:1].isupper()
                and (ch.ref_start_idx == 0 or (prev_sp is not None and prev_sp[2][-1:] in ".?!"))
            )
            sub_ws = [lex.get(tgt[hi], tgt[hi]) for hi in range(ch.hyp_start_idx, ch.hyp_end_idx)]
            if sub_ws:
                if lead_cap and sub_ws[0][:1].islower():
                    sub_ws[0] = sub_ws[0][0].upper() + sub_ws[0][1:]
                if trail_p and sub_ws[-1][-1:] not in ".,!?;:":
                    sub_ws[-1] += trail_p
                out.extend(sub_ws)
        elif ct == "insert":
            for hi in range(ch.hyp_start_idx, ch.hyp_end_idx):
                out.append(lex.get(tgt[hi], tgt[hi]))
    res = restore_case_hygiene(" ".join(out))
    if norm_en(res) != norm_text:
        return _safe_lex_fallback()
    return res


def stitch_all_chunks(texts: Sequence[str]) -> str:
    non_empty = [(t or "").strip() for t in texts if (t or "").strip()]
    if not non_empty:
        return ""
    if len(non_empty) == 1:
        return restore_case_hygiene(non_empty[0])
    stitched_norm = norm_stitch_all(non_empty)
    return project_norm_to_cased(stitched_norm, [(" ".join(non_empty), 1.0)])


def fuse_mcmbr_outputs(greedy: str, samples: Sequence[str]) -> Tuple[str, str]:
    samps = [s for s in samples if s]
    if not samps:
        return greedy, greedy
    cands = ([(greedy, "g", 1.8)] if greedy else []) + [(s, f"s{i}", 1.0) for i, s in enumerate(samps)]
    fused_norm = norm_subadd_wcn(cands, null_scale=0.98, rho=1.0)
    cased_anchor = greedy or samps[0]
    fused_cased = project_norm_to_cased(fused_norm, [(cased_anchor, 2.0)] + [(s, 1.0) for s in samps[:3]])
    return cased_anchor, fused_cased


def fuse_english_chunk(
    sres: Sequence[Tuple[StreamSpec, str]],
    pw_wer: float,
    pro_cased: str,
    pro_mc: str,
    sec_cased: str,
    sec_mc: str,
    tri_txt: str,
    is_longform_call: bool,
    prompt_style: str = "verbatim",
) -> str:
    """Exact production Odesa-1 Pro adaptive WCN-ROVER + cased surface projection."""
    severe_noise = pw_wer >= 0.40
    if not is_longform_call:
        lo_pw, hi_pw = 0.10, 0.26
        alpha = max(0.0, min(1.0, (hi_pw - pw_wer) / max(hi_pw - lo_pw, 1e-6)))
        ew_p = 2.80 + (5.80 - 2.80) * alpha
        ew_q = 1.20 + (1.80 - 1.20) * alpha
        ew_t = 1.20 + (1.40 - 1.20) * alpha
        s_mul = 1.0 - (1.0 - 0.05) * alpha
    else:
        ew_p = 3.80 * (0.72 if severe_noise else 1.0)
        ew_q = 1.60
        ew_t = 2.60
        s_mul = 1.0

    hyps_fams_ws: List[Tuple[str, str, float]] = []
    cased_pool: List[Tuple[str, float]] = []
    if pro_mc:
        hyps_fams_ws.append((pro_mc, "gemma_arb", ew_p))
        cased_pool.append((pro_cased or pro_mc, ew_p))
    if sec_mc:
        hyps_fams_ws.append((sec_mc, "qwen_arb", ew_q))
        cased_pool.append((sec_cased or sec_mc, ew_q))
    if tri_txt:
        hyps_fams_ws.append((tri_txt, "nemo_arb", ew_t))
        cased_pool.append((tri_txt, ew_t))

    for s, t in sres:
        if not t:
            continue
        w = s.weight
        nm = s.name.lower()
        if prompt_style == "clean":
            if "whisper" in nm or "canary" in nm or "musci" in nm or "mini" in nm:
                w *= 1.35
            elif "ctc" in nm:
                w *= 0.65
        if severe_noise and "ctc" in nm:
            w *= 1.35
        sm = (0.55 + 0.45 * s_mul) if s.family == "nemo" else s_mul
        hyps_fams_ws.append((t, s.family, w * sm))
        cased_pool.append((t, w))

    ns_eff = 0.92 if is_longform_call else 1.00
    fused_norm = norm_subadd_wcn(hyps_fams_ws, null_scale=ns_eff, rho=0.25)
    final_chunk = project_norm_to_cased(fused_norm, cased_pool)
    if prompt_style == "clean":
        final_chunk = clean_non_verbatim_text(final_chunk)
    return final_chunk


def fuse_longform_multiscale(
    p1_stream_dicts: Sequence[Dict[str, str]],
    p1_pro_cased: Sequence[str],
    p1_pro_mc: Sequence[str],
    p1_sec_mc: Sequence[str],
    p1_nemo_arb: Sequence[str],
    p1_chunk_fused: Sequence[str],
    by_scale: Dict[str, List[Tuple[int, str]]],
) -> str:
    """Exact production Step 2C multi-scale NORM-space WCN fusion + cased projection."""
    st_streams: Dict[str, str] = {}
    raw_cased_streams: List[str] = [" ".join(t for t in p1_pro_cased if t)]
    for s in ENGLISH_STREAMS:
        st_streams[s.name] = norm_stitch_all([d.get(s.name, "") for d in p1_stream_dicts if d.get(s.name, "")])
        raw_cased_streams.append(" ".join(d.get(s.name, "") for d in p1_stream_dicts if d.get(s.name, "")))

    st_pro_mc = norm_stitch_all([t for t in p1_pro_mc if t])
    st_sec_mc = norm_stitch_all([t for t in p1_sec_mc if t])
    st_nemo_arb = norm_stitch_all([t for t in p1_nemo_arb if t])
    st_p1_dual = norm_stitch_all([t for t in p1_chunk_fused if t])

    def _assemble_scale(sc_name: str) -> Tuple[str, str]:
        items = sorted(by_scale.get(sc_name, []), key=lambda x: x[0])
        win_texts = [t for _, t in items if t]
        if not win_texts:
            return "", ""
        stitched_norm = norm_stitch_all(win_texts)
        cased_full = project_norm_to_cased(stitched_norm, [(" ".join(win_texts), 1.0)])
        return cased_full, stitched_norm

    lf_80a_c, lf_80a = _assemble_scale("lf_80a")
    lf_80b_c, lf_80b = _assemble_scale("lf_80b")
    lf_120a_c, lf_120a = _assemble_scale("lf_120a")
    lf_120s_c, lf_120s = _assemble_scale("lf_120s")

    all_hyps_full: List[Tuple[str, str, float]] = [
        (st_p1_dual, "gemma_arb", 5.5),
        (st_pro_mc, "gemma_arb", 1.5),
    ]
    if st_nemo_arb:
        all_hyps_full.append((st_nemo_arb, "nemo_arb", 1.5))
    if st_sec_mc:
        all_hyps_full.append((st_sec_mc, "qwen_arb", 2.4))
    if lf_80a:
        all_hyps_full.append((lf_80a, "nemo_lf", 4.6))
    if lf_80b:
        all_hyps_full.append((lf_80b, "nemo_lf", 4.6))
    if lf_120a:
        all_hyps_full.append((lf_120a, "nemo_lf", 4.6))
    if lf_120s:
        all_hyps_full.append((lf_120s, "nemo_lf_solo", 3.4))
    for s in ENGLISH_STREAMS:
        if st_streams.get(s.name):
            w = 2.0 if s.family == "nemo" else s.weight * 0.70
            all_hyps_full.append((st_streams[s.name], s.family, w))

    fused_norm = norm_subadd_wcn(all_hyps_full, null_scale=1.00, rho=0.45)
    cased_pool_lf = [
        (lf_120s_c, 4.5),
        (lf_120a_c, 4.4),
        (lf_80a_c, 4.2),
        (lf_80b_c, 4.0),
        (stitch_all_chunks([t for t in p1_chunk_fused if t]), 4.4),
    ] + [(rc, 1.5) for rc in raw_cased_streams if rc]
    return project_norm_to_cased(fused_norm, cased_pool_lf)


# ── Multilingual metadata, prompts, WCN & stitching ──────────────────────────
@dataclass(frozen=True)
class LangSpec:
    code: str
    name: str
    script: str
    metric: str
    whisper_code: str
    parakeet_v3: bool
    canary_v2: bool


LANG_SPECS: Dict[str, LangSpec] = {
    "en": LangSpec("en", "English", "latin", "wer", "en", True, True),
    "es": LangSpec("es", "Spanish", "latin", "wer", "es", True, True),
    "fr": LangSpec("fr", "French", "latin", "wer", "fr", True, True),
    "de": LangSpec("de", "German", "latin", "wer", "de", True, True),
    "it": LangSpec("it", "Italian", "latin", "wer", "it", True, True),
    "pt": LangSpec("pt", "Portuguese", "latin", "wer", "pt", True, True),
    "nl": LangSpec("nl", "Dutch", "latin", "wer", "nl", True, True),
    "pl": LangSpec("pl", "Polish", "latin", "wer", "pl", True, True),
    "ru": LangSpec("ru", "Russian", "cyrillic", "wer", "ru", True, True),
    "zh": LangSpec("zh", "Chinese", "cjk", "cer", "zh", False, False),
    "ja": LangSpec("ja", "Japanese", "cjk", "cer", "ja", False, False),
    "ko": LangSpec("ko", "Korean", "hangul", "wer", "ko", False, False),
    "ar": LangSpec("ar", "Arabic", "arabic", "wer", "ar", False, False),
    "hi": LangSpec("hi", "Hindi", "devanagari", "wer", "hi", False, False),
    "tr": LangSpec("tr", "Turkish", "latin", "wer", "tr", False, False),
    "vi": LangSpec("vi", "Vietnamese", "latin", "wer", "vi", False, False),
    "bg": LangSpec("bg", "Bulgarian", "cyrillic", "wer", "bg", True, True),
    "hr": LangSpec("hr", "Croatian", "latin", "wer", "hr", True, True),
    "cs": LangSpec("cs", "Czech", "latin", "wer", "cs", True, True),
    "da": LangSpec("da", "Danish", "latin", "wer", "da", True, True),
    "et": LangSpec("et", "Estonian", "latin", "wer", "et", True, True),
    "fi": LangSpec("fi", "Finnish", "latin", "wer", "fi", True, True),
    "el": LangSpec("el", "Greek", "greek", "wer", "el", True, True),
    "hu": LangSpec("hu", "Hungarian", "latin", "wer", "hu", True, True),
    "lv": LangSpec("lv", "Latvian", "latin", "wer", "lv", True, True),
    "lt": LangSpec("lt", "Lithuanian", "latin", "wer", "lt", True, True),
    "mt": LangSpec("mt", "Maltese", "latin", "wer", "mt", True, True),
    "ro": LangSpec("ro", "Romanian", "latin", "wer", "ro", True, True),
    "sk": LangSpec("sk", "Slovak", "latin", "wer", "sk", True, True),
    "sl": LangSpec("sl", "Slovenian", "latin", "wer", "sl", True, True),
    "sv": LangSpec("sv", "Swedish", "latin", "wer", "sv", True, True),
    "uk": LangSpec("uk", "Ukrainian", "cyrillic", "wer", "uk", True, True),
    "yue": LangSpec("yue", "Cantonese", "cjk", "cer", "yue", False, False),
    "id": LangSpec("id", "Indonesian", "latin", "wer", "id", False, False),
    "th": LangSpec("th", "Thai", "thai", "cer", "th", False, False),
    "ms": LangSpec("ms", "Malay", "latin", "wer", "ms", False, False),
}

QWEN3_NATIVE_LANGS = frozenset({
    "es", "fr", "de", "it", "pt", "nl", "pl", "ru",
    "zh", "yue", "ja", "ko", "ar", "hi", "tr", "vi", "id", "th", "ms",
    "cs", "da", "fi", "ro", "sv", "uk", "en",
})
WHISPER_SKIP_LANGS = frozenset({"mt", "ja"})
CER_LANGS = frozenset(k for k, v in LANG_SPECS.items() if v.metric == "cer")
_AR_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_AR_ALEF_RE = re.compile(r"[أإآٱ]")


def canonical_lang(lang: str) -> str:
    raw = (lang or "").strip().lower().replace("_", "-")
    if not raw:
        return "en"
    if raw in LANG_SPECS:
        return raw
    base = raw.split("-", 1)[0]
    return base if base in LANG_SPECS else raw


def get_lang_spec(lang: str) -> LangSpec:
    c = canonical_lang(lang)
    return LANG_SPECS.get(c, LangSpec(c, c, "latin", "wer", c, False, False))


def stream_is_native_for_lang(stream_name: str, lang: str) -> bool:
    c = canonical_lang(lang)
    s = (stream_name or "").strip().lower()
    spec = get_lang_spec(c)
    if "qwen" in s or "mini" in s or "oruk" in s:
        return c in QWEN3_NATIVE_LANGS
    if "parakeet" in s:
        return spec.parakeet_v3
    if "canary" in s:
        return spec.canary_v2
    if "whisper" in s:
        return c not in WHISPER_SKIP_LANGS
    return True


def build_multi_arbiter_prompt(lang_code: str, drafts: Sequence[str]) -> str:
    spec = get_lang_spec(lang_code)
    lang_instr = (
        f"Target language: {spec.name} ({lang_code}). Preserve exact native script, accents/diacritics, "
        "proper nouns, and verbatim spoken words."
    )
    clean_drafts = [strip_runaway_loops_v2(d.strip())[:800] for d in drafts if d and d.strip()]
    if clean_drafts:
        dlines = [f"[Draft {i + 1}]: {d}" for i, d in enumerate(clean_drafts)]
        return (
            f"Listen directly to the audio and produce the single most accurate verbatim transcript. {lang_instr} "
            "Use the ASR draft candidates below only as hints to resolve errors, trusting the audio whenever drafts disagree. "
            "Output ONLY the final transcript on one line with no explanation.\n\n"
            + "\n".join(dlines)
        )
    return (
        f"Listen directly to the audio and produce the single most accurate verbatim transcript. {lang_instr} "
        "Output ONLY the final transcript on one line."
    )


def _is_char_script(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x309F
        or 0x30A0 <= cp <= 0x30FF
        or 0xFF66 <= cp <= 0xFF9F
        or 0x0E00 <= cp <= 0x0E7F
        or 0x0E80 <= cp <= 0x0EFF
        or 0x1780 <= cp <= 0x17FF
    )


def _is_punct_or_symbol(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat.startswith(("P", "S", "C"))


def _strip_punct_keep_combining(s: str) -> str:
    out: List[str] = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat.startswith(("L", "N", "M")):
            out.append(ch)
        elif ch in ("'", "\u2019", "-") and out and out[-1] != " ":
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def norm_multi(text: str, lang: str = "auto") -> str:
    c = canonical_lang(lang)
    if c == "en":
        return norm_en(text)
    s = clean_llm_transcript(text or "")
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    if c == "zh" and _T2S is not None:
        s = _T2S.convert(s)
    if c == "ar":
        s = _AR_DIACRITICS_RE.sub("", s)
        s = _AR_ALEF_RE.sub("ا", s).replace("ى", "ي")
    if c == "tr":
        s = s.replace("\u0130", "i").replace("I", "\u0131")
    s = s.lower()
    s = re.sub(r"[\[\(<][^\]\)>]{1,24}[\]\)>]", " ", s)
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201b", "'").replace("\u02bc", "'").replace("-", " ")
    s = _strip_punct_keep_combining(s)
    s = re.sub(r"(?:^|\s)'+|'+(?:\s|$)", " ", s)
    s = s.replace("'", " ") if c in ("fr", "it", "ca") else s.replace("'", "")
    return re.sub(r"\s+", " ", s).strip()


def tokenize_multi(text: str, lang: str = "auto") -> List[str]:
    normed = norm_multi(text, lang)
    if not normed:
        return []
    c = canonical_lang(lang)
    if c == "en":
        return normed.split()
    toks: List[str] = []
    buf: List[str] = []

    def _flush() -> None:
        if buf:
            toks.append("".join(buf))
            buf.clear()

    for ch in normed:
        if ch.isspace():
            _flush()
        elif _is_char_script(ch):
            _flush()
            if unicodedata.category(ch) == "Mn" and toks and _is_char_script(toks[-1][0]):
                toks[-1] += ch
            else:
                toks.append(ch)
        else:
            buf.append(ch)
    _flush()
    return toks


def detokenize_multi(tokens: Sequence[str], lang: str = "auto") -> str:
    if not tokens:
        return ""
    c = canonical_lang(lang)
    if c == "en" or (c not in CER_LANGS and not any(_is_char_script(t[0]) for t in tokens if t)):
        return " ".join(tokens)
    parts: List[str] = []
    prev_char_script = False
    for t in tokens:
        if not t:
            continue
        cur_char_script = _is_char_script(t[0])
        if parts:
            if not (prev_char_script and cur_char_script):
                if (prev_char_script or cur_char_script) and c in ("zh", "yue", "ja"):
                    pass
                else:
                    parts.append(" ")
        parts.append(t)
        prev_char_script = cur_char_script
    return "".join(parts)


def wcn_fuse_multi(
    hyps_fams_ws: Sequence[Tuple[str, str, float]],
    lang: str = "auto",
    null_scale: float = 0.95,
    rho: float = 0.25,
) -> Tuple[List[str], str]:
    c = canonical_lang(lang)
    if c == "en":
        fused = norm_subadd_wcn(hyps_fams_ws, null_scale=null_scale, rho=rho)
        return (fused.split() if fused else []), fused
    items: List[Tuple[List[str], str, float]] = []
    for h, fam, w in hyps_fams_ws:
        if w <= 0:
            continue
        toks = tokenize_multi(h, c)
        if toks:
            items.append((toks, fam, float(w)))
    if not items:
        return [], ""
    if len(items) == 1:
        return items[0][0], detokenize_multi(items[0][0], c)

    best_bi, best_sc = 0, -1e9
    for i, (ti, _, wi) in enumerate(items):
        sc = wi * 0.25 + sum(
            wj * SequenceMatcher(None, ti, tj, autojunk=False).ratio()
            for j, (tj, _, wj) in enumerate(items)
            if i != j
        )
        if sc > best_sc:
            best_sc, best_bi = sc, i

    bb = items[best_bi][0]
    n = len(bb)
    slots: List[Dict[str, Dict[str, List[float]]]] = [
        defaultdict(lambda: defaultdict(list)) for _ in range(2 * n + 1)
    ]
    for tj, fam_j, wj in items:
        sm = SequenceMatcher(None, bb, tj, autojunk=False)
        ins_seen = set()
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    slots[2 * (i1 + k) + 1][tj[j1 + k]][fam_j].append(wj)
            elif tag == "delete":
                for k in range(i1, i2):
                    slots[2 * k + 1][EPS][fam_j].append(wj)
            elif tag == "insert":
                si = 2 * i1
                slots[si]["\x1f".join(tj[j1:j2])][fam_j].append(wj)
                ins_seen.add(si)
            elif tag == "replace":
                rlen, hlen = i2 - i1, j2 - j1
                L = min(rlen, hlen)
                for k in range(L):
                    slots[2 * (i1 + k) + 1][tj[j1 + k]][fam_j].append(wj)
                for k in range(L, rlen):
                    slots[2 * (i1 + k) + 1][EPS][fam_j].append(wj)
                if hlen > L:
                    si = 2 * min(n, i2)
                    slots[si]["\x1f".join(tj[j1 + L : j2])][fam_j].append(wj)
                    ins_seen.add(si)
        for k in range(0, 2 * n + 1, 2):
            if k not in ins_seen:
                slots[k][EPS][fam_j].append(wj)

    out_toks: List[str] = []
    for votes in slots:
        bt, bs = EPS, -1.0
        for tok, fm in votes.items():
            sc = sum(max(ws) + rho * (sum(ws) - max(ws)) for ws in fm.values())
            eff = sc * null_scale if tok == EPS else sc
            if eff > bs:
                bs, bt = eff, tok
        if bt != EPS:
            out_toks.extend(bt.split("\x1f") if "\x1f" in bt else [bt])
    return out_toks, detokenize_multi(out_toks, c)


def project_multi_to_surface(
    fused_tokens: Sequence[str],
    cased_pool: Sequence[Tuple[str, float]],
    lang: str = "auto",
) -> str:
    c = canonical_lang(lang)
    if c == "en":
        return project_norm_to_cased(" ".join(fused_tokens), cased_pool)
    if not fused_tokens:
        return ""
    best_anc, best_sc = "", -1e9
    for raw_txt, wt in cased_pool:
        hc = clean_llm_transcript(raw_txt or "")
        if not hc or wt <= 0:
            continue
        htoks = tokenize_multi(hc, c)
        if not htoks:
            continue
        sim = SequenceMatcher(None, fused_tokens, htoks, autojunk=False).ratio()
        has_punct = any(unicodedata.category(ch).startswith("P") for ch in hc)
        sc = float(wt) * (0.2 + 0.8 * sim) * (1.12 if has_punct else 1.0)
        if sc > best_sc:
            best_sc, best_anc = sc, hc
    if not best_anc:
        return detokenize_multi(fused_tokens, c)
    if tokenize_multi(best_anc, c) == list(fused_tokens):
        return best_anc
    if c in CER_LANGS:
        return detokenize_multi(fused_tokens, c)

    lex: Dict[str, Counter] = defaultdict(Counter)
    for raw_txt, wt in cased_pool:
        if not raw_txt or wt <= 0:
            continue
        for w in raw_txt.split():
            core = w.strip(".,!?;:\"'()[]¿¡«»„“”")
            if not core:
                continue
            nt = tokenize_multi(core, c)
            if len(nt) == 1:
                lex[nt[0]][core] += wt * (1.5 if any(ch.isupper() for ch in core) else 1.0)
    best_surf = {k: cnt.most_common(1)[0][0] for k, cnt in lex.items()}

    flat_keys, flat_raw = [], []
    for rw in best_anc.split():
        nt = tokenize_multi(rw, c)
        if len(nt) == 1:
            flat_keys.append(nt[0])
            flat_raw.append(rw)
        else:
            for t in nt:
                flat_keys.append(t)
                flat_raw.append(best_surf.get(t, t))

    sm = SequenceMatcher(None, flat_keys, list(fused_tokens), autojunk=False)
    out_words: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out_words.extend(flat_raw[i1:i2])
        elif tag == "replace":
            rlen, hlen = i2 - i1, j2 - j1
            for k in range(hlen):
                tok = fused_tokens[j1 + k]
                surf = best_surf.get(tok, tok)
                if k == hlen - 1 and rlen > 0:
                    m = re.search(r"([.,!?;:]+)$", flat_raw[i2 - 1])
                    if m and not surf.endswith(m.group(1)):
                        surf += m.group(1)
                out_words.append(surf)
        elif tag == "insert":
            for k in range(j1, j2):
                out_words.append(best_surf.get(fused_tokens[k], fused_tokens[k]))
    cand = " ".join(out_words).strip()
    return cand if (cand and tokenize_multi(cand, c) == list(fused_tokens)) else " ".join(best_surf.get(t, t) for t in fused_tokens)


def stitch_multilingual_chunks(chunk_texts: Sequence[str], lang_code: str) -> str:
    parts = [t.strip() for t in chunk_texts if t and t.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    is_cjk_join = canonical_lang(lang_code) in ("zh", "yue", "ja")
    merged = parts[0]
    for nxt in parts[1:]:
        if is_cjk_join:
            m_toks = tokenize_multi(merged, lang_code)
            n_toks = tokenize_multi(nxt, lang_code)
            drop_k = 0
            for k in range(min(18, len(m_toks), len(n_toks)), 1, -1):
                if m_toks[-k:] == n_toks[:k]:
                    drop_k = k
                    break
            if drop_k > 0:
                matched, idx = 0, 0
                while idx < len(nxt) and matched < drop_k:
                    t_ch = tokenize_multi(nxt[idx], lang_code)
                    idx += 1
                    if t_ch:
                        matched += len(t_ch)
                rem = nxt[idx:].lstrip(" ，,。.;:：")
                merged = (merged + rem) if rem else merged
            else:
                merged = merged + nxt
        else:
            m_words = merged.split()
            n_words = nxt.split()
            m_norm = ["".join(tokenize_multi(w, lang_code)) for w in m_words]
            n_norm = ["".join(tokenize_multi(w, lang_code)) for w in n_words]
            drop_k = 0
            for k in range(min(14, len(m_norm), len(n_norm)), 0, -1):
                a, b = m_norm[-k:], n_norm[:k]
                if a == b or (k >= 3 and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.85):
                    drop_k = k
                    break
            rem_words = n_words[drop_k:]
            if rem_words:
                merged = merged + " " + " ".join(rem_words)
    return merged.strip()
