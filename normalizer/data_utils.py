import os
import re

import num2words
from datasets import Audio, IterableDataset, load_dataset
from huggingface_hub import snapshot_download
from normalizer import (
    ArmenianTextNormalizer,
    UrduTextNormalizer,
    BasicMultilingualTextNormalizer,
    EnglishTextNormalizer,
)

from .chinese_normalizer import ChineseTextNormalizer
from .korean_normalizer import KoreanTextNormalizer
from .eval_utils import (
    merge_chunked_manifest,
    normalize_compound_pairs,
    read_manifest,
    write_manifest,
)


def is_target_text_in_range(ref):
    if ref.strip() == "ignore time segment in scoring":
        return False
    else:
        return ref.strip() != ""


# Language-specific filler words / hesitations, removed when the matching
# lang= is passed to the multilingual normalizer. Multi-word entries are
# supported (matched on whitespace boundaries). Currently empty
FILLER_WORDS = {}


class MultilingualNormalizer(BasicMultilingualTextNormalizer):
    """BasicMultilingualTextNormalizer with optional number normalization.

    Call with just text for standard normalization (backward-compatible).
    Pass lang= to also convert digits to words via num2words and remove
    language-specific filler words (see FILLER_WORDS).
    """

    def __init__(self, remove_diacritics: bool = True):
        super().__init__(remove_diacritics)
        self._language_normalizers = {
            "hy": ArmenianTextNormalizer(),
            "zh": ChineseTextNormalizer(),
            "ko": KoreanTextNormalizer(),
            "ur": UrduTextNormalizer(),
        }
        # Pre-compile filler patterns. Each filler word is passed through the
        # base normalization itself, so the pattern matches the normalized
        # text exactly (base normalization may strip punctuation such as "…"
        # or combining marks). Longest-first so that multi-word and longer
        # variants match before their prefixes. Matched on whitespace
        # boundaries ((?<!\S) / (?!\S)) rather than \b, which is unreliable
        # next to combining marks.
        self._filler_patterns = {}
        base_normalize = super().__call__
        for lang, words in FILLER_WORDS.items():
            normalized_words = {base_normalize(w) for w in words}
            normalized_words.discard("")
            self._filler_patterns[lang] = re.compile(
                r"(?<!\S)(?:"
                + "|".join(re.escape(w) for w in sorted(normalized_words, key=len, reverse=True))
                + r")(?!\S)"
            )

    def _remove_fillers(self, text, lang):
        pattern = self._filler_patterns.get(lang)
        if pattern is None:
            return text
        text = pattern.sub("", text)
        return re.sub(r"\s+", " ", text).strip()

    def _normalize_numbers(self, text, lang):
        # Join space-separated thousand groups (e.g. "10 000" -> "10000")
        text = re.sub(r"(\d)\s+(\d{3})\b", r"\1\2", text)

        # Convert remaining digit sequences to words
        def _replace(m):
            try:
                return num2words.num2words(int(m.group()), lang=lang)
            except Exception:
                return m.group()

        return re.sub(r"\d+", _replace, text)

    @staticmethod
    def _normalize_vi_numbers(text):
        # Vietnamese conventions, applied before punctuation is stripped: "." groups thousands
        # ("10.000"), "," is the decimal separator ("3,5" -> "3 phẩy 5", leading zeros read as
        # "không"), and "%" is read "phần trăm". Otherwise "3,5%" would become "ba năm" and
        # "1.234.567" would be split into three numbers. Same rule as the Open TTS Leaderboard
        # normalizer (huggingface/open-tts-leaderboard#35).
        text = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", text)

        def _decimal(m):
            frac = m.group(2)
            zeros = len(frac) - len(frac.lstrip("0"))
            return " ".join(
                [m.group(1), "phẩy"] + ["không"] * zeros + ([frac[zeros:]] if frac[zeros:] else [])
            )

        text = re.sub(r"(\d+),(\d+)", _decimal, text)
        return text.replace("%", " phần trăm")

    # Vietnamese has two accepted tone-mark placements for open syllables ending in
    # "oa", "oe", "uy": traditional "hóa", "khỏe", "thủy" and modern "hoá", "khoẻ", "thuỷ".
    # References and models mix both, so the modern form is mapped to the traditional
    # one. Only open syllables are touched ("hoán", "khuyết" keep their marks), and
    # "qu" + "y" is left alone ("quý" is written the same in both styles).
    _VI_TONE_MOVES = [
        ("o", "àáảãạ", "òóỏõọ", "a"),
        ("o", "èéẻẽẹ", "òóỏõọ", "e"),
        ("u", "ỳýỷỹỵ", "ùúủũụ", "y"),
    ]
    _VI_TONE_PATTERNS = [
        (re.compile(r"(?<!q)" + first + "([" + marked + "])(?!\\w)"), dict(zip(marked, moved)), second)
        for first, marked, moved, second in _VI_TONE_MOVES
    ]

    @classmethod
    def _normalize_vi_tone_placement(cls, text):
        for pattern, moved, second in cls._VI_TONE_PATTERNS:
            text = pattern.sub(lambda m: moved[m.group(1)] + second, text)
        return text

    def __call__(self, s, lang=None):
        language_normalizer = self._language_normalizers.get(lang)
        if language_normalizer is not None:
            return language_normalizer(s)

        if lang == "vi":
            s = self._normalize_vi_numbers(s)
        s = super().__call__(s)
        if lang == "vi":
            s = self._normalize_vi_tone_placement(s)
        if lang is not None:
            s = self._remove_fillers(s, lang)
            s = self._normalize_numbers(s, lang)
        return s


def get_text(sample):
    if "text" in sample:
        return sample["text"]
    elif "sentence" in sample:
        return sample["sentence"]
    elif "normalized_text" in sample:
        return sample["normalized_text"]
    elif "transcript" in sample:
        return sample["transcript"]
    elif "transcription" in sample:
        return sample["transcription"]
    else:
        raise ValueError(
            f"Expected transcript column of either 'text', 'sentence', 'normalized_text' or 'transcript'. Got sample of "
            ".join{sample.keys()}. Ensure a text column name is present in the dataset."
        )


normalizer = EnglishTextNormalizer()

ml_normalizer = MultilingualNormalizer(remove_diacritics=False)


def normalize(batch):
    batch["original_text"] = get_text(batch)
    batch["norm_text"] = normalizer(batch["original_text"])
    return batch


# Chunked datasets provide one reference transcript per parent session instead of
# one per chunk. Maps the chunked dataset repo to the repo holding the transcripts.
CHUNKED_DATASETS = {
    "artificialanalysis/earnings22-cleaned-aa-chunked": {
        "parent_dataset_path": "ArtificialAnalysis/Earnings22-Cleaned-AA",
        "audio_dir": "audio",
    },
}

# Carried into the results manifest so chunks can be reassembled at scoring time.
CHUNK_METADATA_KEYS = ["parent_id", "chunk_index"]


def is_chunked_dataset(dataset_path):
    return str(dataset_path).lower() in CHUNKED_DATASETS


def load_chunked_data(args):
    """Load a chunked dataset, attaching each chunk's parent transcript as `text`."""
    config = CHUNKED_DATASETS[str(args.dataset_path).lower()]

    parent_dataset = load_dataset(
        config["parent_dataset_path"], split=args.split, token=True
    )
    parent_text = {sample["id"]: get_text(sample) for sample in parent_dataset}

    dataset = load_dataset(args.dataset_path, split=args.split, token=True)

    # Audio is not referenced by the metadata file, so fetch it separately.
    audio_root = snapshot_download(
        repo_id=args.dataset_path,
        repo_type="dataset",
        allow_patterns=[f"{config['audio_dir']}/*"],
    )

    missing = sorted(set(dataset["parent_id"]) - set(parent_text))
    if missing:
        raise ValueError(
            f"No transcript found in {config['parent_dataset_path']} for parent "
            f"id(s) {missing}. The chunked and parent datasets are out of sync."
        )

    def attach_audio_and_text(sample):
        sample["audio"] = os.path.join(
            audio_root, config["audio_dir"], sample["file_name"]
        )
        sample["text"] = parent_text[sample["parent_id"]]
        return sample

    dataset = dataset.map(attach_audio_and_text, load_from_cache_file=False)
    dataset = dataset.cast_column("audio", Audio())

    return dataset


def load_data(args):
    from . import voice_code_bench

    if voice_code_bench.is_voice_code_bench(args.dataset_path):
        return voice_code_bench.load_data(args)
    if is_chunked_dataset(args.dataset_path):
        return load_chunked_data(args)
    
    dataset = load_dataset(
        args.dataset_path,
        args.dataset,
        split=args.split,
        streaming=args.streaming,
        token=True,
        revision=getattr(args, "dataset_revision", None),
    )

    return dataset


def prepare_data(dataset, sampling_rate=16000, normalize_text=True):
    # Re-sample and normalize transcriptions
    dataset = dataset.cast_column("audio", Audio(sampling_rate=sampling_rate))
    # NOTE (ebezzam) don't load from cache to account for potential changes in normalization logic
    # IterableDataset (streaming) has no cache, so the kwarg is only needed for Dataset
    map_kwargs = (
        {} if isinstance(dataset, IterableDataset) else {"load_from_cache_file": False}
    )
    if not normalize_text:
        return dataset.map(lambda sample: {"original_text": get_text(sample)}, **map_kwargs)
    dataset = dataset.map(normalize, **map_kwargs)
    dataset = dataset.filter(is_target_text_in_range, input_columns=["norm_text"])

    return dataset


AUDIO_FILEPATH_METADATA_KEYS = [
    "id",  # Main: https://huggingface.co/datasets/hf-audio/open-asr-leaderboard
    "file_name",  # Multilingual: https://huggingface.co/datasets/hf-audio/open-asr-leaderboard-multilingual-datasets
    "file_name",  # Private
]


def _basename_or_none(value):
    if value is None:
        return None
    value = str(value).strip()
    if value == "":
        return None
    return os.path.basename(value)


def extract_audio_filepath_from_sample(sample):
    if sample is None:
        return None

    for key in AUDIO_FILEPATH_METADATA_KEYS:
        try:
            if key in sample:
                basename = _basename_or_none(sample[key])
                if basename is not None:
                    return basename
        except TypeError:
            # AudioDecoder / other non-mapping sample types are not subscriptable.
            return None
    return None


def extract_audio_filepaths_from_batch(batch, batch_size=None):
    if batch_size is None:
        if "audio" in batch:
            batch_size = len(batch["audio"])
        elif len(batch) > 0:
            first_value = next(iter(batch.values()))
            if isinstance(first_value, list):
                batch_size = len(first_value)

    if batch_size is None:
        return []

    for key in AUDIO_FILEPATH_METADATA_KEYS:
        values = batch.get(key)
        if isinstance(values, list) and len(values) == batch_size:
            return [_basename_or_none(v) for v in values]
    return [None] * batch_size
