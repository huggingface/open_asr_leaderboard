import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import num2words
import pyarrow.parquet as pq
from datasets import Audio, Dataset, IterableDataset, load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from normalizer import (
    ArmenianTextNormalizer,
    NepaliTextNormalizer,
    UrduTextNormalizer,
    BasicMultilingualTextNormalizer,
    EnglishTextNormalizer,
)

from .chinese_normalizer import ChineseTextNormalizer
from .fleurs import reference_column
from .korean_normalizer import KoreanTextNormalizer
from .eval_utils import (
    CER_LANGUAGES,
    OIWER_LANGUAGES,
    merge_chunked_manifest,
    normalize_compound_pairs,
    read_manifest,
    score_manifest,
    write_manifest,
)
from .polish_normalizer import polish_prenormalize
from .turkish_normalizer import turkish_prenormalize


def is_target_text_in_range(ref):
    if ref.strip() == "ignore time segment in scoring":
        return False
    else:
        return ref.strip() != ""


# Language-specific filler words / hesitations, removed when the matching
# lang= is passed to the multilingual normalizer. Multi-word entries are
# supported (matched on whitespace boundaries).
FILLER_WORDS = {}

# Same as FILLER_WORDS, written as regexes over the normalized text so that
# elongated spellings are covered without listing each one ("euh", "euuh",
# "euhhh", ...). Each pattern must match a whole token.
FILLER_PATTERNS = {
    # Hesitations, backchannels and interjections, as in EnglishTextNormalizer's
    # list ("ah", "eh", "hm", "hum", ...), plus "ben", "bah", "hein" and "oh",
    # which annotators and models transcribe inconsistently.
    "fr": [
        r"e+u+h+",   # euh, euuh, euhh
        r"h+e+u+h*",  # heu, heuu, heuh
        r"a+h+",     # ah, ahh, aah
        r"e+h+",     # eh, ehh
        r"h+m+",     # hm, hmm, hhm
        r"h+u+m+",   # hum, humm
        r"m{3,}",    # mmm, mmmm ("mm" stays: messieurs, millimètres)
        r"m+h+m*",   # mh, mhm, mmhm
        r"p+f+",     # pf, pff, pfff
        r"be+n",     # ben, been
        r"ba+h+",    # bah, baah
        r"he+i+n+",  # hein, heiin
        r"o+h+",     # oh, ohh, ooh
    ],
}


# French written forms rewritten to their spoken form before the base normalization,
# which would otherwise turn them into tokens that match neither side
# ("14h30" -> "quatorzehtrente", "1er" -> "uner").
_FR_VOWELS = "aàâäæeéèêëiîïoôöœuùûüyhAÀÂÄÆEÉÈÊËIÎÏOÔÖŒUÙÛÜYH"
FRENCH_SPOKEN_FORMS = [
    # Percent: "10 %", "10%", "pourcent" -> "pour cent".
    (re.compile(r"\s*%"), " pour cent"),
    (re.compile(r"\bpourcent\b", re.IGNORECASE), "pour cent"),
    # Spoken reductions before a consonant ("j'suis" -> "je suis"); the standard
    # elision before a vowel, an h or a number ("j'ai", "l'heure", "l'œuvre",
    # "l'11 mai" read "l'onze mai") stays.
    (
        re.compile(rf"\b(j|c|d|qu|n|s|m|t|l)'(?![{_FR_VOWELS}\d])", re.IGNORECASE),
        lambda m: {"qu": "que"}.get(m.group(1).lower(), m.group(1).lower() + "e") + " ",
    ),
]
# Typographic apostrophes, read as "'" by the rules above ("j’suis").
FRENCH_APOSTROPHES = str.maketrans({"\u2019": "'", "\u02bc": "'"})
# Clock times: "14h30", "14 h 30", "14H30", "1h". The hour is written out here,
# feminine and with "heure" in the singular for 0 and 1 ("une heure", "vingt et
# une heures"), as a spelled-out reference reads; the minutes are left to the
# number step.
FRENCH_CLOCK_TIME = re.compile(r"\b(\d{1,2})\s?[hH](?:\s?(\d{2}))?\b")


def _french_clock_time(match):
    hours = int(match.group(1))
    words = num2words.num2words(hours, lang="fr").replace("-", " ")
    if words.endswith("un"):
        words += "e"
    words += " heure" if hours <= 1 else " heures"
    return f"{words} {match.group(2)}" if match.group(2) else words


# Languages whose num2words output joins a number's parts with hyphens that the
# spelled-out reference loses to the base normalization.
NUMBER_HYPHENS_AS_SPACES = {"fr"}
# Digit ordinals: "1er" / "1re" / "1ère", then "2e", "2ème", "2nd"...
FRENCH_FIRST_ORDINALS = re.compile(r"\b1(er|re|ère)\b")
FRENCH_ORDINALS = re.compile(r"\b(\d+)(e|è|ème|eme|nd|nde)\b")
# Compounds written with or without a hyphen ("week-end" / "weekend"), joined after
# the base normalization has turned the hyphen into a space.
FRENCH_JOINED_COMPOUNDS = ["week end", "wi fi", "e mail", "t shirt"]


# Titles, after the base normalization: the spelled-out and abbreviated forms are
# written one way, the abbreviation. Mapping the abbreviations to the full words
# would need the capital and the dot of "M. Dupont" ("m" is also the elided "me"),
# which lowercased predictions no longer have.
FRENCH_TITLES = {
    "monsieur": "m",
    "mr": "m",
    "messieurs": "mm",
    "madame": "mme",
    "mesdames": "mmes",
    "mademoiselle": "mlle",
    "mesdemoiselles": "mlles",
}
_FRENCH_TITLES_PATTERN = re.compile(r"(?<!\S)(" + "|".join(FRENCH_TITLES) + r")(?!\S)")
def french_spoken_forms(text):
    text = text.translate(FRENCH_APOSTROPHES)
    text = FRENCH_CLOCK_TIME.sub(_french_clock_time, text)
    for pattern, replacement in FRENCH_SPOKEN_FORMS:
        text = pattern.sub(replacement, text)
    text = FRENCH_FIRST_ORDINALS.sub(
        lambda m: "premier" if m.group(1) == "er" else "première", text
    )
    return FRENCH_ORDINALS.sub(
        lambda m: num2words.num2words(int(m.group(1)), lang="fr", to="ordinal"), text
    )


def french_written_forms(text):
    """Joins the compounds and abbreviates the titles of normalized French text."""
    for compound in FRENCH_JOINED_COMPOUNDS:
        text = re.sub(rf"(?<!\S){compound}(?!\S)", compound.replace(" ", ""), text)
    return _FRENCH_TITLES_PATTERN.sub(lambda m: FRENCH_TITLES[m.group(1)], text)

# Language-specific fixes applied to the raw text before the generic path. Unlike
# _language_normalizers, which replace the generic path, these keep num2words and
# the filler removal.
LANGUAGE_PRENORMALIZERS = {
    "pl": polish_prenormalize,
    "tr": turkish_prenormalize,
}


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
            "ne": NepaliTextNormalizer(),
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
        for lang in FILLER_WORDS.keys() | FILLER_PATTERNS.keys():
            normalized_words = {base_normalize(w) for w in FILLER_WORDS.get(lang, [])}
            normalized_words.discard("")
            alternatives = [
                re.escape(w) for w in sorted(normalized_words, key=len, reverse=True)
            ] + FILLER_PATTERNS.get(lang, [])
            self._filler_patterns[lang] = re.compile(
                r"(?<!\S)(?:" + "|".join(alternatives) + r")(?!\S)"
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

        # Convert remaining digit sequences to words. In French, num2words joins the
        # parts of a number with hyphens ("quatre-vingt-dix-sept"), which the base
        # normalization has already turned into spaces in the spelled-out form.
        def _replace(m):
            try:
                words = num2words.num2words(int(m.group()), lang=lang)
                return words.replace("-", " ") if lang in NUMBER_HYPHENS_AS_SPACES else words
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
        if lang == "fr":
            s = french_spoken_forms(s)
        prenormalize = LANGUAGE_PRENORMALIZERS.get(lang)
        if prenormalize is not None:
            s = prenormalize(s)
        s = super().__call__(s)
        if lang == "vi":
            s = self._normalize_vi_tone_placement(s)
        if lang is not None:
            s = self._remove_fillers(s, lang)
            s = self._normalize_numbers(s, lang)
        if lang == "fr":
            s = french_written_forms(s)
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


DAVIDAI_REPO = "hf-audio/DAI-ASR-I18N-chunked"
DAVIDAI_REVISION = "9db7f97d9fb6b7a4e87bf00f924801909da549b9"
_DAVIDAI_UNPACK_SHA256 = "d7bf9fae545491c2936b0bbc000e85361a55a2f87e4deef2fcf8ea31e60a8e54"


def is_davidai_config(name):
    return bool(re.fullmatch(r"davidai_[a-z]{2}", name or ""))


def resolve_dataset_path(path, config_name):
    """Only redirect the standard runner defaults for David AI configurations."""
    if is_davidai_config(config_name) and path in (
        None, "hf-audio/open-asr-leaderboard", "hf-audio/open-asr-leaderboard-multilingual-datasets",
    ):
        return DAVIDAI_REPO
    return path


def _read_davidai_tables(root, config):
    # Keep the tables in memory so the private temporary directory can be removed.
    folder = Path(root) / config
    return Dataset(pq.read_table(folder / "parents.parquet")), Dataset(pq.read_table(folder / "test.parquet"))


def _load_davidai_tables(config, path=None, revision=None):
    if not is_davidai_config(config):
        raise ValueError(f"Expected davidai_<language>, got {config!r}")
    if path is not None and str(path) != DAVIDAI_REPO:
        if Path(path).is_dir():
            return _read_davidai_tables(path, config)
        info = HfApi(token=True).dataset_info(str(path), revision=revision)
        if not info.private:
            raise ValueError("Expected a private David AI dataset")
        root = snapshot_download(
            str(path), repo_type="dataset", revision=info.sha, token=True,
            allow_patterns=[f"{config}/parents.parquet", f"{config}/test.parquet"],
        )
        return _read_davidai_tables(root, config)
    if revision not in (None, DAVIDAI_REVISION):
        raise ValueError(f"The private David AI cache is pinned to {DAVIDAI_REVISION}")

    # The private repo's helper checks source access and obtains the key separately.
    # Run only the reviewed bytes, never an unpacker from a user-supplied path.
    helper = hf_hub_download(DAVIDAI_REPO, "unpack.py", repo_type="dataset", revision=DAVIDAI_REVISION, token=True)
    source = Path(helper).read_bytes()
    if hashlib.sha256(source).hexdigest() != _DAVIDAI_UNPACK_SHA256:
        raise ValueError("Unexpected David AI unpacker checksum")
    with tempfile.TemporaryDirectory() as root:
        subprocess.run(
            [sys.executable, "-I", "-c", source.decode(), "--output", root,
             "--revision", DAVIDAI_REVISION, "--languages", config.removeprefix("davidai_")],
            check=True,
        )
        return _read_davidai_tables(root, config)


# Chunked datasets provide one reference transcript per parent session instead of
# one per chunk. Maps the chunked dataset (repo, or "repo:config" when the chunks
# are a config of the parent repo) to the repo holding the transcripts. audio_dir is
# the folder of the chunks' audio files when the metadata does not hold the audio,
# None when the chunks carry it in an `audio` column.
CHUNKED_DATASETS = {
    "artificialanalysis/earnings22-cleaned-aa-chunked": {
        "parent_dataset_path": "ArtificialAnalysis/Earnings22-Cleaned-AA",
        "config_name": None,
        "audio_dir": "audio",
    },
    # French telephony calls (20 s to 5 min): their "chunked" config cuts them in
    # Silero VAD pauses into chunks shorter than 30 s (scripts/make_vad_chunked_dataset.py)
    # so that models limited to 30 s inputs (Whisper, ...) can transcribe them. The
    # default config of the same repo holds the full calls and their transcripts.
    "brunohays/eslo-telephony-fr:chunked": {
        "parent_dataset_path": "BrunoHays/eslo-telephony-fr",
        "config_name": "chunked",
        "audio_dir": None,
    },
    "brunohays/accueil-ubs-fr:chunked": {
        "parent_dataset_path": "BrunoHays/accueil-ubs-fr",
        "config_name": "chunked",
        "audio_dir": None,
    },
}

# Carried into the results manifest so chunks can be reassembled at scoring time.
CHUNK_METADATA_KEYS = ["parent_id", "chunk_index"]


def _chunked_config(dataset_path, config_name=None):
    path = str(dataset_path).lower()
    if config_name:
        config = CHUNKED_DATASETS.get(f"{path}:{config_name}")
        if config is not None:
            return config
    return CHUNKED_DATASETS.get(path)


def is_chunked_dataset(dataset_path, config_name=None):
    return is_davidai_config(config_name) or _chunked_config(dataset_path, config_name) is not None


def requested_config(args):
    """The dataset config a run asks for: --config_name, or --dataset in the scripts
    that name the config that way (load_data passes it to load_dataset)."""
    return getattr(args, "config_name", None) or getattr(args, "dataset", None)


def load_chunked_data(args, config_name=None):
    """Load a chunked dataset, attaching each chunk's parent transcript as `text`.

    config_name is the config of args.dataset_path that holds the chunks (None for
    a repo that holds only chunks, such as Earnings22-Cleaned-AA-chunked).
    """
    revision = getattr(args, "dataset_revision", None)
    if is_davidai_config(config_name):
        if (getattr(args, "max_eval_samples", None) or 0) > 0:
            raise ValueError("David AI scoring requires complete conversations. Omit the sample limit.")
        if args.split != "test":
            raise ValueError("David AI Conversational only has a test split")
        parent_path = resolve_dataset_path(args.dataset_path, config_name)
        parent_dataset, dataset = _load_davidai_tables(config_name, parent_path, revision)
        audio_dir = None
    else:
        config = _chunked_config(args.dataset_path, config_name)
        parent_path = config["parent_dataset_path"]
        audio_dir = config["audio_dir"]
        parent_revision = revision if parent_path == args.dataset_path else getattr(args, "parent_dataset_revision", None)
        parent_dataset = load_dataset(parent_path, split=args.split, token=True, revision=parent_revision)
        chunks_config = config_name if config["config_name"] else None
        dataset = load_dataset(args.dataset_path, chunks_config, split=args.split, token=True, revision=revision)

    if "audio" in parent_dataset.column_names:
        parent_dataset = parent_dataset.remove_columns("audio")
    parent_text = {sample["id"]: get_text(sample) for sample in parent_dataset}

    missing = sorted(set(dataset["parent_id"]) - set(parent_text))
    if missing:
        raise ValueError(
            f"No transcript found in {parent_path} for parent "
            f"id(s) {missing}. The chunked and parent datasets are out of sync."
        )

    audio_root = None
    if audio_dir is not None:
        # Audio is not referenced by the metadata file, so fetch it separately.
        audio_root = snapshot_download(
            repo_id=args.dataset_path,
            repo_type="dataset",
            revision=revision,
            allow_patterns=[f"{audio_dir}/*"],
        )

    def attach_audio_and_text(sample):
        if audio_root is not None:
            sample["audio"] = os.path.join(
                audio_root, audio_dir, sample["file_name"]
            )
        sample["text"] = parent_text[sample["parent_id"]]
        return sample

    if audio_root is None:
        # The chunks carry their audio: leave it undecoded while the text is attached.
        dataset = dataset.cast_column("audio", Audio(decode=False))
    dataset = dataset.map(attach_audio_and_text, load_from_cache_file=False)
    dataset = dataset.cast_column("audio", Audio())

    return dataset


def load_multilingual_dataset(args, config_name, *, dataset_path=None, **kwargs):
    """Adapt the multilingual CLI (repo in --dataset) to the shared chunk loader."""
    path = dataset_path or args.dataset
    revision = getattr(args, "dataset_revision", None)
    if is_chunked_dataset(path, config_name):
        selection = SimpleNamespace(
            dataset_path=path, split=args.split, dataset_revision=revision,
            max_eval_samples=getattr(args, "max_eval_samples", None),
        )
        return load_chunked_data(selection, config_name)
    return load_dataset(path, config_name, split=args.split, streaming=args.streaming, revision=revision, **kwargs)


def report_davidai_score(manifest_path, language):
    score = score_manifest(read_manifest(manifest_path), language=language, multilingual=language != "en", num_workers=1)
    metric = "CER" if language in CER_LANGUAGES else "OI-WER" if language in OIWER_LANGUAGES else "WER"
    print(f"{metric}: {score['wer']} % RTFx: {score['rtfx']}")


def finish_davidai_evaluation(dataset, args, language="en"):
    """Save mapped predictions per chunk and score once per conversation."""
    config = requested_config(args)
    path = getattr(args, "dataset_path", args.dataset)
    manifest_path = write_manifest(
        dataset["text"], dataset["predictions"], args.model_id, resolve_dataset_path(path, config),
        config, args.split, audio_length=dataset["duration"], transcription_time=dataset["transcription_time_s"],
        audio_filepaths=dataset["id"], extra_fields={key: dataset[key] for key in CHUNK_METADATA_KEYS},
    )
    print("Results saved at path:", os.path.abspath(manifest_path))
    report_davidai_score(manifest_path, language)


def load_data(args):
    from . import voice_code_bench

    if voice_code_bench.is_voice_code_bench(args.dataset_path):
        return voice_code_bench.load_data(args)
    config_name = requested_config(args)
    if is_chunked_dataset(args.dataset_path, config_name):
        return load_chunked_data(args, config_name)
    
    dataset = load_dataset(
        args.dataset_path,
        args.dataset,
        split=args.split,
        streaming=args.streaming,
        token=True,
        revision=getattr(args, "dataset_revision", None),
    )

    if reference_column(args.dataset_path, args.dataset) == "raw_transcription":
        dataset = dataset.rename_column("raw_transcription", "text")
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
