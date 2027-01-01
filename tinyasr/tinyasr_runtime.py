"""ctypes binding for TinyASR (https://github.com/dkaraush/tinyasr), shared by run_eval.py and run_eval_ml.py.

TinyASR ships as a Rust library with a C API (`include/tinyasr.h`) and one INT4 model file ("pack") per language
group, all in the Hugging Face repo TelegramMessenger/TinyASR. The Dockerfile in this folder builds the library as a
shared object; this module loads the pack that covers a language and runs the library's whole-file mode (the
full-context second pass, beam 4 by default) on 16 kHz mono float audio.

Not used: the live streaming session, the end-of-turn head, the paragraph model (tinypar) and language
identification. The language is always given, as for the other multilingual runners.
"""
import ctypes
import gzip
import json
import os

import numpy as np
from huggingface_hub import hf_hub_download

MODEL_REPO = "TelegramMessenger/TinyASR"
# Pinned checkpoint of the Hub repo (all packs are files of it).
DEFAULT_REVISION = "444b8ff30da9237f4b0e9532bf483d158dde40cb"
LIB_PATH = os.environ.get("TINYASR_LIB", "/usr/local/lib/libtinyasr.so")
SAMPLING_RATE = 16_000

# Language -> pack (file models/<pack>.tzf.gz of the model repo) for the languages of the leaderboard that TinyASR
# supports. A pack holds several languages, so a few languages share one file.
LANGUAGE_PACKS = {
    "ko": "ko",
    "pl": "pl-cs-sk",
    "tr": "tr-az",
    "en": "en-es-it-pt",
    "es": "en-es-it-pt",
    "it": "en-es-it-pt",
    "pt": "en-es-it-pt",
    "fr": "fr-de",
    "de": "fr-de",
    "nl": "nl-sv-no-da-is-af",
    "zh": "zh",
    "vi": "vi",
    "hi": "hi-mr-ur",
    "mr": "hi-mr-ur",
    "bn": "bn",
    "gu": "gu-bn-pa-si-or-as",
    "or": "gu-bn-pa-si-or-as",
    "pa": "gu-bn-pa-si-or-as",
    "kn": "ta-te-kn-ml",
    "ml": "ta-te-kn-ml",
    "ta": "ta-te-kn-ml",
    "te": "ta-te-kn-ml",
    "ur": "hi-mr-ur",
    "hy": "ka-hy",
}
# The code the library knows a leaderboard language by, where it differs: the zh pack names Simplified and
# Traditional Chinese; the leaderboard's FLEURS (cmn_hans_cn) and AISHELL-1 are Simplified.
LIBRARY_LANGUAGES = {"zh": "zh-Hans"}
# Chinese words are single characters (timed units per character), so no space between words.
UNSPACED_LANGUAGES = {"zh", "yue", "ja"}


def _bind(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    u8p, f32p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float)
    lib.tinyasr_load.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.tinyasr_load.restype = ctypes.c_void_p
    lib.tinyasr_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_free.restype = None
    lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinyasr_set_threads.restype = None
    lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
    lib.tinyasr_lang_count.restype = ctypes.c_uint32
    lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinyasr_lang.restype = ctypes.c_char_p
    lib.tinyasr_file_new.argtypes = [ctypes.c_void_p, f32p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_uint32]
    lib.tinyasr_file_new.restype = ctypes.c_void_p
    lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_next.restype = ctypes.c_char_p       # copied at once; valid until the next call anyway
    lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_free.restype = None
    lib.tinyasr_version.argtypes = []
    lib.tinyasr_version.restype = ctypes.c_uint32
    return lib


class TinyASR:
    """One loaded pack. `transcribe` may be called from several threads at once: each call makes its own file object
    and the library runs it on the calling thread (the ctypes call releases the GIL)."""

    def __init__(self, language: str, pack: str | None = None, revision: str = DEFAULT_REVISION,
                 beam: int = 0, threads: int = 1, lib_path: str = LIB_PATH):
        self.language = language.lower()
        self.pack = pack or LANGUAGE_PACKS.get(self.language)
        self.library_language = LIBRARY_LANGUAGES.get(self.language, self.language)
        if self.pack is None:
            raise ValueError(f"TinyASR has no pack for language '{language}'; known: {sorted(LANGUAGE_PACKS)}")
        self.revision, self.beam = revision, beam          # beam 0: the library's default (4)
        self.lib = _bind(lib_path)

        def read(name: str) -> bytes:
            path = hf_hub_download(MODEL_REPO, f"models/{name}", revision=revision)
            with gzip.open(path, "rb") as f:
                return f.read()                            # the library wants the files uncompressed

        asr, vad = read(f"{self.pack}.tzf.gz"), read("silero_vad.onnx.gz")
        self.model_bytes = len(asr)
        err = ctypes.create_string_buffer(512)
        u8 = ctypes.c_uint8
        self.models = self.lib.tinyasr_load((u8 * len(asr)).from_buffer_copy(asr), len(asr),
                                            (u8 * len(vad)).from_buffer_copy(vad), len(vad), err, len(err))
        if not self.models:
            raise RuntimeError(f"tinyasr_load failed for pack {self.pack}: {err.value.decode(errors='replace')}")
        self.lib.tinyasr_set_threads(self.models, max(1, threads))
        self.languages = [self.lib.tinyasr_lang(self.models, i).decode()
                          for i in range(self.lib.tinyasr_lang_count(self.models))]
        if self.library_language.lower() not in [l.lower() for l in self.languages]:
            raise ValueError(f"pack {self.pack} covers {self.languages}, not '{self.library_language}'")

    def transcribe(self, audio: np.ndarray) -> str:
        pcm = np.ascontiguousarray(audio, dtype=np.float32)
        f = self.lib.tinyasr_file_new(self.models, pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pcm.size,
                                      self.library_language.encode(), self.beam)
        if not f:
            raise RuntimeError("tinyasr_file_new returned NULL")
        words = []
        try:
            while True:
                piece = self.lib.tinyasr_file_next(f)
                if piece is None:
                    break
                words.extend(w["text"] for w in json.loads(piece) if w["text"].strip())
        finally:
            self.lib.tinyasr_file_free(f)
        return ("" if self.language in UNSPACED_LANGUAGES else " ").join(words)

    def close(self):
        if self.models:
            self.lib.tinyasr_free(self.models)
            self.models = None


def default_workers() -> int:
    """Clips transcribed at once by default: the CPU cores this process may use (not the host's, in a container)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(n, 64))


def synthetic_audio(seconds: float, seed: int = 0) -> np.ndarray:
    """Low-level noise, independent of any dataset: warm-up must not use evaluation audio (nor its lengths)."""
    rng = np.random.default_rng(seed)
    return (0.01 * rng.standard_normal(int(seconds * SAMPLING_RATE))).astype(np.float32)


def warmup(asr: "TinyASR", pool, workers: int, seconds=(2.0, 8.0, 30.0), rounds: int = 2):
    """Untimed: every worker thread runs the model on synthetic clips so the first timed batch is not the first call."""
    clips = [synthetic_audio(s, seed=i) for i, s in enumerate(seconds)]
    for _ in range(rounds):
        list(pool.map(lambda clip: asr.transcribe(clip), clips * max(1, workers)))
