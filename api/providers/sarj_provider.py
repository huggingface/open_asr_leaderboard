import io
import os
import time
from typing import Optional

import numpy as np
import requests
import soundfile as sf

from . import APIProvider, PermanentError, register

# Sarj speech-to-text API (https://sarj.ai): OpenAI-compatible POST /openai/v1/audio/transcriptions, multipart
# with `file`, `model` and an optional `language`; the reply is JSON with the transcript in `text`.
# `sarj/sarj-stt-v2` transcribes Arabic (dialects, detected automatically), English, mixed Arabic-English and Urdu.
# `language` is a hint: "ur" and "en" pin the output language, and any other value (e.g. "ar") is left out so the
# model detects the language itself. Urdu needs the hint: without it some Urdu speech comes back in another language.
# The model takes no prompt and has no transcription modes: every dataset of a language gets the same request.
# The file route serves the same model as the streaming API, with its production look-ahead (one 80 ms frame).
# The audio is sent as 16 kHz mono FLAC. A request takes up to 3600 s and 25 MiB; recordings longer than CHUNK_S
# (only the long-form sets) are sent in pieces cut at the quietest point within SEARCH_S seconds before each nominal
# boundary.
# The API answers 503 (with Retry-After) when it is at capacity and 429 when a key is over its rate. Both are waited
# out here, up to MAX_WAIT_S per request, instead of spending transcribe_with_retry()'s ten one-second retries, after
# which run_eval.py would record an empty hypothesis.
# run_api.sh passes SARJ_STT_API_URL even when unset (as ""), so an empty value means the default.
ENDPOINT = os.getenv("SARJ_STT_API_URL") or "https://sarj-stt-v2.sarj.ai/openai/v1/audio/transcriptions"
SR = 16000
CHUNK_S = 600
SEARCH_S = 30
FRAME_S = 0.1
MAX_WAIT_S = 600
MAX_DELAY_S = 30

VARIANT_MODELS = {"sarj-stt-v2": "sarj-stt-v2"}
# Languages sent as a hint; the model detects every other language (Arabic included) itself.
HINT_LANGUAGES = {"en", "ur"}

# Bad key, no credit, unknown model, a rejected request or undecodable audio: retrying cannot help.
PERMANENT_STATUS = {400, 401, 402, 403, 404, 413, 415, 422}
# At capacity, draining, or an error between the edge and the model: worth waiting for.
WAIT_STATUS = {429, 500, 502, 503, 504, 520, 521, 522, 523, 524}


def _chunk_bounds(audio):
    frame = int(FRAME_S * SR)
    n_frames = len(audio) // frame
    energy = np.square(audio[: n_frames * frame].reshape(n_frames, frame)).mean(axis=1)
    bounds, start = [0], 0
    while len(audio) - start > (CHUNK_S + SEARCH_S) * SR:
        target = (start + CHUNK_S * SR) // frame
        lo, hi = target - int(SEARCH_S / FRAME_S), min(target, n_frames - 1)
        cut = (lo + int(np.argmin(energy[lo : hi + 1]))) * frame
        bounds.append(cut)
        start = cut
    bounds.append(len(audio))
    return bounds


def _retry_after(resp, default):
    try:
        return min(max(float(resp.headers.get("Retry-After", "")), 1.0), MAX_DELAY_S)
    except ValueError:
        return default


@register("sarj")
class SarjProvider(APIProvider):
    def _post(self, model, audio, language, api_key):
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="FLAC")
        data = {"model": model, "response_format": "json"}
        if language in HINT_LANGUAGES:
            data["language"] = language
        deadline = time.monotonic() + MAX_WAIT_S
        delay = 2.0
        while True:
            resp, error = None, None
            try:
                resp = requests.post(
                    ENDPOINT,
                    headers={"Authorization": f"Bearer {api_key}"},
                    data=data,
                    files={"file": ("audio.flac", buf.getvalue(), "audio/flac")},
                    timeout=(10, 600),
                )
            except requests.RequestException as e:  # connection reset, timeout: wait and try again
                error = f"{type(e).__name__}: {e}"
            if resp is not None:
                if resp.status_code == 200:
                    return (resp.json().get("text") or "").strip()
                if resp.status_code in PERMANENT_STATUS:
                    raise PermanentError(f"Sarj API {resp.status_code}: {resp.text[:300]}")
                if resp.status_code not in WAIT_STATUS:
                    resp.raise_for_status()  # anything else: transcribe_with_retry() retries
                error = f"{resp.status_code}: {resp.text[:200]}"
            wait = _retry_after(resp, delay) if resp is not None else delay
            if time.monotonic() + wait > deadline:
                raise RuntimeError(f"Sarj API still unavailable after {MAX_WAIT_S} s ({error})")
            time.sleep(wait)
            delay = min(delay * 2, MAX_DELAY_S)

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        api_key = os.getenv("SARJ_STT_API_KEY")
        if not api_key:
            raise ValueError("SARJ_STT_API_KEY environment variable not set")
        if model_variant not in VARIANT_MODELS:
            raise PermanentError(
                f"Unknown Sarj model 'sarj/{model_variant}'. Known: " + ", ".join(f"sarj/{m}" for m in VARIANT_MODELS)
            )
        if prompt:
            raise PermanentError("sarj/sarj-stt-v2 takes no prompt")
        if use_url:
            raw = requests.get(sample["row"]["audio"][0]["src"], timeout=120).content
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
        elif audio_file_path is not None:
            audio, sr = sf.read(audio_file_path, dtype="float32")
        else:
            audio, sr = np.asarray(sample["audio"]["array"], dtype="float32"), sample["audio"]["sampling_rate"]
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)

        model = VARIANT_MODELS[model_variant]
        bounds = _chunk_bounds(audio)
        texts = [self._post(model, audio[s:e], language, api_key) for s, e in zip(bounds[:-1], bounds[1:])]
        return " ".join(t for t in texts if t)
