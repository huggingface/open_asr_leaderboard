import io
import os
import time
from typing import Optional

import librosa
import requests
import soundfile as sf

from . import APIProvider, PermanentError, register

SR = 16000
MAX_WAIT_S = 360
MAX_DELAY_S = 30
TIMEOUT = (10, 1800)

PERMANENT_STATUS = {400, 401, 402, 403, 404, 413, 415, 422}
WAIT_STATUS = {429, 500, 502, 503, 504, 520, 521, 522, 523, 524}


def _to_flac(raw: bytes) -> bytes:
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    buf = io.BytesIO()
    sf.write(buf, audio, SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def _retry_after(resp, default):
    try:
        return min(max(float(resp.headers.get("Retry-After", "")), 1.0), MAX_DELAY_S)
    except ValueError:
        return default


@register("plaud")
class PlaudProvider(APIProvider):
    """Plaud. Model variants: "Plaud-Transcribe-1". Env: PLAUD_API_KEY, PLAUD_API_URL."""

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        url, key = os.getenv("PLAUD_API_URL"), os.getenv("PLAUD_API_KEY")
        if not url or not key:
            raise PermanentError("PLAUD_API_URL and PLAUD_API_KEY must be set")
        if use_url:
            raw = requests.get(sample["row"]["audio"][0]["src"], timeout=60).content
        else:
            with open(audio_file_path, "rb") as f:
                raw = f.read()
        body = _to_flac(raw)
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "audio/flac"}
        params = {"language": (language or "en").strip().lower(), "chunk_mode": "overlap"}

        deadline = time.monotonic() + MAX_WAIT_S
        delay = 2.0
        while True:
            resp, error = None, None
            try:
                resp = requests.post(url, headers=headers, params=params, data=body, timeout=TIMEOUT)
            except requests.RequestException as e:
                error = f"{type(e).__name__}: {e}"
            if resp is not None:
                if resp.status_code in PERMANENT_STATUS:
                    raise PermanentError(f"Plaud API returned {resp.status_code}: {resp.text[:300]}")
                if resp.status_code not in WAIT_STATUS:
                    resp.raise_for_status()
                    return resp.json()["text"]
                error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            wait = _retry_after(resp, delay) if resp is not None else delay
            if time.monotonic() + wait > deadline:
                raise RuntimeError(f"Plaud API unavailable after {MAX_WAIT_S}s: {error}")
            time.sleep(wait)
            delay = min(delay * 2, MAX_DELAY_S)
