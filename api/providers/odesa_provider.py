import io
import os
import threading
import time
from typing import Optional

import numpy as np
import requests
import soundfile as sf

from . import APIProvider, PermanentError, register

# Odesa-1 ASR (Spero / PatientDesk AI): OpenAI-compatible POST /v1/audio/transcriptions.
# Zero data retention: audio and transcripts are processed strictly in memory and never logged or stored.
# The API natively handles recordings up to 60 minutes (25 MiB upload ceiling); for very long recordings
# (> 630 s, e.g. hour-long long-form splits), this client splits at low-energy boundaries into ~10-minute
# 16 kHz mono FLAC chunks (~9 MB each) so every request stays well below upload and proxy timeouts.
ENDPOINT = os.getenv("ODESA_API_URL") or "https://api.spero.patientdesk.ai/v1/audio/transcriptions"
SR = 16000
CHUNK_S = 600
SEARCH_S = 30
FRAME_S = 0.1
MAX_RETRY_WAIT_S = 15.0

VARIANT_MODELS = {
    "odesa-1-pro": "odesa-1-pro",
    "odesa-1-fast": "odesa-1-fast",
    "odesa-1-mini": "odesa-1-mini",
}

# Thread-local HTTP sessions preserve TLS + HTTP/1.1 keep-alive across ThreadPoolExecutor workers.
_TLS = threading.local()


def _session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        _TLS.session = sess
    return sess


def _chunk_bounds(audio: np.ndarray) -> list[int]:
    """Split audio longer than CHUNK_S + SEARCH_S at the quietest 0.1 s energy valley near each boundary."""
    frame = int(FRAME_S * SR)
    n_frames = len(audio) // frame
    if n_frames == 0:
        return [0, len(audio)]
    energy = np.square(audio[: n_frames * frame].reshape(n_frames, frame)).mean(axis=1)
    bounds, start = [0], 0
    while len(audio) - start > (CHUNK_S + SEARCH_S) * SR:
        target = (start + CHUNK_S * SR) // frame
        lo = max(0, target - int(SEARCH_S / FRAME_S))
        hi = min(target, n_frames - 1)
        cut = (lo + int(np.argmin(energy[lo : hi + 1]))) * frame
        bounds.append(cut)
        start = cut
    bounds.append(len(audio))
    return bounds


@register("SperoAI")
class OdesaProvider(APIProvider):
    def _post(
        self,
        model: str,
        audio: np.ndarray,
        api_key: str,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        endpoint = os.getenv("ODESA_API_URL") or ENDPOINT
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="FLAC")
        data = {
            "model": model,
            "response_format": "text",
            "language": language or "en",
            "temperature": "0.0",
        }
        if prompt:
            pl = prompt.strip().lower()
            if pl in ("verbatim", "clean", "verbatim_latin"):
                data["transcription_mode"] = pl
            else:
                data["prompt"] = prompt

        resp = _session().post(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": ("audio.flac", buf.getvalue(), "audio/flac")},
            data=data,
            timeout=300,
        )
        if resp.status_code in (400, 401, 402, 403, 404, 413):
            raise PermanentError(f"Odesa API {resp.status_code}: {resp.text[:300]}")
        if resp.status_code in (429, 503):
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    time.sleep(min(float(retry_after), MAX_RETRY_WAIT_S))
                except ValueError:
                    pass
            resp.raise_for_status()
        resp.raise_for_status()
        return resp.text.strip()

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        api_key = os.getenv("ODESA_API_KEY")
        if not api_key:
            raise ValueError("ODESA_API_KEY environment variable not set")
        if model_variant not in VARIANT_MODELS:
            raise PermanentError(
                f"Unknown Odesa model 'SperoAI/{model_variant}'. Known: "
                + ", ".join(f"SperoAI/{m}" for m in VARIANT_MODELS)
            )

        if use_url:
            raw = _session().get(sample["row"]["audio"][0]["src"], timeout=120).content
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
        elif audio_file_path is not None:
            audio, sr = sf.read(audio_file_path, dtype="float32")
        else:
            audio = np.asarray(sample["audio"]["array"], dtype="float32")
            sr = int(sample["audio"]["sampling_rate"])

        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)

        model = VARIANT_MODELS[model_variant]
        bounds = _chunk_bounds(audio)
        texts = [
            self._post(model, audio[s:e], api_key, language=language, prompt=prompt)
            for s, e in zip(bounds[:-1], bounds[1:])
        ]
        return " ".join(t for t in texts if t)
