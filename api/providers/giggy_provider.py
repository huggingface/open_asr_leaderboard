import base64
import io
import os
import time
from typing import Optional

import numpy as np
import requests
import soundfile as sf

from . import APIProvider, PermanentError, register

# Giggy STT: async JSON API via POST /v1/audio/transcriptions (mode "fast") with
# source_audio_data_url (PCM16 mono 16 kHz WAV), returning HTTP 202 and a generation_uuid
# polled at GET /v1/generations/{generation_uuid} until completed, then fetching result.url.
# Using the async JSON path supports concurrent requests (unlike multipart uploads, which
# share a 1-active-upload-per-account staging gate).
# Auth uses xi-api-key. run_api.sh passes GIGGY_API_URL even when unset (as ""), so an empty
# value means the default.
_RAW_URL = (os.getenv("GIGGY_API_URL") or "https://api.giggy.ai/v1").rstrip("/")
BASE_URL = (
    _RAW_URL[: -len("/audio/transcriptions")]
    if _RAW_URL.endswith("/audio/transcriptions")
    else _RAW_URL
)
TRANSCRIBE_ENDPOINT = f"{BASE_URL}/audio/transcriptions"
GENERATION_ENDPOINT = f"{BASE_URL}/generations"
SUPPORTED_MODELS = frozenset({"giggy-stt"})
TARGET_SR = 16000
POLL_INTERVAL_S = 1.0
POLL_TIMEOUT_S = 600.0


def _to_wav_data_url(audio: np.ndarray, sr: int) -> str:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        import librosa

        audio = librosa.resample(audio.astype(np.float32, copy=False), orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@register("giggy")
class GiggyProvider(APIProvider):
    def _submit_and_poll(self, data_url: str, api_key: str, language: Optional[str]) -> str:
        headers = {"xi-api-key": api_key}
        payload = {
            "mode": "fast",
            "source_audio_data_url": data_url,
        }
        if language:
            payload["language"] = language
        resp = requests.post(
            TRANSCRIBE_ENDPOINT,
            headers={**headers, "Content-Type": "application/json"},
            json=payload,
            timeout=120,
        )
        if resp.status_code in (400, 401, 403, 404, 413):
            raise PermanentError(f"Giggy API {resp.status_code}: {resp.text[:300]}")
        resp.raise_for_status()  # 429 / 5xx are retried by transcribe_with_retry()
        body = resp.json()
        gen_id = (body.get("generation") or {}).get("generation_uuid") or body.get("generation_uuid")
        if not gen_id:
            raise RuntimeError(f"Giggy API response missing generation_uuid: {str(body)[:300]}")

        poll_url = f"{GENERATION_ENDPOINT}/{gen_id}"
        deadline = time.monotonic() + POLL_TIMEOUT_S
        while True:
            poll = requests.get(poll_url, headers=headers, timeout=60)
            if poll.status_code in (400, 401, 403, 404):
                raise PermanentError(f"Giggy poll {poll.status_code}: {poll.text[:300]}")
            poll.raise_for_status()
            gen = (poll.json().get("generation") or {})
            status = gen.get("status")
            if status in ("completed", "succeeded"):
                result_url = (gen.get("result") or {}).get("url")
                if not result_url:
                    return ""
                tr = requests.get(result_url, timeout=60)
                tr.raise_for_status()
                if "application/json" in tr.headers.get("content-type", ""):
                    return (tr.json().get("text") or "").strip()
                return tr.text.strip()
            if status in ("failed", "cancelled", "error"):
                raise RuntimeError(f"Giggy STT job {gen_id} {status}: {gen.get('error_code')}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Giggy STT job {gen_id} timed out after {POLL_TIMEOUT_S}s (status={status})")
            time.sleep(POLL_INTERVAL_S)

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        api_key = os.getenv("GIGGY_API_KEY")
        if not api_key:
            raise ValueError("GIGGY_API_KEY environment variable not set")
        if model_variant not in SUPPORTED_MODELS:
            raise PermanentError(
                f"Unknown Giggy model 'giggy/{model_variant}'. Known: giggy/giggy-stt"
            )
        if use_url:
            src_url = sample["row"]["audio"][0]["src"]
            raw = requests.get(src_url, timeout=120)
            raw.raise_for_status()
            audio, sr = sf.read(io.BytesIO(raw.content), dtype="float32")
        elif audio_file_path is not None:
            audio, sr = sf.read(audio_file_path, dtype="float32")
        else:
            audio = np.asarray(sample["audio"]["array"], dtype=np.float32)
            sr = sample["audio"]["sampling_rate"]
        data_url = _to_wav_data_url(audio, sr)
        return self._submit_and_poll(data_url, api_key, language)
