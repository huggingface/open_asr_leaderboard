"""360 Voice Indic v1. The endpoint is pinned to Hindi."""

import os
import re
from urllib.parse import urlsplit

import numpy as np
import requests
import soundfile as sf

from . import APIProvider, PermanentError, register


@register("360voice")
class Voice360Provider(APIProvider):
    def transcribe(
        self, model_variant, audio_file_path, sample, use_url=False, language="en", prompt=None
    ):
        if model_variant != "indic-v1" or language != "hi" or prompt:
            raise PermanentError("Only the fixed Hindi transcription mode is supported")
        if use_url or not audio_file_path:
            raise PermanentError("Local audio file required")
        url = os.getenv("VOICE360_HINDI_URL", "")
        key = os.getenv("VOICE360_API_KEY", "")
        u = urlsplit(url)
        if not (
            key
            and u.scheme == "https"
            and u.hostname
            and u.username is None
            and not u.query
            and not u.fragment
            and re.fullmatch(r"/v1/orgs/[A-Za-z0-9_-]+/audio/transcriptions", u.path)
        ):
            raise PermanentError("Configure a dedicated HTTPS transcription URL and key")
        with sf.SoundFile(audio_file_path) as f:
            if f.samplerate != 16000 or f.channels != 1 or not 0 < len(f) <= 125 * 16000:
                raise PermanentError("Expected mono 16 kHz audio up to 125 seconds")
            audio = f.read(dtype="float32")
            if not np.isfinite(audio).all():
                raise PermanentError("Non-finite audio")
            pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype("<i2")
        try:
            response = requests.post(
                url,
                data=pcm.tobytes(),
                headers={
                    "Content-Type": "application/octet-stream",
                    "Authorization": "Bearer " + key,
                },
                timeout=(60, 180),
                allow_redirects=False,
            )
        except requests.RequestException:
            raise RuntimeError("Transcription transport error") from None
        if response.status_code == 429 or response.status_code >= 500:
            raise RuntimeError("Temporary transcription error")
        if response.status_code != 200:
            raise PermanentError(f"Transcription failed ({response.status_code})")
        try:
            text = response.json()["text"]
            if not isinstance(text, str):
                raise TypeError
        except (KeyError, TypeError, ValueError):
            raise PermanentError("Invalid transcription response") from None
        return text.strip()
