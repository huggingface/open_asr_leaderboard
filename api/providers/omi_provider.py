import os
from typing import Optional

import requests
from urllib3.util.retry import Retry

from . import APIProvider, PermanentError, register


@register("omi-health")
class OmiProvider(APIProvider):
    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        if model_variant != "omi-medical-2" or language != "en":
            raise PermanentError("This provider evaluates omi-medical-2 on English audio.")
        if use_url or not audio_file_path or prompt:
            raise PermanentError("Use the file-based runner without a prompt.")

        key = os.environ.get("OMI_API_KEY")
        if not key:
            raise PermanentError("Set OMI_API_KEY before starting the evaluation.")

        # Require RAM-only delivery. Its documented limits cover this track.
        with open(audio_file_path, "rb") as audio_file, requests.post(
            "https://api.us.omi.health/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {key}", "X-Omi-Retention": "none"},
            data={
                "model": model_variant,
                "language": language,
                "dictionary": "false",
                "response_format": "json",
            },
            files={"file": ("audio.wav", audio_file, "audio/wav")},
            timeout=(10, 180),
            allow_redirects=False,
        ) as response:
            if response.status_code in (429, 503):
                Retry().sleep_for_retry(response.raw)
            if response.status_code in (408, 429) or response.status_code >= 500:
                response.raise_for_status()
            if response.status_code != 200:
                raise PermanentError(f"Omi expected an inline result, got HTTP {response.status_code}.")
            text = response.json().get("text")
            if not isinstance(text, str):
                raise PermanentError("Omi returned no text field.")
            return text
