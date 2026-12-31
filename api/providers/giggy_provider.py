import os
from typing import Optional

import requests

from . import APIProvider, PermanentError, register

# Giggy STT: POST /v1/audio/transcriptions (model "giggy-stt").
# Auth uses xi-api-key. WAV uploads support up to 12 hours (others up to 3h / 500 MB).
# run_api.sh passes GIGGY_API_URL even when unset (as ""), so an empty value means the default.
ENDPOINT = os.getenv("GIGGY_API_URL") or "https://api.giggy.ai/v1/audio/transcriptions"
SUPPORTED_MODELS = frozenset({"giggy-stt"})


@register("giggy")
class GiggyProvider(APIProvider):
    def _post(self, model: str, file_tuple: tuple, api_key: str, language: Optional[str]) -> str:
        data = {
            "model": model,
            "response_format": "json",
        }
        if language:
            data["language"] = language
        resp = requests.post(
            ENDPOINT,
            headers={"xi-api-key": api_key},
            data=data,
            files={"file": file_tuple},
            timeout=300,
        )
        if resp.status_code in (400, 401, 403, 404, 413):
            raise PermanentError(f"Giggy API {resp.status_code}: {resp.text[:300]}")
        resp.raise_for_status()  # 429 / 5xx are retried by transcribe_with_retry()
        if "application/json" in resp.headers.get("content-type", ""):
            return (resp.json().get("text") or "").strip()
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
            return self._post(model_variant, ("audio.wav", raw.content, "audio/wav"), api_key, language)
        if audio_file_path is None:
            raise PermanentError("GiggyProvider requires audio_file_path or use_url=True")
        with open(audio_file_path, "rb") as audio_file:
            filename = os.path.basename(audio_file_path)
            return self._post(model_variant, (filename, audio_file, "audio/wav"), api_key, language)
