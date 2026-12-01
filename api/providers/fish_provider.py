import os
from typing import Optional

import requests

from . import APIProvider, PermanentError, register


@register("fish")
class FishAudioProvider(APIProvider):
    """Fish Audio STT. Model variants: "transcribe-1-pro". Env: FISH_API_KEY."""

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {os.environ['FISH_API_KEY']}",
            "model": model_variant,
        }
        # diarize/tag_audio_events off: avoids inline <|speaker:N|> markers the normalizer doesn't strip.
        data = {"language": language or "en", "diarize": "false", "tag_audio_events": "false"}
        if use_url:
            audio_bytes = requests.get(sample["row"]["audio"][0]["src"], timeout=60).content
        else:
            with open(audio_file_path, "rb") as f:
                audio_bytes = f.read()
        files = {"audio": ("audio.wav", audio_bytes)}
        r = requests.post(
            "https://api.fish.audio/v1/asr",
            headers=headers,
            files=files,
            data=data,
            timeout=(10, 900),
        )
        if r.status_code in (400, 401, 402, 413, 415):
            raise PermanentError(f"Fish Audio API returned {r.status_code}: {r.text}")
        r.raise_for_status()
        return r.json()["text"]
