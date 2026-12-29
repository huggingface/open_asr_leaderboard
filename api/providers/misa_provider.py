import os
from typing import Optional

import requests

from . import APIProvider, PermanentError, register


@register("misa")
class MisaProvider(APIProvider):
    """MISA ASR. Model variants: "misa-asr-2.0-nano" (Vietnamese). No API key is needed.
    Env: MISA_API_URL (default: the public Hugging Face Space of the model)."""

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        if language != "vi":
            raise PermanentError(f"MISA {model_variant} supports Vietnamese only, got '{language}'.")
        base = (os.getenv("MISA_API_URL") or "https://quangdung-misa-asr-2-0-nano-api.hf.space").rstrip("/")
        if use_url:
            audio = requests.get(sample["row"]["audio"][0]["src"], timeout=60).content
        else:
            with open(audio_file_path, "rb") as f:
                audio = f.read()
        r = requests.post(
            f"{base}/v1/audio/transcriptions",
            files={"file": ("audio.wav", audio)},
            data={"model": model_variant, "language": language},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["text"]
