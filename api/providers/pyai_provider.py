import os
import tempfile
from typing import Optional

import numpy as np
import requests
import soundfile as sf

from . import APIProvider, PermanentError, register

DEFAULT_API_BASE = "https://api.pyai.com"

# Keep each multipart upload safely below typical 25 MB request limits by
# splitting long recordings (~10 minute chunks, ~19 MB at 16 kHz PCM16 WAV)
# at the quietest frame near each boundary so words are rarely cut.
MAX_UPLOAD_BYTES = 24 * 1024 * 1024
CHUNK_S = 600
SEARCH_S = 30
FRAME_S = 0.1

_MODEL_ALIASES = {
    "hear": "pyai-hear",
    "pyai-hear": "pyai-hear",
}


def _chunk_bounds(audio: np.ndarray, sr: int) -> list[int]:
    """Return sample offsets splitting `audio` into ~CHUNK_S pieces at low-energy points."""
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    frame = max(1, int(FRAME_S * sr))
    n_frames = len(mono) // frame
    if n_frames == 0:
        return [0, len(audio)]

    energy = np.square(mono[: n_frames * frame].reshape(n_frames, frame)).mean(axis=1)
    bounds, start = [0], 0
    while len(audio) - start > (CHUNK_S + SEARCH_S) * sr:
        target = (start + CHUNK_S * sr) // frame
        lo = max(start // frame + 1, target - int(SEARCH_S / FRAME_S))
        hi = min(target, n_frames - 1)
        if lo > hi:
            break
        cut = (lo + int(np.argmin(energy[lo : hi + 1]))) * frame
        bounds.append(cut)
        start = cut
    bounds.append(len(audio))
    return bounds


@register("pyai")
class PyAIProvider(APIProvider):
    """PyAI Hear Speech-to-Text API (OpenAI-compatible /v1/audio/transcriptions).

    Docs: https://pyai.com
    Environment variable: PYAI_API_KEY
    Model ID: pyai/pyai-hear (EN and FR parity)
    """

    def _endpoint(self) -> str:
        base = os.getenv("PYAI_API_BASE", DEFAULT_API_BASE).rstrip("/")
        return f"{base}/v1/audio/transcriptions"

    def _post_audio(
        self,
        api_key: str,
        model: str,
        filename: str,
        audio_bytes: bytes,
        language: str,
        prompt: Optional[str],
    ) -> str:
        data = {
            "model": model,
            "response_format": "json",
        }
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt

        response = requests.post(
            self._endpoint(),
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (filename, audio_bytes, "audio/wav")},
            data=data,
            timeout=300,
        )

        if response.status_code in (401, 402, 403):
            raise PermanentError(
                f"PyAI API refused request ({response.status_code}): {response.text[:300]}"
            )
        if response.status_code == 429:
            raise RuntimeError(f"PyAI API rate limited (429): {response.text[:300]}")
        if not response.ok:
            raise RuntimeError(
                f"PyAI API error ({response.status_code}): {response.text[:300]}"
            )

        payload = response.json()
        return str(payload.get("text", "")).strip()

    def _transcribe_chunked(
        self,
        api_key: str,
        model: str,
        audio_file_path: str,
        language: str,
        prompt: Optional[str],
    ) -> str:
        audio, sr = sf.read(audio_file_path, dtype="float32")
        bounds = _chunk_bounds(audio, sr)
        texts: list[str] = []
        for idx, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            with tempfile.NamedTemporaryFile(suffix=".wav") as chunk_file:
                sf.write(chunk_file.name, audio[start:end], sr, format="WAV")
                with open(chunk_file.name, "rb") as f:
                    chunk_bytes = f.read()
            text = self._post_audio(
                api_key=api_key,
                model=model,
                filename=f"chunk_{idx}.wav",
                audio_bytes=chunk_bytes,
                language=language,
                prompt=prompt,
            )
            if text:
                texts.append(text)
        return " ".join(texts)

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        api_key = os.getenv("PYAI_API_KEY")
        if not api_key:
            raise PermanentError("PYAI_API_KEY environment variable not set")

        model = _MODEL_ALIASES.get(model_variant, model_variant)

        if use_url:
            audio_url = sample["row"]["audio"][0]["src"]
            resp = requests.get(audio_url, timeout=120)
            if not resp.ok:
                raise PermanentError(f"Failed to fetch audio URL ({resp.status_code})")
            audio_bytes = resp.content
            if len(audio_bytes) > MAX_UPLOAD_BYTES:
                with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                    tmp.write(audio_bytes)
                    tmp.flush()
                    return self._transcribe_chunked(
                        api_key, model, tmp.name, language, prompt
                    )
            return self._post_audio(
                api_key=api_key,
                model=model,
                filename="audio.wav",
                audio_bytes=audio_bytes,
                language=language,
                prompt=prompt,
            )

        if not audio_file_path:
            raise PermanentError("audio_file_path is required when use_url=False")

        if os.path.getsize(audio_file_path) > MAX_UPLOAD_BYTES:
            return self._transcribe_chunked(
                api_key, model, audio_file_path, language, prompt
            )

        with open(audio_file_path, "rb") as f:
            audio_bytes = f.read()

        return self._post_audio(
            api_key=api_key,
            model=model,
            filename=os.path.basename(audio_file_path) or "audio.wav",
            audio_bytes=audio_bytes,
            language=language,
            prompt=prompt,
        )
