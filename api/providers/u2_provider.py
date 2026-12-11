"""U2-ASR through the public MaaS realtime WebSocket API."""

import asyncio
import io
import json
import os
from typing import Optional

import numpy as np
import soundfile as sf
from websockets.asyncio.client import connect

from . import APIProvider, PermanentError, register


ENDPOINT = "wss://maas-api.unisound.com/v2/audio/asr/realtime?model=u2-asr"
LANGUAGES = {
    "en": "en-US",
    "de": "de-DE",
    "it": "it-IT",
    "pt": "pt-BR",
    "es": "es-MX",
    "fr": "fr-FR",
}
SAMPLE_RATE = 16000
FRAME_BYTES = 1280


def read_pcm(path):
    try:
        with sf.SoundFile(path) as audio:
            if audio.format not in ("WAV", "WAVEX"):
                raise PermanentError("U2-ASR requires a WAV file")
            if audio.samplerate != SAMPLE_RATE or audio.channels != 1:
                raise PermanentError("U2-ASR requires mono 16000 Hz audio")
            if len(audio) == 0:
                raise PermanentError("U2-ASR requires non-empty audio")
            samples = audio.read(dtype="float32")
        if not np.isfinite(samples).all():
            raise PermanentError("U2-ASR requires finite audio samples")
        output = io.BytesIO()
        sf.write(output, samples, SAMPLE_RATE, format="RAW", subtype="PCM_16", endian="LITTLE")
        return output.getvalue()
    except PermanentError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError):
        raise PermanentError("U2-ASR could not read the audio file") from None


async def exchange(pcm, language, key):
    start = {
        "type": "start",
        "data": {
            "format": "pcm",
            "sample": "16k",
            "language": language,
            "variable": "false",
            "punctuation": "false",
            "post_proc": "false",
            "speaker_separate": "false",
            "enable_auto_lang": "false",
        },
    }
    async with connect(
        ENDPOINT,
        additional_headers={"Authorization": "Bearer " + key},
        open_timeout=30,
        close_timeout=5,
        max_size=1024 * 1024,
        compression=None,
        ping_timeout=None,
    ) as ws:
        await ws.send(json.dumps(start))

        async def send_audio():
            for offset in range(0, len(pcm), FRAME_BYTES):
                await ws.send(pcm[offset:offset + FRAME_BYTES])
            await ws.send(json.dumps({"type": "end"}))

        async def receive_text():
            parts = []
            while True:
                message = json.loads(await ws.recv())
                status = message.get("base_resp", {}).get("status_code")
                if type(status) is not int or status != 0:
                    raise RuntimeError("MaaS ASR request failed")
                if message.get("type") == "fixed":
                    text = message.get("text")
                    if not isinstance(text, str):
                        raise RuntimeError("MaaS ASR returned an invalid transcript")
                    if text:
                        parts.append(text)
                if message.get("end") is True:
                    return " ".join(parts)

        tasks = [asyncio.create_task(send_audio()), asyncio.create_task(receive_text())]
        try:
            async with asyncio.timeout(max(180, len(pcm) / (SAMPLE_RATE * 2) + 120)):
                _, text = await asyncio.gather(*tasks)
                return text
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@register("U2")
class U2Provider(APIProvider):
    def transcribe(
        self, model_variant: str, audio_file_path: Optional[str], sample: dict,
        use_url: bool = False, language: str = "en", prompt: Optional[str] = None,
    ) -> str:
        # The sample may contain a reference transcript; never read or send it.
        if model_variant != "U2-ASR":
            raise PermanentError("Unsupported U2-ASR model variant")
        if language not in LANGUAGES:
            raise PermanentError("Unsupported U2-ASR evaluation language")
        if use_url or not audio_file_path:
            raise PermanentError("U2-ASR requires a local audio file")
        if prompt is not None:
            raise PermanentError("U2-ASR evaluation does not use prompts")
        key = os.environ.get("U2_ASR_API_KEY", "").strip()
        if not key or any(char.isspace() for char in key):
            raise PermanentError("Set U2_ASR_API_KEY privately before evaluation")
        pcm = read_pcm(audio_file_path)
        try:
            return asyncio.run(exchange(pcm, LANGUAGES[language], key))
        except Exception:
            # Let the official runner retry without exposing response bodies or headers.
            raise RuntimeError("MaaS U2-ASR transcription failed") from None
