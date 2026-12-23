import io
import json
import os
from typing import Optional
from urllib.parse import urlencode

import numpy as np
import requests
import soundfile as sf
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from . import APIProvider, PermanentError, register

DEFAULT_API_URL = "wss://api.chariot.in/v1/asr/ws"
SUPPORTED_LANGUAGES = {
    "en", "hi", "bn", "gu", "kn", "ml", "mr", "or", "pa", "sa", "ta", "te",
}
# 256 KiB (~8 s @ 16 kHz mono PCM16): short clips go in a single frame and long-form
# files stay well under WebSocket frame-size limits without client-side chunking.
FRAME_BYTES = 256 * 1024
PERMANENT_WS_CODES = {1008, 4402, 4413}


@register("chariot-ai")
class ChariotProvider(APIProvider):
    """Chariot AI Speech-to-Text (`chariot-ai/chariot-1-asr-realtime`).

    Model announcement: https://chariot.in/news/introducing-chariot-1-asr-realtime/
    API documentation: https://docs.chariot.in/guides/speech-to-text/websocket
    """

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        api_key = (os.getenv("CHARIOT_API_KEY") or "").strip()
        if not api_key:
            raise PermanentError("CHARIOT_API_KEY is not set.")

        if use_url:
            resp = requests.get(sample["row"]["audio"][0]["src"], timeout=120)
            resp.raise_for_status()
            audio, sr = sf.read(io.BytesIO(resp.content), dtype="int16", always_2d=False)
        else:
            audio, sr = sf.read(audio_file_path, dtype="int16", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1).astype("<i2")
        pcm = np.ascontiguousarray(audio, dtype="<i2").tobytes()

        lang = (language or "").strip().lower()
        lang = lang if lang in SUPPORTED_LANGUAGES else "none"
        style = "codemix" if lang in ("en", "none") else "native"

        base_url = (os.getenv("CHARIOT_API_URL") or "").strip() or DEFAULT_API_URL
        query = urlencode({
            "model_type": model_variant,
            "audio_format": f"pcm_{sr}",
            "language": lang,
            "mode": "high_accuracy",
            "style": style,
        })
        ws_url = f"{base_url}{'&' if '?' in base_url else '?'}{query}"

        def _handle(raw) -> Optional[str]:
            if isinstance(raw, (bytes, bytearray)):
                return None
            ev = json.loads(raw)
            if ev.get("type") == "transcript.done":
                return (ev.get("text") or "").strip()
            if ev.get("type") == "error":
                code = ev.get("code")
                cls = PermanentError if code in PERMANENT_WS_CODES else RuntimeError
                raise cls(f"Chariot WS error ({code}): {ev.get('message')}")
            return None

        try:
            with connect(
                ws_url,
                additional_headers={"chariotai-api-key": api_key},
                open_timeout=30,
                ping_timeout=60,
                max_size=16 * 1024 * 1024,
            ) as ws:
                for off in range(0, len(pcm), FRAME_BYTES):
                    ws.send(pcm[off : off + FRAME_BYTES])
                    while True:
                        try:
                            done = _handle(ws.recv(timeout=0))
                            if done is not None:
                                return done
                        except TimeoutError:
                            break
                ws.send(json.dumps({"type": "input.done"}))
                while True:
                    done = _handle(ws.recv())
                    if done is not None:
                        return done
        except ConnectionClosed as exc:
            code = exc.rcvd.code if exc.rcvd else None
            cls = PermanentError if code in PERMANENT_WS_CODES else RuntimeError
            raise cls(f"Chariot WS closed ({code}): {exc}") from exc
