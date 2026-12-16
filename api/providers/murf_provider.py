import io
import json
import os
import time
from typing import Optional

import numpy as np
import requests
import soundfile as sf

from . import APIProvider, PermanentError, register

# Murf Speech to Text with Finch-Global (https://murf.ai/api/docs/models/finch).
#
# `murf/finch-global-1.0` streams each clip over the realtime WebSocket
# (https://murf.ai/api/docs/speech-to-text/streaming), the interface a voice agent uses:
#   - connect to wss://us-east.api.murf.ai/v1/transcription/stream-input with `model`, `language`,
#     `commit_mode=manual` (the clip is one turn, ended by CloseStream), `bvc=false` and
#     `text_formatting=true`; the key goes in the `api-key` handshake header, never in the URL;
#   - send 16 kHz mono 16-bit PCM in 100 ms binary frames, then {"type": "CloseStream"};
#   - read `final` messages until the server closes with 1000, and join them in order.
# Settings are identical for every dataset and there is no prompt.
#
# Pacing: the harness times each request, so real-time pacing caps RTFx at 1. Frames are sent as fast
# as the socket takes them by default; MURF_STREAMING_PACE=1 sends them at real-time pace instead.
#
# `murf/finch-global-1.0-file` sends the same clip to the file transcription endpoint
# (https://murf.ai/api/docs/speech-to-text/file-transcription), as a reference for comparing transports.
#
# Finch-Global transcribes en, de, es, fr, it, pt and nl. Audio without speech returns an empty transcript,
# which is reported as "." so that run_eval.py does not count it as a failed request.
# run_api.sh passes MURF_API_URL even when unset (as ""), so an empty value means the default host.

HOST = os.getenv("MURF_API_URL") or "us-east.api.murf.ai"
STREAM_PATH = "/v1/transcription/stream-input"
FILE_PATH = "/v1/transcription/speech-to-text"
SR = 16000
FRAME_MS = 100
LANGUAGES = {"en", "de", "es", "fr", "it", "pt", "nl"}

# variant -> (API model, transport)
VARIANTS = {
    "finch-global-1.0": ("finch_global_1.0", "stream"),
    "finch-global-1.0-file": ("finch_global_1.0", "file"),
}

STREAM_PARAMS = {"commit_mode": "manual", "bvc": "false", "text_formatting": "true"}

# WebSocket close codes (https://murf.ai/api/docs/speech-to-text/errors).
CLOSE_BAD_KEY = 4001
CLOSE_BAD_PARAMS = 4002
CLOSE_CONCURRENCY = 4004  # all streaming slots in use: wait and reconnect
PERMANENT_CLOSE = {CLOSE_BAD_KEY, CLOSE_BAD_PARAMS}

# File endpoint statuses: retrying cannot help a bad key, request or file.
PERMANENT_STATUS = {400, 401, 402, 403, 404, 413, 415, 422}
WAIT_STATUS = {429, 500, 502, 503, 504}

MAX_WAIT_S = 300  # how long a request may wait for a free slot before giving up
MAX_DELAY_S = 30


def _load_pcm16(audio_file_path: Optional[str], sample: dict, use_url: bool) -> np.ndarray:
    """Return the clip as 16 kHz mono int16 samples."""
    if use_url:
        raw = requests.get(sample["row"]["audio"][0]["src"], timeout=120).content
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
    elif audio_file_path is not None:
        audio, sr = sf.read(audio_file_path, dtype="float32")
    else:
        audio, sr = np.asarray(sample["audio"]["array"], dtype="float32"), sample["audio"]["sampling_rate"]
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


@register("murf")
class MurfProvider(APIProvider):
    # ── Streaming (WebSocket) ────────────────────────────────────────────────
    def _stream(self, model: str, language: str, pcm: np.ndarray, api_key: str) -> str:
        from websockets.exceptions import ConnectionClosed, InvalidStatus
        from websockets.sync.client import connect

        pace = os.getenv("MURF_STREAMING_PACE", "0") == "1"
        query = "&".join(f"{k}={v}" for k, v in {"model": model, "language": language, **STREAM_PARAMS}.items())
        url = os.getenv("MURF_STREAM_URL") or f"wss://{HOST}{STREAM_PATH}"
        url = f"{url}?{query}"
        data = pcm.tobytes()
        frame_bytes = SR * FRAME_MS // 1000 * 2

        deadline = time.monotonic() + MAX_WAIT_S
        delay = 1.0
        while True:
            finals = []
            try:
                with connect(
                    url,
                    additional_headers={"api-key": api_key},
                    open_timeout=30,
                    close_timeout=30,
                    max_size=None,
                ) as ws:
                    for offset in range(0, len(data), frame_bytes):
                        ws.send(data[offset : offset + frame_bytes])
                        if pace:
                            time.sleep(FRAME_MS / 1000)
                    ws.send(json.dumps({"type": "CloseStream"}))
                    for raw in ws:  # ends when the server closes the socket
                        if isinstance(raw, (bytes, bytearray)):
                            continue
                        event = json.loads(raw)
                        kind = event.get("type")
                        if kind == "final":
                            finals.append((event.get("transcript") or "").strip())
                        elif kind == "Error":
                            raise RuntimeError(f"Murf streaming error: {json.dumps(event)[:300]}")
                return " ".join(t for t in finals if t) or "."
            except InvalidStatus as e:
                status = e.response.status_code
                if status in PERMANENT_STATUS:
                    raise PermanentError(f"Murf streaming handshake {status}")
                error = f"handshake {status}"
            except ConnectionClosed as e:
                code = e.rcvd.code if e.rcvd else None
                if code in PERMANENT_CLOSE:
                    raise PermanentError(f"Murf streaming closed {code}: {e.rcvd.reason}")
                if code != CLOSE_CONCURRENCY:
                    raise RuntimeError(f"Murf streaming closed early ({code})")  # transcribe_with_retry retries
                error = f"close {code} (streaming slots full)"
            if time.monotonic() + delay > deadline:
                raise RuntimeError(f"Murf streaming unavailable after {MAX_WAIT_S} s ({error})")
            time.sleep(delay)
            delay = min(delay * 2, MAX_DELAY_S)

    # ── File transcription (HTTPS) ───────────────────────────────────────────
    def _file(self, model: str, language: str, pcm: np.ndarray, api_key: str) -> str:
        buf = io.BytesIO()
        sf.write(buf, pcm, SR, format="FLAC")
        url = f"https://{HOST}{FILE_PATH}"
        deadline = time.monotonic() + MAX_WAIT_S
        delay = 1.0
        while True:
            resp = requests.post(
                url,
                headers={"api-key": api_key},
                data={"model": model, "language_code": language, "timestamps_granularity": "none"},
                files={"file": ("audio.flac", buf.getvalue(), "audio/flac")},
                timeout=(10, 660),
            )
            if resp.status_code == 200:
                body = resp.json()  # a 200 can still carry a failure after keepalive spaces
                detail = body.get("detail")
                if detail:
                    raise RuntimeError(f"Murf file transcription failed: {json.dumps(detail)[:300]}")
                return (body.get("text") or "").strip() or "."
            if resp.status_code in PERMANENT_STATUS:
                raise PermanentError(f"Murf API {resp.status_code}: {resp.text[:300]}")
            if resp.status_code not in WAIT_STATUS:
                resp.raise_for_status()
            if time.monotonic() + delay > deadline:
                raise RuntimeError(f"Murf API still {resp.status_code} after {MAX_WAIT_S} s: {resp.text[:200]}")
            time.sleep(delay)
            delay = min(delay * 2, MAX_DELAY_S)

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        api_key = os.getenv("MURF_API_KEY")
        if not api_key:
            raise ValueError("MURF_API_KEY environment variable not set")
        if model_variant not in VARIANTS:
            raise PermanentError(f"Unknown Murf model 'murf/{model_variant}'. Known: " + ", ".join(f"murf/{v}" for v in VARIANTS))
        language = (language or "en").lower()
        if language not in LANGUAGES:
            raise PermanentError(f"Finch-Global does not transcribe '{language}'. Supported: {sorted(LANGUAGES)}")
        if prompt:
            raise PermanentError("Finch-Global takes no prompt")
        model, transport = VARIANTS[model_variant]
        pcm = _load_pcm16(audio_file_path, sample, use_url)
        if transport == "stream":
            return self._stream(model, language, pcm, api_key)
        return self._file(model, language, pcm, api_key)
