import io
import itertools
import json
import os
import time

import numpy as np
import requests
import soundfile as sf

from . import APIProvider, PermanentError, register

# Murf Speech to Text with Finch-Global (https://murf.ai/api/docs/models/finch).
#
# `murf/finch-global-1.0` sends each clip, whole, to the file transcription endpoint
# (https://murf.ai/api/docs/speech-to-text/file-transcription):
#   - POST https://us-east.api.murf.ai/v1/transcription/speech-to-text, multipart, with `model`,
#     `language_code` and `timestamps_granularity=none`; the key goes in the `api-key` header;
#   - the clip is sent as 16 kHz mono FLAC;
#   - a job still running after the 600 s synchronous wait is polled by its transcription_id;
#   - recordings longer than the endpoint's one-hour limit are cut at quiet points into parts
#     under that limit, sent one after another, and the transcripts joined.
# Background voice cancellation (`bvc`) is off. Settings are identical for every dataset and there is no prompt.
#
# `murf/finch-global-1.0-streaming` streams the same clip over the realtime WebSocket
# (https://murf.ai/api/docs/speech-to-text/streaming), the interface a voice agent uses:
#   - connect to wss://us-east.api.murf.ai/v1/transcription/stream-input with `model`, `language`,
#     `commit_mode=manual` (the clip is one turn, ended by CloseStream), `bvc=false` and
#     `text_formatting=true`;
#   - send 16 kHz mono 16-bit PCM in 100 ms binary frames, then {"type": "CloseStream"};
#   - read `final` messages until the server closes with 1000, and join them in order.
# Frames are sent at real-time pace, as Murf's streaming guide does; the harness times each request,
# so this variant's RTFx is at most 1. MURF_STREAMING_PACE=0 sends frames as fast as the socket takes them.
#
# Finch-Global transcribes en, de, es, fr, it, pt and nl. Audio without speech returns an empty transcript,
# which is reported as "." so that run_eval.py does not count it as a failed request.
# run_api.sh passes MURF_API_URL even when unset (as ""), so an empty value means the default host.

HOST = os.getenv("MURF_API_URL") or "us-east.api.murf.ai"
INDIC_HOST = os.getenv("MURF_INDIC_API_URL") or "in.api.murf.ai"
STREAM_PATH = "/v1/transcription/stream-input"
FILE_PATH = "/v1/transcription/speech-to-text"
SR = 16000
FRAME_MS = 100
LANGUAGES = {"en", "de", "es", "fr", "it", "pt", "nl"}
INDIC_LANGUAGES = {"hi"}
# Finch-Indic's output script: omitted = code-mixed (English words in Latin script), "native" or "romanized"
INDIC_MODE = os.getenv("MURF_INDIC_MODE", "native")  # native scored best on Monsoon Hindi (4.99% vs 5.92% code-mixed)

# variant -> (API model, transport)
VARIANTS = {
    "finch-global-1.0": ("finch_global_1.0", "file"),
    "finch-global-1.0-streaming": ("finch_global_1.0", "stream"),
    "finch-indic-1.0": ("finch_indic_1.0", "file"),
}
MODEL_LANGUAGES = {"finch_global_1.0": LANGUAGES, "finch_indic_1.0": INDIC_LANGUAGES}

STREAM_PARAMS = {"commit_mode": "manual", "bvc": "false", "text_formatting": "true"}

# WebSocket close codes (https://murf.ai/api/docs/speech-to-text/errors).
CLOSE_BAD_KEY = 4001
CLOSE_BAD_PARAMS = 4002
CLOSE_CONCURRENCY = 4004  # all streaming slots in use: wait and reconnect
PERMANENT_CLOSE = {CLOSE_BAD_KEY, CLOSE_BAD_PARAMS}

# File endpoint statuses: retrying cannot help a bad key, request or file.
PERMANENT_STATUS = {400, 401, 402, 403, 404, 413, 415, 422}
WAIT_STATUS = {429, 500, 502, 503, 504}

MAX_FILE_S = 3600  # the file endpoint's audio length limit
PART_S = 3300  # target length of each part of a longer recording
SEARCH_S = 15  # each cut is moved to the quietest 100 ms within this many seconds of its target
POLL_S = 5

MAX_WAIT_S = 300  # how long a request may wait for a free slot before giving up
MAX_DELAY_S = 30


def _load_pcm16(audio_file_path: str | None, sample: dict, use_url: bool) -> np.ndarray:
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


def _split(pcm: np.ndarray) -> list:
    """Cut a recording longer than the file endpoint's limit at quiet points into parts under it."""
    if len(pcm) <= MAX_FILE_S * SR:
        return [pcm]
    n_parts = int(np.ceil(len(pcm) / (PART_S * SR)))
    step = len(pcm) // n_parts
    frame = SR // 10
    cuts = [0]
    for k in range(1, n_parts):
        target = k * step
        window = int(SEARCH_S * SR)
        lo, hi = max(cuts[-1] + frame, target - window), min(len(pcm) - frame, target + window)
        starts = np.arange(lo, hi, frame)
        energy = [float(np.mean(np.abs(pcm[i : i + frame].astype(np.float32)))) for i in starts]
        cuts.append(int(starts[int(np.argmin(energy))]))
    cuts.append(len(pcm))
    return [pcm[a:b] for a, b in itertools.pairwise(cuts)]


@register("murf")
class MurfProvider(APIProvider):
    # ── Streaming (WebSocket) ────────────────────────────────────────────────
    def _stream(self, model: str, language: str, pcm: np.ndarray, api_key: str) -> str:
        from websockets.exceptions import ConnectionClosed, InvalidStatus
        from websockets.sync.client import connect

        pace = os.getenv("MURF_STREAMING_PACE", "1") != "0"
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
    def _poll(self, transcription_id: str, api_key: str, host: str = HOST) -> dict:
        url = f"https://{host}{FILE_PATH}/transcripts/{transcription_id}"
        while True:
            time.sleep(POLL_S)
            resp = requests.get(url, headers={"api-key": api_key}, timeout=60)
            if resp.status_code in WAIT_STATUS:
                continue
            resp.raise_for_status()
            body = resp.json()
            status = body.get("status")
            if status == "completed":
                return body.get("result") or {}
            if status not in ("queued", "processing", "running", "pending", None):
                raise RuntimeError(f"Murf transcription {transcription_id} {status}: {json.dumps(body)[:300]}")

    def _file_part(self, model: str, language: str, pcm: np.ndarray, api_key: str) -> str:
        buf = io.BytesIO()
        sf.write(buf, pcm, SR, format="FLAC")
        indic = model == "finch_indic_1.0"
        host = INDIC_HOST if indic else HOST
        url = f"https://{host}{FILE_PATH}"
        fields = {"model": model, "language_code": language, "timestamps_granularity": "none"}
        if indic and INDIC_MODE:
            fields["mode"] = INDIC_MODE
        deadline = time.monotonic() + MAX_WAIT_S
        delay = 1.0
        while True:
            resp = requests.post(
                url,
                headers={"api-key": api_key},
                data=fields,
                files={"file": ("audio.flac", buf.getvalue(), "audio/flac")},
                timeout=(10, 660),
            )
            if resp.status_code == 200:
                body = resp.json()  # a 200 can still carry a failure after keepalive spaces
                detail = body.get("detail")
                if detail:
                    if isinstance(detail, str) and "timed out" in detail and body.get("transcription_id"):
                        body = self._poll(body["transcription_id"], api_key, host)  # still running: poll for it
                    else:
                        raise RuntimeError(f"Murf file transcription failed: {json.dumps(detail)[:300]}")
                for w in body.get("warnings") or []:
                    print(f"Murf warning: {json.dumps(w)[:200]}")
                return (body.get("text") or "").strip()
            if resp.status_code in PERMANENT_STATUS:
                raise PermanentError(f"Murf API {resp.status_code}: {resp.text[:300]}")
            if resp.status_code not in WAIT_STATUS:
                resp.raise_for_status()
            if time.monotonic() + delay > deadline:
                raise RuntimeError(f"Murf API still {resp.status_code} after {MAX_WAIT_S} s: {resp.text[:200]}")
            time.sleep(delay)
            delay = min(delay * 2, MAX_DELAY_S)

    def _file(self, model: str, language: str, pcm: np.ndarray, api_key: str) -> str:
        texts = [self._file_part(model, language, part, api_key) for part in _split(pcm)]
        return " ".join(t for t in texts if t) or "."

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: str | None,
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: str | None = None,
    ) -> str:
        api_key = os.getenv("MURF_API_KEY")
        if not api_key:
            raise ValueError("MURF_API_KEY environment variable not set")
        if model_variant not in VARIANTS:
            raise PermanentError(f"Unknown Murf model 'murf/{model_variant}'. Known: " + ", ".join(f"murf/{v}" for v in VARIANTS))
        model, transport = VARIANTS[model_variant]
        language = (language or "en").lower()
        supported = MODEL_LANGUAGES[model]
        if language not in supported:
            raise PermanentError(f"{model} does not transcribe '{language}'. Supported: {sorted(supported)}")
        if prompt:
            raise PermanentError("Finch takes no prompt")
        pcm = _load_pcm16(audio_file_path, sample, use_url)
        if transport == "stream":
            return self._stream(model, language, pcm, api_key)
        return self._file(model, language, pcm, api_key)
