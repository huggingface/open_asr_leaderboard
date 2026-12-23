"""Open ASR Leaderboard API provider adapter for Le Scribe Audio Public REST API v1.

Supports English short-form, Multilingual (French, German, Spanish, Italian, Portuguese, Dutch, ...),
and Long-form (Earnings21, Earnings22, CORAAL) tracks under strict zero data retention (`ephemeral=true`).

- Short clips (<= 125 s): synchronous HTTP 200 in-memory fast-path (no disk, S3, or DB retention).
- Long-form (> 125 s): asynchronous 2-pass pipeline with atomic zero-retention purge on
  `GET /api/v1/public/transcriptions/{file_id}?consume=true` plus defensive
  `DELETE /api/v1/public/transcriptions/{file_id}` cleanup on abort/timeout.

Usage:
    LESCRIBEAUDIO_API_KEY="lsa_api_..." \
    MODEL="lescribeaudio/standard-v2 4" \
    DATASETS="voxpopuli_cleaned_aa:test" \
    bash api/run_api.sh

Supported model variants:
    - lescribeaudio/standard-v2      (Google Cloud Vertex AI ZDR: 1-pass sync <=125s, 2-pass async >125s)
    - lescribeaudio/sovereign-eu-v2  (100% France/EU Mistral AI + OVHcloud AI Endpoints ZDR, outside US Cloud Act)

Environment variables:
    LESCRIBEAUDIO_API_KEY       Required. Bearer API key (`lsa_api_...`).
    LESCRIBEAUDIO_API_URL       Optional. Defaults to `https://lescribeaudio.com/api/v1/public`.
    LESCRIBEAUDIO_POLL_INTERVAL Optional. Polling interval in seconds for long-form jobs (default: 3.0).
    LESCRIBEAUDIO_TIMEOUT       Optional. Per-file timeout in seconds for long-form jobs (default: 3600).
"""

from __future__ import annotations

import io
import mimetypes
import os
import re
import threading
import time
from typing import Optional
from urllib.parse import urlparse

import requests

from . import APIProvider, PermanentError, register

DEFAULT_API_URL = "https://lescribeaudio.com/api/v1/public"
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MiB Public REST API ceiling
MAX_RETRY_WAIT_S = 15.0
MAX_CONSECUTIVE_POLL_ERRORS = 6

VARIANT_TO_INFERENCE_MODE = {
    "standard-v2": "standard",
    "sovereign-eu-v2": "sovereign_eu",
}

_SAFE_LANG_RE = re.compile(r"^[a-z]{2,5}(?:-[a-zA-Z]{2,4})?$")
_SPEAKER_PREFIX_RE = re.compile(
    r"^\s*(?:\*\*[^*\n]{1,90}?:\*\*|(?:Intervenant[e]?|Speaker|Sprecher(?:in)?|Locuteur|Locutrice|Participant[e]?)\s+\d+\s*:)\s*",
    flags=re.IGNORECASE,
)

# Thread-local HTTP sessions preserve TLS + HTTP/1.1 keep-alive across ThreadPoolExecutor workers.
_TLS = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        _TLS.session = sess
    return sess


def _respect_retry_after(response: requests.Response, default_wait: float = 0.0) -> None:
    """Sleeps up to MAX_RETRY_WAIT_S when the API supplies a Retry-After header."""
    raw = (response.headers.get("Retry-After") or "").strip()
    wait_s = default_wait
    if raw:
        try:
            wait_s = float(raw)
        except ValueError:
            wait_s = default_wait
    if wait_s > 0:
        time.sleep(min(wait_s, MAX_RETRY_WAIT_S))


def extract_plain_transcript(payload: dict) -> str:
    """Extracts speaker-label-free spoken text from a completed Le Scribe Audio API payload."""
    if not isinstance(payload, dict):
        return ""

    plain = payload.get("plain_text")
    if isinstance(plain, str) and plain.strip():
        return plain.strip()

    segments = payload.get("segments")
    if isinstance(segments, list) and segments:
        parts = [str(seg.get("text") or "").strip() for seg in segments if isinstance(seg, dict)]
        joined = " ".join(p for p in parts if p).strip()
        if joined:
            return joined

    raw_text = str(payload.get("text") or "").strip()
    if not raw_text:
        return ""
    cleaned_lines = [_SPEAKER_PREFIX_RE.sub("", line).strip() for line in raw_text.splitlines()]
    return " ".join(line for line in cleaned_lines if line).strip()


@register("lescribeaudio")
class LeScribeAudioProvider(APIProvider):
    """Adapter for Le Scribe Audio Public REST API v1 (`/api/v1/public/transcriptions`, ephemeral ZDR)."""

    def __init__(self):
        self.api_key = (os.getenv("LESCRIBEAUDIO_API_KEY") or "").strip()
        self.api_url = (os.getenv("LESCRIBEAUDIO_API_URL") or DEFAULT_API_URL).strip().rstrip("/")
        self.poll_interval = float(os.getenv("LESCRIBEAUDIO_POLL_INTERVAL") or "3.0")
        self.job_timeout = float(os.getenv("LESCRIBEAUDIO_TIMEOUT") or "3600.0")
        self.submit_timeout = float(os.getenv("LESCRIBEAUDIO_SUBMIT_TIMEOUT") or "300.0")

        if not self.api_key:
            raise PermanentError("LESCRIBEAUDIO_API_KEY environment variable not set")

        parsed = urlparse(self.api_url)
        is_local = parsed.hostname in ("127.0.0.1", "localhost")
        if (
            parsed.scheme not in ("https", "http")
            or (parsed.scheme == "http" and not is_local)
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise PermanentError(
                "LESCRIBEAUDIO_API_URL must be an HTTPS URL (or localhost HTTP) without credentials, query, or fragment"
            )

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _poll_long_form(self, status_url: str) -> tuple[dict, bool]:
        """Polls an async ephemeral job until completion, tolerating brief transient HTTP blips."""
        session = _get_session()
        deadline = time.monotonic() + self.job_timeout
        sleep_s = max(1.0, min(self.poll_interval, 10.0))
        consecutive_errors = 0

        while time.monotonic() < deadline:
            try:
                poll_resp = session.get(
                    status_url,
                    params={"consume": "true"},
                    headers=self._headers(),
                    timeout=30,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                consecutive_errors += 1
                if consecutive_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                    raise RuntimeError(f"Le Scribe Audio polling failed after {consecutive_errors} network errors: {exc}") from exc
                time.sleep(min(sleep_s * consecutive_errors, MAX_RETRY_WAIT_S))
                continue

            if 300 <= poll_resp.status_code < 400:
                raise PermanentError("Le Scribe Audio poll returned a redirect; check LESCRIBEAUDIO_API_URL")
            if 400 <= poll_resp.status_code < 500 and poll_resp.status_code not in (408, 429):
                raise PermanentError(
                    f"Le Scribe Audio poll returned HTTP {poll_resp.status_code}: {poll_resp.text[:300]}"
                )
            if poll_resp.status_code in (408, 429) or poll_resp.status_code >= 500:
                consecutive_errors += 1
                if consecutive_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                    poll_resp.raise_for_status()
                _respect_retry_after(poll_resp, default_wait=min(sleep_s * consecutive_errors, MAX_RETRY_WAIT_S))
                continue

            consecutive_errors = 0
            try:
                poll_payload = poll_resp.json()
            except ValueError as exc:
                raise PermanentError("Le Scribe Audio poll returned invalid JSON") from exc

            if not isinstance(poll_payload, dict):
                raise PermanentError("Le Scribe Audio poll returned unexpected non-object JSON")

            status = str(poll_payload.get("status") or "").lower()
            if status == "completed":
                return poll_payload, bool(poll_payload.get("purged") is True)
            if status in ("failed", "error", "cancelled"):
                raise RuntimeError(f"Le Scribe Audio long-form job ended with status={status!r}")

            time.sleep(sleep_s)

        raise RuntimeError(f"Le Scribe Audio long-form job timed out after {self.job_timeout:.0f}s")

    def _resolve_audio_upload(
        self,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool,
    ) -> tuple[str, bytes, str]:
        """Returns `(filename, audio_bytes, mime_type)` ready for multipart upload."""
        if use_url:
            try:
                src_url = sample["row"]["audio"][0]["src"]
            except (KeyError, IndexError, TypeError) as exc:
                raise PermanentError("Sample is missing row.audio[0].src for use_url=True") from exc
            # Fetch client-side so Hugging Face Datasets Server 302 redirects are followed safely
            # (the Le Scribe Audio API rejects 3xx redirects on server-side source_url fetches).
            audio_resp = _get_session().get(src_url, timeout=120)
            audio_resp.raise_for_status()
            audio_bytes = audio_resp.content
            if not audio_bytes:
                raise PermanentError(f"Downloaded empty audio payload from {src_url}")
            if len(audio_bytes) > MAX_UPLOAD_BYTES:
                raise PermanentError(
                    f"Audio payload ({len(audio_bytes)} bytes) exceeds 500 MiB Public API ceiling"
                )
            return "audio.wav", audio_bytes, "audio/wav"

        if audio_file_path:
            if not os.path.exists(audio_file_path):
                raise PermanentError(f"Audio file does not exist: {audio_file_path}")
            size_bytes = os.path.getsize(audio_file_path)
            if size_bytes == 0:
                raise PermanentError(f"Audio file is empty: {audio_file_path}")
            if size_bytes > MAX_UPLOAD_BYTES:
                raise PermanentError(
                    f"Audio file ({size_bytes} bytes) exceeds 500 MiB Public API ceiling"
                )
            filename = os.path.basename(audio_file_path) or "audio.wav"
            mime_type = mimetypes.guess_type(filename)[0] or "audio/wav"
            with open(audio_file_path, "rb") as audio_fh:
                audio_bytes = audio_fh.read()
            return filename, audio_bytes, mime_type

        if isinstance(sample, dict) and isinstance(sample.get("audio"), dict):
            import soundfile as sf

            buf = io.BytesIO()
            sf.write(
                buf,
                sample["audio"]["array"],
                int(sample["audio"]["sampling_rate"]),
                format="WAV",
                subtype="PCM_16",
            )
            return "audio.wav", buf.getvalue(), "audio/wav"

        raise PermanentError("LeScribeAudioProvider requires audio_file_path, use_url=True, or sample['audio']")

    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        variant = (model_variant or "standard-v2").strip()
        if variant not in VARIANT_TO_INFERENCE_MODE:
            supported = ", ".join(f"lescribeaudio/{v}" for v in sorted(VARIANT_TO_INFERENCE_MODE))
            raise PermanentError(f"Unknown model variant {variant!r}; supported: {supported}")

        if prompt is None or prompt == "" or prompt.strip().lower() == "full":
            verbatim_mode = "full"
        elif prompt.strip().lower() == "clean":
            verbatim_mode = "clean"
        else:
            raise PermanentError(
                "LeScribeAudioProvider only accepts transcription mode switches ('full' or 'clean'), not arbitrary prompts"
            )

        inference_mode = VARIANT_TO_INFERENCE_MODE[variant]
        filename, audio_bytes, mime_type = self._resolve_audio_upload(audio_file_path, sample, use_url)

        form_data = {
            "verbatim_mode": verbatim_mode,
            "inference_mode": inference_mode,
            "generate_summary": "false",
            "ephemeral": "true",
        }
        cleaned_lang = (language or "").strip().lower()
        if cleaned_lang and _SAFE_LANG_RE.match(cleaned_lang):
            form_data["language"] = cleaned_lang

        endpoint = f"{self.api_url}/transcriptions"
        session = _get_session()
        submit_resp = session.post(
            endpoint,
            headers=self._headers(),
            files={"file": (filename, audio_bytes, mime_type)},
            data=form_data,
            timeout=self.submit_timeout,
            allow_redirects=False,
        )

        if 300 <= submit_resp.status_code < 400:
            raise PermanentError("Le Scribe Audio returned a redirect; check LESCRIBEAUDIO_API_URL")
        if 400 <= submit_resp.status_code < 500 and submit_resp.status_code not in (408, 429):
            raise PermanentError(
                f"Le Scribe Audio submit returned HTTP {submit_resp.status_code}: {submit_resp.text[:300]}"
            )
        if submit_resp.status_code in (429, 503):
            _respect_retry_after(submit_resp)
        submit_resp.raise_for_status()

        try:
            payload = submit_resp.json()
        except ValueError as exc:
            raise PermanentError("Le Scribe Audio submit returned invalid JSON") from exc

        if not isinstance(payload, dict):
            raise PermanentError("Le Scribe Audio submit returned unexpected non-object JSON")

        # Short-form synchronous zero-retention fast-path (<= 125 s -> HTTP 200, purged in memory)
        if submit_resp.status_code == 200 and str(payload.get("status") or "").lower() == "completed":
            return extract_plain_transcript(payload)

        # Long-form asynchronous 2-pass ephemeral job (> 125 s -> HTTP 202 + file_id)
        file_id = payload.get("file_id")
        if not isinstance(file_id, str) or not file_id:
            raise PermanentError("Le Scribe Audio async submit response missing 'file_id'")

        status_url = f"{endpoint}/{file_id}"
        already_purged = False
        try:
            poll_payload, already_purged = self._poll_long_form(status_url)
            return extract_plain_transcript(poll_payload)
        finally:
            if not already_purged:
                try:
                    session.delete(
                        status_url,
                        headers=self._headers(),
                        timeout=15,
                        allow_redirects=False,
                    )
                except requests.RequestException:
                    pass  # Server-side 1-hour ephemeral TTL sweeper also guarantees cleanup.
