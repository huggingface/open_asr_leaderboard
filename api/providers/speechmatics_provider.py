"""Speechmatics batch transcription via the speechmatics-batch SDK.

Jobs are submitted with synchronous transcription (``wait``): the server holds
the request open and returns the transcript in the same response, so a short
clip needs a single round trip. Jobs still running when the wait elapses, such
as long-form recordings, fall back to polling.
"""

import os
import threading
from typing import Optional

from speechmatics.batch import (
    AuthenticationError,
    BatchError,
    Client,
    FetchData,
    FormatType,
    JobConfig,
    JobError,
    JobStatus,
    JobType,
    TranscriptionConfig,
    TransportError,
)
from speechmatics.batch import TimeoutError as SpeechmaticsTimeoutError

from . import APIProvider, PermanentError, register

# Speechmatics codes that differ from the 2-letter codes used by the datasets.
LANGUAGE_CODES = {
    "zh": "cmn",
}

# Multilingual models: they take language "multi" with the expected language as
# a hint, and apply smart formatting by default (they accept enable_entities only
# for advanced entity detection).
MULTILINGUAL_MODELS = {"melia-1"}

# How long the submit request may block waiting for the job to finish (capped server-side).
SYNC_WAIT_SECONDS = 60

# Overall limit when polling after the sync wait. Long-form recordings run up to
# about an hour, which the SDK's default timeout of one hour does not leave room for.
JOB_TIMEOUT_SECONDS = 3 * 3600

# A single client is shared by all worker threads, so that requests reuse pooled
# connections instead of opening a new TLS connection for every sample.
_client: Optional[Client] = None
_client_lock = threading.Lock()


def _get_client(api_key: str) -> Client:
    global _client
    with _client_lock:
        if _client is None:
            _client = Client(api_key=api_key)
        return _client


def _transcription_config(model: str, language: str) -> TranscriptionConfig:
    language = LANGUAGE_CODES.get(language, language)
    if model in MULTILINGUAL_MODELS:
        return TranscriptionConfig(
            model=model, language="multi", language_hints=[language]
        )
    return TranscriptionConfig(model=model, language=language, enable_entities=True)


def _status_code(error: Exception) -> Optional[int]:
    """HTTP status code of the transport error behind an SDK error, if any."""
    cause = error.__cause__
    return cause.status_code if isinstance(cause, TransportError) else None


def _fetch_failed(client: Client, job_id: str) -> bool:
    """Whether a job failed because Speechmatics could not download its audio URL."""
    try:
        errors = client.get_job_info(job_id, wait=0).errors
    except Exception:
        return False
    return bool(errors) and "failed to fetch file" in errors[-1].message


@register("speechmatics")
class SpeechmaticsProvider(APIProvider):
    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
    ) -> str:
        api_key = os.getenv("SPEECHMATICS_API_KEY")
        if not api_key:
            raise ValueError("SPEECHMATICS_API_KEY environment variable not set")

        audio_url = sample["row"]["audio"][0]["src"] if use_url else None
        config = JobConfig(
            type=JobType.TRANSCRIPTION,
            fetch_data=FetchData(url=audio_url) if audio_url else None,
            transcription_config=_transcription_config(model_variant, language),
        )

        client = _get_client(api_key)
        job_id = None
        try:
            job = client.submit_job(
                None if audio_url else audio_file_path,
                config=config,
                wait=SYNC_WAIT_SECONDS,
                format_type=FormatType.TXT,
            )
            job_id = job.id

            if job.status == JobStatus.DONE:
                if job.transcript is not None:
                    return job.transcript
                return client.get_transcript(job_id, format_type=FormatType.TXT)

            return client.wait_for_completion(
                job_id, format_type=FormatType.TXT, timeout=JOB_TIMEOUT_SECONDS
            )
        except AuthenticationError as e:
            raise ValueError("Invalid Speechmatics API credentials") from e
        except BatchError as e:
            if _status_code(e) == 400:
                # The API rejected the job (Bad request): retrying the same request cannot succeed.
                raise PermanentError(
                    f"Speechmatics API responded with 400 Bad request: {e.__cause__}"
                ) from e
            raise RuntimeError(f"Speechmatics API error: {e}") from e
        except (JobError, SpeechmaticsTimeoutError) as e:
            if audio_url and job_id and _fetch_failed(client, job_id):
                raise PermanentError(
                    f"Could not fetch URL {audio_url}, not retrying"
                ) from e
            raise RuntimeError(f"Speechmatics transcription failed: {e}") from e
