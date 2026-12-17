"""Offline tests for api/providers/murf_provider.py: the file variant against a fake HTTP client,
the streaming variant against a mock Finch WebSocket server.

Run from the repo root: pytest tests/test_murf_provider.py
"""
import json
import os
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
os.environ["no_proxy"] = os.environ["NO_PROXY"] + ",localhost,127.0.0.1"

from websockets.sync.server import serve  # noqa: E402

from providers import PermanentError, get_provider  # noqa: E402
import providers.murf_provider as murf  # noqa: E402


class MockFinch:
    """Records each session and answers as configured."""

    def __init__(self, behaviour="ok"):
        self.behaviour = behaviour  # ok | two_finals | empty | bad_key | busy_once | drop
        self.sessions = []
        self.busy_left = 1

    def handler(self, ws):
        req = ws.request
        session = {"query": parse_qs(urlparse(req.path).query), "headers": dict(req.headers), "bytes": 0, "frames": 0}
        self.sessions.append(session)
        if self.behaviour == "bad_key":
            ws.close(4001, "invalid api key")
            return
        if self.behaviour == "busy_once" and self.busy_left:
            self.busy_left -= 1
            ws.close(4004, "concurrency limit reached")
            return
        ws.send(json.dumps({"type": "SessionStarted", "commit_mode": "manual"}))
        for msg in ws:
            if isinstance(msg, bytes):
                session["bytes"] += len(msg)
                session["frames"] += 1
                if self.behaviour == "drop":
                    ws.close(1011, "internal error")
                    return
                continue
            if json.loads(msg).get("type") == "CloseStream":
                if self.behaviour == "two_finals":
                    ws.send(json.dumps({"type": "final", "transcript": "hello there"}))
                    ws.send(json.dumps({"type": "final", "transcript": "general kenobi"}))
                elif self.behaviour == "empty":
                    ws.send(json.dumps({"type": "final", "transcript": ""}))
                else:
                    ws.send(json.dumps({"type": "partial", "transcript": "hello"}))
                    ws.send(json.dumps({"type": "final", "transcript": "hello world"}))
                ws.close(1000)
                return


@pytest.fixture
def mock(monkeypatch):
    servers = []

    def start(behaviour="ok"):
        finch = MockFinch(behaviour)
        server = serve(finch.handler, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        port = server.socket.getsockname()[1]
        monkeypatch.setenv("MURF_STREAM_URL", f"ws://127.0.0.1:{port}/v1/transcription/stream-input")
        monkeypatch.setenv("MURF_API_KEY", "test-key")
        monkeypatch.setenv("MURF_STREAMING_PACE", "0")  # keeps the tests fast; pacing has its own tests
        monkeypatch.setattr(murf, "MAX_WAIT_S", 10)
        return finch

    yield start
    for s in servers:
        s.shutdown()


def wav(tmp_path, seconds=2.0, sr=16000, channels=1):
    n = int(seconds * sr)
    audio = 0.1 * np.sin(2 * np.pi * 440 * np.arange(n) / sr)
    if channels == 2:
        audio = np.stack([audio, audio], axis=1)
    path = tmp_path / "clip.wav"
    sf.write(path, audio, sr)
    return str(path)


STREAM = "finch-global-1.0-streaming"


def run(path, variant=STREAM, **kw):
    provider, v = get_provider(f"murf/{variant}")
    assert v == variant
    return provider.transcribe(v, path, {}, **kw)


def test_registry():
    provider, variant = get_provider("murf/finch-global-1.0")
    assert isinstance(provider, murf.MurfProvider) and variant == "finch-global-1.0"


def test_handshake_parameters(mock, tmp_path):
    finch = mock()
    assert run(wav(tmp_path), language="de") == "hello world"
    s = finch.sessions[0]
    q = {k: v[0] for k, v in s["query"].items()}
    assert q == {"model": "finch_global_1.0", "language": "de", "commit_mode": "manual", "bvc": "false", "text_formatting": "true"}
    assert s["headers"].get("api-key") == "test-key"
    assert "api_key" not in s["query"]


def test_audio_framing(mock, tmp_path):
    finch = mock()
    run(wav(tmp_path, seconds=2.05))
    s = finch.sessions[0]
    assert s["bytes"] == int(2.05 * 16000) * 2
    assert s["frames"] == 21  # 20 full 100 ms frames + 1 partial frame


def test_stereo_and_8k_are_converted(mock, tmp_path):
    finch = mock()
    run(wav(tmp_path, seconds=1.0, sr=8000, channels=2))
    assert finch.sessions[0]["bytes"] == 16000 * 2


def test_unpaced_when_asked(mock, tmp_path):
    mock()  # the fixture sets MURF_STREAMING_PACE=0
    start = time.monotonic()
    run(wav(tmp_path, seconds=30.0))
    assert time.monotonic() - start < 3.0


def test_paced_by_default(mock, tmp_path, monkeypatch):
    mock()
    monkeypatch.delenv("MURF_STREAMING_PACE")
    start = time.monotonic()
    run(wav(tmp_path, seconds=1.0))
    assert time.monotonic() - start >= 0.95


def test_finals_are_joined_in_order(mock, tmp_path):
    mock("two_finals")
    assert run(wav(tmp_path)) == "hello there general kenobi"


def test_empty_transcript_reported_as_dot(mock, tmp_path):
    mock("empty")
    assert run(wav(tmp_path)) == "."


def test_bad_key_is_permanent(mock, tmp_path):
    mock("bad_key")
    with pytest.raises(PermanentError):
        run(wav(tmp_path))


def test_busy_is_retried(mock, tmp_path):
    finch = mock("busy_once")
    assert run(wav(tmp_path)) == "hello world"
    assert len(finch.sessions) == 2


def test_dropped_connection_is_transient(mock, tmp_path):
    mock("drop")
    with pytest.raises(RuntimeError):
        run(wav(tmp_path))


@pytest.mark.parametrize("language", ["hy", "zh", "hi"])
def test_unsupported_language_is_permanent(mock, tmp_path, language):
    mock()
    with pytest.raises(PermanentError):
        run(wav(tmp_path), language=language)


def test_prompt_is_rejected(mock, tmp_path):
    mock()
    with pytest.raises(PermanentError):
        run(wav(tmp_path), prompt="verbatim")


def test_unknown_variant_is_permanent(mock, tmp_path):
    mock()
    provider, _ = get_provider("murf/finch-global-1.0")
    with pytest.raises(PermanentError):
        provider.transcribe("finch-indic-1.0", wav(tmp_path), {})


def test_missing_key(monkeypatch, tmp_path):
    monkeypatch.delenv("MURF_API_KEY", raising=False)
    with pytest.raises(ValueError):
        run(wav(tmp_path))
    with pytest.raises(ValueError):
        run(wav(tmp_path), variant="finch-global-1.0")


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_file_variant(monkeypatch, tmp_path):
    monkeypatch.setenv("MURF_API_KEY", "test-key")
    calls = []
    replies = [FakeResponse(429, {"detail": "offline transcription capacity reached"}), FakeResponse(200, {"text": "hello file"})]

    def fake_post(url, headers, data, files, timeout):
        calls.append((url, headers, data))
        return replies.pop(0)

    monkeypatch.setattr(murf.requests, "post", fake_post)
    monkeypatch.setattr(murf.time, "sleep", lambda s: None)
    assert run(wav(tmp_path), variant="finch-global-1.0") == "hello file"
    url, headers, data = calls[-1]
    assert url.endswith("/v1/transcription/speech-to-text") and headers == {"api-key": "test-key"}
    assert data == {"model": "finch_global_1.0", "language_code": "en", "timestamps_granularity": "none"}
    assert len(calls) == 2


def test_file_variant_failure_in_200(monkeypatch, tmp_path):
    monkeypatch.setenv("MURF_API_KEY", "test-key")
    monkeypatch.setattr(murf.requests, "post", lambda *a, **k: FakeResponse(200, {"detail": {"code": "transcription_failed"}}))
    with pytest.raises(RuntimeError):
        run(wav(tmp_path), variant="finch-global-1.0")


def test_file_variant_is_default():
    assert murf.VARIANTS["finch-global-1.0"] == ("finch_global_1.0", "file")
    assert murf.VARIANTS["finch-global-1.0-streaming"] == ("finch_global_1.0", "stream")


def test_file_variant_empty_transcript_reported_as_dot(monkeypatch, tmp_path):
    monkeypatch.setenv("MURF_API_KEY", "test-key")
    monkeypatch.setattr(murf.requests, "post", lambda *a, **k: FakeResponse(200, {"text": ""}))
    assert run(wav(tmp_path), variant="finch-global-1.0") == "."


def test_file_variant_polls_after_synchronous_timeout(monkeypatch, tmp_path):
    monkeypatch.setenv("MURF_API_KEY", "test-key")
    monkeypatch.setattr(murf.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        murf.requests, "post",
        lambda *a, **k: FakeResponse(200, {"detail": "offline transcription timed out", "transcription_id": "t1"}),
    )
    polls = []
    replies = [FakeResponse(200, {"status": "processing"}), FakeResponse(200, {"status": "completed", "result": {"text": "late"}})]

    def fake_get(url, headers, timeout):
        polls.append(url)
        return replies.pop(0)

    monkeypatch.setattr(murf.requests, "get", fake_get)
    assert run(wav(tmp_path), variant="finch-global-1.0") == "late"
    assert polls[-1].endswith("/v1/transcription/speech-to-text/transcripts/t1") and len(polls) == 2


def test_short_recording_is_not_split():
    pcm = np.zeros(10 * murf.SR, dtype=np.int16)
    assert len(murf._split(pcm)) == 1


def test_long_recording_is_split_at_a_quiet_point(monkeypatch):
    monkeypatch.setattr(murf, "MAX_FILE_S", 60)
    monkeypatch.setattr(murf, "PART_S", 50)
    monkeypatch.setattr(murf, "SEARCH_S", 5)
    sr = murf.SR
    pcm = np.full(100 * sr, 1000, dtype=np.int16)  # 100 s of "speech"
    pcm[52 * sr : 52 * sr + sr // 5] = 0  # 200 ms pause near the 50 s target
    parts = murf._split(pcm)
    assert len(parts) == 2 and sum(len(p) for p in parts) == len(pcm)
    assert 52 * sr <= len(parts[0]) < 52 * sr + sr // 5
    assert all(len(p) <= 60 * sr for p in parts)


def test_long_recording_parts_are_joined(monkeypatch, tmp_path):
    monkeypatch.setenv("MURF_API_KEY", "test-key")
    monkeypatch.setattr(murf, "MAX_FILE_S", 1)
    monkeypatch.setattr(murf, "PART_S", 1)
    monkeypatch.setattr(murf, "SEARCH_S", 0.2)
    texts = iter(["one", "two", "three"])
    monkeypatch.setattr(murf.requests, "post", lambda *a, **k: FakeResponse(200, {"text": next(texts)}))
    assert run(wav(tmp_path, seconds=2.5), variant="finch-global-1.0") == "one two three"


def test_indic_variant_goes_to_india_host_in_native_script(monkeypatch, tmp_path):
    monkeypatch.setenv("MURF_API_KEY", "test-key")
    calls = []

    def fake_post(url, headers, data, files, timeout):
        calls.append((url, data))
        return FakeResponse(200, {"text": "नमस्ते"})

    monkeypatch.setattr(murf.requests, "post", fake_post)
    assert run(wav(tmp_path), variant="finch-indic-1.0", language="hi") == "नमस्ते"
    url, data = calls[-1]
    assert url == "https://in.api.murf.ai/v1/transcription/speech-to-text"
    assert data == {"model": "finch_indic_1.0", "language_code": "hi", "timestamps_granularity": "none", "mode": "native"}


def test_indic_variant_rejects_european_languages(tmp_path, monkeypatch):
    monkeypatch.setenv("MURF_API_KEY", "test-key")
    with pytest.raises(PermanentError):
        run(wav(tmp_path), variant="finch-indic-1.0", language="de")
