"""U2-ASR MaaS provider: default STDOpus, optional PCM; codec embedded."""

import asyncio
import datetime
import hashlib
import io
import json
import os
import threading
import time
import uuid
from typing import Optional

import numpy as np
import soundfile as sf
from websockets.asyncio.client import connect

from . import APIProvider, PermanentError, register


ENDPOINT = "wss://maas-api.unisound.com/v2/audio/asr/realtime?model=u2-asr"
LANGUAGES = {
    "en": "en-US", "de": "de-DE", "it": "it-IT", "pt": "pt-BR",
    "es": "es-MX", "fr": "fr-FR", "vi": "vi-VN",
}
SAMPLE_RATE = 16000
PCM_FRAME_BYTES = 1280
BITRATE = 32000
APPLICATION = "voip"
_CODEC = None
_CODEC_LOCK = threading.Lock()
_DIAGNOSTIC_LOCK = threading.Lock()


# Embedded STDOpus codec; official runtime is the Docker system libopus 1.5.2.
import ctypes as C
from pathlib import Path
import platform
import struct

RATE = 16000
FRAME_SAMPLES = 320
GROUP_FRAMES = 6

def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def library_path():
    system = platform.system()
    if platform.machine().lower() not in ('amd64', 'x86_64'):
        raise RuntimeError('This validation package supports x86_64 only')
    if system == 'Windows':
        raise RuntimeError('The submitted provider supports the official Linux Docker runtime only')
    if system == 'Linux':
        return Path('/usr/lib/x86_64-linux-gnu/libopus.so.0')
    raise RuntimeError('Unsupported platform')


class Codec:
    def __init__(self):
        path = library_path()
        self.lib = lib = C.CDLL(str(path.resolve()))
        self.path = path
        lib.opus_get_version_string.restype = C.c_char_p
        lib.opus_encoder_create.argtypes = [C.c_int, C.c_int, C.c_int, C.POINTER(C.c_int)]
        lib.opus_encoder_create.restype = C.c_void_p
        lib.opus_encoder_destroy.argtypes = [C.c_void_p]
        lib.opus_encoder_ctl.argtypes = [C.c_void_p, C.c_int]
        lib.opus_encoder_ctl.restype = C.c_int
        lib.opus_encode.argtypes = [C.c_void_p, C.POINTER(C.c_int16), C.c_int, C.c_void_p, C.c_int32]
        lib.opus_encode.restype = C.c_int32
        lib.opus_decoder_create.argtypes = [C.c_int, C.c_int, C.POINTER(C.c_int)]
        lib.opus_decoder_create.restype = C.c_void_p
        lib.opus_decoder_destroy.argtypes = [C.c_void_p]
        lib.opus_decode.argtypes = [C.c_void_p, C.c_void_p, C.c_int32, C.POINTER(C.c_int16), C.c_int, C.c_int]
        lib.opus_decode.restype = C.c_int
        self.version = lib.opus_get_version_string().decode()
        if '1.5.2' not in self.version:
            raise RuntimeError('Unexpected codec version')

    def encode(self, pcm, bitrate=32000, application='voip'):
        if application not in ('voip', 'audio') or not pcm or len(pcm) % 2:
            raise ValueError('Invalid encoding input')
        begin = time.perf_counter()
        lib = self.lib
        error = C.c_int()
        enc = lib.opus_encoder_create(RATE, 1, {'voip':2048, 'audio':2049}[application], C.byref(error))
        if not enc or error.value:
            raise RuntimeError('Opus encoder creation failed')
        packets = []
        try:
            # Explicit controls: bitrate, VBR, constrained-VBR, complexity, FEC,
            # expected packet loss and DTX. One independent state per recording.
            for request, value in [(4002, bitrate), (4006, 1), (4020, 0), (4010, 10),
                                   (4012, 0), (4014, 0), (4016, 0)]:
                if lib.opus_encoder_ctl(enc, request, C.c_int(value)) != 0:
                    raise RuntimeError('Opus encoder control failed')
            lookahead = C.c_int()
            if lib.opus_encoder_ctl(enc, 4027, C.byref(lookahead)) != 0:
                raise RuntimeError('Opus lookahead query failed')
            n = len(pcm)//2
            frame_count = (n+lookahead.value+FRAME_SAMPLES-1)//FRAME_SAMPLES
            padded = pcm + b'\0'*(2*(frame_count*FRAME_SAMPLES-n))
            out = C.create_string_buffer(4096)
            for offset in range(0, len(padded), FRAME_SAMPLES*2):
                block = C.create_string_buffer(padded[offset:offset+FRAME_SAMPLES*2])
                size = lib.opus_encode(enc, C.cast(block, C.POINTER(C.c_int16)), FRAME_SAMPLES, out, len(out))
                if size <= 0:
                    raise RuntimeError('Opus frame encoding failed')
                packet = out.raw[:size]
                final_range = C.c_uint32()
                if lib.opus_encoder_ctl(enc, 4031, C.byref(final_range)) != 0:
                    raise RuntimeError('Opus final-range query failed')
                packets.append(struct.pack('>II', size, final_range.value)+packet)
        finally:
            lib.opus_encoder_destroy(enc)
        messages = [b''.join(packets[i:i+GROUP_FRAMES]) for i in range(0, len(packets), GROUP_FRAMES)]
        wire = b''.join(messages)
        meta = dict(codec=self.version, bitrate=bitrate, application=application, vbr=True,
                    constrained_vbr=False, complexity=10, fec=False, packet_loss=0, dtx=False,
                    sample_rate=RATE, channels=1, frame_ms=20, message_audio_ms=120,
                    original_samples=n, original_audio_seconds=n/RATE,
                    encoder_lookahead_samples=lookahead.value, encoded_samples=frame_count*FRAME_SAMPLES,
                    padding_samples=frame_count*FRAME_SAMPLES-n, packets=len(packets), messages=len(messages),
                    pcm_sha256=sha(pcm), stdopus_sha256=sha(wire), stdopus_bytes=len(wire),
                    message_lengths=[len(x) for x in messages], encode_seconds=time.perf_counter()-begin)
        return messages, meta

    def decode(self, stream):
        lib = self.lib
        error = C.c_int()
        dec = lib.opus_decoder_create(RATE, 1, C.byref(error))
        if not dec or error.value:
            raise RuntimeError('Opus decoder creation failed')
        raw = bytearray()
        offset = 0
        try:
            while offset < len(stream):
                if offset+8 > len(stream):
                    raise ValueError('Truncated STDOpus header')
                length, final_range = struct.unpack_from('>II', stream, offset)
                offset += 8
                if not 0 < length <= 4096 or offset+length > len(stream):
                    raise ValueError('Invalid STDOpus packet size')
                packet = C.create_string_buffer(stream[offset:offset+length])
                offset += length
                samples = (C.c_int16*FRAME_SAMPLES)()
                n = lib.opus_decode(dec, packet, length, samples, FRAME_SAMPLES, 0)
                if n != FRAME_SAMPLES:
                    raise RuntimeError('Unexpected decoded frame duration')
                raw.extend(C.string_at(samples, n*2))
        finally:
            lib.opus_decoder_destroy(dec)
        return bytes(raw)


def audio_format():
    value = os.environ.get("U2_ASR_AUDIO_FORMAT", "opus").strip().lower()
    if value not in ("opus", "pcm"):
        raise PermanentError("U2_ASR_AUDIO_FORMAT must be opus or pcm")
    return value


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


def codec():
    global _CODEC
    with _CODEC_LOCK:
        if _CODEC is None:
            try:
                _CODEC = Codec()
            except Exception:
                raise PermanentError("U2-ASR requires the validated libopus 1.5.2 runtime") from None
        return _CODEC


def diagnostics(record):
    """Optional local JSONL: no credentials, response bodies or transcript text."""
    path = os.environ.get("U2_ASR_DIAGNOSTICS_PATH")
    if not path:
        return
    # A diagnostics failure must not turn a completed recognition into a retry.
    try:
        line = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode()
        with _DIAGNOSTIC_LOCK:
            fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
            try:
                with os.fdopen(fd, "ab") as stream:
                    stream.write(line)
            except BaseException:
                # fdopen owns the descriptor after a successful construction.
                raise
    except OSError:
        pass


async def exchange(messages, duration, language, key, record, began, audio_format):
    start = {
        "type": "start",
        "data": {
            "format": audio_format, "sample": "16k", "language": language,
            "variable": "false", "punctuation": "false", "post_proc": "false",
            "speaker_separate": "false", "enable_auto_lang": "false",
        },
    }
    connected = time.perf_counter()
    cleanup_started = None
    try:
        async with connect(
            ENDPOINT,
            additional_headers={"Authorization": "Bearer " + key},
            open_timeout=30, close_timeout=5, max_size=1024 * 1024,
            compression=None, ping_timeout=None,
        ) as ws:
            record["connection_seconds"] = time.perf_counter() - connected
            record["connected_at_seconds"] = time.perf_counter() - began
            await ws.send(json.dumps(start))

            async def send_audio():
                sending = time.perf_counter()
                for message in messages:
                    await ws.send(message)
                await ws.send(json.dumps({"type": "end"}))
                record["send_calls_seconds"] = time.perf_counter() - sending
                record["end_sent_at_seconds"] = time.perf_counter() - began

            async def receive_text():
                parts = []
                while True:
                    message = json.loads(await ws.recv())
                    status = message.get("base_resp", {}).get("status_code")
                    if type(status) is not int or status != 0:
                        if type(status) is int:
                            record["status_code"] = status
                        raise RuntimeError("MaaS ASR request failed")
                    if message.get("type") == "fixed":
                        text = message.get("text")
                        if not isinstance(text, str):
                            raise RuntimeError("MaaS ASR returned an invalid transcript")
                        if text:
                            parts.append(text)
                    if message.get("end") is True:
                        record["final_end_at_seconds"] = time.perf_counter() - began
                        return " ".join(parts)

            tasks = [asyncio.create_task(send_audio()), asyncio.create_task(receive_text())]
            try:
                async with asyncio.timeout(max(180, duration + 120)):
                    _, text = await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                cleanup_started = time.perf_counter()
        # Keep WebSocket cleanup inside transcribe and the official runner timer.
        return text
    finally:
        if cleanup_started is not None:
            record["cleanup_seconds"] = time.perf_counter() - cleanup_started


@register("U2")
class U2Provider(APIProvider):
    def transcribe(
        self, model_variant: str, audio_file_path: Optional[str], sample: dict,
        use_url: bool = False, language: str = "en", prompt: Optional[str] = None,
    ) -> str:
        # Do not read sample: it can contain the reference transcript.
        began = time.perf_counter()
        record = {
            "request_id": str(uuid.uuid4()), "language": language,
            "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "client_retries": 0, "ok": False,
        }
        try:
            if model_variant != "U2-ASR":
                raise PermanentError("Unsupported U2-ASR model variant")
            if language not in LANGUAGES:
                raise PermanentError("Unsupported U2-ASR evaluation language")
            if use_url or not audio_file_path:
                raise PermanentError("U2-ASR requires a local audio file")
            if prompt is not None:
                raise PermanentError("U2-ASR evaluation does not use prompts")
            selected_format = audio_format()
            record["format"] = selected_format
            key = os.environ.get("U2_ASR_API_KEY", "").strip()
            if not key or any(char.isspace() for char in key):
                raise PermanentError("Set U2_ASR_API_KEY privately before evaluation")
            reading = time.perf_counter()
            pcm = read_pcm(audio_file_path)
            record["read_pcm_seconds"] = time.perf_counter() - reading
            record["audio_seconds"] = len(pcm) / (SAMPLE_RATE * 2)
            if selected_format == "opus":
                encoding = time.perf_counter()
                encoder = codec()
                messages, metadata = encoder.encode(pcm, BITRATE, APPLICATION)
                record["encode_stage_seconds"] = time.perf_counter() - encoding
                record["encoding"] = metadata
                record.update(bitrate=BITRATE, application=APPLICATION, message_audio_ms=120)
            else:
                # Preserve the submitted PCM path's 40 ms message grouping.
                messages = [pcm[offset:offset + PCM_FRAME_BYTES]
                            for offset in range(0, len(pcm), PCM_FRAME_BYTES)]
                record["message_audio_ms"] = PCM_FRAME_BYTES / (SAMPLE_RATE * 2) * 1000
            text = asyncio.run(exchange(messages, record["audio_seconds"], LANGUAGES[language],
                                        key, record, began, selected_format))
            record.update(ok=True, empty=not bool(text.strip()),
                          text_sha256=hashlib.sha256(text.encode()).hexdigest())
            # A successful empty transcript is retained, with no provider retry.
            return text
        except PermanentError as error:
            record["error_type"] = type(error).__name__
            raise
        except Exception as error:
            record["error_type"] = type(error).__name__
            raise RuntimeError("MaaS U2-ASR transcription failed") from None
        finally:
            record["provider_seconds_before_log"] = time.perf_counter() - began
            diagnostics(record)
