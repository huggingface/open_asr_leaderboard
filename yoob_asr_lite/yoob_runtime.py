"""ONNX Runtime inference for yoob-ai/Yoob-ASR-Lite-v1 (114M parameters, token-and-duration decoder, greedy)."""
import json
import os
import threading

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

MODEL_REPO = "yoob-ai/Yoob-ASR-Lite-v1"
DEFAULT_REVISION = "d84bb6ae7b434323ec477709f87f76f06ce82761"
SAMPLING_RATE = 16000
PARTS = ("encoder", "decoder", "joint")
MAX_WINDOW_S = 30  # longer audio is cut at the quietest 100 ms between 20 and 30 s


def default_workers():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:  # a container's CPU quota
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            cpus = min(cpus, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return min(cpus, 64)


class YoobASRLite:
    def __init__(self, precision="int4", revision=DEFAULT_REVISION, model_dir=None, threads=1, repo=MODEL_REPO):
        files = [f"onnx/{precision}/{p}.onnx" for p in PARTS]
        root = model_dir or snapshot_download(repo, revision=revision, allow_patterns=files + ["onnx/config.json", "tokenizer.json"])
        paths = [os.path.join(root, f) for f in files]
        self.model_bytes = sum(os.path.getsize(p) for p in paths)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.encoder, self.decoder, self.joint = (
            ort.InferenceSession(p, options, providers=["CPUExecutionProvider"]) for p in paths)
        with open(os.path.join(root, "onnx", "config.json")) as f:
            self.config = json.load(f)
        self.tokenizer = Tokenizer.from_file(os.path.join(root, "tokenizer.json"))

    def _greedy(self, encoded, frames):
        c = self.config
        vocab, blank, durations = c["vocab_size"], c["blank_id"], c["durations"]
        h = np.zeros((c["decoder_layers"], 1, c["decoder_dim"]), np.float32)
        state = np.zeros_like(h)

        def step(token, h, state):
            return self.decoder.run(None, {"token": np.array([[token]], np.int64), "h": h, "c": state})

        out, h, state = step(blank, h, state)
        tokens, t, same = [], 0, 0
        while t < frames:
            logits = self.joint.run(None, {"enc_t": encoded[t:t + 1], "dec": out[:, 0]})[0][0]
            token, duration = int(logits[:vocab].argmax()), durations[int(logits[vocab:].argmax())]
            if token == blank:
                duration = max(duration, 1)
            else:
                tokens.append(token)
                out, h, state = step(token, h, state)
            same = same + 1 if duration == 0 else 0
            if same >= c["max_symbols_per_step"]:
                duration, same = 1, 0
            t += duration
        return tokens

    @staticmethod
    def _windows(audio):
        low, high, block = 20 * SAMPLING_RATE, MAX_WINDOW_S * SAMPLING_RATE, SAMPLING_RATE // 10
        while len(audio) > high:
            energy = (audio[low:high].reshape(-1, block) ** 2).mean(1)
            cut = low + int(energy.argmin()) * block + block // 2
            yield audio[:cut]
            audio = audio[cut:]
        yield audio

    def transcribe(self, audio):
        """16 kHz mono float32 samples -> text"""
        texts = []
        for window in self._windows(audio):
            if len(window) < SAMPLING_RATE // 10:
                continue
            encoded, frames = self.encoder.run(
                None, {"audio": window[None].astype(np.float32), "audio_len": np.array([len(window)], np.int64)})
            texts.append(self.tokenizer.decode(self._greedy(encoded[0], int(frames[0])), skip_special_tokens=True).strip())
        return " ".join(text for text in texts if text)


def warmup(asr, pool, workers):
    """Generated noise of 1 to 30 s on every worker; no evaluation audio."""
    barrier = threading.Barrier(workers)

    def run(seed):
        barrier.wait()
        rng = np.random.default_rng(seed)
        for seconds in (1, 5, 10, 20, MAX_WINDOW_S):
            asr.transcribe(0.05 * rng.standard_normal(seconds * SAMPLING_RATE).astype(np.float32))

    list(pool.map(run, range(workers)))
