#!/usr/bin/env python3
"""Isolated single-model batch stage runner for Odesa-1 Pro on a single H200 GPU.

Running each checkpoint stage in its own subprocess guarantees:
  1. 100% GPU VRAM cleanup between stages (zero cross-framework fragmentation).
  2. Strict `VLLM_PLUGINS` isolation (`sov_transcribe` vs `nemo_speechlm` vs stock vLLM).
  3. Clean virtualenv isolation (`/opt/venv` for vLLM 0.32 + Granite Transformers;
     `/opt/venv-nemo` with cleared `LD_LIBRARY_PATH` for NeMo 3.0 models).
  4. Dataset-independent synthetic warmup (untimed) followed by pure batched inference timing.
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

# Allow importing odesa_core regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odesa_core import (  # noqa: E402
    NEMO_SOLO_PROMPT,
    PINNED_REVISIONS,
    PRO_MODEL_ID,
    PRO_MODEL_REVISION,
    build_nemo_lf_prompt,
    clean_llm_transcript,
    de_echo_guard,
    ENGLISH_STREAMS,
    fuse_english_chunk,
    fuse_mcmbr_outputs,
    looks_looped_v2,
    norm_en,
    stitch_all_chunks,
)

SAMPLE_RATE = 16_000
WARMUP_DURATIONS_S = (1.0, 5.0, 15.0)
VLLM_HOST = "127.0.0.1"
VLLM_PORT = int(os.environ.get("ODESA_VLLM_PORT", "8000"))


# ── Stage catalog (all revisions pinned to immutable SHAs) ───────────────────
STAGE_SPECS: Dict[str, Dict[str, Any]] = {
    "en_odesa_fast": {
        "backend": "vllm_transcribe",
        "model_id": "SperoAI/odesa-1-fast",
        "revision": PINNED_REVISIONS["SperoAI/odesa-1-fast"],
        "vllm_plugins": "sov_transcribe",
        "trust_remote_code": True,
        "max_model_len": 8192,
        "max_num_seqs": 128,
        "gpu_mem": 0.85,
        "prefix_cache": True,
        "concurrency": 128,
    },
    "en_odesa_mini": {
        "backend": "vllm_transcribe",
        "model_id": "SperoAI/odesa-1-mini",
        "revision": PINNED_REVISIONS["SperoAI/odesa-1-mini"],
        "vllm_plugins": "",
        "trust_remote_code": False,
        "max_model_len": 4096,
        "max_num_seqs": 128,
        "gpu_mem": 0.85,
        "prefix_cache": True,
        "concurrency": 128,
        "default_language": "en",
    },
    "en_orukqwen": {
        "backend": "vllm_transcribe",
        "model_id": "oruk/orukqwen-asr-1.7b",
        "revision": PINNED_REVISIONS["oruk/orukqwen-asr-1.7b"],
        "vllm_plugins": "",
        "trust_remote_code": False,
        "max_model_len": 4096,
        "max_num_seqs": 128,
        "gpu_mem": 0.85,
        "prefix_cache": True,
        "concurrency": 128,
        "default_language": "en",
    },
    "ml_orukqwen": {
        "backend": "vllm_transcribe",
        "model_id": "oruk/orukqwen-asr-1.7b",
        "revision": PINNED_REVISIONS["oruk/orukqwen-asr-1.7b"],
        "vllm_plugins": "",
        "trust_remote_code": False,
        "max_model_len": 4096,
        "max_num_seqs": 128,
        "gpu_mem": 0.85,
        "prefix_cache": True,
        "concurrency": 128,
    },
    "en_whisper": {
        "backend": "vllm_transcribe",
        "model_id": "TheStageAI/thewhisper-large-v3-turbo",
        "revision": PINNED_REVISIONS["TheStageAI/thewhisper-large-v3-turbo"],
        "ignore_patterns": ["*/*"],
        "vllm_plugins": "",
        "trust_remote_code": False,
        "is_whisper": True,
        "max_num_seqs": 128,
        "gpu_mem": 0.60,
        "prefix_cache": False,
        "concurrency": 128,
        "default_language": "en",
    },
    "ml_whisper": {
        "backend": "vllm_transcribe",
        "model_id": "TheStageAI/thewhisper-large-v3-turbo",
        "revision": PINNED_REVISIONS["TheStageAI/thewhisper-large-v3-turbo"],
        "ignore_patterns": ["*/*"],
        "vllm_plugins": "",
        "trust_remote_code": False,
        "is_whisper": True,
        "max_num_seqs": 128,
        "gpu_mem": 0.60,
        "prefix_cache": False,
        "concurrency": 128,
    },
    "en_nemo35": {
        "backend": "vllm_nemo35_solo",
        "model_id": PRO_MODEL_ID,
        "revision": PRO_MODEL_REVISION,
        "subfolder": "arbiters/nemo35-arbiter",
        "vllm_plugins": "nemo_speechlm",
        "is_nemo35": True,
        "max_num_seqs": 64,
        "gpu_mem": 0.90,
        "concurrency": 64,
    },
    "en_granite_ctc": {
        "backend": "granite_ctc",
        "model_id": "ibm-granite/granite-speech-5.0-470m-turboctc",
        "revision": PINNED_REVISIONS["ibm-granite/granite-speech-5.0-470m-turboctc"],
        "batch_size": 64,
    },
    "en_granite_2b": {
        "backend": "granite_2b",
        "model_id": "ibm-granite/granite-speech-5.0-2b",
        "revision": PINNED_REVISIONS["ibm-granite/granite-speech-5.0-2b"],
        "batch_size": 32,
    },
    "en_fluid": {
        "backend": "fluid_tdt",
        "venv": "nemo",
        "model_id": "FluidVoice-Labs/fluid-speech-pro",
        "revision": PINNED_REVISIONS["FluidVoice-Labs/fluid-speech-pro"],
        "ignore_patterns": ["*/*"],
        "batch_size": 64,
    },
    "en_canary_qwen": {
        "backend": "canary_qwen",
        "venv": "nemo",
        "model_id": "nvidia/canary-qwen-2.5b",
        "revision": PINNED_REVISIONS["nvidia/canary-qwen-2.5b"],
        "batch_size": 32,
    },
    "ml_canary_v2": {
        "backend": "canary_1b_v2",
        "venv": "nemo",
        "model_id": "nvidia/canary-1b-v2",
        "revision": PINNED_REVISIONS["nvidia/canary-1b-v2"],
        "ignore_patterns": ["*/*"],
        "batch_size": 64,
    },
    "ml_parakeet_v3": {
        "backend": "parakeet_v3",
        "venv": "nemo",
        "model_id": "nvidia/parakeet-tdt-0.6b-v3",
        "revision": PINNED_REVISIONS["nvidia/parakeet-tdt-0.6b-v3"],
        "ignore_patterns": ["*/*"],
        "batch_size": 64,
    },
    "arb_pro": {
        "backend": "vllm_arbiter",
        "model_id": PRO_MODEL_ID,
        "revision": PRO_MODEL_REVISION,
        "root_only": True,
        "vllm_plugins": "sov_transcribe",
        "trust_remote_code": True,
        "max_model_len": 8192,
        "max_num_seqs": 128,
        "gpu_mem": 0.85,
        "prefix_cache": True,
        "concurrency": 96,
        "is_qwen_arb": False,
    },
    "arb_mini": {
        "backend": "vllm_arbiter",
        "model_id": PRO_MODEL_ID,
        "revision": PRO_MODEL_REVISION,
        "subfolder": "arbiters/mini-arbiter",
        "vllm_plugins": "",
        "trust_remote_code": False,
        "max_model_len": 4096,
        "max_num_seqs": 128,
        "gpu_mem": 0.85,
        "prefix_cache": True,
        "concurrency": 128,
        "is_qwen_arb": True,
    },
    "arb_multi": {
        "backend": "vllm_multi_arbiter",
        "model_id": PRO_MODEL_ID,
        "revision": PRO_MODEL_REVISION,
        "subfolder": "arbiters/multi-arbiter",
        "vllm_plugins": "",
        "trust_remote_code": False,
        "max_model_len": 4096,
        "max_num_seqs": 64,
        "gpu_mem": 0.85,
        "prefix_cache": True,
        "concurrency": 64,
    },
    "arb_nemo35_lf": {
        "backend": "vllm_nemo35_longform",
        "model_id": PRO_MODEL_ID,
        "revision": PRO_MODEL_REVISION,
        "subfolder": "arbiters/nemo35-arbiter",
        "vllm_plugins": "nemo_speechlm",
        "is_nemo35": True,
        "max_num_seqs": 64,
        "gpu_mem": 0.90,
        "concurrency": 48,
    },
}


def resolve_checkpoint_dir(spec: Dict[str, Any]) -> str:
    """Download the pinned Hugging Face checkpoint (or subfolder) into HF cache and return its local dir."""
    from huggingface_hub import snapshot_download

    model_id = spec["model_id"]
    revision = spec["revision"]
    subfolder = spec.get("subfolder", "")
    if subfolder:
        root = snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=[f"{subfolder}/*"],
        )
        return os.path.join(root, subfolder)
    if spec.get("root_only"):
        return snapshot_download(
            repo_id=model_id,
            revision=revision,
            ignore_patterns=["arbiters/*", "pipeline/*"],
        )
    ignore_patterns = spec.get("ignore_patterns")
    if ignore_patterns:
        return snapshot_download(
            repo_id=model_id,
            revision=revision,
            ignore_patterns=ignore_patterns,
        )
    return snapshot_download(repo_id=model_id, revision=revision)


def count_safetensors_params(local_dir: str) -> int:
    from safetensors import safe_open

    total = 0
    for path in sorted(Path(local_dir).glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                total += math.prod(handle.get_slice(key).get_shape())
    return total


def _make_dummy_wav_bytes(duration_s: float) -> bytes:
    rng = np.random.default_rng(1234)
    n = max(1600, int(duration_s * SAMPLE_RATE))
    wav = rng.normal(0.0, 1e-4, size=n).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_dummy_wav_array(duration_s: float) -> np.ndarray:
    rng = np.random.default_rng(1234)
    n = max(1600, int(duration_s * SAMPLE_RATE))
    return rng.normal(0.0, 1e-4, size=n).astype(np.float32)


def _wav_bytes_to_flac_data_url(wav: np.ndarray) -> str:
    buf = io.BytesIO()
    sf.write(buf, wav.astype(np.float32, copy=False), SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return "data:audio/flac;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _file_to_wav_b64(wav_path: str) -> str:
    with open(wav_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


# ── Loopback vLLM server lifecycle ───────────────────────────────────────────
class VLLMServer:
    def __init__(self, spec: Dict[str, Any], local_dir: str, served_name: str):
        self.spec = spec
        self.local_dir = local_dir
        self.served_name = served_name
        self.proc: Optional[subprocess.Popen] = None
        self.log_path = tempfile.mktemp(prefix=f"vllm_{served_name.replace('/', '_')}_", suffix=".log")
        self.log_fh = None

    @property
    def base_url(self) -> str:
        return f"http://{VLLM_HOST}:{VLLM_PORT}"

    def start(self, timeout_s: int = 1800) -> None:
        vllm_bin = os.path.join(os.path.dirname(sys.executable), "vllm")
        if not os.path.exists(vllm_bin):
            vllm_bin = "vllm"

        cmd: List[str] = [
            vllm_bin,
            "serve",
            self.local_dir,
            "--served-model-name",
            self.served_name,
            "--host",
            VLLM_HOST,
            "--port",
            str(VLLM_PORT),
            "--dtype",
            "bfloat16",
            "--gpu-memory-utilization",
            str(self.spec.get("gpu_mem", 0.85)),
            "--max-num-seqs",
            str(self.spec.get("max_num_seqs", 128)),
        ]

        env = os.environ.copy()
        env["VLLM_PLUGINS"] = str(self.spec.get("vllm_plugins", ""))
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        env["TOKENIZERS_PARALLELISM"] = "false"
        # Ensure cache directories are always writable even under non-root UID containers
        cache_root = os.path.expanduser("~/.cache")
        if not os.access(cache_root, os.W_OK):
            cache_root = "/tmp/odesa_cache"
            os.makedirs(cache_root, exist_ok=True)
            env["XDG_CACHE_HOME"] = cache_root
            env["VLLM_CACHE_ROOT"] = os.path.join(cache_root, "vllm")
            env["FLASHINFER_WORKSPACE_BASE"] = cache_root
            env["TRITON_CACHE_DIR"] = os.path.join(cache_root, "triton")
            env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(cache_root, "torchinductor")

        if self.spec.get("is_nemo35"):
            env["VLLM_USE_V2_MODEL_RUNNER"] = "0"
            env["VLLM_MAX_AUDIO_DECODE_DURATION_S"] = "3600"
            env["VLLM_MAX_AUDIO_CLIP_FILESIZE_MB"] = "180"
            cmd.extend([
                "--trust-remote-code",
                "--kv-cache-dtype", "auto",
                "--max-model-len", "32768",
                "--max-num-batched-tokens", "4096",
                "--enable-chunked-prefill",
                "--no-enable-prefix-caching",
                "--use-replayssm",
                "--mamba-backend", "flashinfer",
                "--mamba-cache-mode", "none",
                "--mm-processor-cache-gb", "0",
                "--no-async-scheduling",
                "--limit-mm-per-prompt", '{"audio":{"count":1,"length":57600000}}',
                "--speculative-config", '{"method":"mtp","num_speculative_tokens":8}',
                "--reasoning-parser", "nemotron_v3",
                "--trust-request-mm-kwargs",
            ])
        else:
            if self.spec.get("trust_remote_code"):
                cmd.append("--trust-remote-code")
            if not self.spec.get("is_whisper"):
                cmd.extend(["--max-model-len", str(self.spec.get("max_model_len", 4096))])
            if self.spec.get("prefix_cache"):
                cmd.append("--enable-prefix-caching")
            cmd.append("--async-scheduling")

        self.log_fh = open(self.log_path, "w", encoding="utf-8")
        print(f"[stage_runner] Starting vLLM ({self.served_name}): VLLM_PLUGINS={env['VLLM_PLUGINS']!r}", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

        import requests

        deadline = time.monotonic() + timeout_s
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._dump_tail()
                raise RuntimeError(f"vLLM exited early (rc={self.proc.returncode}) for {self.served_name}")
            try:
                r = requests.get(health_url, timeout=2.0)
                if r.status_code == 200:
                    print(f"[stage_runner] vLLM healthy for {self.served_name}", flush=True)
                    return
            except Exception:
                pass
            time.sleep(2.0)

        self._dump_tail()
        raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s for {self.served_name}")

    def _dump_tail(self, n_lines: int = 500) -> None:
        try:
            lines = Path(self.log_path).read_text(encoding="utf-8", errors="replace").splitlines()
            print(f"=== vLLM log ({len(lines)} lines, showing last {min(len(lines), n_lines)}) ===", file=sys.stderr, flush=True)
            print("\n".join(lines[-n_lines:]), file=sys.stderr, flush=True)
        except Exception:
            pass

    def stop(self) -> None:
        if self.proc is not None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.5)
            if self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
            try:
                self.proc.wait(timeout=10)
            except Exception:
                pass
            self.proc = None
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:
                pass
            self.log_fh = None
        try:
            os.unlink(self.log_path)
        except OSError:
            pass


def _make_session(pool_size: int):
    import requests

    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("http://", adapter)
    return sess


# ── vLLM stage executors ─────────────────────────────────────────────────────
def _run_vllm_transcribe(spec: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    local_dir = resolve_checkpoint_dir(spec)
    param_count = count_safetensors_params(local_dir)
    served_name = spec["model_id"]
    concurrency = int(spec.get("concurrency", 128))
    default_lang = spec.get("default_language")

    srv = VLLMServer(spec, local_dir, served_name)
    srv.start()
    try:
        sess = _make_session(concurrency + 8)
        url = f"{srv.base_url}/v1/audio/transcriptions"

        def _call_bytes(wav_bytes: bytes, lang: Optional[str]) -> str:
            data = {"model": served_name, "temperature": "0.00"}
            if lang and lang != "auto":
                data["language"] = lang
            for att in range(2):
                try:
                    r = sess.post(url, files={"file": ("chunk.wav", wav_bytes, "audio/wav")}, data=data, timeout=180.0)
                    if r.status_code == 400 and "language" in data:
                        d2 = {k: v for k, v in data.items() if k != "language"}
                        r = sess.post(url, files={"file": ("chunk.wav", wav_bytes, "audio/wav")}, data=d2, timeout=180.0)
                    r.raise_for_status()
                    txt = (r.json().get("text") or "").strip()
                    if "<asr_text>" in txt:
                        txt = txt.split("<asr_text>", 1)[1].strip()
                    return clean_llm_transcript(txt)
                except Exception:
                    if att == 0:
                        time.sleep(0.25)
            return ""

        # Dataset-independent synthetic warmup (untimed)
        dummy_bytes = [_make_dummy_wav_bytes(d) for d in WARMUP_DURATIONS_S]
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_call_bytes, b, default_lang or "en") for b in dummy_bytes]
            for f in futs:
                f.result()

        by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for t in tasks:
            by_ds[int(t["dataset_idx"])].append(t)

        outputs: Dict[str, str] = {}
        elapsed_by_ds: Dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for ds_idx in sorted(by_ds):
                ds_tasks = by_ds[ds_idx]
                t0 = time.perf_counter()

                def _one(task: Dict[str, Any]) -> Tuple[str, str]:
                    with open(task["wav_path"], "rb") as fh:
                        wb = fh.read()
                    lang = task.get("language") or default_lang
                    return task["id"], _call_bytes(wb, lang)

                for tid, txt in pool.map(_one, ds_tasks):
                    outputs[tid] = txt
                elapsed_by_ds[str(ds_idx)] = time.perf_counter() - t0

        return {"outputs": outputs, "elapsed_s_by_dataset": elapsed_by_ds, "param_count": param_count}
    finally:
        srv.stop()


def _run_vllm_nemo35_solo(spec: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    local_dir = resolve_checkpoint_dir(spec)
    param_count = count_safetensors_params(local_dir)
    served_name = "odesa-nemo35-arbiter"
    concurrency = int(spec.get("concurrency", 64))

    srv = VLLMServer(spec, local_dir, served_name)
    srv.start()
    try:
        sess = _make_session(concurrency + 8)
        url = f"{srv.base_url}/v1/chat/completions"

        def _call_b64(b64: str) -> str:
            payload = {
                "model": served_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": NEMO_SOLO_PROMPT},
                            {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            for att in range(2):
                try:
                    r = sess.post(url, json=payload, timeout=180.0)
                    r.raise_for_status()
                    txt = ((r.json().get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
                    return clean_llm_transcript(txt)
                except Exception:
                    if att == 0:
                        time.sleep(0.3)
            return ""

        # Synthetic warmup (untimed)
        dummy_b64 = [base64.b64encode(_make_dummy_wav_bytes(d)).decode("ascii") for d in WARMUP_DURATIONS_S]
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for f in [pool.submit(_call_b64, b) for b in dummy_b64]:
                f.result()

        by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for t in tasks:
            by_ds[int(t["dataset_idx"])].append(t)

        outputs: Dict[str, str] = {}
        elapsed_by_ds: Dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for ds_idx in sorted(by_ds):
                ds_tasks = by_ds[ds_idx]
                t0 = time.perf_counter()

                def _one(task: Dict[str, Any]) -> Tuple[str, str]:
                    return task["id"], _call_b64(_file_to_wav_b64(task["wav_path"]))

                for tid, txt in pool.map(_one, ds_tasks):
                    outputs[tid] = txt
                elapsed_by_ds[str(ds_idx)] = time.perf_counter() - t0

        return {"outputs": outputs, "elapsed_s_by_dataset": elapsed_by_ds, "param_count": param_count}
    finally:
        srv.stop()


def _run_vllm_arbiter(spec: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    local_dir = resolve_checkpoint_dir(spec)
    param_count = count_safetensors_params(local_dir)
    is_qwen_arb = bool(spec.get("is_qwen_arb", False))
    served_name = "odesa-1-mini-arbiter" if is_qwen_arb else PRO_MODEL_ID
    concurrency = int(spec.get("concurrency", 96))

    srv = VLLMServer(spec, local_dir, served_name)
    srv.start()
    try:
        sess = _make_session(concurrency * 2 + 16)
        url = f"{srv.base_url}/v1/chat/completions"

        def _build_msgs(prompt: str, b64: str) -> List[Dict[str, Any]]:
            if is_qwen_arb:
                return [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}}]},
                ]
            return [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                    ],
                }
            ]

        def _is_bad(txt: str, dur_s: float, med_wc: int) -> bool:
            if not txt:
                return True
            if looks_looped_v2(txt, dur_s):
                return True
            wc = len(norm_en(txt).split())
            if med_wc >= 3 and wc > int(med_wc * 1.9) + 14:
                return True
            if med_wc == 0 and wc > 8:
                return True
            return False

        def _call_greedy(msgs: List[Dict[str, Any]], dur_s: float, med_wc: int) -> str:
            try:
                p_g: Dict[str, Any] = {"model": served_name, "messages": msgs, "temperature": 0.0, "max_tokens": 448}
                if not is_qwen_arb:
                    p_g["chat_template_kwargs"] = {"enable_thinking": False}
                r = sess.post(url, json=p_g, timeout=180.0)
                r.raise_for_status()
                raw_g = clean_llm_transcript((r.json().get("choices") or [{}])[0].get("message", {}).get("content") or "")
                if _is_bad(raw_g, dur_s, med_wc):
                    p_r: Dict[str, Any] = {
                        "model": served_name,
                        "messages": msgs,
                        "temperature": 0.2,
                        "top_p": 0.90,
                        "max_tokens": 448,
                    }
                    if not is_qwen_arb:
                        p_r["chat_template_kwargs"] = {"enable_thinking": False}
                    r2 = sess.post(url, json=p_r, timeout=180.0)
                    if r2.status_code == 200:
                        cand = clean_llm_transcript((r2.json().get("choices") or [{}])[0].get("message", {}).get("content") or "")
                        raw_g = cand if (cand and not _is_bad(cand, dur_s, med_wc)) else ""
                    else:
                        raw_g = ""
                return raw_g
            except Exception:
                return ""

        def _call_mc(msgs: List[Dict[str, Any]], n_mc: int, dur_s: float, med_wc: int) -> List[str]:
            out_s: List[str] = []
            try:
                p_mc: Dict[str, Any] = {
                    "model": served_name,
                    "messages": msgs,
                    "n": int(n_mc),
                    "temperature": 0.45,
                    "top_k": 5,
                    "top_p": 0.90,
                    "max_tokens": 448,
                }
                if not is_qwen_arb:
                    p_mc["chat_template_kwargs"] = {"enable_thinking": False}
                r = sess.post(url, json=p_mc, timeout=240.0)
                r.raise_for_status()
                for ch in r.json().get("choices", []):
                    raw_s = clean_llm_transcript((ch.get("message") or {}).get("content") or "")
                    if raw_s and not _is_bad(raw_s, dur_s, med_wc):
                        out_s.append(raw_s)
            except Exception:
                pass
            return out_s

        # Synthetic warmup (untimed)
        dummy_msgs = [
            _build_msgs("Transcribe the audio verbatim.\n[Draft 1]: ", base64.b64encode(_make_dummy_wav_bytes(d)).decode("ascii"))
            for d in WARMUP_DURATIONS_S
        ]
        with ThreadPoolExecutor(max_workers=len(dummy_msgs)) as pool:
            for f in [pool.submit(_call_greedy, m, d, 0) for m, d in zip(dummy_msgs, WARMUP_DURATIONS_S)]:
                f.result()

        by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for t in tasks:
            by_ds[int(t["dataset_idx"])].append(t)

        cased_out: Dict[str, str] = {}
        mc_out: Dict[str, str] = {}
        elapsed_by_ds: Dict[str, float] = {}

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for ds_idx in sorted(by_ds):
                ds_tasks = by_ds[ds_idx]
                t0 = time.perf_counter()

                # Dispatch greedy and MC-MBR concurrently so vLLM prefix-caches the audio+prompt KV!
                greedy_futs = {}
                mc_futs = {}
                for task in ds_tasks:
                    tid = task["id"]
                    b64 = _file_to_wav_b64(task["wav_path"])
                    msgs = _build_msgs(task["prompt"], b64)
                    dur_s = float(task.get("duration_s", 5.0))
                    med_wc = int(task.get("med_wc", 0))
                    n_mc = int(task.get("n_mc", 0))
                    greedy_futs[tid] = pool.submit(_call_greedy, msgs, dur_s, med_wc)
                    if n_mc > 0:
                        mc_futs[tid] = pool.submit(_call_mc, msgs, n_mc, dur_s, med_wc)

                for task in ds_tasks:
                    tid = task["id"]
                    g = greedy_futs[tid].result()
                    if tid in mc_futs:
                        samps = mc_futs[tid].result()
                        anc, fused = fuse_mcmbr_outputs(g, samps)
                        cased_out[tid] = anc
                        mc_out[tid] = fused
                    else:
                        cased_out[tid] = g
                        mc_out[tid] = g

                elapsed_by_ds[str(ds_idx)] = time.perf_counter() - t0

        return {
            "outputs": cased_out,
            "mc_outputs": mc_out,
            "elapsed_s_by_dataset": elapsed_by_ds,
            "param_count": param_count,
        }
    finally:
        srv.stop()


def _run_vllm_multi_arbiter(spec: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    local_dir = resolve_checkpoint_dir(spec)
    param_count = count_safetensors_params(local_dir)
    served_name = "odesa-multi-arbiter"
    concurrency = int(spec.get("concurrency", 64))

    srv = VLLMServer(spec, local_dir, served_name)
    srv.start()
    try:
        sess = _make_session(concurrency + 8)
        url = f"{srv.base_url}/v1/chat/completions"

        def _call_one(b64: str, prompt: str, dur_s: float) -> str:
            # Gemma-4-E4B multilingual arbiter exact ordering: audio_url FIRST, text SECOND!
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            for temp in (0.0, 0.2):
                payload: Dict[str, Any] = {
                    "model": served_name,
                    "messages": msgs,
                    "temperature": temp,
                    "max_tokens": 448,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                if temp > 0.0:
                    payload["top_p"] = 0.90
                try:
                    r = sess.post(url, json=payload, timeout=180.0)
                    r.raise_for_status()
                    txt = ((r.json().get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
                    if "</think>" in txt:
                        txt = txt.split("</think>", 1)[1].strip()
                    txt = clean_llm_transcript(txt)
                    if txt and not looks_looped_v2(txt, dur_s):
                        return txt
                except Exception:
                    if temp == 0.0:
                        time.sleep(0.2)
            return ""

        # Synthetic warmup (untimed)
        dummy_b64 = [base64.b64encode(_make_dummy_wav_bytes(d)).decode("ascii") for d in WARMUP_DURATIONS_S]
        with ThreadPoolExecutor(max_workers=len(dummy_b64)) as pool:
            for f in [pool.submit(_call_one, b, "Transcribe the audio verbatim.", d) for b, d in zip(dummy_b64, WARMUP_DURATIONS_S)]:
                f.result()

        by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for t in tasks:
            by_ds[int(t["dataset_idx"])].append(t)

        outputs: Dict[str, str] = {}
        elapsed_by_ds: Dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for ds_idx in sorted(by_ds):
                ds_tasks = by_ds[ds_idx]
                t0 = time.perf_counter()

                def _one(task: Dict[str, Any]) -> Tuple[str, str]:
                    b64 = _file_to_wav_b64(task["wav_path"])
                    return task["id"], _call_one(b64, task["prompt"], float(task.get("duration_s", 5.0)))

                for tid, txt in pool.map(_one, ds_tasks):
                    outputs[tid] = txt
                elapsed_by_ds[str(ds_idx)] = time.perf_counter() - t0

        return {"outputs": outputs, "elapsed_s_by_dataset": elapsed_by_ds, "param_count": param_count}
    finally:
        srv.stop()


def _run_vllm_nemo35_longform(spec: Dict[str, Any], payload_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Single-boot Nemotron-3.5 BF16 long-form stage:
      Phase A: Chunk-level Nemotron-3.5 arbiter on long-form (>60s) recordings.
      Phase B: All 4 continuous long-form scales (80s-a, 80s-b shifted, 120s-a, 120s-solo).
    Running both phases against one live vLLM process avoids loading the 63 GB model twice.
    """
    local_dir = resolve_checkpoint_dir(spec)
    param_count = count_safetensors_params(local_dir)
    served_name = "odesa-nemo35-arbiter"
    concurrency = int(spec.get("concurrency", 48))

    chunk_tasks: List[Dict[str, Any]] = payload_obj.get("chunk_tasks", [])
    lf_samples: List[Dict[str, Any]] = payload_obj.get("lf_samples", [])

    srv = VLLMServer(spec, local_dir, served_name)
    srv.start()
    try:
        sess = _make_session(concurrency + 8)
        url = f"{srv.base_url}/v1/chat/completions"

        def _call_nemo(prompt: str, data_url: str, max_tokens: int, stop: List[str], timeout_s: float = 180.0) -> str:
            body: Dict[str, Any] = {
                "model": served_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "audio_url", "audio_url": {"url": data_url}},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "chat_template_kwargs": {"enable_thinking": False},
                "skip_special_tokens": True,
            }
            if stop:
                body["stop"] = stop
            for att in range(2):
                try:
                    r = sess.post(url, json=body, timeout=timeout_s)
                    if r.status_code == 200:
                        msg = (r.json().get("choices") or [{}])[0].get("message") or {}
                        txt = clean_llm_transcript(msg.get("content") or "")
                        if txt:
                            return txt
                except Exception:
                    time.sleep(0.5)
            return ""

        # Synthetic warmup (untimed)
        dummy_b64 = [base64.b64encode(_make_dummy_wav_bytes(d)).decode("ascii") for d in WARMUP_DURATIONS_S]
        with ThreadPoolExecutor(max_workers=len(dummy_b64)) as pool:
            for f in [pool.submit(_call_nemo, NEMO_SOLO_PROMPT, f"data:audio/wav;base64,{b}", 64, ["\n\n"]) for b in dummy_b64]:
                f.result()

        elapsed_by_ds: Dict[str, float] = defaultdict(float)

        # Phase A: Chunk-level Nemotron-3.5 arbiter
        chunk_outputs: Dict[str, str] = {}
        chunk_by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for t in chunk_tasks:
            chunk_by_ds[int(t["dataset_idx"])].append(t)

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for ds_idx in sorted(chunk_by_ds):
                ds_tasks = chunk_by_ds[ds_idx]
                t0 = time.perf_counter()

                def _one_chunk(task: Dict[str, Any]) -> Tuple[str, str]:
                    fb = task["fallback"]
                    pr = task["prompt"]
                    if not pr:
                        return task["id"], fb
                    b64 = _file_to_wav_b64(task["wav_path"])
                    max_tok = min(640, int(len(fb.split()) * 1.65) + 50)
                    raw = _call_nemo(
                        pr,
                        f"data:audio/wav;base64,{b64}",
                        max_tok,
                        ["\n\n", "Candidate 1:", "Candidate 2:"],
                        timeout_s=90.0,
                    )
                    txt, _ = de_echo_guard(raw, fb, max_ratio=1.22, min_ratio=0.58)
                    return task["id"], txt

                for tid, txt in pool.map(_one_chunk, ds_tasks):
                    chunk_outputs[tid] = txt
                elapsed_by_ds[str(ds_idx)] += time.perf_counter() - t0

        # Phase B: Build and run all 4 continuous long-form scales (80s-a, 80s-b, 120s-a, 120s-solo)
        scale_outputs: Dict[str, Dict[str, List[Tuple[int, str]]]] = {}
        samples_by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for s in lf_samples:
            samples_by_ds[int(s["dataset_idx"])].append(s)

        scale_specs = [("lf_80a", 4, 0), ("lf_80b", 4, 2), ("lf_120a", 6, 0), ("lf_120s", 6, 0)]

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for ds_idx in sorted(samples_by_ds):
                ds_samps = samples_by_ds[ds_idx]
                t0 = time.perf_counter()
                win_jobs: List[Dict[str, Any]] = []
                for samp in ds_samps:
                    sid = samp["sample_id"]
                    scale_outputs[sid] = defaultdict(list)
                    full_wav, _ = sf.read(samp["full_wav_path"], dtype="float32")
                    chunk_spans = samp["chunk_spans"]  # list of [s0, s1]
                    chunk_silent = samp["chunk_silent"]
                    chunk_ids = samp["chunk_ids"]
                    n_ch = len(chunk_spans)

                    p1_pro_cased = samp["p1_pro_cased"]
                    p1_pro_mc = samp["p1_pro_mc"]
                    p1_sec_cased = samp["p1_sec_cased"]
                    p1_sec_mc = samp["p1_sec_mc"]
                    p1_stream_dicts = samp["p1_stream_dicts"]
                    p1_pw_wer = samp["p1_pw_wer"]
                    prompt_style = samp.get("prompt_style", "verbatim")
                    p1_nemo_arb = [chunk_outputs.get(cid, "") for cid in chunk_ids]

                    # Compute exact Pass-1 chunk fused drafts INCLUDING Phase-A tri-arbiter (matches pipeline.py)
                    p1_chunk_fused = []
                    for k in range(n_ch):
                        if chunk_silent[k]:
                            p1_chunk_fused.append("")
                            continue
                        sres = [(s, p1_stream_dicts[k].get(s.name, "")) for s in ENGLISH_STREAMS]
                        p1_chunk_fused.append(
                            fuse_english_chunk(
                                sres=sres,
                                pw_wer=float(p1_pw_wer[k]),
                                pro_cased=p1_pro_cased[k],
                                pro_mc=p1_pro_mc[k],
                                sec_cased=p1_sec_cased[k],
                                sec_mc=p1_sec_mc[k],
                                tri_txt=p1_nemo_arb[k],
                                is_longform_call=True,
                                prompt_style=prompt_style,
                            )
                        )

                    p1_fast = [d.get("sov-stage1b-ft", "") for d in p1_stream_dicts]
                    p1_mini = [d.get("odesa-1-mini-v2", "") for d in p1_stream_dicts]
                    p1_nemo_stream = [d.get("nemotron-3.5-30b-fp8", "") for d in p1_stream_dicts]

                    for sc_name, group_k, shift_k in scale_specs:
                        windows: List[Tuple[int, int, int]] = []
                        pos, gi = 0, 0
                        if 0 < shift_k < n_ch:
                            windows.append((gi, 0, shift_k))
                            pos, gi = shift_k, 1
                        while pos < n_ch:
                            windows.append((gi, pos, min(n_ch, pos + group_k)))
                            pos += group_k
                            gi += 1

                        for gi, a_ci, b_ci in windows:
                            active = [k for k in range(a_ci, b_ci) if not chunk_silent[k]]
                            if not active:
                                continue
                            segs = []
                            seg_s, seg_e = chunk_spans[active[0]]
                            for k in active[1:]:
                                cs, ce = chunk_spans[k]
                                if cs <= seg_e:
                                    seg_e = max(seg_e, ce)
                                else:
                                    segs.append(full_wav[seg_s:seg_e])
                                    seg_s, seg_e = cs, ce
                            segs.append(full_wav[seg_s:seg_e])
                            w_wav = np.concatenate(segs)

                            cands_raw = [
                                stitch_all_chunks([p1_pro_mc[k] or p1_chunk_fused[k] for k in active]),
                                stitch_all_chunks([p1_nemo_arb[k] or p1_nemo_stream[k] for k in active]),
                                stitch_all_chunks([p1_sec_mc[k] for k in active]),
                                stitch_all_chunks([p1_fast[k] for k in active]),
                                stitch_all_chunks([p1_mini[k] for k in active]),
                            ]
                            pr, guard_ref, shortcut = build_nemo_lf_prompt(sc_name, cands_raw)
                            if shortcut:
                                scale_outputs[sid][sc_name].append((gi, shortcut))
                            elif pr:
                                win_jobs.append({
                                    "sid": sid,
                                    "sc_name": sc_name,
                                    "gi": gi,
                                    "prompt": pr,
                                    "guard_ref": guard_ref,
                                    "data_url": _wav_bytes_to_flac_data_url(w_wav),
                                })

                def _one_win(job: Dict[str, Any]) -> Tuple[str, str, int, str]:
                    sc_name = job["sc_name"]
                    guard_ref = job["guard_ref"]
                    max_tok = min(2048, int(len(guard_ref.split()) * 1.65) + (120 if sc_name == "lf_120s" else 90))
                    stop = ["\n\n"] if sc_name == "lf_120s" else ["\n\n", "Candidate 1:", "Candidate 2:"]
                    raw = _call_nemo(job["prompt"], job["data_url"], max_tok, stop, timeout_s=240.0)
                    txt, _ = de_echo_guard(raw, guard_ref, max_ratio=1.28, min_ratio=0.72)
                    return job["sid"], sc_name, job["gi"], txt

                for sid, sc_name, gi, txt in pool.map(_one_win, win_jobs):
                    if txt:
                        scale_outputs[sid][sc_name].append((gi, txt))

                elapsed_by_ds[str(ds_idx)] += time.perf_counter() - t0

        return {
            "chunk_outputs": chunk_outputs,
            "scale_outputs": {sid: dict(v) for sid, v in scale_outputs.items()},
            "elapsed_s_by_dataset": dict(elapsed_by_ds),
            "param_count": param_count,
        }
    finally:
        srv.stop()


# ── Direct PyTorch / NeMo batched stage executors ────────────────────────────
def _load_wavs(paths: Sequence[str]) -> List[np.ndarray]:
    out = []
    for p in paths:
        w, _ = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=-1)
        out.append(np.ascontiguousarray(w, dtype=np.float32))
    return out


def _run_granite_ctc(spec: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    local_dir = resolve_checkpoint_dir(spec)
    proc = AutoProcessor.from_pretrained(local_dir)
    model = AutoModelForCTC.from_pretrained(local_dir, dtype=torch.bfloat16).to("cuda").eval()
    param_count = sum(p.numel() for p in model.parameters())
    batch_size = int(spec.get("batch_size", 64))

    def _infer(wavs: List[np.ndarray]) -> List[str]:
        inp = proc(audio=wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        inp = {k: (v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")) for k, v in inp.items()}
        with torch.inference_mode():
            logits = model(**inp).logits
        ids = torch.argmax(logits, dim=-1)
        return [clean_llm_transcript(s.strip()) for s in proc.batch_decode(ids)]

    # Synthetic warmup (untimed)
    for d in WARMUP_DURATIONS_S:
        _infer([_make_dummy_wav_array(d), _make_dummy_wav_array(d)])
    torch.cuda.synchronize()

    by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        by_ds[int(t["dataset_idx"])].append(t)

    outputs: Dict[str, str] = {}
    elapsed_by_ds: Dict[str, float] = {}
    for ds_idx in sorted(by_ds):
        ds_tasks = sorted(by_ds[ds_idx], key=lambda x: float(x.get("duration_s", 0.0)))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for start in range(0, len(ds_tasks), batch_size):
            grp = ds_tasks[start : start + batch_size]
            wavs = _load_wavs([x["wav_path"] for x in grp])
            try:
                preds = _infer(wavs)
            except Exception:
                preds = [_infer([w])[0] for w in wavs]
            for x, p in zip(grp, preds):
                outputs[x["id"]] = p
        torch.cuda.synchronize()
        elapsed_by_ds[str(ds_idx)] = time.perf_counter() - t0

    return {"outputs": outputs, "elapsed_s_by_dataset": elapsed_by_ds, "param_count": param_count}


def _run_granite_2b(spec: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, GenerationConfig

    local_dir = resolve_checkpoint_dir(spec)
    proc = AutoProcessor.from_pretrained(local_dir)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        local_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    param_count = sum(p.numel() for p in model.parameters())
    batch_size = int(spec.get("batch_size", 32))

    chat = [{"role": "user", "content": "<|audio|>can you transcribe the speech into a written format?"}]
    text_prompt = proc.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    gen_cfg = GenerationConfig.from_model_config(model.config)
    gen_cfg.do_sample = False
    gen_cfg.max_new_tokens = 256

    def _infer(wavs: List[np.ndarray]) -> List[str]:
        B = len(wavs)
        if B == 1:
            inp = proc(text=text_prompt, audio=wavs[0], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        else:
            inp = proc(text=[text_prompt] * B, audio=wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        inp = {k: (v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")) for k, v in inp.items()}
        pl = int(inp["input_ids"].shape[1])
        with torch.inference_mode():
            out = model.generate(**inp, generation_config=gen_cfg)
        return [clean_llm_transcript(proc.tokenizer.decode(o[pl:], skip_special_tokens=True).strip()) for o in out]

    # Synthetic warmup (untimed)
    for d in WARMUP_DURATIONS_S:
        _infer([_make_dummy_wav_array(d), _make_dummy_wav_array(d)])
    torch.cuda.synchronize()

    by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        by_ds[int(t["dataset_idx"])].append(t)

    outputs: Dict[str, str] = {}
    elapsed_by_ds: Dict[str, float] = {}
    for ds_idx in sorted(by_ds):
        ds_tasks = sorted(by_ds[ds_idx], key=lambda x: float(x.get("duration_s", 0.0)))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for start in range(0, len(ds_tasks), batch_size):
            grp = ds_tasks[start : start + batch_size]
            wavs = _load_wavs([x["wav_path"] for x in grp])
            try:
                preds = _infer(wavs)
            except Exception:
                preds = [_infer([w])[0] for w in wavs]
            for x, p in zip(grp, preds):
                outputs[x["id"]] = p
        torch.cuda.synchronize()
        elapsed_by_ds[str(ds_idx)] = time.perf_counter() - t0

    return {"outputs": outputs, "elapsed_s_by_dataset": elapsed_by_ds, "param_count": param_count}


def _run_fluid_tdt(spec: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    import torch

    local_dir = resolve_checkpoint_dir(spec)
    sys.path.insert(0, local_dir)
    import fluid_speech

    nemo_files = sorted(glob.glob(os.path.join(local_dir, "*.nemo")))
    load_target = nemo_files[0] if nemo_files else spec["model_id"]
    model = fluid_speech.load(load_target, map_location="cuda:0")
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())
    batch_size = int(spec.get("batch_size", 64))

    def _transcribe_paths(paths: List[str]) -> List[str]:
        with torch.inference_mode():
            try:
                out = model.transcribe(paths, batch_size=len(paths), verbose=False)
            except TypeError:
                out = model.transcribe(paths, batch_size=len(paths))
        if isinstance(out, list):
            return [clean_llm_transcript((item.text if hasattr(item, "text") else str(item)).strip()) for item in out]
        return [""] * len(paths)

    # Synthetic warmup (untimed)
    with tempfile.TemporaryDirectory() as td:
        wpaths = []
        for i, d in enumerate(WARMUP_DURATIONS_S):
            p = os.path.join(td, f"w{i}.wav")
            sf.write(p, _make_dummy_wav_array(d), SAMPLE_RATE, subtype="PCM_16")
            wpaths.append(p)
        _transcribe_paths(wpaths)
    torch.cuda.synchronize()

    by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        by_ds[int(t["dataset_idx"])].append(t)

    outputs: Dict[str, str] = {}
    elapsed_by_ds: Dict[str, float] = {}
    for ds_idx in sorted(by_ds):
        ds_tasks = sorted(by_ds[ds_idx], key=lambda x: float(x.get("duration_s", 0.0)))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for start in range(0, len(ds_tasks), batch_size):
            grp = ds_tasks[start : start + batch_size]
            paths = [x["wav_path"] for x in grp]
            try:
                preds = _transcribe_paths(paths)
            except Exception:
                preds = [_transcribe_paths([p])[0] for p in paths]
            for x, p in zip(grp, preds):
                outputs[x["id"]] = p
        torch.cuda.synchronize()
        elapsed_by_ds[str(ds_idx)] = time.perf_counter() - t0

    return {"outputs": outputs, "elapsed_s_by_dataset": elapsed_by_ds, "param_count": param_count}


def _run_canary_qwen(spec: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    import torch
    from nemo.collections.common.prompts import PromptFormatter
    from nemo.collections.speechlm2.models import SALM
    from transformers import GenerationConfig

    local_dir = resolve_checkpoint_dir(spec)
    model = SALM.from_pretrained(local_dir).to("cuda", dtype=torch.bfloat16).eval()
    if hasattr(model.llm, "merge_and_unload"):
        model.llm = model.llm.merge_and_unload()
    param_count = sum(p.numel() for p in model.parameters())
    batch_size = int(spec.get("batch_size", 32))

    fmt = PromptFormatter.resolve(model.cfg.prompt_format)(model.tokenizer)
    prompt_ids = (
        fmt.encode_dialog(turns=[{"role": "user", "content": f"Transcribe the following: {model.audio_locator_tag}"}])["input_ids"]
        .unsqueeze(0)
        .to("cuda")
    )
    gen_cfg = GenerationConfig(
        bos_token_id=model.text_bos_id,
        eos_token_id=model.text_eos_id,
        pad_token_id=model.text_pad_id,
        do_sample=False,
        max_new_tokens=256,
    )

    def _infer(wavs: List[np.ndarray]) -> List[str]:
        B = len(wavs)
        max_len = max(len(w) for w in wavs)
        aud = torch.zeros((B, max_len), dtype=torch.float32)
        lens = []
        for i, w in enumerate(wavs):
            aud[i, : len(w)] = torch.from_numpy(w)
            lens.append(len(w))
        aud = aud.to("cuda")
        alen = torch.tensor(lens, dtype=torch.long, device="cuda")
        prompts = prompt_ids.expand(B, -1).contiguous()
        with torch.inference_mode():
            ids = model.generate(prompts=prompts, audios=aud, audio_lens=alen, generation_config=gen_cfg)
        return [clean_llm_transcript(model.tokenizer.ids_to_text(ids[i].cpu()).strip()) for i in range(B)]

    # Synthetic warmup (untimed)
    for d in WARMUP_DURATIONS_S:
        _infer([_make_dummy_wav_array(d), _make_dummy_wav_array(d)])
    torch.cuda.synchronize()

    by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        by_ds[int(t["dataset_idx"])].append(t)

    outputs: Dict[str, str] = {}
    elapsed_by_ds: Dict[str, float] = {}
    for ds_idx in sorted(by_ds):
        ds_tasks = sorted(by_ds[ds_idx], key=lambda x: float(x.get("duration_s", 0.0)))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for start in range(0, len(ds_tasks), batch_size):
            grp = ds_tasks[start : start + batch_size]
            wavs = _load_wavs([x["wav_path"] for x in grp])
            try:
                preds = _infer(wavs)
            except Exception:
                preds = [_infer([w])[0] for w in wavs]
            for x, p in zip(grp, preds):
                outputs[x["id"]] = p
        torch.cuda.synchronize()
        elapsed_by_ds[str(ds_idx)] = time.perf_counter() - t0

    return {"outputs": outputs, "elapsed_s_by_dataset": elapsed_by_ds, "param_count": param_count}


def _run_nemo_asr(spec: Dict[str, Any], tasks: List[Dict[str, Any]], with_lang: bool) -> Dict[str, Any]:
    import nemo.collections.asr as nemo_asr
    import torch

    local_dir = resolve_checkpoint_dir(spec)
    nemo_files = sorted(glob.glob(os.path.join(local_dir, "*.nemo")))
    if nemo_files:
        model = nemo_asr.models.ASRModel.restore_from(nemo_files[0], map_location="cuda:0").eval()
    else:
        model = nemo_asr.models.ASRModel.from_pretrained(model_name=spec["model_id"]).to("cuda").eval()
    param_count = sum(p.numel() for p in model.parameters())
    batch_size = int(spec.get("batch_size", 64))

    def _transcribe_paths(paths: List[str], lang: Optional[str] = None) -> List[str]:
        with torch.inference_mode():
            kwargs: Dict[str, Any] = {"batch_size": len(paths)}
            if with_lang and lang:
                kwargs.update(source_lang=lang, target_lang=lang, pnc="yes")
            try:
                out = model.transcribe(paths, verbose=False, **kwargs)
            except TypeError:
                out = model.transcribe(paths, **kwargs)
        if isinstance(out, list):
            return [clean_llm_transcript((item.text if hasattr(item, "text") else str(item)).strip()) for item in out]
        return [""] * len(paths)

    # Synthetic warmup (untimed)
    with tempfile.TemporaryDirectory() as td:
        wpaths = []
        for i, d in enumerate(WARMUP_DURATIONS_S):
            p = os.path.join(td, f"w{i}.wav")
            sf.write(p, _make_dummy_wav_array(d), SAMPLE_RATE, subtype="PCM_16")
            wpaths.append(p)
        _transcribe_paths(wpaths, lang="de" if with_lang else None)
    torch.cuda.synchronize()

    by_ds: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        by_ds[int(t["dataset_idx"])].append(t)

    outputs: Dict[str, str] = {}
    elapsed_by_ds: Dict[str, float] = {}
    for ds_idx in sorted(by_ds):
        ds_tasks = by_ds[ds_idx]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if with_lang:
            by_lang: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for x in ds_tasks:
                by_lang[str(x.get("language") or "en")].append(x)
            for lg, lg_tasks in by_lang.items():
                lg_tasks.sort(key=lambda x: float(x.get("duration_s", 0.0)))
                for start in range(0, len(lg_tasks), batch_size):
                    grp = lg_tasks[start : start + batch_size]
                    paths = [x["wav_path"] for x in grp]
                    try:
                        preds = _transcribe_paths(paths, lang=lg)
                    except Exception:
                        preds = [_transcribe_paths([p], lang=lg)[0] for p in paths]
                    for x, p in zip(grp, preds):
                        outputs[x["id"]] = p
        else:
            ds_tasks = sorted(ds_tasks, key=lambda x: float(x.get("duration_s", 0.0)))
            for start in range(0, len(ds_tasks), batch_size):
                grp = ds_tasks[start : start + batch_size]
                paths = [x["wav_path"] for x in grp]
                try:
                    preds = _transcribe_paths(paths)
                except Exception:
                    preds = [_transcribe_paths([p])[0] for p in paths]
                for x, p in zip(grp, preds):
                    outputs[x["id"]] = p
        torch.cuda.synchronize()
        elapsed_by_ds[str(ds_idx)] = time.perf_counter() - t0

    return {"outputs": outputs, "elapsed_s_by_dataset": elapsed_by_ds, "param_count": param_count}


# ── Subprocess dispatcher helper (used by run_eval*.py) ──────────────────────
def run_stage_isolated(stage_name: str, payload: Any, work_dir: str) -> Dict[str, Any]:
    """Execute one model stage in a fresh isolated subprocess with the right virtualenv."""
    spec = STAGE_SPECS[stage_name]
    tasks_path = os.path.join(work_dir, f"stage_{stage_name}_in.json")
    out_path = os.path.join(work_dir, f"stage_{stage_name}_out.json")
    with open(tasks_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

    if spec.get("venv") == "nemo":
        py_bin = os.environ.get("ODESA_NEMO_PYTHON", "/opt/venv-nemo/bin/python")
    else:
        py_bin = os.environ.get("ODESA_VLLM_PYTHON", sys.executable)

    env = os.environ.copy()
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
    os.makedirs(env["NUMBA_CACHE_DIR"], exist_ok=True)
    os.makedirs(env["MPLCONFIGDIR"], exist_ok=True)
    if spec.get("venv") == "nemo":
        # Avoid CUDA 13.0 base-image libcublasLt mismatch with torch 2.10+cu128 in /opt/venv-nemo
        env["LD_LIBRARY_PATH"] = ""

    cmd = [py_bin, os.path.abspath(__file__), "--stage", stage_name, "--tasks", tasks_path, "--out", out_path]
    print(f"[odesa] >>> Launching isolated stage: {stage_name} ({spec['model_id']}@{spec['revision'][:7]})", flush=True)
    subprocess.run(cmd, env=env, check=True)
    with open(out_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=sorted(STAGE_SPECS))
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    spec = STAGE_SPECS[args.stage]
    with open(args.tasks, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    backend = spec["backend"]
    if backend == "vllm_transcribe":
        res = _run_vllm_transcribe(spec, payload)
    elif backend == "vllm_nemo35_solo":
        res = _run_vllm_nemo35_solo(spec, payload)
    elif backend == "vllm_arbiter":
        res = _run_vllm_arbiter(spec, payload)
    elif backend == "vllm_multi_arbiter":
        res = _run_vllm_multi_arbiter(spec, payload)
    elif backend == "vllm_nemo35_longform":
        res = _run_vllm_nemo35_longform(spec, payload)
    elif backend == "granite_ctc":
        res = _run_granite_ctc(spec, payload)
    elif backend == "granite_2b":
        res = _run_granite_2b(spec, payload)
    elif backend == "fluid_tdt":
        res = _run_fluid_tdt(spec, payload)
    elif backend == "canary_qwen":
        res = _run_canary_qwen(spec, payload)
    elif backend == "canary_1b_v2":
        res = _run_nemo_asr(spec, payload, with_lang=True)
    elif backend == "parakeet_v3":
        res = _run_nemo_asr(spec, payload, with_lang=False)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)


if __name__ == "__main__":
    main()
