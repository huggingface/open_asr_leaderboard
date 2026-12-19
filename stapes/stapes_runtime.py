"""PyTorch inference for d3xvn/stapes-nl (https://github.com/d3xvn/stapes), used by run_eval_ml.py.

Stapes is a 9.3M-parameter Conformer-style CTC model over characters, trained in MLX. This is a port of its
inference: the numpy log-mel front end, the network (float16 weights run in float32), and a beam search with the
released KenLM 3-gram through pyctcdecode, with the decoding settings stored in the model's config
(beam 64, alpha 0.3, beta 0). It outputs the leaderboard's normalized Dutch text directly: lowercase, no
punctuation, numbers written out.
"""
import json
import math
import multiprocessing as mp
import os

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from torch import nn

MODEL_REPO = "d3xvn/stapes-nl"
DEFAULT_REVISION = "212ede82ddf794bec5433563e59423c68c8a346e"
SAMPLING_RATE = 16_000

# Front end: 25 ms Hann window, 10 ms hop, no centering, |rfft|^2 -> Slaney mel -> natural log.
N_FFT, WIN, HOP, N_MELS = 512, 400, 160, 80
_WINDOW = np.hanning(WIN + 1)[:-1].astype(np.float32)
_MEL = librosa.filters.mel(sr=SAMPLING_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=20.0, fmax=7600.0).astype(np.float32)


def log_mel(wav: np.ndarray) -> np.ndarray:
    """(samples,) float32 -> (frames, 80) float32; frame t covers samples [160 t, 160 t + 400)."""
    if len(wav) < WIN:
        wav = np.pad(wav, (0, WIN - len(wav)))
    n = 1 + (len(wav) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    power = np.abs(np.fft.rfft(wav[idx] * _WINDOW, n=N_FFT, axis=1)) ** 2
    return np.log(power.astype(np.float32) @ _MEL.T + 1e-6)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope(x, cos, sin):
    """Non-interleaved rotary embedding over the last dim (MLX nn.RoPE, traditional=False)."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)

    def forward(self, x, bias, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = rope(self.q_norm(q), cos, sin), rope(self.k_norm(k), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class ConvModule(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        self.pw_in = nn.Linear(dim, 2 * dim)
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = RMSNorm(dim)
        self.pw_out = nn.Linear(dim, dim)

    def forward(self, x, mask):
        a, g = self.pw_in(x).chunk(2, dim=-1)
        h = self.dw((a * torch.sigmoid(g) * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        return self.pw_out(F.silu(self.norm(h)))


class SwiGLU(nn.Module):
    def __init__(self, dim, ff):
        super().__init__()
        self.w1 = nn.Linear(dim, ff, bias=False)
        self.w3 = nn.Linear(dim, ff, bias=False)
        self.w2 = nn.Linear(ff, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, dim, heads, ff, kernel):
        super().__init__()
        self.norm_attn, self.attn = RMSNorm(dim), Attention(dim, heads)
        self.norm_conv, self.conv = RMSNorm(dim), ConvModule(dim, kernel)
        self.norm_ff, self.ff = RMSNorm(dim), SwiGLU(dim, ff)

    def forward(self, x, mask, bias, cos, sin):
        x = x + self.attn(self.norm_attn(x), bias, cos, sin)
        x = x + self.conv(self.norm_conv(x), mask)
        return x + self.ff(self.norm_ff(x))


class Stem(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c, (s1, s2) = cfg["stem_channels"], cfg["time_strides"]
        self.conv1 = nn.Conv2d(1, c, 3, stride=(s1, 2), padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, stride=(s2, 2), padding=1)
        self.proj = nn.Linear(c * ((cfg["n_mels"] + 3) // 4), cfg["dim"])

    def forward(self, x, lengths):
        x = F.silu(self.conv1(x[:, None]))
        # Zero conv1's output past each clip's end, so a padded batch gives the same result as one clip at a time.
        l1 = (lengths - 1) // self.conv1.stride[0] + 1
        x = x * (torch.arange(x.shape[2], device=x.device)[None, :] < l1[:, None])[:, None, :, None]
        x = F.silu(self.conv2(x))
        B, C, T, Fq = x.shape
        return self.proj(x.permute(0, 2, 3, 1).reshape(B, T, Fq * C))


class StapesModel(nn.Module):
    """Module names match the MLX checkpoint's."""

    def __init__(self, cfg):
        super().__init__()
        self.strides = cfg["time_strides"]
        self.head_dim = cfg["dim"] // cfg["heads"]
        self.stem = Stem(cfg)
        self.blocks = nn.ModuleList(Block(cfg["dim"], cfg["heads"], cfg["ff"], cfg["conv_kernel"]) for _ in range(cfg["layers"]))
        self.norm = RMSNorm(cfg["dim"])
        self.head = nn.Linear(cfg["dim"], cfg["vocab"])

    def out_lengths(self, lengths):
        for s in self.strides:
            lengths = (lengths - 1) // s + 1
        return lengths

    def forward(self, feats, lengths):
        """feats (B, T, 80), lengths (B,) -> log-probs (B, T', vocab), out lengths (B,)."""
        T = feats.shape[1]
        m = (torch.arange(T, device=feats.device)[None, :] < lengths[:, None]).float()[..., None]
        n = m.sum(1, keepdim=True).clamp(min=1.0)
        mean = (feats * m).sum(1, keepdim=True) / n
        var = (((feats - mean) * m) ** 2).sum(1, keepdim=True) / n
        x = self.stem((feats - mean) * torch.rsqrt(var + 1e-5) * m, lengths)
        T2 = x.shape[1]
        out_len = self.out_lengths(lengths)
        mask = (torch.arange(T2, device=x.device)[None, :] < out_len[:, None]).float()
        bias = torch.where(mask > 0, 0.0, -1e9)[:, None, None, :]
        half = self.head_dim // 2
        inv = 10000.0 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
        ang = torch.arange(T2, device=x.device, dtype=torch.float32)[:, None] * inv[None, :]
        cos, sin = ang.cos(), ang.sin()
        for block in self.blocks:
            x = block(x, mask, bias, cos, sin)
        return torch.log_softmax(self.head(self.norm(x)), dim=-1), out_len


def _torch_state(weights):
    """MLX's channels-last conv weights -> PyTorch's layout; everything else is unchanged."""
    out = {}
    for k, v in weights.items():
        t = torch.from_numpy(v.astype(np.float32))
        if k in ("stem.conv1.weight", "stem.conv2.weight"):
            t = t.permute(0, 3, 1, 2)
        elif k.endswith("conv.dw.weight"):
            t = t.permute(0, 2, 1)
        out[k] = t.contiguous()
    return out


_DECODER = None


def _beam(args):
    lp, beam = args
    return _DECODER.decode(lp, beam_width=beam)


class Stapes:
    def __init__(self, revision=DEFAULT_REVISION, device=None, workers=None, beam=None):
        global _DECODER
        from pyctcdecode import build_ctcdecoder

        path = lambda name: hf_hub_download(MODEL_REPO, name, revision=revision)
        meta = json.load(open(path("stapes-nl-9m.json")))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = StapesModel(meta["model"])
        self.model.load_state_dict(_torch_state(load_file(path("stapes-nl-9m.safetensors"))))
        self.model.to(self.device).eval()
        self.params = sum(p.numel() for p in self.model.parameters())
        lm = meta["lm"]
        self.beam = beam or lm["beam"]
        vocab = open(path(lm["vocab"]), encoding="utf-8").read().split()
        _DECODER = build_ctcdecoder([""] + list(meta["alphabet"]), path(lm["file"]), unigrams=vocab,
                                    alpha=lm["alpha"], beta=lm["beta"])
        self.lm_bytes = os.path.getsize(path(lm["file"]))
        # Forked after the decoder is built, so workers share it without pickling.
        self.workers = workers or default_workers()
        self.pool = mp.get_context("fork").Pool(self.workers) if self.workers > 1 else None

    @torch.inference_mode()
    def log_probs(self, audios):
        feats = [log_mel(a) for a in audios]
        T = max(len(f) for f in feats)
        x = np.zeros((len(feats), T, N_MELS), np.float32)
        for i, f in enumerate(feats):
            x[i, : len(f)] = f
        lengths = torch.tensor([len(f) for f in feats], device=self.device)
        lp, out_len = self.model(torch.from_numpy(x).to(self.device), lengths)
        lp, out_len = lp.float().cpu().numpy(), out_len.tolist()
        return [lp[i, : out_len[i]] for i in range(len(audios))]

    def transcribe(self, audios):
        """List of 16 kHz mono float32 arrays -> list of transcripts. Clips are batched by length for the
        network; the beam search runs on CPU across the worker pool."""
        order = sorted(range(len(audios)), key=lambda i: len(audios[i]))
        lps = [None] * len(audios)
        step = 64 if self.device.type == "cuda" else 8
        for k in range(0, len(order), step):
            idx = order[k : k + step]
            for i, lp in zip(idx, self.log_probs([audios[i] for i in idx])):
                lps[i] = lp
        jobs = [(lp, self.beam) for lp in lps]
        if self.pool is None:
            return [_beam(j) for j in jobs]
        return self.pool.map(_beam, jobs, chunksize=max(1, math.ceil(len(jobs) / (4 * self.workers))))


def default_workers():
    """The cores this process may use, at most 64."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(64, n))


def warmup(asr, steps=3):
    """Dummy audio only, nothing from the test sets."""
    rng = np.random.default_rng(0)
    for _ in range(steps):
        asr.transcribe([rng.standard_normal(SAMPLING_RATE * s).astype(np.float32) * 0.05 for s in (2, 5, 10, 20)])
