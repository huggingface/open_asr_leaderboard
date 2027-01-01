#!/usr/bin/env python3
"""Hugging Face Open ASR Leaderboard long-form English evaluator for SperoAI/odesa-1-pro.

Delegates to `run_eval.py` with `--streaming` enabled by default so hour-long recordings
(Earnings21, Earnings22, CORAAL) stream cleanly without Arrow block overflows and
automatically trigger the duration-gated (>60 s) multi-scale Nemotron-3.5 engine.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval  # noqa: E402


if __name__ == "__main__":
    run_eval.main(default_streaming=True)
