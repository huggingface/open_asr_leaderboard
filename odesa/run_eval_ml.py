#!/usr/bin/env python3
"""Hugging Face Open ASR Leaderboard multilingual evaluator for SperoAI/odesa-1-pro.

Evaluates the 4 native multilingual Stage-1 acoustic streams (`orukqwen-asr-1.7b`,
`canary-1b-v2`, `parakeet-tdt-0.6b-v3`, `thewhisper-large-v3-turbo`, filtered per language
by native coverage) followed by the audio-grounded `arbiters/multi-arbiter` (Gemma-4-E4B
WiSE-FT), with script-aware WCN-ROVER fallback and overlap-aware chunk stitching.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_AUDIO_DECODER_BACKEND", "soundfile")

import numpy as np
import soundfile as sf
from datasets import Audio, IterableDataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalizer import data_utils  # noqa: E402
from normalizer.eval_utils import (  # noqa: E402
    CER_LANGUAGES,
    OIWER_LANGUAGES,
    print_ml_cer,
    score_manifest,
    score_oiwer,
)
from odesa_core import (  # noqa: E402
    MULTILINGUAL_STREAMS,
    PRO_MODEL_ID,
    PRO_MODEL_REVISION,
    build_multi_arbiter_prompt,
    canonical_lang,
    chunk_long_audio_overlap_v2,
    get_lang_spec,
    is_silent_chunk,
    looks_looped_v2,
    normalize_ultra_quiet,
    project_multi_to_surface,
    stitch_multilingual_chunks,
    stream_is_native_for_lang,
    wcn_fuse_multi,
)
from stage_runner import run_stage_isolated  # noqa: E402

SAMPLE_RATE = 16_000
LONG_THRESHOLD_S = 29.5


@dataclass
class MLChunk:
    chunk_id: str
    dataset_idx: int
    language: str
    duration_s: float
    silent: bool
    wav_path: str


@dataclass
class MLSample:
    reference: str
    duration_s: float
    audio_filepath: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunks: List[MLChunk] = field(default_factory=list)


@dataclass
class MLDatasetBundle:
    ds_idx: int
    args: argparse.Namespace
    language: str
    samples: List[MLSample] = field(default_factory=list)


def _extract_mono_16k(audio_field: Any) -> np.ndarray:
    if isinstance(audio_field, dict):
        arr = audio_field["array"]
        sr = int(audio_field["sampling_rate"])
    else:
        samples = audio_field.get_all_samples()
        data = getattr(samples, "data", samples)
        arr = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)
        sr = int(getattr(samples, "sample_rate", SAMPLE_RATE))
    wav = np.asarray(arr, dtype=np.float32)
    if wav.ndim == 2:
        axis = 0 if wav.shape[0] <= wav.shape[1] else 1
        wav = wav.mean(axis=axis, dtype=np.float32)
    wav = wav.reshape(-1)
    if sr != SAMPLE_RATE:
        import soxr

        wav = soxr.resample(wav, sr, SAMPLE_RATE, quality="HQ").astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def _extract_reference(row: Dict[str, Any]) -> str:
    if row.get("lattice") is not None:
        return json.dumps(row["lattice"], ensure_ascii=False)
    return data_utils.get_text(row)


def _prepare_ml_dataset(ds_idx: int, ds_args: argparse.Namespace, work_dir: str) -> MLDatasetBundle:
    lang_code = canonical_lang(ds_args.language)
    config_name = ds_args.config_name or None
    dataset = data_utils.load_multilingual_dataset(ds_args, config_name, token=True)
    if ds_args.dataset == "google/fleurs" and config_name == "ko_kr":
        dataset = dataset.rename_column("raw_transcription", "text")
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))

    if ds_args.max_eval_samples is not None and ds_args.max_eval_samples > 0:
        if isinstance(dataset, IterableDataset) or ds_args.streaming:
            dataset = dataset.take(ds_args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(ds_args.max_eval_samples, len(dataset))))

    chunk_dir = os.path.join(work_dir, f"ml_chunks_ds{ds_idx}")
    os.makedirs(chunk_dir, exist_ok=True)
    bundle = MLDatasetBundle(ds_idx=ds_idx, args=ds_args, language=lang_code)

    desc = f"Preparing ML ds[{ds_idx}] {config_name or ds_args.dataset} ({lang_code})"
    for s_idx, row in enumerate(tqdm(dataset, desc=desc)):
        ref = _extract_reference(row)
        if not data_utils.is_target_text_in_range(ref):
            continue
        raw_wav = _extract_mono_16k(row["audio"])
        dur_s = len(raw_wav) / float(SAMPLE_RATE)
        wav = normalize_ultra_quiet(raw_wav, threshold_db=-33.0, target_db=-22.0)
        raw_chunks = chunk_long_audio_overlap_v2(
            wav,
            sr=SAMPLE_RATE,
            long_threshold_s=LONG_THRESHOLD_S,
            target_s=21.0,
            overlap_s=2.0,
            pad_s=0.25 if dur_s > LONG_THRESHOLD_S else 0.0,
        )
        fp = data_utils.extract_audio_filepath_from_sample(row) or f"sample_{s_idx}"
        sample = MLSample(reference=ref, duration_s=dur_s, audio_filepath=fp)
        if data_utils.is_davidai_config(config_name):
            sample.metadata = {key: row[key] for key in data_utils.CHUNK_METADATA_KEYS}
        for c_idx, (s0, s1, cw) in enumerate(raw_chunks):
            # Multilingual digital silence threshold (-72 dBFS) preserves quiet mic speech
            silent = is_silent_chunk(raw_wav[s0:s1], rms_thresh_db=-72.0, p99_thresh=0.0005)
            cid = f"m{ds_idx}_s{s_idx}_c{c_idx}"
            wpath = ""
            if not silent:
                wpath = os.path.join(chunk_dir, f"{cid}.wav")
                sf.write(wpath, cw, SAMPLE_RATE, format="WAV", subtype="PCM_16")
            sample.chunks.append(
                MLChunk(
                    chunk_id=cid,
                    dataset_idx=ds_idx,
                    language=lang_code,
                    duration_s=max(0.5, (s1 - s0) / float(SAMPLE_RATE)),
                    silent=silent,
                    wav_path=wpath,
                )
            )
        bundle.samples.append(sample)

    if not bundle.samples:
        raise RuntimeError(f"No samples remained for {ds_args.dataset}/{config_name}")
    return bundle


def evaluate_ml_bundles(bundles: List[MLDatasetBundle], model_id: str, revision: str, results_dest_dir: Optional[str]) -> None:
    with tempfile.TemporaryDirectory(prefix="odesa_eval_ml_") as work_dir:
        prepared = [_prepare_ml_dataset(i, b.args, work_dir) for i, b in enumerate(bundles)]
        ds_time: Dict[int, float] = {i: 0.0 for i in range(len(prepared))}
        unique_param_counts: Dict[str, int] = {}

        # ── Stage 1: Native Multilingual Front-End Streams (filtered per language) ──
        stream_outputs: Dict[str, Dict[str, str]] = {s.name: {} for s in MULTILINGUAL_STREAMS}
        for s in MULTILINGUAL_STREAMS:
            tasks: List[Dict[str, Any]] = []
            for b in prepared:
                if not stream_is_native_for_lang(s.name, b.language):
                    continue
                spec = get_lang_spec(b.language)
                lang_hint = spec.whisper_code or b.language
                for sample in b.samples:
                    for ch in sample.chunks:
                        if ch.silent:
                            continue
                        tasks.append({
                            "id": ch.chunk_id,
                            "dataset_idx": ch.dataset_idx,
                            "wav_path": ch.wav_path,
                            "duration_s": ch.duration_s,
                            "language": lang_hint,
                        })
            if not tasks:
                continue
            res = run_stage_isolated(s.stage_key, tasks, work_dir)
            stream_outputs[s.name] = res["outputs"]
            unique_param_counts[f"{s.model_id}::"] = int(res["param_count"])
            for k, v in res["elapsed_s_by_dataset"].items():
                ds_time[int(k)] += float(v)

        # ── Stage 2: Build audio-grounded Gemma-4-E4B multilingual arbiter prompts ──
        arb_tasks: List[Dict[str, Any]] = []
        chunk_drafts: Dict[str, List[tuple]] = {}
        for b in prepared:
            t_c0 = time.perf_counter()
            native_streams = [s for s in MULTILINGUAL_STREAMS if stream_is_native_for_lang(s.name, b.language)]
            for sample in b.samples:
                for ch in sample.chunks:
                    if ch.silent:
                        continue
                    sres = []
                    for st in native_streams:
                        txt = stream_outputs[st.name].get(ch.chunk_id, "")
                        if txt and not looks_looped_v2(txt, ch.duration_s):
                            sres.append((st, txt))
                    chunk_drafts[ch.chunk_id] = sres
                    arb_tasks.append({
                        "id": ch.chunk_id,
                        "dataset_idx": ch.dataset_idx,
                        "wav_path": ch.wav_path,
                        "duration_s": ch.duration_s,
                        "prompt": build_multi_arbiter_prompt(b.language, [t for _, t in sres]),
                    })
            ds_time[b.ds_idx] += time.perf_counter() - t_c0

        arb_res = run_stage_isolated("arb_multi", arb_tasks, work_dir)
        arb_outputs = arb_res["outputs"]
        unique_param_counts[f"{PRO_MODEL_ID}::arbiters/multi-arbiter"] = int(arb_res["param_count"])
        for k, v in arb_res["elapsed_s_by_dataset"].items():
            ds_time[int(k)] += float(v)

        total_params = sum(unique_param_counts.values())
        print(f"Model size: {total_params / 1e9:.2f}B parameters ({len(unique_param_counts)} checkpoints)", flush=True)

        # ── Stage 3: Assemble chunks, WCN fallback if needed, write manifests ──
        for b in prepared:
            t_f0 = time.perf_counter()
            predictions: List[str] = []
            for sample in b.samples:
                chunk_texts: List[str] = []
                for ch in sample.chunks:
                    if ch.silent:
                        chunk_texts.append("")
                        continue
                    arb_out = arb_outputs.get(ch.chunk_id, "")
                    if arb_out:
                        chunk_texts.append(arb_out)
                        continue
                    sres = chunk_drafts.get(ch.chunk_id, [])
                    if sres:
                        hyps_ws = [(txt, st.family, st.weight) for st, txt in sres]
                        fused_toks, _ = wcn_fuse_multi(hyps_ws, lang=b.language, null_scale=0.95, rho=0.25)
                        if fused_toks:
                            chunk_texts.append(
                                project_multi_to_surface(
                                    fused_toks,
                                    [(txt, st.weight) for st, txt in sres],
                                    lang=b.language,
                                )
                            )
                        else:
                            chunk_texts.append(sres[0][1])
                    else:
                        chunk_texts.append("")
                predictions.append(stitch_multilingual_chunks(chunk_texts, b.language))
            ds_time[b.ds_idx] += time.perf_counter() - t_f0

            durations = [s.duration_s for s in b.samples]
            total_dur = max(sum(durations), 1e-6)
            total_inf = max(ds_time[b.ds_idx], 1e-6)
            sample_times = [max(1e-6, total_inf * d / total_dur) for d in durations]

            manifest_path = data_utils.write_manifest(
                [s.reference for s in b.samples],
                predictions,
                model_id,
                b.args.dataset,
                b.args.config_name or "",
                b.args.split,
                audio_length=durations,
                transcription_time=sample_times,
                audio_filepaths=[s.audio_filepath for s in b.samples],
                extra_fields={
                    **{key: [s.metadata[key] for s in b.samples] for key in b.samples[0].metadata},
                    "model_revision": [revision] * len(b.samples),
                    "language": [b.language] * len(b.samples),
                },
            )
            print("Results saved at path:", os.path.abspath(manifest_path), flush=True)
            if results_dest_dir:
                os.makedirs(results_dest_dir, exist_ok=True)
                shutil.copyfile(manifest_path, os.path.join(results_dest_dir, os.path.basename(manifest_path)))

            rtfx = round(total_dur / total_inf, 2)
            label = b.args.config_name or b.args.dataset
            if data_utils.is_davidai_config(b.args.config_name):
                data_utils.report_davidai_score(manifest_path, b.language)
            elif b.language in CER_LANGUAGES:
                print_ml_cer(
                    {
                        "references": [s.reference for s in b.samples],
                        "predictions": predictions,
                        "audio_length_s": durations,
                        "transcription_time_s": sample_times,
                    },
                    b.language,
                )
            elif b.language in OIWER_LANGUAGES:
                try:
                    manifest_rows = [{"text": s.reference, "pred_text": p} for s, p in zip(b.samples, predictions)]
                    err, *_ = score_oiwer(manifest_rows, OIWER_LANGUAGES[b.language])
                    print(f"[{label}] OIWER: {round(100.0 * err, 2)} % RTFx: {rtfx}", flush=True)
                except ImportError as exc:
                    print(f"[{label}] OIWER skipped in job ({exc}); RTFx: {rtfx}", flush=True)
            else:
                score = score_manifest(
                    data_utils.read_manifest(manifest_path),
                    language=b.language,
                    multilingual=True,
                    num_workers=1,
                )
                print(f"[{label}] WER: {score['wer']} % RTFx: {rtfx}", flush=True)


def build_ml_dataset_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--dataset", type=str, default="hf-audio/open-asr-leaderboard-multilingual-datasets")
    p.add_argument("--dataset_revision", type=str, default=None, help="Dataset repo revision (commit sha) to load; default: the latest.")
    p.add_argument("--config_name", type=str, default="")
    p.add_argument("--language", type=str, required=True)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--max_eval_samples", type=int, default=-1)
    p.add_argument("--streaming", action="store_true")
    return p


def main() -> None:
    ds_parser = build_ml_dataset_parser()
    parser = argparse.ArgumentParser(parents=[ds_parser])
    parser.add_argument("--model_id", type=str, default=PRO_MODEL_ID)
    parser.add_argument("--revision", type=str, default=PRO_MODEL_REVISION)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--eval_args_file", type=str, default=None)
    parser.add_argument("--results_dest_dir", type=str, default=os.environ.get("RESULTS_DEST_DIR", ""))
    # Allow omitting --language at top level when --eval_args_file supplies per-dataset languages
    for action in parser._actions:
        if action.dest == "language":
            action.required = False
            action.default = ""
    args = parser.parse_args()

    if args.revision != PRO_MODEL_REVISION:
        raise ValueError(f"--revision must stay pinned to {PRO_MODEL_REVISION}, got {args.revision!r}")

    bundles: List[MLDatasetBundle] = []
    if args.eval_args_file:
        with open(args.eval_args_file, "r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                ds_args = ds_parser.parse_args(shlex.split(line))
                bundles.append(MLDatasetBundle(ds_idx=idx, args=ds_args, language=canonical_lang(ds_args.language)))
    else:
        if not args.language:
            parser.error("--language is required when --eval_args_file is not provided")
        bundles.append(MLDatasetBundle(ds_idx=0, args=args, language=canonical_lang(args.language)))

    if not bundles:
        raise RuntimeError("No multilingual datasets configured for evaluation.")

    evaluate_ml_bundles(bundles, args.model_id, args.revision, args.results_dest_dir or None)


if __name__ == "__main__":
    main()
