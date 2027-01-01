#!/usr/bin/env python3
"""Hugging Face Open ASR Leaderboard evaluator for SperoAI/odesa-1-pro (English short-form,
VoiceCodeBench, and automatic >60s multi-scale long-form).

Supports both single-dataset invocation and multi-dataset `--eval_args_file` batch execution so
each checkpoint loads once per HF Job on a single H200 GPU.
"""
from __future__ import annotations

import argparse
import copy
import os
import shlex
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_AUDIO_DECODER_BACKEND", "soundfile")

import numpy as np
import soundfile as sf
from datasets import IterableDataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalizer import data_utils, voice_code_bench  # noqa: E402
from normalizer.eval_utils import score_manifest  # noqa: E402
from odesa_core import (  # noqa: E402
    ENGLISH_STREAMS,
    PRO_MODEL_ID,
    PRO_MODEL_REVISION,
    PROMPT_STYLES,
    build_arbiter_prompt,
    build_nemo_chunk_arbiter_prompt,
    build_qwen_arbiter_prompt,
    chunk_long_audio_overlap_v2,
    clean_non_verbatim_text,
    compute_pairwise_disagreement,
    extract_same_call_entities,
    fuse_english_chunk,
    fuse_longform_multiscale,
    is_silent_chunk,
    norm_en,
    normalize_ultra_quiet,
    stitch_all_chunks,
)
from stage_runner import run_stage_isolated  # noqa: E402

SAMPLE_RATE = 16_000
LONG_THRESHOLD_S = 29.5
LONGFORM_MIN_DURATION_S = 60.0
MCMBR_MIN_PW = 0.14
MCMBR_SAMPLES = 8
SECONDARY_MCMBR_SAMPLES = 6


@dataclass
class PreparedChunk:
    chunk_id: str
    dataset_idx: int
    sample_idx: int
    chunk_idx: int
    start_samp: int
    end_samp: int
    duration_s: float
    silent: bool
    wav_path: str


@dataclass
class PreparedSample:
    sample_id: str
    dataset_idx: int
    reference: str
    duration_s: float
    audio_filepath: str
    is_longform: bool
    full_wav_path: str
    chunks: List[PreparedChunk] = field(default_factory=list)
    parent_id: Optional[str] = None
    chunk_index: Optional[int] = None
    audio_id: Optional[str] = None
    voice_code_bench_revision: Optional[str] = None


@dataclass
class DatasetBundle:
    ds_idx: int
    args: argparse.Namespace
    is_vcb: bool
    is_chunked: bool
    samples: List[PreparedSample] = field(default_factory=list)
    prep_time_s: float = 0.0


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


def _prepare_dataset(ds_idx: int, ds_args: argparse.Namespace, work_dir: str) -> DatasetBundle:
    is_vcb = voice_code_bench.is_voice_code_bench(ds_args.dataset_path)
    is_chunked = data_utils.is_chunked_dataset(ds_args.dataset_path, data_utils.requested_config(ds_args))

    load_args = copy.copy(ds_args)
    load_args.dataset = ds_args.dataset or None
    dataset = data_utils.load_data(load_args)
    dataset = data_utils.prepare_data(dataset, sampling_rate=SAMPLE_RATE, normalize_text=not is_vcb)

    if ds_args.max_eval_samples is not None and ds_args.max_eval_samples > 0:
        if isinstance(dataset, IterableDataset) or ds_args.streaming:
            dataset = dataset.take(ds_args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(ds_args.max_eval_samples, len(dataset))))

    chunk_dir = os.path.join(work_dir, f"chunks_ds{ds_idx}")
    os.makedirs(chunk_dir, exist_ok=True)
    bundle = DatasetBundle(ds_idx=ds_idx, args=ds_args, is_vcb=is_vcb, is_chunked=is_chunked)

    t0 = time.perf_counter()
    desc = f"Preparing ds[{ds_idx}] {ds_args.dataset or ds_args.dataset_path}"
    for s_idx, row in enumerate(tqdm(dataset, desc=desc)):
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
        is_lf = dur_s > LONGFORM_MIN_DURATION_S
        full_wav_path = ""
        if is_lf:
            full_wav_path = os.path.join(chunk_dir, f"s{s_idx}_full.wav")
            sf.write(full_wav_path, wav, SAMPLE_RATE, format="WAV", subtype="PCM_16")

        fp = data_utils.extract_audio_filepath_from_sample(row) or f"sample_{s_idx}"
        ref = row["original_text"] if "original_text" in row else data_utils.get_text(row)
        sample = PreparedSample(
            sample_id=f"d{ds_idx}_s{s_idx}",
            dataset_idx=ds_idx,
            reference=ref,
            duration_s=dur_s,
            audio_filepath=fp,
            is_longform=is_lf,
            full_wav_path=full_wav_path,
            parent_id=row.get("parent_id"),
            chunk_index=row.get("chunk_index"),
            audio_id=row.get("audio_id"),
            voice_code_bench_revision=row.get("voice_code_bench_revision"),
        )
        for c_idx, (s0, s1, cw) in enumerate(raw_chunks):
            silent = is_silent_chunk(raw_wav[s0:s1])
            cid = f"d{ds_idx}_s{s_idx}_c{c_idx}"
            wpath = ""
            if not silent:
                wpath = os.path.join(chunk_dir, f"{cid}.wav")
                sf.write(wpath, cw, SAMPLE_RATE, format="WAV", subtype="PCM_16")
            sample.chunks.append(
                PreparedChunk(
                    chunk_id=cid,
                    dataset_idx=ds_idx,
                    sample_idx=s_idx,
                    chunk_idx=c_idx,
                    start_samp=s0,
                    end_samp=s1,
                    duration_s=max(0.25, (s1 - s0) / float(SAMPLE_RATE)),
                    silent=silent,
                    wav_path=wpath,
                )
            )
        bundle.samples.append(sample)

    bundle.prep_time_s = time.perf_counter() - t0
    if not bundle.samples:
        raise RuntimeError(f"No samples remained for dataset {ds_args.dataset_path}/{ds_args.dataset}")
    return bundle


def evaluate_bundles(bundles: List[DatasetBundle], model_id: str, revision: str, results_dest_dir: Optional[str]) -> None:
    with tempfile.TemporaryDirectory(prefix="odesa_eval_en_") as work_dir:
        # Prepare all datasets first so every model loads once across the entire track.
        prepared: List[DatasetBundle] = [
            _prepare_dataset(i, b.args, work_dir) for i, b in enumerate(bundles)
        ]

        active_chunks: List[PreparedChunk] = [
            ch for b in prepared for s in b.samples for ch in s.chunks if not ch.silent
        ]
        print(
            f"[odesa] Prepared {len(prepared)} dataset(s), "
            f"{sum(len(b.samples) for b in prepared)} samples, {len(active_chunks)} non-silent chunks.",
            flush=True,
        )

        # Accumulate exact per-dataset timed inference (excluding model load & warmup)
        ds_time: Dict[int, float] = {i: 0.0 for i in range(len(prepared))}
        unique_param_counts: Dict[str, int] = {}

        # ── Stage 1: 9 Front-End Acoustic Streams (one model at a time on H200) ──
        base_tasks = [
            {
                "id": ch.chunk_id,
                "dataset_idx": ch.dataset_idx,
                "wav_path": ch.wav_path,
                "duration_s": ch.duration_s,
                "language": "en",
            }
            for ch in active_chunks
        ]

        stream_outputs: Dict[str, Dict[str, str]] = {}
        for s in ENGLISH_STREAMS:
            res = run_stage_isolated(s.stage_key, base_tasks, work_dir)
            stream_outputs[s.name] = res["outputs"]
            unique_param_counts[f"{s.model_id}::{s.subfolder}"] = int(res["param_count"])
            for k, v in res["elapsed_s_by_dataset"].items():
                ds_time[int(k)] += float(v)

        # ── Stage 2 (CPU): Pairwise disagreement, same-call entities & arbiter prompts ──
        pro_tasks: List[Dict[str, Any]] = []
        mini_tasks: List[Dict[str, Any]] = []
        nemo_chunk_tasks: List[Dict[str, Any]] = []
        chunk_meta: Dict[str, Dict[str, Any]] = {}

        for b in prepared:
            t_cpu0 = time.perf_counter()
            prompt_style = b.args.prompt_style
            for sample in b.samples:
                # Same-call entity glossary for multi-chunk non-longform clips (>= 3 chunks, e.g. 50-60s clips)
                ctx_str = ""
                if (not sample.is_longform) and len(sample.chunks) >= 3:
                    all_drafts = [
                        [stream_outputs[s.name].get(ch.chunk_id, "") for s in ENGLISH_STREAMS]
                        for ch in sample.chunks
                        if not ch.silent
                    ]
                    ctx_str = extract_same_call_entities(all_drafts)

                for ch in sample.chunks:
                    if ch.silent:
                        continue
                    sres = [(s, stream_outputs[s.name].get(ch.chunk_id, "")) for s in ENGLISH_STREAMS]
                    wcs = sorted(len(norm_en(t).split()) for _, t in sres if t)
                    med_wc = wcs[len(wcs) // 2] if wcs else 0
                    if med_wc == 0:
                        chunk_meta[ch.chunk_id] = {"skip": True, "pw_wer": 0.0, "med_wc": 0}
                        continue

                    strong_hyps = [t for s, t in sres if t and (s.family in ("gemma", "nemo") or s.slot == 2)]
                    pw_wer = compute_pairwise_disagreement(strong_hyps if len(strong_hyps) >= 2 else [t for _, t in sres])
                    if sample.is_longform:
                        all9_pw = compute_pairwise_disagreement([t for _, t in sres])
                        use_mc = all9_pw >= 0.04
                    else:
                        use_mc = pw_wer >= MCMBR_MIN_PW

                    n_mc_pro = MCMBR_SAMPLES if use_mc else 0
                    n_mc_sec = SECONDARY_MCMBR_SAMPLES if (use_mc and sample.is_longform) else 0

                    drafts_by_slot = {s.slot: t for s, t in sres}
                    pro_prompt = build_arbiter_prompt(drafts_by_slot, context_terms=ctx_str, transcription_mode=prompt_style)
                    qwen_prompt = build_qwen_arbiter_prompt(drafts_by_slot, context_terms=ctx_str)

                    chunk_meta[ch.chunk_id] = {"skip": False, "pw_wer": pw_wer, "med_wc": med_wc}
                    pro_tasks.append({
                        "id": ch.chunk_id,
                        "dataset_idx": ch.dataset_idx,
                        "wav_path": ch.wav_path,
                        "prompt": pro_prompt,
                        "duration_s": ch.duration_s,
                        "med_wc": med_wc,
                        "n_mc": n_mc_pro,
                    })
                    mini_tasks.append({
                        "id": ch.chunk_id,
                        "dataset_idx": ch.dataset_idx,
                        "wav_path": ch.wav_path,
                        "prompt": qwen_prompt,
                        "duration_s": ch.duration_s,
                        "med_wc": med_wc,
                        "n_mc": n_mc_sec,
                    })

                    if sample.is_longform:
                        slot_pref = {9: 0, 1: 1, 2: 2, 3: 3, 4: 4, 8: 5, 5: 6, 6: 7, 7: 8}
                        tri_order = sorted(sres, key=lambda x: slot_pref.get(x[0].slot, 99))
                        tri_drafts = [t for _, t in tri_order if t]
                        pr_n, fb_n = build_nemo_chunk_arbiter_prompt(tri_drafts, context_terms=ctx_str)
                        nemo_chunk_tasks.append({
                            "id": ch.chunk_id,
                            "dataset_idx": ch.dataset_idx,
                            "wav_path": ch.wav_path,
                            "prompt": pr_n,
                            "fallback": fb_n,
                        })
            ds_time[b.ds_idx] += time.perf_counter() - t_cpu0

        # ── Stage 3: Primary 26.6B MoE Arbiter (greedy + MC-8) ──
        pro_res = run_stage_isolated("arb_pro", pro_tasks, work_dir)
        unique_param_counts[f"{PRO_MODEL_ID}::"] = int(pro_res["param_count"])
        for k, v in pro_res["elapsed_s_by_dataset"].items():
            ds_time[int(k)] += float(v)
        pro_cased_map = pro_res["outputs"]
        pro_mc_map = pro_res["mc_outputs"]

        # ── Stage 4: Secondary 2.04B Qwen3-ASR Arbiter (greedy + MC-6 on long-form) ──
        mini_res = run_stage_isolated("arb_mini", mini_tasks, work_dir)
        unique_param_counts[f"{PRO_MODEL_ID}::arbiters/mini-arbiter"] = int(mini_res["param_count"])
        for k, v in mini_res["elapsed_s_by_dataset"].items():
            ds_time[int(k)] += float(v)
        sec_cased_map = mini_res["outputs"]
        sec_mc_map = mini_res["mc_outputs"]

        # ── Stage 5 (Duration-Gated >60s): Nemotron-3.5 Chunk Arbiter + 4 Continuous Scales ──
        lf_samples_payload: List[Dict[str, Any]] = []
        for b in prepared:
            for sample in b.samples:
                if not sample.is_longform:
                    continue
                lf_samples_payload.append({
                    "sample_id": sample.sample_id,
                    "dataset_idx": sample.dataset_idx,
                    "full_wav_path": sample.full_wav_path,
                    "prompt_style": b.args.prompt_style,
                    "chunk_spans": [[ch.start_samp, ch.end_samp] for ch in sample.chunks],
                    "chunk_silent": [ch.silent for ch in sample.chunks],
                    "chunk_ids": [ch.chunk_id for ch in sample.chunks],
                    "p1_stream_dicts": [
                        {s.name: stream_outputs[s.name].get(ch.chunk_id, "") for s in ENGLISH_STREAMS}
                        for ch in sample.chunks
                    ],
                    "p1_pw_wer": [chunk_meta.get(ch.chunk_id, {}).get("pw_wer", 0.0) for ch in sample.chunks],
                    "p1_pro_cased": [pro_cased_map.get(ch.chunk_id, "") for ch in sample.chunks],
                    "p1_pro_mc": [pro_mc_map.get(ch.chunk_id, "") for ch in sample.chunks],
                    "p1_sec_cased": [sec_cased_map.get(ch.chunk_id, "") for ch in sample.chunks],
                    "p1_sec_mc": [sec_mc_map.get(ch.chunk_id, "") for ch in sample.chunks],
                })

        nemo_chunk_map: Dict[str, str] = {}
        lf_scale_map: Dict[str, Dict[str, List[Tuple[int, str]]]] = {}
        if lf_samples_payload:
            lf_res = run_stage_isolated(
                "arb_nemo35_lf",
                {"chunk_tasks": nemo_chunk_tasks, "lf_samples": lf_samples_payload},
                work_dir,
            )
            nemo_chunk_map = lf_res["chunk_outputs"]
            lf_scale_map = lf_res["scale_outputs"]
            for k, v in lf_res["elapsed_s_by_dataset"].items():
                ds_time[int(k)] += float(v)

        total_params = sum(unique_param_counts.values())
        print(f"Model size: {total_params / 1e9:.2f}B parameters ({len(unique_param_counts)} checkpoints)", flush=True)

        # ── Stage 6 (CPU): Adaptive WCN-ROVER + Cased Projection + Manifest Writing ──
        for b in prepared:
            t_f0 = time.perf_counter()
            prompt_style = b.args.prompt_style
            predictions: List[str] = []
            for sample in b.samples:
                chunk_texts: List[str] = []
                p1_stream_dicts: List[Dict[str, str]] = []
                p1_pro_cased: List[str] = []
                p1_pro_mc: List[str] = []
                p1_sec_mc: List[str] = []
                p1_nemo_arb: List[str] = []

                for ch in sample.chunks:
                    meta = chunk_meta.get(ch.chunk_id, {"skip": True, "pw_wer": 0.0})
                    if ch.silent or meta.get("skip"):
                        chunk_texts.append("")
                        p1_stream_dicts.append({})
                        p1_pro_cased.append("")
                        p1_pro_mc.append("")
                        p1_sec_mc.append("")
                        p1_nemo_arb.append("")
                        continue
                    sres = [(s, stream_outputs[s.name].get(ch.chunk_id, "")) for s in ENGLISH_STREAMS]
                    p1_stream_dicts.append({s.name: t for s, t in sres})
                    pc = pro_cased_map.get(ch.chunk_id, "")
                    pm = pro_mc_map.get(ch.chunk_id, "")
                    sc = sec_cased_map.get(ch.chunk_id, "")
                    sm = sec_mc_map.get(ch.chunk_id, "")
                    nt = nemo_chunk_map.get(ch.chunk_id, "") if sample.is_longform else ""
                    p1_pro_cased.append(pc)
                    p1_pro_mc.append(pm)
                    p1_sec_mc.append(sm)
                    p1_nemo_arb.append(nt)
                    chunk_texts.append(
                        fuse_english_chunk(
                            sres=sres,
                            pw_wer=float(meta["pw_wer"]),
                            pro_cased=pc,
                            pro_mc=pm,
                            sec_cased=sc,
                            sec_mc=sm,
                            tri_txt=nt,
                            is_longform_call=sample.is_longform,
                            prompt_style=prompt_style,
                        )
                    )

                if sample.is_longform and any(chunk_texts):
                    final_txt = fuse_longform_multiscale(
                        p1_stream_dicts=p1_stream_dicts,
                        p1_pro_cased=p1_pro_cased,
                        p1_pro_mc=p1_pro_mc,
                        p1_sec_mc=p1_sec_mc,
                        p1_nemo_arb=p1_nemo_arb,
                        p1_chunk_fused=chunk_texts,
                        by_scale=lf_scale_map.get(sample.sample_id, {}),
                    )
                else:
                    final_txt = stitch_all_chunks(chunk_texts)

                if prompt_style == "clean":
                    final_txt = clean_non_verbatim_text(final_txt)
                predictions.append(final_txt)

            ds_time[b.ds_idx] += time.perf_counter() - t_f0

            durations = [s.duration_s for s in b.samples]
            total_dur = max(sum(durations), 1e-6)
            total_inf = max(ds_time[b.ds_idx], 1e-6)
            sample_times = [max(1e-6, total_inf * d / total_dur) for d in durations]

            extra_fields: Dict[str, List[Any]] = {
                "model_revision": [revision] * len(b.samples),
                "prompt_style": [prompt_style] * len(b.samples),
            }
            if b.is_chunked:
                extra_fields["parent_id"] = [s.parent_id for s in b.samples]
                extra_fields["chunk_index"] = [s.chunk_index for s in b.samples]
            if b.is_vcb:
                extra_fields["audio_id"] = [s.audio_id for s in b.samples]
                extra_fields["voice_code_bench_revision"] = [s.voice_code_bench_revision for s in b.samples]

            manifest_path = data_utils.write_manifest(
                [s.reference for s in b.samples],
                predictions,
                model_id,
                b.args.dataset_path,
                b.args.dataset or "",
                b.args.split,
                audio_length=durations,
                transcription_time=sample_times,
                audio_filepaths=[s.audio_filepath for s in b.samples],
                extra_fields=extra_fields,
            )
            print("Results saved at path:", os.path.abspath(manifest_path), flush=True)
            if results_dest_dir:
                os.makedirs(results_dest_dir, exist_ok=True)
                shutil.copyfile(manifest_path, os.path.join(results_dest_dir, os.path.basename(manifest_path)))

            rtfx = round(total_dur / total_inf, 2)
            if b.is_vcb:
                print(f"[{b.args.dataset or b.args.dataset_path}] RTFx: {rtfx}", flush=True)
                continue

            score = score_manifest(data_utils.read_manifest(manifest_path), language="en", num_workers=1)
            print(f"[{b.args.dataset or b.args.dataset_path}] WER: {score['wer']} % RTFx: {rtfx}", flush=True)


def build_dataset_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--dataset_path", type=str, default="hf-audio/open-asr-leaderboard")
    p.add_argument("--dataset", type=str, default="")
    p.add_argument("--dataset_revision", type=str, default=None)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--prompt_style", type=str, choices=PROMPT_STYLES, default="verbatim")
    p.add_argument("--max_eval_samples", type=int, default=-1)
    p.add_argument("--streaming", action="store_true")
    return p


def main(default_streaming: bool = False) -> None:
    ds_parser = build_dataset_parser()
    parser = argparse.ArgumentParser(parents=[ds_parser])
    parser.add_argument("--model_id", type=str, default=PRO_MODEL_ID)
    parser.add_argument("--revision", type=str, default=PRO_MODEL_REVISION)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--eval_args_file", type=str, default=None)
    parser.add_argument("--results_dest_dir", type=str, default=os.environ.get("RESULTS_DEST_DIR", ""))
    args = parser.parse_args()

    if args.revision != PRO_MODEL_REVISION:
        raise ValueError(f"--revision must stay pinned to {PRO_MODEL_REVISION}, got {args.revision!r}")

    bundles: List[DatasetBundle] = []
    if args.eval_args_file:
        with open(args.eval_args_file, "r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                ds_args = ds_parser.parse_args(shlex.split(line))
                if default_streaming:
                    ds_args.streaming = True
                bundles.append(DatasetBundle(ds_idx=idx, args=ds_args, is_vcb=False, is_chunked=False))
    else:
        if default_streaming:
            args.streaming = True
        bundles.append(DatasetBundle(ds_idx=0, args=args, is_vcb=False, is_chunked=False))

    if not bundles:
        raise RuntimeError("No datasets configured for evaluation.")

    evaluate_bundles(bundles, args.model_id, args.revision, args.results_dest_dir or None)


if __name__ == "__main__":
    main()
