#!/usr/bin/env python3
"""Run the KrokoMusci dataset list from submit_jobs.sh in one HF Job.

--dry-run requires only Python's standard library and never downloads or runs a model.
Full and smoke runs must use separate, new output directories.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_REPO = "hf-audio/open-asr-leaderboard"
DEFAULT_PUBLIC = {
    "ami_cleaned", "gigaspeech_cleaned", "voxpopuli_cleaned_aa", "earnings22_cleaned_aa_chunked", "spgispeech", "urgent2024",
    "monsoon_en_in",
}
ALL_PUBLIC = DEFAULT_PUBLIC | {"librispeech_clean", "librispeech_other", "urgent2024_clean"}
VOICE_CODE_BENCH = "voice_code_bench"
VOICE_CODE_REPO = "besimple-ai/voice-code-bench"
VOICE_CODE_REVISION = "bef2824f83ef1c796f3e79731a3b0741708730df"
EARNINGS22_PARENT = "ArtificialAnalysis/Earnings22-Cleaned-AA"


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--beam", type=int, default=6,
                        help="RNN-T beam width; must match the exported ONNX bundle")
    parser.add_argument("--precision", choices=("fp16", "fp32", "bf16"), default="fp16")
    parser.add_argument("--min-audio-seconds", type=float, default=0.1)
    parser.add_argument("--opt-audio-seconds", type=float, default=10.0)
    parser.add_argument("--max-audio-seconds", type=float, default=40.0)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--engine-cache", type=Path, default=Path("/tmp/kroko-engines"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", args.model_id):
        parser.error("--model-id must be owner/repository")
    if not re.fullmatch(r"[0-9a-f]{40}", args.model_revision):
        parser.error("--model-revision must be an immutable 40-character Hub commit SHA")
    args.batch_size = args.batch_size if args.batch_size is not None else (2 if args.mode == "smoke" else 256)
    args.workers = args.workers if args.workers is not None else (1 if args.mode == "smoke" else 3)
    profile = (args.min_audio_seconds, args.opt_audio_seconds, args.max_audio_seconds)
    if not all(math.isfinite(x) and x > 0 for x in profile) or tuple(sorted(profile)) != profile:
        parser.error("Expected finite 0 < min <= opt <= max audio duration")
    if args.batch_size < 1 or args.workers < 1 or args.warmup_steps < 1 or args.beam < 1:
        parser.error("Batch size, workers, beam and warmup steps must be positive")
    args.output_dir = args.output_dir.resolve()
    args.engine_cache = args.engine_cache.resolve()
    return args


def load_suite():
    revisions = {}
    repo_keys = set()
    for line in os.environ.get("KM_DATASET_PINS", "").splitlines():
        repo, revision = line.split()
        repo_key = repo.casefold()
        if repo_key in repo_keys or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Expected one immutable revision for {repo}")
        repo_keys.add(repo_key)
        revisions[repo] = revision

    datasets = {}
    for line in os.environ.get("KM_DATASET_CONFIGS", "").splitlines():
        dataset_id, config, split, *repo_fields = line.split()
        if len(repo_fields) > 1:
            raise ValueError("Expected dataset ID, config, split, and optionally a dataset repository")
        repo = repo_fields[0] if repo_fields else DEFAULT_DATASET_REPO
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", dataset_id) or dataset_id in datasets:
            raise ValueError(f"Invalid or duplicate dataset ID: {dataset_id}")
        if repo not in revisions:
            raise ValueError(f"Add a revision for {repo} to DATASET_PINS")
        if (dataset_id == VOICE_CODE_BENCH) != (repo == VOICE_CODE_REPO):
            raise ValueError("The VoiceCodeBench entry must use ID voice_code_bench and repo besimple-ai/voice-code-bench")
        if dataset_id == VOICE_CODE_BENCH and (config, split, revisions[repo]) != ("default", "test", VOICE_CODE_REVISION):
            raise ValueError("The VoiceCodeBench grader requires the pinned default test split")
        if repo == EARNINGS22_PARENT + "-chunked" and EARNINGS22_PARENT not in revisions:
            raise ValueError(f"Add a revision for {EARNINGS22_PARENT} to DATASET_PINS")
        datasets[dataset_id] = {"id": dataset_id, "repo": repo, "config": "" if config == "-" else config, "split": split}
    if not datasets:
        raise ValueError("Select at least one dataset in DATASET_CONFIGS")
    return {"dataset_revisions": revisions, "datasets": list(datasets.values())}


def reference_public_ids(suite):
    # The image's reference suite defines the published aggregates only. The launch list comes from GitHub.
    reference = json.loads((ROOT / "suite.json").read_text())
    selected = {row["id"]: row for row in suite["datasets"]}
    pins = suite["dataset_revisions"]
    reference_pins = reference["dataset_revisions"]
    matching = {
        row["id"] for row in reference["datasets"]
        if selected.get(row["id"]) == row and pins[row["repo"]] == reference_pins[row["repo"]]
    }
    if pins.get(EARNINGS22_PARENT) != reference_pins.get(EARNINGS22_PARENT):
        matching.discard("earnings22_cleaned_aa_chunked")
    return matching


def build_plan(args):
    suite = load_suite()
    rows = suite["datasets"]
    if args.mode == "smoke":
        rows = [row for row in rows if row["id"] == "librispeech_clean"]
    if not rows:
        raise ValueError("The smoke test requires the librispeech_clean entry")
    plan = []
    for row in rows:
        command = [sys.executable, str(ROOT / "run_eval.py"),
            "--model-id", args.model_id, "--model-revision", args.model_revision,
            "--report-name", args.model_id + f" (fast-gpu-asr, RNN-T beam {args.beam})",
            "--model-family", "zipformer",
            "--decoder-type", "transducer_modified_beam_search", "--beam", str(args.beam),
            "--blank-penalty", "0.0", "--batch-size", str(args.batch_size),
            "--workers", str(args.workers), "--precision", args.precision,
            "--device", "0", "--optimization-level", "5",
            "--min-audio-seconds", str(args.min_audio_seconds),
            "--opt-audio-seconds", str(args.opt_audio_seconds),
            "--max-audio-seconds", str(args.max_audio_seconds),
            "--warmup-steps", str(args.warmup_steps),
            "--engine-cache", str(args.engine_cache),
            "--dataset-path", row["repo"], "--dataset", row["config"],
            "--dataset-revision", suite["dataset_revisions"][row["repo"]],
            "--split", row["split"], "--max-eval-samples", "3" if args.mode == "smoke" else "-1"]
        plan.append({"dataset": row, "command": command, "cwd": str(args.output_dir / row["id"])})
    return plan


def validate_manifest(rows, metadata, expected_revision):
    if not rows or len(rows) != metadata["samples"]:
        raise ValueError("Manifest count does not match the evaluator's filtered input count")
    if metadata["revision"] != expected_revision:
        raise ValueError("Evaluated model revision differs from the requested release")
    for row in rows:
        if not isinstance(row.get("text"), str) or not isinstance(row.get("pred_text"), str):
            raise ValueError("Manifest must retain raw reference and prediction strings")
        for key in ("duration", "time"):
            if not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(f"Invalid measured {key}")
    if any("parent_id" in row for row in rows):
        parents = {}
        for row in rows:
            if "parent_id" not in row or "chunk_index" not in row:
                raise ValueError("Incomplete chunk metadata")
            parents.setdefault(row["parent_id"], []).append(row)
        for chunks in parents.values():
            if sorted(row["chunk_index"] for row in chunks) != list(range(len(chunks))):
                raise ValueError("Missing or duplicate chunks in a session")
            if len({row["text"] for row in chunks}) != 1:
                raise ValueError("Conflicting parent transcripts in a session")
    seconds = sum(row["duration"] for row in rows)
    elapsed = sum(row["time"] for row in rows)
    if not math.isclose(seconds, metadata["audio_seconds"], rel_tol=1e-8, abs_tol=1e-5):
        raise ValueError("Audio-duration metadata differs from the result manifest")
    return seconds, elapsed


def score_split(item, model_revision):
    from kaldialign import batch_error_rate
    from normalizer import EnglishTextNormalizer
    from normalizer.eval_utils import read_manifest, merge_chunked_manifest

    result_dir = Path(item["cwd"]) / "results"
    manifests = list(result_dir.glob("*.jsonl"))
    if len(manifests) != 1:
        raise ValueError(f"Expected exactly one result manifest: {result_dir}")
    manifest = manifests[0]
    metadata = json.loads(manifest.with_suffix(".metadata.json").read_text())
    rows = read_manifest(manifest)
    seconds, elapsed = validate_manifest(rows, metadata, model_revision)
    sessions = merge_chunked_manifest(rows)
    if item["dataset"]["id"] == VOICE_CODE_BENCH:
        from normalizer.voice_code_data import DATASET_REVISION, RECORDINGS

        if (len(sessions) != RECORDINGS or len({row.get("audio_id") for row in sessions}) != RECORDINGS
                or any(not row.get("audio_id") or row.get("voice_code_bench_revision") != DATASET_REVISION
                       for row in sessions)):
            raise ValueError("VoiceCodeBench requires one prediction for each of its 300 pinned recordings")
    normalizer = EnglishTextNormalizer()
    refs = [tuple(normalizer(row["text"]).split()) for row in sessions]
    predictions = [tuple(normalizer(row["pred_text"]).split()) for row in sessions]
    errors = batch_error_rate(refs, predictions, merge_compounds=True)
    wer = float(errors["err_rate"]) * 100
    if not math.isfinite(wer) or wer < 0:
        raise ValueError("Invalid WER result")
    with manifest.open("rb") as handle:
        manifest_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    return {**item["dataset"], "WER_percent": wer, "RTFx": seconds / elapsed,
        "input_clips": len(rows), "scored_sessions": len(sessions),
        "audio_seconds": seconds, "inference_seconds": elapsed,
        "manifest": str(manifest.relative_to(Path(item["cwd"]).parent)),
        "manifest_sha256": manifest_sha, "hardware": metadata["hardware"],
        "export_settings": metadata["export_settings"]}


def execute(args, *, release_check=None, run_command=None, score=None):
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps({"mode": args.mode, "jobs": plan}, indent=2))
        return
    if args.output_dir.exists():
        raise ValueError("Output directory already exists; select a new run ID to preserve prior results")
    args.output_dir.mkdir(parents=True)
    suite = load_suite()
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1",
                 "KM_DATASET_REVISIONS": json.dumps(suite["dataset_revisions"])}
    if release_check is None:
        from preflight_model import check_release
        release_check = check_release
    run_command = run_command or subprocess.run
    score = score or score_split
    status = {"state": "preflight", "mode": args.mode, "started_at": now(),
        "model_id": args.model_id, "model_revision": args.model_revision,
        "completed_datasets": [], "expected_datasets": len(plan)}
    write_json(args.output_dir / "status.json", status)
    plan_receipt = {"suite": suite, "jobs": plan}
    overlay_sha256 = os.environ.get("KM_OVERLAY_SHA256")
    if overlay_sha256:
        checkout_revision = os.environ.get("KM_CHECKOUT_REVISION") or None
        plan_receipt["source"] = {
            "overlay_sha256": overlay_sha256,
            "checkout_revision": checkout_revision,
            "checkout_dirty": os.environ.get("KM_CHECKOUT_DIRTY") == "1" if checkout_revision else None,
        }
    write_json(args.output_dir / "plan.json", plan_receipt)
    try:
        receipt = release_check(args.model_id, args.model_revision)
        write_json(args.output_dir / "model-release.json", receipt)
        if receipt.get("language") != "en":
            raise ValueError("This evaluation requires an English model")
        if receipt.get("export", {}).get("beam") != args.beam:
            raise ValueError("Requested beam does not match the exported ONNX bundle")
        packages = {}
        for name in ("torch", "fast-gpu-asr", "tensorrt-cu13", "tensorrt-cu13-bindings", "cupy-cuda13x", "datasets", "huggingface-hub", "kaldialign"):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = None
        write_json(args.output_dir / "environment.json", {"python": sys.version, "packages": packages})
        results = []
        for item in plan:
            target = Path(item["cwd"])
            target.mkdir()
            status.update(state="evaluating", current_dataset=item["dataset"]["id"])
            write_json(args.output_dir / "status.json", status)
            with (target / "evaluation.log").open("w") as log:
                run_command(item["command"], cwd=target, stdout=log, stderr=subprocess.STDOUT,
                    env=child_env, check=True)
            row = score(item, args.model_revision)
            write_json(target / "score.json", row)
            results.append(row)
            status["completed_datasets"].append(row["id"])
            write_json(args.output_dir / "status.json", status)
            print(f"{row['id']}: WER {row['WER_percent']:.4f}%, RTFx {row['RTFx']:.2f}", flush=True)
        if len(results) != len(plan):
            raise ValueError("A partial suite cannot be marked complete")
        scored = [row for row in results if row["id"] != VOICE_CODE_BENCH] or results
        seconds = sum(row["audio_seconds"] for row in scored)
        elapsed = sum(row["inference_seconds"] for row in scored)
        summary = {"model_id": args.model_id, "model_revision": args.model_revision,
            "mode": args.mode, "complete": True, "completed_at": now(),
            "scope": "selected test sets" if args.mode == "full" else "three-clip smoke test",
            "official_leaderboard_result": False, "datasets": results,
            "macro_WER_percent": sum(row["WER_percent"] for row in scored) / len(scored),
            "pooled_RTFx": seconds / elapsed, "audio_seconds": seconds, "inference_seconds": elapsed,
            "beam": args.beam,
            "notes": "Aggregate WER weights each selected test set equally. VoiceCodeBench appears separately when other sets are present."}
        if args.mode == "full":
            reference_ids = reference_public_ids(suite)
            public = summary["open_asr_public"] = {}
            for name, ids in (("default_seven", DEFAULT_PUBLIC), ("all_ten", ALL_PUBLIC)):
                if not ids <= reference_ids:
                    continue
                rows = [row for row in results if row["id"] in ids]
                public[name] = {
                    "macro_WER_percent": math.fsum(round(row["WER_percent"], 2) for row in rows) / len(rows),
                    "pooled_RTFx": math.fsum(row["audio_seconds"] for row in rows)
                    / math.fsum(row["inference_seconds"] for row in rows),
                }
        write_json(args.output_dir / "summary.json", summary)
        status.update(state="complete", finished_at=now())
        status.pop("current_dataset", None)
        write_json(args.output_dir / "status.json", status)
    except BaseException as error:
        # Error details can contain authenticated URLs: retain type and dataset only.
        status.update(state="failed", error_type=type(error).__name__, finished_at=now())
        write_json(args.output_dir / "status.json", status)
        raise


def main(argv=None):
    execute(parse_args(argv))


if __name__ == "__main__":
    main()
