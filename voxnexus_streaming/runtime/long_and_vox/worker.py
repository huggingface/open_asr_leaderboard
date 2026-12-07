"""Full two-mode orchestration; delegate inference and scoring to the pinned Space.

Only instrumentation and revision pinning are added. No decoder/scorer changes.
Each dataset runs in a separate process; failed and completed outputs are kept.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone

RUNNER_SHA = "6553d5f31c4098b64818f819d23d4380ebcc18873ce5aecef48a2f21b2a7395e"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_manifest(expected, observed):
    if not expected or len(expected) != len(observed):
        raise ValueError(f"Coverage mismatch: {len(expected)} expected, {len(observed)} observed")
    for index, (source, result) in enumerate(zip(expected, observed, strict=True)):
        for key in ["audio_filepath", "text", "parent_id", "chunk_index", "audio_id", "voice_code_bench_revision"]:
            if key in source and source[key] != result.get(key):
                raise ValueError(f"Row {index} {key} differs from pinned prepared source")
        if not isinstance(result.get("pred_text"), str):
            raise ValueError(f"Row {index} has no raw transcript")
        for key in ["duration", "time"]:
            value = result.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Row {index} invalid {key}")
    return {"validated_rows": len(observed), "every_source_id_reference_and_order_match": True,
            "empty_predictions_retained": sum(not x["pred_text"] for x in observed),
            "audio_seconds": sum(x["duration"] for x in observed),
            "inference_seconds": sum(x["time"] for x in observed)}


def child(spec, plan, root):
    sys.path.insert(0, "/app")
    from normalizer import data_utils
    runner_path = Path("/app/run_eval.py")
    if sha(Path("/app/batch_geometry.py")) != plan["batch_geometry_sha256"]:
        raise RuntimeError("Batch geometry differs from approved fix")
    if sha(runner_path) != RUNNER_SHA:
        raise RuntimeError("Space runner differs from the validated deployed version")
    module_spec = importlib.util.spec_from_file_location("published_runner", runner_path)
    runner = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(runner)
    # Observe, never reimplement, the existing native streaming decoder.
    if plan["mode"] != "streaming" or plan["batch_policy"] != "fixed":
        raise ValueError("This dedicated worker accepts cached streaming with fixed batch only")
    observed_batches, native_batches = [], []
    original_model_loader = runner.load_model
    original_decode = runner.decode_batch

    def load_model(args):
        recognizer, hashes, meta, tail = original_model_loader(args)
        original_native = recognizer.decode_streams
        if "online_recognizer" not in type(recognizer).__module__:
            raise RuntimeError("Expected the native OnlineRecognizer class")
        def native_decode(streams):
            count = len(streams)
            if not 0 < count <= plan["batch_size"]:
                raise RuntimeError("Native ready batch exceeds approved streaming batch")
            native_batches.append(count)
            return original_native(streams)
        recognizer.decode_streams = native_decode
        return recognizer, hashes, meta, tail

    def decode(recognizer, audios, mode, tail_seconds):
        if native_batches:
            raise RuntimeError("Unconsumed native batch observations")
        if mode != "streaming" or tail_seconds != 1.5:
            raise RuntimeError("Unexpected stream mode or tail")
        values = original_decode(recognizer, audios, mode, tail_seconds)
        if not native_batches:
            raise RuntimeError("No native cached decode occurred")
        observed_batches.append({"mode": mode, "policy": "fixed",
            "requested_batch": plan["batch_size"], "actual_batch": len(audios),
            "warmup": len(observed_batches) == 0,
            "graph_time_frames": 109, "chunk_samples": 15360,
            "longest_audio_s": max(map(len, audios)) / 16000,
            "native_decode_calls": len(native_batches),
            "native_min_ready_batch": min(native_batches),
            "native_max_ready_batch": max(native_batches)})
        native_batches.clear()
        return values

    runner.load_model = load_model
    runner.decode_batch = decode

    # Preserve the official loader and its dataset aliases, pin its Hub calls.
    original_load = data_utils.load_dataset
    original_snapshot = data_utils.snapshot_download
    pins = plan["dataset_pins"]
    aliases = plan["dataset_aliases"]

    def pinned_load(path, *args, **kwargs):
        canonical = aliases.get(path, path)
        if canonical in pins:
            requested = kwargs.get("revision")
            if requested and requested != pins[canonical]:
                raise ValueError(f"Unexpected source revision for {canonical}")
            kwargs["revision"] = pins[canonical]
        return original_load(canonical, *args, **kwargs)

    def pinned_snapshot(*args, **kwargs):
        repo = kwargs.get("repo_id", args[0] if args else None)
        if repo in pins:
            requested = kwargs.get("revision")
            if requested and requested != pins[repo]:
                raise ValueError(f"Unexpected snapshot revision for {repo}")
            kwargs["revision"] = pins[repo]
        return original_snapshot(*args, **kwargs)

    data_utils.load_dataset = pinned_load
    data_utils.snapshot_download = pinned_snapshot
    original_prepare = data_utils.prepare_data
    original_write = data_utils.write_manifest
    expected = []

    def prepare(dataset, *args, **kwargs):
        if len(dataset) != spec["raw_rows"]:
            raise ValueError(f"Raw source coverage differs: {len(dataset)} != {spec['raw_rows']}")
        prepared = original_prepare(dataset, *args, **kwargs)
        metadata = prepared.remove_columns("audio")
        keys = ["parent_id", "chunk_index", "audio_id", "voice_code_bench_revision"]
        for index, row in enumerate(metadata):
            filename = data_utils.extract_audio_filepath_from_sample(row)
            expected.append({"audio_filepath": filename or f"sample_{index}",
                             "text": row["original_text"],
                             **{key: row[key] for key in keys if key in row}})
        with (root / "EXPECTED.jsonl").open("w") as f:
            for row in expected:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        pinned_expected = plan.get("reference_expected_shas", {}).get(spec["name"])
        if pinned_expected and sha(root / "EXPECTED.jsonl") != pinned_expected:
            raise ValueError("Prepared source IDs/references differ from accepted offline data")
        dump(root / "SOURCE-COVERAGE.json", {"source": spec, "raw_rows": len(dataset),
             "prepared_rows": len(prepared), "official_filter_removed": len(dataset) - len(prepared),
             "expected_sha256": sha(root / "EXPECTED.jsonl"), "dataset_pins": pins,
             "prepared_fingerprint": prepared._fingerprint})
        return prepared

    def write(*args, **kwargs):
        path = Path(original_write(*args, **kwargs)).resolve()
        receipt = validate_manifest(expected, json_rows(path))
        receipt.update({"manifest": str(path), "manifest_sha256": sha(path),
                        "expected_sha256": sha(root / "EXPECTED.jsonl"), "at": stamp()})
        dump(root / "COVERAGE-VERIFIED.json", receipt)
        return str(path)

    data_utils.prepare_data = prepare
    data_utils.write_manifest = write
    argv = ["--revision", plan["model_revision"], "--mode", plan["mode"], "--provider", plan["provider"], "--batch_size", str(plan["batch_size"]),
            "--batch_policy", plan["batch_policy"], "--num_threads", "1", "--warmup_batches", "1", "--max_eval_samples", "-1",
            "--dataset_path", spec["repo"], "--dataset", spec["config"],
            "--split", "test", "--output_dir", str(root / "outputs")]
    if spec.get("revision"):
        argv.extend(["--dataset_revision", spec["revision"]])
    dump(root / "ACTUAL-ARGS.json", argv)
    rc = runner.main(argv)
    metadata_files = list((root / "outputs").glob("*/results/*.metadata.json"))
    if rc or len(metadata_files) != 1:
        raise RuntimeError(f"Invalid runner completion: rc={rc}, metadata={len(metadata_files)}")
    metadata = json.loads(metadata_files[0].read_text())
    coverage = json.loads((root / "COVERAGE-VERIFIED.json").read_text())
    if metadata["partial_smoke"] or metadata["scored_rows"] != coverage["validated_rows"]:
        raise RuntimeError("Runner output is partial or coverage disagrees")
    if metadata["mode"] != plan["mode"] or metadata["batch_size"] != plan["batch_size"] or metadata["batch_policy"] != plan["batch_policy"]:
        raise RuntimeError("Effective inference parameters differ")
    if (metadata["semantics"] != "Cached C48/L192 OnlineRecognizer,0.96s chunks"
            or metadata["encoder_metadata"].get("T") != "109"
            or metadata["encoder_metadata"].get("decode_chunk_len") != "96"
            or metadata["chunk_seconds"] != 0.96 or metadata["tail_padding_seconds"] != 1.5
            or metadata["asset_sha256"]["encoder.onnx"] != "24b57b5afa0eed26e5514aecf4ad6c8804b06cd4e62b9c7d3b1ccf3102a2fec5"):
        raise RuntimeError("Actual graph/streaming chunk/tail differs from approved cached model")
    if native_batches:
        raise RuntimeError("Native decode observations were not closed by outer batch observer")
    batch_path = metadata_files[0].parent.parent / "BATCHES.jsonl"
    # Written after timed inference: observations do not add disk I/O to RTFx.
    with batch_path.open("x") as f:
        for batch in observed_batches:
            f.write(json.dumps(batch) + "\n")
    batches = [b for b in observed_batches if not b["warmup"]]
    if not batches or sum(b["actual_batch"] for b in batches) != coverage["validated_rows"]:
        raise RuntimeError("Actual streaming batch ledger does not cover all source rows")
    if sum(b["warmup"] for b in observed_batches) != 1:
        raise RuntimeError("Expected exactly the unchanged one synthetic warmup batch")
    if any(b["mode"] != "streaming" or b["policy"] != "fixed"
           or b["requested_batch"] != plan["batch_size"]
           or not 0 < b["actual_batch"] <= plan["batch_size"]
           or not 0 < b["native_max_ready_batch"] <= b["actual_batch"]
           or b["graph_time_frames"] != 109 or b["chunk_samples"] != 15360
           for b in observed_batches):
        raise RuntimeError("Streaming batch/chunk observations violate the requested configuration")
    dump(root / "BATCH-VERIFIED.json", {"path": str(batch_path), "sha256": sha(batch_path),
         "total_rows": coverage["validated_rows"], "groups": len(batches),
         "min_batch": min(b["actual_batch"] for b in batches),
         "max_batch": max(b["actual_batch"] for b in batches),
         "native_max_ready_batch": max(b["native_max_ready_batch"] for b in batches),
         "native_decode_calls": sum(b["native_decode_calls"] for b in batches),
         "warmup_groups": 1, "timing_io": "ledger persisted only after runner.main/timed inference",
         "policy": "fixed", "mode": "streaming", "chunk_seconds": 0.96,
         "fixed_encoder_frames": 109, "memory_backoffs": None})
    dump(root / "ACCEPTED.json", {"at": stamp(), "dataset": spec["name"],
         "batch_ledger": json.loads((root / "BATCH-VERIFIED.json").read_text()),
         "metadata_path": str(metadata_files[0]), "metadata_sha256": sha(metadata_files[0]),
         "manifest": coverage["manifest"], "manifest_sha256": coverage["manifest_sha256"],
         "coverage": coverage, "score": metadata["score"],
         "source_coverage": json.loads((root / "SOURCE-COVERAGE.json").read_text())})


def parent(plan):
    job = os.environ.get("HF_JOB_ID", stamp().replace(":", "-"))
    root = Path("/results") / plan["result_prefix"] / job.replace("/", "-") / plan["mode"]
    root.mkdir(parents=True, exist_ok=False)
    dump(root / "PLAN.json", plan)
    dump(root / "WORKER.json", {"sha256": sha(Path(__file__)), "pid": os.getpid(), "at": stamp()})
    Path(root / "full_eval.py").write_bytes(Path(__file__).read_bytes())
    started = time.monotonic()
    state = {"stage": "running", "job_id": job, "root": str(root), "completed": [], "failed": [],
             "current": None, "last_progress": None}
    stop = threading.Event()

    def heartbeat():
        while not stop.is_set():
            snapshot = {**state, "updated_at": stamp(), "elapsed_seconds": time.monotonic() - started}
            try:
                gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                snapshot["gpu"] = gpu.stdout.strip()
            except Exception as exc:
                snapshot["gpu_observation_error"] = type(exc).__name__
            dump(root / "STATUS.json", snapshot)
            stop.wait(20)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        for spec in plan["datasets"]:
            state.update(current=spec["name"], last_progress=None)
            component = root / spec["name"] / "run"
            component.mkdir(parents=True, exist_ok=False)
            print(json.dumps({"event": "DATASET_START", "dataset": spec["name"], "at": stamp()}), flush=True)
            command = [sys.executable, "-u", __file__, "--plan", str(root / "PLAN.json"),
                       "--child", spec["name"], "--output", str(component)]
            with (component / "RUN.log").open("w") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                dump(component / "PROCESS.json", {"pid": process.pid, "command": command, "at": stamp()})
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if "PROGRESS " in line or "COMPLETE_SPLIT" in line:
                        state["last_progress"] = line.strip()[-500:]
                        print(spec["name"], line.strip(), flush=True)
                rc = process.wait()
            if rc == 0 and (component / "ACCEPTED.json").is_file():
                state["completed"].append(spec["name"])
                print(json.dumps({"event": "DATASET_ACCEPTED", **json.loads((component / "ACCEPTED.json").read_text())}), flush=True)
            else:
                state["failed"].append(spec["name"])
                dump(component / "ERROR.json", {"returncode": rc, "at": stamp(), "parameters_changed": False})
                print(json.dumps({"event": "DATASET_ERROR", "dataset": spec["name"], "returncode": rc}), flush=True)
        state.update(stage="asr_complete" if not state["failed"] else "needs_recovery", current=None)
    finally:
        stop.set()
        thread.join(timeout=12)
        dump(root / "FINAL.json", {**state, "finished_at": stamp(), "elapsed_seconds": time.monotonic() - started,
                                  "ctem_status": "not launched in this Job"})
    return bool(state["failed"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--child")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    if args.child:
        spec = next(d for d in plan["datasets"] if d["name"] == args.child)
        try:
            child(spec, plan, args.output)
        except Exception:
            dump(args.output / "EXCEPTION.json", {"traceback": traceback.format_exc(), "at": stamp()})
            raise
        return 0
    return parent(plan)


if __name__ == "__main__":
    raise SystemExit(main())
