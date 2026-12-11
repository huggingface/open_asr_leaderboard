"""Launch a selected VoxNexus evaluation configuration; --dry-run checks the payload locally."""
import argparse
import base64
from collections import Counter
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import uuid

from job_status import wait_for_job

HERE = Path(__file__).resolve().parent
EXPECTED_GROUPS = {
    "public7": {"ami_cleaned", "earnings22_cleaned_aa_chunked", "gigaspeech_cleaned",
                "spgispeech", "urgent2024", "urgent2024_clean", "monsoon_en_in"},
    "long_and_vox": {"voice_code_bench", "voxpopuli_cleaned_aa"},
}


def validate_protocol(protocol):
    mode = protocol["mode"]
    policy = {"offline": "length_safe", "streaming": "fixed"}.get(mode)
    if (policy is None or protocol["modes"] != [mode] or
            protocol["batch_size"] != 256 or protocol["batch_policy"] != policy):
        raise ValueError("Expected the selected offline or streaming batch256 protocol")
    groups = protocol["groups"]
    if Counter(x["name"] for x in groups) != Counter(EXPECTED_GROUPS.keys()):
        raise ValueError("Expected each of public7 and long_and_vox exactly once")
    names = []
    for group in groups:
        datasets = group["datasets"]
        if Counter(x["name"] for x in datasets) != Counter(EXPECTED_GROUPS[group["name"]]):
            raise ValueError(f"Incomplete/duplicate dataset group: {group['name']}")
        if any(d["split"] != "test" or d["raw_rows"] < 1 for d in datasets):
            raise ValueError("Expected complete test splits")
        names.extend(d["name"] for d in datasets)
    if len(names) != 9 or len(set(names)) != 9:
        raise ValueError("Dataset groups must be disjoint and cover exactly nine datasets")


def image_identity(image):
    if not image:
        return {"reference": None, "digest": None, "immutable": False}
    if "://" in image or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*(?:@sha256:[0-9a-f]{64})?", image):
        raise ValueError("Expected an OCI image or hf.co/spaces/owner/name, optionally @sha256:<64 lowercase hex>")
    digest = image.split("@", 1)[1] if "@" in image else None
    return {"reference": image, "digest": digest, "immutable": digest is not None}


def make_command(package=None):
    package = Path(package or HERE).resolve()
    protocol = json.loads((package / "protocol.json").read_text())
    validate_protocol(protocol)
    if hashlib.sha256((HERE / "Dockerfile").read_bytes()).hexdigest() != protocol["image"]["dockerfile_sha256"]:
        raise ValueError("Dockerfile differs from the packaged protocol")
    files = [(HERE / "cloud_run.py", "cloud_run.py"), (package / "protocol.json", "protocol.json")]
    for group in protocol["groups"]:
        for filename, key in [("run_eval.py", "runner_sha256"),
                              ("batch_geometry.py", "batch_geometry_sha256"),
                              ("worker.py", "worker_sha256")]:
            relative = Path("runtime") / group["name"] / filename
            path = package / relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != group[key]:
                raise ValueError(f"Pinned source differs: {relative}")
            files.append((path, relative.as_posix()))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path, name in files:
            data = path.read_bytes()
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(data), 0o644
            archive.addfile(entry, io.BytesIO(data))
    payload = base64.b64encode(gzip.compress(buffer.getvalue(), mtime=0)).decode()
    bootstrap = ("import base64,io,tarfile,pathlib,os,sys;"
                 "p=pathlib.Path('/tmp/voxnexus-submission');p.mkdir(exist_ok=False);"
                 f"tarfile.open(fileobj=io.BytesIO(base64.b64decode({payload!r}))).extractall(p);"
                 "os.execv(sys.executable,[sys.executable,'-u',str(p/'cloud_run.py')])")
    if len(bootstrap.encode()) >= 120000:
        raise ValueError("Job command exceeds the safe Linux argument limit")
    return protocol, bootstrap


def online_check(api, protocol, bucket):
    if len(bucket.split("/")) != 2 or not all(bucket.split("/")):
        raise ValueError("Set RESULTS_BUCKET to an existing writable owner/bucket")
    api.whoami()
    api.bucket_info(bucket)
    api.model_info(protocol["model"], revision=protocol["model_revision"])
    # Registry pull/build validity and actual bucket write permission are checked by
    # the execution platform; this read-only check does not claim to verify them.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=HERE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-online", action="store_true", help="With --dry-run, also read Hub identity/model/bucket metadata")
    parser.add_argument("--image", default=os.environ.get("VOXNEXUS_IMAGE"))
    parser.add_argument("--output-dir", type=Path, default=Path("voxnexus-results"))
    args = parser.parse_args()
    if args.check_online and not args.dry_run:
        parser.error("--check-online is a read-only addition to --dry-run")
    package = args.package.resolve()
    protocol, bootstrap = make_command(package)
    image = image_identity(args.image)
    if args.dry_run:
        if args.check_online:
            from huggingface_hub import HfApi
            online_check(HfApi(), protocol, os.environ.get("RESULTS_BUCKET", ""))
        print(json.dumps({"dry_run": True, "jobs_submitted": 0,
                          "validation": "offline_payload_and_online_metadata" if args.check_online else "offline_payload_only",
                          "environment_checked": False, "registry_pull_checked": False,
                          "mode": protocol["mode"], "command_bytes": len(bootstrap.encode()),
                          "batch_upper_bound": 256, "image": image,
                          "dockerfile_sha256": protocol["image"]["dockerfile_sha256"],
                          "groups": {x["name"]: [y["name"] for y in x["datasets"]]
                                     for x in protocol["groups"]}}, indent=2))
        return
    if not args.image:
        parser.error("Pass --image or set VOXNEXUS_IMAGE; use an immutable @sha256 digest for reproducible runs")
    if not image["immutable"]:
        print("Image reference is mutable; this run will record no immutable image digest", flush=True)
    hf = shutil.which("hf")
    if not hf:
        parser.error("Install huggingface_hub so that hf is on PATH")
    from huggingface_hub import HfApi, get_token
    import httpx
    token = get_token()
    if not token:
        parser.error("Set HF_TOKEN or run hf auth login")
    api = HfApi()
    bucket = os.environ.get("RESULTS_BUCKET", "")
    if len(bucket.split("/")) != 2 or not all(bucket.split("/")):
        parser.error("Set RESULTS_BUCKET to an existing writable owner/bucket")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record_path = args.output_dir / "asr-job.json"
    fingerprint = hashlib.sha256(bootstrap.encode()).hexdigest()
    protocol_sha = hashlib.sha256((package / "protocol.json").read_bytes()).hexdigest()
    if record_path.exists():
        receipt = json.loads(record_path.read_text())
        if (receipt["bucket"] != bucket or receipt["bootstrap_sha256"] != fingerprint or
                receipt["protocol_sha256"] != protocol_sha or receipt["image"] != image):
            raise RuntimeError("Existing run uses different inputs; preserve its receipt and choose a new directory")
    else:
        online_check(api, protocol, bucket)
        namespace = os.environ.get("ORG_NAME") or api.whoami()["name"]
        prefix = "voxnexus-" + protocol["mode"] + "-reproduction/" + uuid.uuid4().hex
        command = [hf, "jobs", "run", "--namespace", namespace, "--flavor", "h200",
                   "--timeout", os.environ.get("ASR_TIMEOUT", "8h"), "--detach", "--format", "json",
                   "--secrets", "HF_TOKEN", "--env", "RUN_PREFIX=" + prefix,
                   "--volume", f"hf://buckets/{bucket}:/results", args.image,
                   "--", "python3", "-u", "-c", bootstrap]
        # A durable intent closes the submit/receipt crash window: an uncertain
        # response must be reconciled by the operator, never automatically retried.
        intent = args.output_dir / "asr-submit-intent.json"
        if intent.exists():
            raise RuntimeError(f"Submission receipt missing but {intent} exists; inspect hf jobs ls --namespace {namespace} and reconcile its Job ID before retrying")
        with intent.open("x") as f:
            json.dump({"namespace": namespace, "prefix": prefix, "image": image}, f)
        try:
            result = subprocess.run(command, env=dict(os.environ, HF_TOKEN=token),
                                    capture_output=True, text=True, check=True)
            records = []
            for line in result.stdout.splitlines():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            if len(records) != 1 or "id" not in records[0]:
                raise RuntimeError("Unexpected submission response")
        except Exception as exc:
            raise RuntimeError(f"Submission outcome uncertain; inspect hf jobs ls --namespace {namespace} and {intent}. Do not resubmit until reconciled.") from exc
        receipt = {"id": records[0]["id"], "namespace": namespace, "bucket": bucket,
                   "prefix": prefix, "bootstrap_sha256": fingerprint,
                   "protocol_sha256": protocol_sha, "image": image,
                   "dockerfile_sha256": protocol["image"]["dockerfile_sha256"]}
        temporary = record_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(record_path)
    resume = shlex.join(["python3", str(HERE / "submit_hf.py"), "--package", str(package), "--image", args.image,
                         "--output-dir", str(args.output_dir.resolve())])
    wait_for_job(api, receipt, record_path, resume)
    indexes = [x.path for x in api.list_bucket_tree(bucket, prefix=receipt["prefix"], recursive=True)
               if x.path.endswith("/RUN-SUMMARY.json")]
    if len(indexes) != 1:
        raise RuntimeError(f"Missing/ambiguous complete-run index; preserve {record_path}; resume with {resume}")
    response = httpx.get(f"https://huggingface.co/buckets/{bucket}/resolve/{indexes[0]}",
                         headers={"Authorization": "Bearer " + token}, follow_redirects=True, timeout=60)
    response.raise_for_status()
    index = response.json()
    expected = set().union(*EXPECTED_GROUPS.values())
    if (not index["complete"] or Counter(x["dataset"] for x in index["datasets"]) != Counter(expected)
            or index["model_revision"] != protocol["model_revision"]):
        raise RuntimeError("Unexpected accepted run")
    index["image"] = image
    index["dockerfile_sha256"] = protocol["image"]["dockerfile_sha256"]
    (args.output_dir / "RUN-SUMMARY.json").write_text(json.dumps(index, indent=2) + "\n")
    (args.output_dir / "vcb-manifest.txt").write_text(index["vcb_manifest"] + "\n")


if __name__ == "__main__":
    main()
