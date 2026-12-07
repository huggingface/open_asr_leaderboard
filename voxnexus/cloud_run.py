"""Run the selected offline or streaming evaluation workers."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
APP = Path("/app")
RESULTS = Path("/results")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    if os.environ.get("NVIDIA_TF32_OVERRIDE"):
        raise RuntimeError("Use the evaluated default CUDA math configuration")
    if (APP / "normalizer-commit.txt").read_text().strip() != protocol["official_code_revision"]:
        raise RuntimeError("The image's official normalizer revision differs")
    for name, expected in protocol["official_files"].items():
        if name.startswith("normalizer/") and digest(APP / name) != expected:
            raise RuntimeError(f"Official source differs: {name}")
    prefix = os.environ["RUN_PREFIX"]
    job = os.environ["HF_JOB_ID"].replace("/", "-")
    index_path = RESULTS / prefix / job / "RUN-SUMMARY.json"
    index_path.parent.mkdir(parents=True, exist_ok=False)
    records = []
    for group in protocol["groups"]:
        src = HERE / "runtime" / group["name"]
        for filename, key in [("run_eval.py", "runner_sha256"),
                              ("batch_geometry.py", "batch_geometry_sha256"),
                              ("worker.py", "worker_sha256")]:
            if digest(src / filename) != group[key]:
                raise RuntimeError(f"Submission source differs: {group['name']}/{filename}")
        for filename in ["run_eval.py", "batch_geometry.py"]:
            shutil.copyfile(src / filename, APP / filename)
        # Clear imported modules before switching runtime groups.
        pycache = (APP / "__pycache__")
        if pycache.is_dir():
            for filename in ["run_eval", "batch_geometry"]:
                for cached in pycache.glob(filename + ".*.pyc"):
                    cached.unlink()
        plan = {k: protocol[k] for k in ["model_revision", "dataset_pins", "dataset_aliases",
                                        "batch_size", "batch_policy", "mode", "modes", "provider"]}
        if "reference_expected_shas" in protocol:
            plan["reference_expected_shas"] = protocol["reference_expected_shas"]
        plan.update(datasets=group["datasets"], batch_geometry_sha256=group["batch_geometry_sha256"],
                    result_prefix=prefix + "/" + group["name"])
        path = index_path.parent / (group["name"] + "-plan.json")
        path.write_text(json.dumps(plan))
        subprocess.run([sys.executable, "-u", str(src / "worker.py"), "--plan", str(path)], check=True)
        group_root = RESULTS / plan["result_prefix"] / job / protocol["mode"]
        final = json.loads((group_root / "FINAL.json").read_text())
        if final["failed"] or set(final["completed"]) != {x["name"] for x in group["datasets"]}:
            raise RuntimeError("Partial/failed ASR must never proceed to CTEM")
        for spec in group["datasets"]:
            accepted = json.loads((group_root / spec["name"] / "run/ACCEPTED.json").read_text())
            manifest = Path(accepted["manifest"])
            if digest(manifest) != accepted["manifest_sha256"]:
                raise RuntimeError("Accepted manifest changed")
            records.append({"dataset": spec["name"], "score": accepted["score"],
                            "manifest": manifest.relative_to(RESULTS).as_posix(),
                            "sha256": accepted["manifest_sha256"],
                            "rows": accepted["coverage"]["validated_rows"]})
    if len(records) != 9 or sum(x["rows"] for x in records) != 71184:
        raise RuntimeError("Unexpected full public coverage")
    index = {"model": protocol["model"], "model_revision": protocol["model_revision"],
             "mode": protocol["mode"], "complete": True, "datasets": records,
             "vcb_manifest": next(x["manifest"] for x in records if x["dataset"] == "voice_code_bench")}
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    print("RUN_INDEX=" + index_path.relative_to(RESULTS).as_posix(), flush=True)


if __name__ == "__main__":
    main()
