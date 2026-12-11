"""Validate both Python commands and the official helpers before paid work."""
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

REQUIRED = ("huggingface_hub", "httpx", "requests", "datasets", "num2words",
            "kaldialign", "regex", "tqdm", "jsonschema")


def main():
    if sys.version_info < (3, 12):
        raise SystemExit("Use Python 3.12+ and activate the environment containing both python and python3")
    expected = None
    probe = ("import sys,json,importlib;"
             f"[importlib.import_module(x) for x in {REQUIRED!r}];"
             "print(json.dumps({'prefix':sys.prefix,'version':list(sys.version_info[:3]),"
             "'executable':sys.executable}))")
    for command in ("python3", "python"):
        binary = shutil.which(command)
        if not binary:
            raise SystemExit(f"Missing {command}; activate the Python 3.12+ environment")
        result = subprocess.run([binary, "-c", probe], capture_output=True, text=True)
        if result.returncode:
            raise SystemExit(f"{command} lacks required helper dependencies; install voxnexus/requirements.txt in that environment")
        info = json.loads(result.stdout)
        identity = (str(Path(info["prefix"]).resolve()), tuple(info["version"]))
        if info["version"] < [3, 12, 0] or (expected is not None and identity != expected):
            raise SystemExit("python and python3 must select the same Python 3.12+ environment and version")
        expected = identity
    if not shutil.which("hf"):
        raise SystemExit("Install huggingface_hub so that hf is on PATH")
    # This is the import path used by the downloaded official summary helper.
    if len(sys.argv) > 1:
        sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
        importlib.import_module("normalizer.data_utils")
        importlib.import_module("normalizer.voice_code_bench_judge")
    print("Python commands and official helper dependencies verified; no Jobs created")


if __name__ == "__main__":
    main()
