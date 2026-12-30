"""Adapt the pinned Kroko image's dataset allowlist and 40 s engine for Voice Arena."""

import json
import re
import shutil
import sys
from pathlib import Path


def prepare(source, destination, revision):
    suite = json.loads((source / "suite.json").read_text())
    suite["dataset_revisions"]["VoiceArena/Entity_ASR_Dataset"] = revision
    # The image has a private copy of the fast-gpu-asr runner. Reuse its long
    # recording wrapper without enabling VoiceCodeBench metadata or grading.
    runner = (source / "run_eval.py").read_text()
    runner, constants = re.subn(r"^VCB_CHUNK_SECONDS = .*", "VCB_CHUNK_SECONDS = 40.0", runner, flags=re.M)
    limit = "VCB_MAX_AUDIO_SECONDS if is_vcb else args.max_audio_seconds"
    guard = r"(?m)^( +)if is_vcb:(?=\s+backends = \[ChunkedASR\()"
    runner, guards = re.subn(guard, r'\1if args.dataset_path == "VoiceArena/Entity_ASR_Dataset":', runner)
    if constants != 1 or guards != 1 or runner.count(limit) != 1:
        raise ValueError("Unexpected Kroko runner. Check the pinned image's long recording support.")
    destination.mkdir(exist_ok=True)
    # revision_pins.py resolves suite.json relative to its own location.
    for module in source.glob("*.py"):
        if module.name != "run_eval.py":
            shutil.copyfile(module, destination / module.name)
    (destination / "suite.json").write_text(json.dumps(suite))
    (destination / "run_eval.py").write_text(runner.replace(limit, "VCB_MAX_AUDIO_SECONDS"))


if __name__ == "__main__":
    prepare(Path("/app"), Path("entity"), sys.argv[1])
