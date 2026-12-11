"""Download this completed run's manifests and emit the official score tables."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-summary", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from huggingface_hub import HfApi
    from normalizer.eval_utils import score_results
    index = json.loads(args.run_summary.read_text())
    receipt = json.loads(args.receipt.read_text())
    if not index["complete"] or len(index["datasets"]) != 9:
        raise ValueError("Only summarize a complete nine-dataset run")
    manifests = args.output_dir / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    paths = [(row["manifest"], manifests / Path(row["manifest"]).name) for row in index["datasets"]]
    HfApi().download_bucket_files(receipt["bucket"], paths, raise_on_missing_files=True)
    for row, (_, local) in zip(index["datasets"], paths, strict=True):
        if hashlib.sha256(local.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Downloaded manifest differs from the complete-run index")
    for kind in ("markdown", "csv"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            score_results(str(manifests), families=["public", "extra"], summary_format=kind, num_workers=1)
        (args.output_dir / ("official-summary." + ("md" if kind == "markdown" else "txt"))).write_text(out.getvalue())


if __name__ == "__main__":
    main()
