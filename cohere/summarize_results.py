"""Print the leaderboard-style summary blocks from a results directory.

Public family WER/RTFx and all other family summaries use the official
``normalizer.eval_utils.score_results`` implementation. VoiceCodeBench's WER
is scored separately using the official VoiceCodeBench rule that excludes
empty normalized references; CTEM is shown separately and is never averaged
with WER.

Usage::

    PYTHONPATH=. python cohere/summarize_results.py <results-root>
"""

import json
import sys
import tempfile
from pathlib import Path

from normalizer import data_utils
from normalizer.eval_utils import read_manifest, score_manifest, score_results

VCB_SUFFIX = "DATASET_besimple-ai-voice-code-bench_default_test.jsonl"


def score_public_family(results_dir: Path) -> None:
    """Exclude VoiceCodeBench from the family scorer; report its WER/CTEM below."""
    manifests = list(results_dir.glob(f"*{VCB_SUFFIX}"))
    if not manifests:
        score_results(
            str(results_dir), language="en", families=["public"], summary_format="markdown"
        )
        return

    with tempfile.TemporaryDirectory(prefix="oasr-public-", dir=results_dir.parent) as temp_dir:
        temp_results = Path(temp_dir)
        for path in results_dir.iterdir():
            if path.is_file() and not path.name.endswith(VCB_SUFFIX):
                (temp_results / path.name).symlink_to(path.resolve())
        score_results(
            str(temp_results), language="en", families=["public"], summary_format="markdown"
        )


def print_voice_code_bench(results_dir: Path) -> None:
    for manifest_path in sorted(results_dir.glob(f"*{VCB_SUFFIX}")):
        manifest = read_manifest(str(manifest_path))
        wer_rows = [
            row for row in manifest
            if data_utils.is_target_text_in_range(data_utils.normalizer(row["text"]))
        ]
        wer = score_manifest(wer_rows)
        ctem_path = manifest_path.with_suffix(".ctem.json")
        if ctem_path.is_file():
            ctem = json.loads(ctem_path.read_text(encoding="utf-8"))
            metric = (
                f"CTEM {ctem['ctem_percent']:.2f}% "
                f"({ctem['correct_entities']}/{ctem['total_entities']})"
            )
        else:
            metric = "CTEM pending"
        print(
            f"VoiceCodeBench: WER {wer['wer']:.2f}% / RTFx {wer['rtfx']:.2f}; {metric} "
            f"({len(manifest)} recordings, {len(wer_rows)} WER-scored)"
        )


def main() -> None:
    root = Path(sys.argv[1]).resolve()
    if not root.is_dir():
        raise SystemExit(f"Not a results directory: {root}")
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        results_dir = model_dir / "results"
        if not results_dir.is_dir():
            print(f"== {model_dir.name}: no results/ directory, skipping ==")
            continue
        print(f"\n## {model_dir.name}\n")
        scored = False
        for family, language, multilingual in (
            ("public", "en", False),
            ("longform", "en", False),
            *[(f"ml_{code}", code, True) for code in ("de", "fr", "it", "es", "pt", "nl", "zh", "ko", "pl")],
        ):
            try:
                if family == "public":
                    score_public_family(results_dir)
                else:
                    score_results(
                        str(results_dir),
                        multilingual=multilingual,
                        language=language,
                        families=[family],
                        summary_format="markdown",
                    )
                scored = True
            except ValueError as error:
                message = str(error)
                if "No result files found" in message and "matching families" in message:
                    continue
                print(f"  family {family}: {error}")
        print_voice_code_bench(results_dir)
        if not scored:
            print("  (no family scored; expected at least one of longform/public/ml_*)")


if __name__ == "__main__":
    main()
