"""Print a local RTFx breakdown for one saved ASR manifest, without rerunning inference."""

import argparse
import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


@dataclass
class Bucket:
    rows: int = 0
    durations: int = 0
    timed: int = 0
    audio: float = 0.0
    elapsed: float = 0.0

    def add(self, duration, time):
        self.rows += 1
        if positive(duration):
            self.durations += 1
            self.audio += duration
            if positive(time):
                self.timed += 1
                self.elapsed += time

    def report(self, label):
        audio = f"{self.audio:.2f}" if self.durations == self.rows else "-"
        rtfx = f"{self.audio / self.elapsed:.2f}" if self.timed == self.rows else "-"
        print(f"| {label} | {self.rows} | {self.timed} | {audio} | {rtfx} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL written by run_eval.py")
    parser.add_argument(
        "--bounds", type=float, nargs="+", default=[5, 15, 30],
        help="Inclusive upper bounds in seconds (default 5 15 30)",
    )
    args = parser.parse_args()
    bounds = args.bounds
    if not all(positive(hi) and lo < hi for lo, hi in zip([0] + bounds, bounds)):
        parser.error("Bounds must be finite, positive and strictly increasing.")

    labels = [f"({lo:g}, {hi:g}]" for lo, hi in zip([0] + bounds, bounds)]
    labels.extend([f"> {bounds[-1]:g}", "Unknown"])
    buckets = [Bucket() for _ in labels]
    total = Bucket()
    with args.manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                parser.error(f"Invalid JSON on line {line_number}: {exc.msg}")
            if not isinstance(row, dict):
                parser.error(f"Expected a JSON object on line {line_number}")
            duration, time = row.get("duration"), row.get("time")
            index = bisect_left(bounds, duration) if positive(duration) else -1
            buckets[index].add(duration, time)
            total.add(duration, time)

    if not total.rows:
        parser.error("The manifest is empty.")
    print("| Segment (s) | Rows | Timed | Audio (s) | RTFx |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for label, bucket in zip(labels, buckets):
        if bucket.rows:
            bucket.report(label)
    total.report("All")
    print("\nUses recorded times. Batch-shared times do not measure individual clip latency.")


if __name__ == "__main__":
    main()
