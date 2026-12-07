"""Download exact official scoring sources; no Jobs or inference."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.package / "protocol.json").read_text())
    revision = protocol["official_code_revision"]
    for name, expected in protocol["official_files"].items():
        destination = args.output / name
        if destination.exists():
            data = destination.read_bytes()
        else:
            with urlopen(f"https://raw.githubusercontent.com/huggingface/open_asr_leaderboard/{revision}/{name}", timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"Pinned upstream source differs: {name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    print(f"Verified {len(protocol['official_files'])} official files at {revision}")


if __name__ == "__main__":
    main()
