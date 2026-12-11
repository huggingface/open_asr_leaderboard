"""Observe a saved HF Job with bounded retries, without submitting any Job."""
import argparse
import json
from pathlib import Path
import sys
import time


def transient_error(exc):
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    if code is not None:
        return code in (408, 429) or 500 <= code <= 599
    import httpx
    import requests
    return isinstance(exc, (ConnectionError, TimeoutError, OSError,
                            httpx.TransportError, requests.exceptions.RequestException))


def wait_for_job(api, receipt, receipt_path, resume_command, *, max_errors=30,
                 poll_interval=20, sleep=time.sleep):
    if max_errors < 1 or poll_interval < 0:
        raise ValueError("Expected a positive retry limit and nonnegative polling interval")
    recovery = (f"Receipt: {Path(receipt_path).resolve()}; "
                f"Job: {receipt['namespace']}/{receipt['id']}; "
                f"Resume observation: {resume_command}. No replacement Job was submitted.")
    errors = 0
    while True:
        try:
            job = api.inspect_job(job_id=receipt["id"], namespace=receipt["namespace"])
        except Exception as exc:
            errors += 1
            if not transient_error(exc) or errors >= max_errors:
                raise RuntimeError(f"Job observation failed ({type(exc).__name__}). {recovery}") from exc
            print(f"Transient Job status error; retry {errors}/{max_errors}", file=sys.stderr, flush=True)
            sleep(poll_interval)
            continue
        errors = 0
        stage = getattr(getattr(job, "status", None), "stage", None)
        print(f"Job {receipt['id']}: {stage}", flush=True)
        if stage == "COMPLETED":
            return job
        if stage in {"ERROR", "CANCELED", "DELETED"}:
            raise RuntimeError(f"Saved Job ended as {stage}. {recovery}")
        sleep(poll_interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--resume-command", required=True)
    args = parser.parse_args()
    from huggingface_hub import HfApi
    wait_for_job(HfApi(), json.loads(args.receipt.read_text()), args.receipt, args.resume_command)


if __name__ == "__main__":
    main()
