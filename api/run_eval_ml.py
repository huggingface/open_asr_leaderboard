import argparse
import json
from typing import Optional
import datasets
from datasets import Audio
import soundfile as sf
from kaldialign import batch_error_rate
import tempfile
import time
import os
import requests
import itertools
from tqdm import tqdm
from dotenv import load_dotenv
from normalizer import data_utils
from normalizer.fleurs import reference_column
from normalizer.eval_utils import CER_LANGUAGES, OIWER_LANGUAGES, normalize_compound_pairs, print_ml_cer, score_oiwer
import concurrent.futures
from providers import get_provider, PermanentError

load_dotenv()


def fetch_audio_urls(dataset_path, config_name, split, batch_size=100, max_retries=20):
    API_URL = "https://datasets-server.huggingface.co/rows"

    # Single-config repos have no config name locally, but the datasets-server
    # still addresses them as "default".
    config_name = config_name or "default"

    size_url = f"https://datasets-server.huggingface.co/size?dataset={dataset_path}&config={config_name}&split={split}"
    size_response = requests.get(size_url).json()
    total_rows = size_response["size"]["config"]["num_rows"]
    for offset in tqdm(range(0, total_rows, batch_size), desc="Fetching audio URLs"):
        params = {
            "dataset": dataset_path,
            "config": config_name,
            "split": split,
            "offset": offset,
            "length": min(batch_size, total_rows - offset),
        }

        retries = 0
        while retries <= max_retries:
            try:
                headers = {}
                if os.environ.get("HF_TOKEN") is not None:
                    headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
                else:
                    print("HF_TOKEN not set, might experience rate-limiting.")
                response = requests.get(API_URL, params=params)
                response.raise_for_status()
                data = response.json()
                yield from data["rows"]
                break
            except (requests.exceptions.RequestException, ValueError) as e:
                retries += 1
                print(
                    f"Error fetching data: {e}, retrying ({retries}/{max_retries})..."
                )
                time.sleep(10)
                if retries >= max_retries:
                    raise Exception("Max retries exceeded while fetching data.")


def transcribe_with_retry(
    model_name: str,
    audio_file_path: Optional[str],
    sample: dict,
    max_retries=10,
    use_url=False,
    language="en",
    prompt=None,
):
    provider, variant = get_provider(model_name)
    kwargs = dict(use_url=use_url, language=language)
    if prompt is not None:
        kwargs["prompt"] = prompt
    retries = 0
    while retries <= max_retries:
        try:
            return provider.transcribe(variant, audio_file_path, sample, **kwargs)
        except PermanentError:
            raise
        except Exception as e:
            retries += 1
            if retries > max_retries:
                raise e

            if not use_url:
                sf.write(
                    audio_file_path,
                    sample["audio"]["array"],
                    sample["audio"]["sampling_rate"],
                    format="WAV",
                )
            delay = 1
            print(
                f"API Error: {str(e)}. Retrying in {delay}s... (Attempt {retries}/{max_retries})"
            )
            time.sleep(delay)


def transcribe_dataset(
    dataset_path,
    config_name,
    split,
    model_name,
    language,
    use_url=False,
    max_samples=None,
    max_workers=4,
    prompt=None,
    dataset_revision=None,
):
    # Chunked sets (e.g. the "chunked" config of BrunoHays/eslo-telephony-fr): each chunk
    # carries its parent's transcript, chunk predictions are joined per parent before scoring.
    is_chunked = data_utils.is_chunked_dataset(dataset_path, config_name)
    if is_chunked and use_url:
        raise ValueError("Chunked datasets cannot be read with --use_url.")
    metadata_keys = data_utils.CHUNK_METADATA_KEYS if is_chunked else []

    if use_url:
        audio_rows = fetch_audio_urls(dataset_path, config_name, split)
        if max_samples:
            audio_rows = itertools.islice(audio_rows, max_samples)
        ds = audio_rows
    else:
        # config_name is None/"" for single-config repos (e.g. HF_Hindi_Private_Set)
        if is_chunked:
            ds = data_utils.load_chunked_data(
                argparse.Namespace(dataset_path=dataset_path, split=split, dataset_revision=dataset_revision,
                                   max_eval_samples=max_samples), config_name
            )
        else:
            ds = datasets.load_dataset(dataset_path, config_name or None, split=split, streaming=False, revision=dataset_revision)
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

    results = {
        "references": [],
        "predictions": [],
        "audio_length_s": [],
        "transcription_time_s": [],
        **{key: [] for key in metadata_keys},
    }

    print(f"Transcribing with model: {model_name}, language: {language}, config: {config_name}")

    def get_reference(row):
        """Reference text, or the JSON-encoded lattice when the dataset has one.

        Lattice datasets (e.g. hf-audio/HF_Hindi_Private_Set) give a list of
        accepted variants per word; scoring decodes it and uses voi_oiwer
        (see normalizer/eval_utils.py).
        """
        if row.get("lattice") is not None:
            return json.dumps(row["lattice"], ensure_ascii=False)
        return row[reference_column(dataset_path, config_name)].strip()

    def process_sample(sample):
        if use_url:
            reference = get_reference(sample["row"])
            audio_duration = sample["row"]["audio_length_s"]
            start = time.time()
            try:
                transcription = transcribe_with_retry(
                    model_name, None, sample, use_url=True, language=language, prompt=prompt
                )
            except Exception as e:
                print(f"Failed to transcribe after retries: {e}")
                return None

        else:
            reference = get_reference(sample)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
                sf.write(
                    tmpfile.name,
                    sample["audio"]["array"],
                    sample["audio"]["sampling_rate"],
                    format="WAV",
                )
                tmp_path = tmpfile.name
                audio_duration = (
                    len(sample["audio"]["array"]) / sample["audio"]["sampling_rate"]
                )

            start = time.time()
            try:
                transcription = transcribe_with_retry(
                    model_name, tmp_path, sample, use_url=False, language=language, prompt=prompt
                )
            except Exception as e:
                print(f"Failed to transcribe after retries: {e}")
                os.unlink(tmp_path)
                return None
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                else:
                    print(f"File {tmp_path} does not exist")

        transcription_time = time.time() - start
        metadata = {key: sample[key] for key in metadata_keys}
        return reference, transcription, audio_duration, transcription_time, metadata

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_sample = {
            executor.submit(process_sample, sample): sample for sample in ds
        }
        for future in tqdm(
            concurrent.futures.as_completed(future_to_sample),
            total=len(future_to_sample),
            desc="Transcribing",
        ):
            result = future.result()
            if result:
                reference, transcription, audio_duration, transcription_time, metadata = result
                results["predictions"].append(transcription)
                results["references"].append(reference)
                results["audio_length_s"].append(audio_duration)
                results["transcription_time_s"].append(transcription_time)
                for key in metadata_keys:
                    results[key].append(metadata[key])

    # Filter empty references (consistent with English pipeline's prepare_data)
    keys = list(results)
    filtered = [
        row for row in zip(*(results[key] for key in keys))
        if data_utils.is_target_text_in_range(row[keys.index("references")])
    ]
    if filtered:
        results = {key: list(values) for key, values in zip(keys, zip(*filtered))}

    manifest_path = data_utils.write_manifest(
        results["references"],
        results["predictions"],
        model_name.replace("/", "-"),
        dataset_path,
        config_name or "",
        split,
        audio_length=results["audio_length_s"],
        transcription_time=results["transcription_time_s"],
        extra_fields={key: results[key] for key in metadata_keys},
    )

    print("Results saved at path:", manifest_path)

    if data_utils.is_davidai_config(config_name):
        return data_utils.report_davidai_score(manifest_path, language)
    if is_chunked:
        # Score whole calls: chunk predictions joined against the call transcript.
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        results["references"] = [session["text"] for session in sessions]
        results["predictions"] = [session["pred_text"] for session in sessions]

    if language in CER_LANGUAGES:
        print_ml_cer(results, language)
        return

    if language in OIWER_LANGUAGES:
        # Lattice-based, orthography-aware scoring (voi_oiwer applies its own
        # normalization internally, so no external normalizer is used here).
        manifest = [
            {"text": ref, "pred_text": pred}
            for ref, pred in zip(results["references"], results["predictions"])
        ]
        wer, _ins, _del, _sub = score_oiwer(manifest, OIWER_LANGUAGES[language])
    else:
        norm_refs = [data_utils.ml_normalizer(r, lang=language) for r in results["references"]]
        norm_preds = [data_utils.ml_normalizer(t, lang=language) for t in results["predictions"]]
        wer_refs, wer_preds = normalize_compound_pairs(norm_refs, norm_preds)
        refs_split = [tuple(r.split()) for r in wer_refs]
        preds_split = [tuple(p.split()) for p in wer_preds]
        wer = batch_error_rate(refs_split, preds_split, merge_compounds=True)["err_rate"]
    wer_percent = round(100 * wer, 2)
    rtfx = round(
        sum(results["audio_length_s"]) / sum(results["transcription_time_s"]), 2
    )

    print("WER:", wer_percent, "%")
    print("RTFx:", rtfx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multilingual API Transcription Script with Concurrency"
    )
    parser.add_argument("--dataset_revision", default=None)
    parser.add_argument("--dataset_path", "--dataset", default="hf-audio/open-asr-leaderboard-multilingual-datasets")
    parser.add_argument(
        "--config_name",
        default=None,
        help="Dataset config name, e.g. 'fleurs_de'. Omit for single-config repos.",
    )
    parser.add_argument("--language", required=True, help="Language code, e.g. 'de'")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--model_name",
        required=True,
        help="Prefix model name with provider prefix (e.g., 'assembly/', 'openai/', 'elevenlabs/', 'revai/', 'speechmatics/' or 'aquavoice/')",
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--max_workers", type=int, default=300, help="Number of concurrent threads"
    )
    parser.add_argument(
        "--use_url",
        action="store_true",
        help="Use URL-based audio fetching instead of datasets",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional prompt to pass to the provider (e.g., 'Output must be in lexical format.')",
    )

    args = parser.parse_args()

    transcribe_dataset(
        dataset_path=args.dataset_path,
        dataset_revision=args.dataset_revision,
        config_name=args.config_name,
        split=args.split,
        model_name=args.model_name,
        language=args.language,
        use_url=args.use_url,
        max_samples=args.max_samples,
        max_workers=args.max_workers,
        prompt=args.prompt,
    )
