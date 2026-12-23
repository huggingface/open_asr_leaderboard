import argparse
import os
import time

os.environ.setdefault("HF_AUDIO_DECODER_BACKEND", "soundfile")

import evaluate
import numpy as np
import soundfile
import torch
from datasets import Audio, load_dataset
from tqdm import tqdm

import openwhispr_ribbon
from normalizer import data_utils
from normalizer.eval_utils import normalize_compound_pairs

wer_metric = evaluate.load("wer")


def main(args):
    config_name = args.config_name
    split_name = args.split
    language = args.language or (config_name.split("_", 1)[1] if "_" in config_name else "en")
    print(f"Detected language: {language}")

    cache_dir = os.path.join(os.getcwd(), "audio_cache", config_name, split_name)
    os.makedirs(cache_dir, exist_ok=True)

    if args.device >= 0:
        device = torch.device(f"cuda:{args.device}")
        compute_dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        compute_dtype = torch.float32

    asr_model = openwhispr_ribbon.load(
        args.model_id,
        map_location=device,
        clean_mode=args.clean_mode,
        revision=args.model_revision,
    )
    print(f"Model revision: {args.model_revision or 'latest'}")
    print(f"Transcription mode: {'clean (edited)' if args.clean_mode else 'verbatim'}")

    asr_model.to(compute_dtype)
    asr_model.eval()
    print(f"Model size: {sum(p.numel() for p in asr_model.parameters()) / 1e9:.2f}B parameters")

    # Chunked sets (e.g. the "chunked" config of BrunoHays/eslo-telephony-fr): each chunk
    # carries its parent's transcript, chunk predictions are joined per parent before scoring.
    is_chunked = data_utils.is_chunked_dataset(args.dataset, config_name)
    metadata_keys = data_utils.CHUNK_METADATA_KEYS if is_chunked else []
    if is_chunked:
        dataset = data_utils.load_chunked_data(
            argparse.Namespace(dataset_path=args.dataset, split=split_name, dataset_revision=args.dataset_revision), config_name
        )
    else:
        dataset = load_dataset(args.dataset, config_name, split=split_name, streaming=args.streaming, revision=args.dataset_revision)
    if args.dataset == "google/fleurs" and config_name == "pl_pl":
        dataset = dataset.rename_column("raw_transcription", "text")
        dataset = dataset.rename_column("path", "file_name")
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples!")
        dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))

    openwhispr_ribbon.configure_decoding(asr_model)

    def download_audio_files(batch):
        audio_paths = []
        durations = []
        # Chunked sets name their rows by `id` (no `file_name` column).
        file_names = batch["file_name"] if "file_name" in batch else batch["id"]
        for i, (file_name, sample, duration) in enumerate(
            zip(file_names, batch["audio"], batch.get("duration", [None] * len(file_names)))
        ):
            unique_id = f"{config_name}_{i}_{os.path.basename(file_name).replace('.wav', '')}"
            audio_path = os.path.join(cache_dir, f"{unique_id}.wav")
            audio_array = np.float32(sample["array"])
            sample_rate = sample["sampling_rate"]
            if not os.path.exists(audio_path):
                os.makedirs(os.path.dirname(audio_path), exist_ok=True)
                soundfile.write(audio_path, audio_array, sample_rate)
            audio_paths.append(audio_path)
            durations.append(duration if duration is not None else len(audio_array) / sample_rate)

        batch["references"] = list(batch["text"])
        batch["audio_filepaths"] = audio_paths
        batch["durations"] = durations
        return batch

    dataset = dataset.map(
        download_audio_files,
        batch_size=args.batch_size,
        batched=True,
        remove_columns=["audio"],
    )

    all_data = {"audio_filepaths": [], "durations": [], "references": [], **{key: [] for key in metadata_keys}}
    for row in tqdm(dataset, desc="Collecting samples"):
        for key in all_data:
            all_data[key].append(row[key])

    sorted_indices = sorted(
        range(len(all_data["durations"])),
        key=lambda k: all_data["durations"][k],
        reverse=True,
    )
    for key in all_data:
        all_data[key] = [all_data[key][i] for i in sorted_indices]

    total_time = 0.0
    for warmup_round in range(2):
        audio_files = (
            all_data["audio_filepaths"][: args.batch_size * 4]
            if warmup_round == 0
            else all_data["audio_filepaths"]
        )
        start_time = time.time()
        with torch.inference_mode(), torch.no_grad():
            transcriptions = asr_model.transcribe(
                audio_files, batch_size=args.batch_size, verbose=False, num_workers=1
            )
        end_time = time.time()
        if warmup_round == 1:
            total_time = end_time - start_time

    if isinstance(transcriptions, tuple) and len(transcriptions) == 2:
        transcriptions = transcriptions[0]

    references = all_data["references"]
    predictions = [
        (pred[0] if isinstance(pred, list) else pred).text for pred in transcriptions
    ]

    filtered = [
        (ref, pred, dur, *meta)
        for ref, pred, dur, *meta in zip(
            references, predictions, all_data["durations"], *(all_data[key] for key in metadata_keys)
        )
        if data_utils.is_target_text_in_range(ref)
    ]
    if filtered:
        refs_t, preds_t, durs_t, *meta_t = zip(*filtered)
        references, predictions, all_data["durations"] = list(refs_t), list(preds_t), list(durs_t)
        for key, values in zip(metadata_keys, meta_t):
            all_data[key] = list(values)

    avg_time = total_time / len(all_data["audio_filepaths"])
    manifest_path = data_utils.write_manifest(
        references,
        predictions,
        args.model_id,
        args.dataset,
        config_name,
        split_name,
        audio_length=all_data["durations"],
        transcription_time=[avg_time] * len(all_data["audio_filepaths"]),
        extra_fields={key: all_data[key] for key in metadata_keys},
    )
    print("Results saved at path:", os.path.abspath(manifest_path))

    if is_chunked:
        # Score whole calls: chunk predictions joined against the call transcript.
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        references = [session["text"] for session in sessions]
        predictions = [session["pred_text"] for session in sessions]

    if language == "en":
        norm_refs = [data_utils.normalizer(r) for r in references]
        norm_preds = [data_utils.normalizer(p) for p in predictions]
    else:
        norm_refs = [data_utils.ml_normalizer(r, lang=language) for r in references]
        norm_preds = [data_utils.ml_normalizer(p, lang=language) for p in predictions]
    wer_refs, wer_preds = normalize_compound_pairs(norm_refs, norm_preds)
    wer = round(100 * wer_metric.compute(references=wer_refs, predictions=wer_preds), 2)
    rtfx = round(sum(all_data["durations"]) / total_time, 2)

    print(f"Dataset: {args.dataset}")
    print(f"Language: {language}")
    print(f"Config: {config_name}")
    print(f"Model: {args.model_id}")
    print(f"RTFX: {rtfx}")
    print(f"WER: {wer}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--model_revision", type=str, default=None)
    parser.add_argument("--clean_mode", action="store_true")
    parser.add_argument(
        "--dataset",
        type=str,
        default="hf-audio/open-asr-leaderboard-multilingual-datasets",
    )
    parser.add_argument("--dataset_revision", type=str, default=None, help="Dataset repo revision (commit sha) to load; default: the latest.")
    parser.add_argument("--config_name", type=str, required=True)
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    main(parser.parse_args())
