import argparse
import os
import time

os.environ.setdefault("HF_AUDIO_DECODER_BACKEND", "soundfile")

import evaluate
import numpy as np
import soundfile
import torch
from tqdm import tqdm

import openwhispr_ribbon
from normalizer import data_utils, entity_audio, voice_code_bench

wer_metric = evaluate.load("wer")


def main(args):
    data_cache_root = args.data_cache_root if args.data_cache_root is not None else os.getcwd()
    cache_dir = os.path.join(data_cache_root, "audio_cache", args.dataset, args.split)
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

    is_chunked = data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args))
    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    metadata_keys = (
        voice_code_bench.MANIFEST_KEYS
        if is_vcb
        else data_utils.CHUNK_METADATA_KEYS
        if is_chunked
        else []
    )

    dataset = data_utils.load_data(args)
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples !")
        dataset = dataset.take(args.max_eval_samples)

    dataset = data_utils.prepare_data(dataset, normalize_text=not is_vcb)
    dataset = entity_audio.prepare(dataset, args.dataset_path)
    openwhispr_ribbon.configure_decoding(asr_model)

    def download_audio_files(batch):
        audio_paths = []
        original_audio_paths = []
        durations = []
        file_names = batch.get("file_name", [None] * len(batch["audio"]))

        if "id" in batch:
            ids = batch["id"]
        else:
            start_idx = (
                len([f for f in os.listdir(cache_dir) if f.endswith(".wav")])
                if os.path.exists(cache_dir)
                else 0
            )
            ids = [f"sample_{start_idx + i}" for i in range(len(batch["audio"]))]

        for sample_id, file_name, audio_sample in zip(ids, file_names, batch["audio"]):
            original_id = sample_id
            clean_id = sample_id.replace("/", "_").removesuffix(".wav")
            audio_path = os.path.join(cache_dir, f"{clean_id}.wav")
            audio_sample = entity_audio.decode(audio_sample)
            audio_array = np.float32(audio_sample["array"])
            sample_rate = audio_sample["sampling_rate"]

            if not os.path.exists(audio_path):
                os.makedirs(os.path.dirname(audio_path), exist_ok=True)
                soundfile.write(audio_path, audio_array, sample_rate)

            audio_paths.append(audio_path)
            if file_name is not None:
                original_audio_paths.append(os.path.basename(str(file_name)))
            else:
                original_audio_paths.append(original_id)
            durations.append(len(audio_array) / sample_rate)

        batch["references"] = batch["original_text"]
        batch["audio_filepaths"] = audio_paths
        batch["original_audio_filepaths"] = original_audio_paths
        batch["durations"] = durations
        return batch

    dataset = dataset.map(
        download_audio_files,
        batch_size=args.batch_size,
        batched=True,
        remove_columns=["audio"],
    )

    all_data = {
        "audio_filepaths": [],
        "original_audio_filepaths": [],
        "durations": [],
        "references": [],
        **{key: [] for key in metadata_keys},
    }
    for row in tqdm(dataset, desc="Downloading Samples"):
        for key in all_data:
            all_data[key].append(row[key])

    sorted_indices = sorted(
        range(len(all_data["durations"])),
        key=lambda k: all_data["durations"][k],
        reverse=True,
    )
    for key, values in all_data.items():
        all_data[key] = [values[i] for i in sorted_indices]

    total_time = 0.0
    for run_idx in range(2):
        audio_files = (
            all_data["audio_filepaths"][: args.batch_size * 4]
            if run_idx == 0
            else all_data["audio_filepaths"]
        )
        start_time = time.time()
        with torch.inference_mode(), torch.no_grad():
            transcriptions = asr_model.transcribe(
                audio_files, batch_size=args.batch_size, verbose=False, num_workers=1
            )
        end_time = time.time()
        if run_idx == 1:
            total_time += end_time - start_time

    if isinstance(transcriptions, tuple) and len(transcriptions) == 2:
        transcriptions = transcriptions[0]
    predictions = [
        (pred[0] if isinstance(pred, list) else pred).text for pred in transcriptions
    ]

    avg_time = total_time / len(all_data["audio_filepaths"])
    manifest_path = data_utils.write_manifest(
        all_data["references"],
        predictions,
        args.model_id,
        args.dataset_path,
        args.dataset,
        args.split,
        audio_length=all_data["durations"],
        transcription_time=[avg_time] * len(all_data["audio_filepaths"]),
        audio_filepaths=all_data["original_audio_filepaths"],
        extra_fields={key: all_data[key] for key in metadata_keys},
    )
    print("Results saved at path:", os.path.abspath(manifest_path))

    rtfx = round(sum(all_data["durations"]) / total_time, 2)
    if is_vcb:
        print("RTFX:", rtfx)
        return

    if is_chunked:
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        references = [session["text"] for session in sessions]
        scored_preds = [session["pred_text"] for session in sessions]
    else:
        references = all_data["references"]
        scored_preds = predictions

    norm_references = [data_utils.normalizer(r) for r in references]
    norm_predictions = [data_utils.normalizer(p) for p in scored_preds]
    wer = round(100 * wer_metric.compute(references=norm_references, predictions=norm_predictions), 2)

    print("RTFX:", rtfx)
    print("WER:", wer, "%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--data_cache_root", type=str, default=None)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--model_revision", type=str, default=None)
    parser.add_argument("--clean_mode", action="store_true")
    main(parser.parse_args())
