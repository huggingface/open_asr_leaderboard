import argparse
import io
import os
import time

os.environ.setdefault("HF_AUDIO_DECODER_BACKEND", "soundfile")

import evaluate
import numpy as np
import soundfile
import torch
from tqdm import tqdm

import openwhispr_ribbon
from normalizer import data_utils

wer_metric = evaluate.load("wer")


def main(args):
    cache_dir = os.path.join(os.getcwd(), "audio_cache", args.dataset, args.split)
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

    if args.longform:
        asr_model.change_attention_model("rel_pos_local_attn", [128, 128])
    asr_model.to(compute_dtype)
    asr_model.eval()
    print(f"Model size: {sum(p.numel() for p in asr_model.parameters()) / 1e9:.2f}B parameters")

    dataset = data_utils.load_data(args)
    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples !")
        dataset = dataset.take(args.max_eval_samples)

    dataset = data_utils.prepare_data(dataset)
    openwhispr_ribbon.configure_decoding(asr_model, longform=args.longform)

    def download_audio_files(batch, indices):
        audio_paths = []
        durations = []
        for global_idx, sample in zip(indices, batch["audio"]):
            audio_path = os.path.join(cache_dir, f"sample_{global_idx}.wav")
            if isinstance(sample, dict) and "bytes" in sample and "array" not in sample:
                with io.BytesIO(sample["bytes"]) as audio_file:
                    audio_array, sample_rate = soundfile.read(audio_file, dtype="float32")
            else:
                audio_array = np.float32(sample["array"])
                sample_rate = sample.get("sampling_rate", 16000) if isinstance(sample, dict) else 16000

            if not os.path.exists(audio_path):
                os.makedirs(os.path.dirname(audio_path), exist_ok=True)
                soundfile.write(audio_path, audio_array, sample_rate)

            audio_paths.append(audio_path)
            durations.append(len(audio_array) / sample_rate)

        batch["references"] = batch["original_text"]
        batch["audio_filepaths"] = audio_paths
        batch["durations"] = durations
        return batch

    dataset = dataset.map(
        download_audio_files,
        batch_size=args.batch_size,
        batched=True,
        with_indices=True,
        remove_columns=["audio"],
    )

    all_data = {"audio_filepaths": [], "durations": [], "references": []}
    for row in tqdm(dataset, desc="Downloading Samples"):
        for key in all_data:
            all_data[key].append(row[key])

    sorted_indices = sorted(
        range(len(all_data["durations"])),
        key=lambda k: all_data["durations"][k],
        reverse=True,
    )
    for key in all_data:
        all_data[key] = [all_data[key][i] for i in sorted_indices]

    def make_warmup_file(max_duration_s=30):
        """Create a fixed dummy warmup clip independent of evaluation audio lengths."""
        warmup_path = os.path.join(cache_dir, f"_warmup_{max_duration_s}s.wav")
        if not os.path.exists(warmup_path):
            dummy_audio = np.zeros(max_duration_s * 16000, dtype="float32")
            soundfile.write(warmup_path, dummy_audio, 16000)
        return warmup_path

    total_time = 0.0
    for run_idx in range(2):
        if run_idx == 0:
            audio_files = (
                [make_warmup_file()]
                if args.longform
                else all_data["audio_filepaths"][: args.batch_size * 4]
            )
        else:
            audio_files = all_data["audio_filepaths"]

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
    )
    print("Results saved at path:", os.path.abspath(manifest_path))

    norm_refs = [data_utils.normalizer(r) for r in all_data["references"]]
    norm_preds = [data_utils.normalizer(p) for p in predictions]
    wer = round(100 * wer_metric.compute(references=norm_refs, predictions=norm_preds), 2)
    rtfx = round(sum(all_data["durations"]) / total_time, 2)

    print("RTFX:", rtfx)
    print("WER:", wer, "%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--model_revision", type=str, default=None)
    parser.add_argument("--clean_mode", action="store_true")
    parser.add_argument("--dataset_path", type=str, default="hf-audio/open-asr-leaderboard")
    parser.add_argument("--dataset_revision", type=str, default=None)
    parser.add_argument("--data_files", type=str, default=None)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--longform", action="store_true")
    main(parser.parse_args())
