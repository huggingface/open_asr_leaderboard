import argparse

import io
import os
import torch
import evaluate
import soundfile
import lhotse

from tqdm import tqdm
from normalizer import data_utils
from normalizer import voice_code_bench
import numpy as np

from nemo.collections.asr.models import ASRModel
import time


from nemo.collections.speechlm2.models.salm import SALM
from omegaconf import OmegaConf
from pathlib import Path
from transformers import GenerationConfig



class ToAudio(torch.utils.data.Dataset):
    def __getitem__(self, cuts):
        cuts = lhotse.CutSet([c.to_mono(mono_downmix=True) if isinstance(c, lhotse.MultiCut) else c for c in cuts])
        audios, audio_lens = cuts.load_audio(collate=True)
        return {"cuts": cuts, "audios": audios, "audio_lens": audio_lens}


def setup_dloader(audio_files, batch_size, num_workers):
    cuts = lhotse.CutSet([lhotse.Recording.from_file(p).to_cut() for p in audio_files])
    cuts = cuts.resample(16000)
    return torch.utils.data.DataLoader(
        dataset=ToAudio(),
        sampler=lhotse.dataset.DynamicCutSampler(cuts, max_cuts=batch_size),
        num_workers=num_workers,
        batch_size=None,
    )


def transcribe(model, dloader) -> list[str]:
    hyps = []
    eos_tokens = torch.tensor([model.text_eos_id])
    for batch_idx, batch in enumerate(dloader):
        answer_ids = model.generate(
            prompts=[
                [
                    {"role": "user", "slots": {"message": f"Transcribe the following: {model.audio_locator_tag}"}}
                ]
            ] * len(batch["cuts"]),
            audios=batch["audios"].to(model.device, non_blocking=True),
            audio_lens=batch["audio_lens"].to(model.device, non_blocking=True),
            generation_config=GenerationConfig(
                max_new_tokens=128,
                bos_token_id=model.text_bos_id,
                eos_token_id=eos_tokens,
                pad_token_id=model.text_pad_id,
            ),
        )
        answer_ids = [parse_hyp(ans, eos_tokens) for ans in answer_ids.cpu()]
        hyps.extend(model.tokenizer.ids_to_text(ans).strip() for ans in answer_ids)
    return hyps


def chunk_audio_files(audio_files, chunk_length_s):
    """Split recordings into fixed-size chunks and return paths plus group sizes."""
    chunk_paths = []
    chunks_per_file = []
    for audio_path in audio_files:
        audio, sample_rate = soundfile.read(audio_path, dtype="float32")
        chunk_samples = int(chunk_length_s * sample_rate)
        file_chunk_paths = []
        for index, start in enumerate(range(0, len(audio), chunk_samples)):
            chunk_path = f"{audio_path}.chunk-{index:05d}.wav"
            if not os.path.exists(chunk_path):
                soundfile.write(chunk_path, audio[start : start + chunk_samples], sample_rate)
            file_chunk_paths.append(chunk_path)
        chunk_paths.extend(file_chunk_paths)
        chunks_per_file.append(len(file_chunk_paths))
    return chunk_paths, chunks_per_file


def merge_chunk_transcriptions(transcriptions, chunks_per_file):
    merged = []
    offset = 0
    for count in chunks_per_file:
        merged.append(" ".join(transcriptions[offset : offset + count]))
        offset += count
    return merged


def parse_hyp(answer: torch.Tensor, eos_tokens):
    end = (answer == torch.isin(answer, eos_tokens)).nonzero(as_tuple=True)[0]
    if end.numel() == 0:
        return answer
    end = end[0]
    return answer[:end]


def main(args):

    data_cache_root = args.data_cache_root if args.data_cache_root is not None else os.getcwd()
    DATA_CACHE_DIR = os.path.join(data_cache_root, "audio_cache")
    DATASET_NAME = args.dataset
    SPLIT_NAME = args.split

    CACHE_DIR = os.path.join(DATA_CACHE_DIR, DATASET_NAME, SPLIT_NAME)
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)

    torch.set_float32_matmul_precision("medium")

    device = torch.device(f"cuda:{args.device}")
    model = SALM.from_pretrained(args.model_id).eval().to(torch.bfloat16).to(device)
    print(f"Model size: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")

    is_chunked = data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args))
    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    metadata_keys = (
        voice_code_bench.MANIFEST_KEYS if is_vcb
        else data_utils.CHUNK_METADATA_KEYS if is_chunked else []
    )

    dataset = data_utils.load_data(args)

    def download_audio_files(batch):

        # download audio files and write the paths, transcriptions and durations to a manifest file
        audio_paths = []
        original_audio_paths = []
        durations = []
        file_names = batch.get("file_name", [None] * len(batch["audio"]))

        # Use 'id' column if available, otherwise generate sequential IDs
        if "id" in batch:
            ids = batch["id"]
        else:
            # Generate IDs based on index
            start_idx = len([f for f in os.listdir(CACHE_DIR) if f.endswith('.wav')]) if os.path.exists(CACHE_DIR) else 0
            ids = [f"sample_{start_idx + i}" for i in range(len(batch["audio"]))]

        for id, file_name, sample in zip(ids, file_names, batch["audio"]):

            # first step added here to make ID and wav filenames unique
            # several datasets like earnings22 have a hierarchical structure
            # for eg. earnings22/test/4432298/281.wav, earnings22/test/4450488/281.wav
            # lhotse uses the filename (281.wav) here as unique ID to create and name cuts
            # ref: https://github.com/lhotse-speech/lhotse/blob/master/lhotse/dataset/collation.py#L186
            original_id = id  # preserve before sanitization for use as audio_filepath
            id = id.replace('/', '_').removesuffix('.wav')

            audio_path = os.path.join(CACHE_DIR, f"{id}.wav")
            audio_array = np.float32(sample["array"])
            sample_rate = sample["sampling_rate"]

            if not os.path.exists(audio_path):
                os.makedirs(os.path.dirname(audio_path), exist_ok=True)
                soundfile.write(audio_path, audio_array, sample_rate)

            audio_paths.append(audio_path)
            if file_name is not None:
                original_audio_paths.append(os.path.basename(str(file_name)))
            else:
                original_audio_paths.append(original_id)
            durations.append(len(audio_array) / sample_rate)


        batch["references"] = batch["original_text"]  # raw; normalization applied at scoring time
        batch["audio_filepaths"] = audio_paths
        batch["original_audio_filepaths"] = original_audio_paths
        batch["durations"] = durations

        return batch


    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples !")
        dataset = dataset.take(args.max_eval_samples)

    dataset = data_utils.prepare_data(dataset, normalize_text=not is_vcb)

    # prepraing the offline dataset
    dataset = dataset.map(download_audio_files, batch_size=args.batch_size, batched=True, remove_columns=["audio"])

    # Write manifest from daraset batch using json and keys audio_filepath, duration, text

    all_data = {
        "audio_filepaths": [],
        "original_audio_filepaths": [],
        "durations": [],
        "references": [],
    }
    all_data.update({key: [] for key in metadata_keys})

    data_itr = iter(dataset)
    for data in tqdm(data_itr, desc="Downloading Samples"):
        for key in all_data:
            all_data[key].append(data[key])

    # Sort audio_filepaths and references based on durations values
    sorted_indices = sorted(range(len(all_data["durations"])), key=lambda k: all_data["durations"][k], reverse=True)
    for key, values in all_data.items():
        all_data[key] = [values[i] for i in sorted_indices]


    total_time = 0
    for _ in range(2): # warmup once and calculate rtf
        if _ == 0:
            audio_files = all_data["audio_filepaths"][:1]
        else:
            audio_files = all_data["audio_filepaths"]
        if args.longform:
            inference_files, chunks_per_file = chunk_audio_files(audio_files, args.chunk_length_s)
            if _ == 0:
                # One fixed-size chunk is sufficient to initialize the model;
                # the complete recording is processed in the timed pass below.
                inference_files = inference_files[:1]
                chunks_per_file = [1]
        else:
            inference_files = audio_files
            chunks_per_file = None
        dloader = setup_dloader(audio_files=inference_files, batch_size=args.batch_size, num_workers=1)
        with torch.inference_mode():
            start_time = time.time()
            transcriptions = transcribe(model, dloader)
            end_time = time.time()
        if chunks_per_file is not None:
            transcriptions = merge_chunk_transcriptions(transcriptions, chunks_per_file)
        if _ == 1:
            total_time += end_time - start_time
    total_time = total_time

    if isinstance(transcriptions, tuple) and len(transcriptions) == 2:
        transcriptions = transcriptions[0]
    predictions = [pred for pred in transcriptions]  # raw; normalization applied at scoring time

    avg_time = total_time / len(all_data["audio_filepaths"])

    # Write manifest results (WER and RTFX)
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

    if is_vcb:
        print("RTFX:", round(sum(all_data["durations"]) / total_time, 2))
        print("Score CTEM with python -m normalizer.voice_code_bench --manifest", manifest_path,
              "--verifier-cache results/voice_code_bench.qwen27b-verifier-cache.json --verifier-mode live-fill")
        return

    if is_chunked:
        sessions = data_utils.merge_chunked_manifest(
            data_utils.read_manifest(manifest_path)
        )
        references = [session["text"] for session in sessions]
        predictions = [session["pred_text"] for session in sessions]
    else:
        references = all_data["references"]

    wer_metric = evaluate.load("wer")
    norm_refs = [data_utils.normalizer(r) for r in references]
    norm_preds = [data_utils.normalizer(p) for p in predictions]
    wer = wer_metric.compute(references=norm_refs, predictions=norm_preds)
    wer = round(100 * wer, 2)

    audio_length = sum(all_data["durations"])
    rtfx = audio_length / total_time
    rtfx = round(rtfx, 2)

    print("RTFX:", rtfx)
    print("WER:", wer, "%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_id", type=str, required=True, help="Model identifier. Should be loadable with NVIDIA NeMo.",
    )
    parser.add_argument(
        '--dataset_path', type=str, default='hf-audio/open-asr-leaderboard', help='Dataset path. By default, it is `hf-audio/open-asr-leaderboard`'
    )
    parser.add_argument(
        '--dataset_revision', type=str, default=None, help='Optional immutable dataset revision used for reproducible evaluations.'
    )
    parser.add_argument(
        '--data_files', type=str, default=None, help='Optional local Parquet glob supplied by an HF Jobs dataset mount.'
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name. *E.g.* `'librispeech_asr` for the LibriSpeech ASR dataset, or `'common_voice'` for Common Voice. The full list of dataset names "
        "can be found at `https://huggingface.co/datasets/hf-audio/open-asr-leaderboard`",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split of the dataset. *E.g.* `'validation`' for the dev split, or `'test'` for the test split.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="The device to run the pipeline on. -1 for CPU (default), 0 for the first GPU and so on.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Number of samples to go through each streamed batch.",
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=None,
        help="Number of samples to be evaluated. Put a lower number e.g. 64 for testing this script.",
    )
    parser.add_argument(
        "--longform",
        action="store_true",
        help="Split long recordings into chunks and concatenate their transcriptions.",
    )
    parser.add_argument(
        "--chunk_length_s",
        type=float,
        default=30,
        help="Chunk length used with --longform.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream the dataset lazily over the network instead of downloading it in full before the evaluation. Off by default for reproducible benchmark timings.",
    )
    parser.add_argument(
        "--data_cache_root",
        type=str,
        default=None,
        help="Root directory for caching audio files. Defaults to 'audio_cache' in current directory.",
    )
    args = parser.parse_args()
    if args.chunk_length_s <= 0:
        parser.error("--chunk_length_s must be positive")

    main(args)
