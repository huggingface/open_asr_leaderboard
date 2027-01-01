"""Evaluate the Hugging Face GigaAM Multilingual v2 RNN-T on one Open ASR Leaderboard split."""

import argparse
import time

import numpy as np
import torch
from datasets import Audio
from transformers import AutoModel

from normalizer import data_utils, voice_code_bench
from normalizer.eval_utils import read_manifest, score_manifest

MODEL_ID = "ai-sage/GigaAM-Multilingual-v2"
MODEL_REVISION = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
SAMPLE_RATE = 16000


@torch.inference_mode()
def transcribe(model, waveforms, language):
    device = next(model.encoder.parameters()).device
    signals = [torch.as_tensor(wave, dtype=torch.float32) for wave in waveforms]
    lengths = torch.tensor([wave.numel() for wave in signals], device=device)
    padded = torch.nn.utils.rnn.pad_sequence(signals, batch_first=True).to(device)
    encoded, lengths = model(padded, lengths, language)
    outputs = model.decodings["e2e"].decode(model.heads["e2e"], encoded.float(), lengths)
    return [text for text, _, _ in outputs]


def main(args):
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    # The Hub loader casts only the encoder when the target device is passed at load time.
    model = AutoModel.from_pretrained(
        args.model_id,
        revision=args.revision,
        trust_remote_code=True,
        device=device,
        dtype=getattr(torch, args.dtype),
    ).eval().model
    if args.language not in model.cfg.language_conditioning.languages:
        raise ValueError(f"Unsupported GigaAM language: {args.language}")
    print(f"Total ASR parameters: {sum(p.numel() for p in model.parameters()):,}")

    english = args.language == "en"
    is_vcb = voice_code_bench.is_voice_code_bench(args.dataset_path)
    dataset = data_utils.load_data(args)
    if args.max_eval_samples > 0:
        dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))
    for field in ("duration", "audio_length_s", "duration_seconds"):
        if field in dataset.column_names:
            dataset = dataset.sort(field, reverse=True)
            break
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE, mono=True))

    dummy = [np.zeros(SAMPLE_RATE, dtype=np.float32)] * args.batch_size
    for _ in range(args.warmup_steps):
        transcribe(model, dummy, args.language)
    torch.cuda.synchronize(device)

    refs, predictions, paths, durations, times = [], [], [], [], []
    metadata_keys = (
        voice_code_bench.MANIFEST_KEYS if is_vcb
        else data_utils.CHUNK_METADATA_KEYS if data_utils.is_chunked_dataset(args.dataset_path, data_utils.requested_config(args))
        else []
    )
    extra = {key: [] for key in metadata_keys}
    for batch in dataset.iter(batch_size=args.batch_size):
        references = data_utils.get_text(batch)
        filter_texts = map(data_utils.normalizer, references) if english and not is_vcb else references
        keep = [i for i, text in enumerate(filter_texts) if data_utils.is_target_text_in_range(text)]
        if not keep:
            continue
        audio = batch["audio"]
        waves = [audio[i]["array"] for i in keep]
        filenames = data_utils.extract_audio_filepaths_from_batch(batch, len(audio))

        start = time.perf_counter()
        texts = transcribe(model, waves, args.language)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        predictions.extend(texts)
        refs.extend(references[i] for i in keep)
        for key, values in extra.items():
            values.extend(batch[key][i] for i in keep)
        paths.extend(filenames[i] for i in keep)
        durations.extend(len(wave) / SAMPLE_RATE for wave in waves)
        times.extend([elapsed / len(waves)] * len(waves))

    if not refs:
        raise ValueError("The split contained no scorable references")
    path = data_utils.write_manifest(
        refs, predictions, args.model_id, args.dataset_path, args.dataset or "", args.split,
        audio_length=durations, transcription_time=times, audio_filepaths=paths, extra_fields=extra,
    )
    score = score_manifest(read_manifest(path), language=args.language, multilingual=not english, num_workers=4)
    print(f"{path}  WER {score['wer']:.2f}%  RTFx {score['rtfx']:.2f}")


def cli(multilingual=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION, help="Pinned RNN-T Hub revision")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--device", type=int, default=0)
    if multilingual:
        parser.add_argument("--dataset", dest="dataset_path", default="hf-audio/open-asr-leaderboard-multilingual-datasets", help="Hub dataset repository")
        parser.add_argument("--config_name", dest="dataset", required=True)
        parser.add_argument("--language", required=True)
    else:
        parser.add_argument("--dataset_path", default="hf-audio/open-asr-leaderboard", help="Hub dataset repository")
        parser.add_argument("--dataset", help="Hub dataset configuration")
        parser.set_defaults(language="en")
    parser.add_argument("--dataset_revision")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--max_eval_samples", type=int, default=-1)
    parser.set_defaults(streaming=False)
    args = parser.parse_args()
    if args.max_eval_samples < -1 or args.max_eval_samples == 0:
        parser.error("max_eval_samples must be positive or -1")
    if args.batch_size < 1 or args.warmup_steps < 0:
        parser.error("batch_size must be positive and warmup_steps nonnegative")
    args.dataset = args.dataset or None
    main(args)


if __name__ == "__main__":
    cli()
