"""Multilingual ASR evaluation for Trelis/tara.

Tara (https://huggingface.co/Trelis/tara) is a Whisper large-v3 fine-tune (1.54B parameters,
Apache-2.0) for Hindi and Hindi-English code-switched speech. Of the leaderboard's multilingual
sets only Hindi overlaps, with Monsoon and optional Vistaar and Vaani splits.

Decoding follows the model card: an explicit decoder prefix, greedy decoding, bfloat16. The prefix
is the transcription mode and is the only prompt; it is the same for every dataset:

  mixedcode (default)  <|hi|><|mixedcode|>  Hindi in Devanagari, English words in Latin script
  hi                   <|hi|>               Devanagari only
  en                   <|en|>               English

The mixed-code mode is the model card's recommended default when the language mix is unknown.

Tara takes one 30 s window per clip (standard Whisper), so longer audio is truncated by the feature
extractor; the longest Monsoon clip is 15 s. The checkpoint is pinned to transformers 4.46 because
later releases changed how Whisper's `generate` treats an explicit `decoder_input_ids` prefix.

Batching note: in bfloat16 a batch differs slightly from decoding the same clips one at a time
(about 1 clip in 16 changes by a word or a final danda). Use --batch_size=1 for exact model-card
fidelity.
"""

import argparse
import json
import os
import re
import time

import evaluate
import numpy as np
import torch
from datasets import Audio, load_dataset
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from normalizer import data_utils
from normalizer.eval_utils import normalize_compound_pairs

wer_metric = evaluate.load("wer")

SAMPLING_RATE = 16_000
SUPPORTED_LANGUAGES = {"hi", "en"}
MAX_TARGET_POSITIONS = 448


def main(args):
    CONFIG_NAME = args.config_name  # None for single-config repos (e.g. VoiceArena/Monsoon_hi_test)
    SPLIT_NAME = args.split

    # Determine language for normalization: use --language if provided, otherwise
    # extract from config_name (e.g. "fleurs_hi") or, for single-config repos,
    # from the dataset name (e.g. "Monsoon_hi_test").
    if args.language:
        LANGUAGE = args.language
    else:
        source = CONFIG_NAME if CONFIG_NAME else os.path.basename(args.dataset)
        lang_match = re.search(r"_([a-z]{2})(?:_test)?$", source)
        LANGUAGE = lang_match.group(1) if lang_match else "hi"

    if LANGUAGE not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Tara supports {sorted(SUPPORTED_LANGUAGES)}, got '{LANGUAGE}'.")

    device = torch.device(f"cuda:{args.device}" if args.device >= 0 else "cpu")
    dtype = getattr(torch, args.dtype)

    processor = WhisperProcessor.from_pretrained(args.model_id, revision=args.revision)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model_id, revision=args.revision, torch_dtype=dtype
    )
    model = model.to(device).eval()
    print(f"Model size: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")

    # The decoder prefix is passed explicitly, so nothing may be forced from the generation config.
    model.generation_config.forced_decoder_ids = None
    model.generation_config.task = None
    model.generation_config.language = None

    tokenizer = processor.tokenizer
    token_names = (
        "<|startoftranscript|>", "<|hi|>", "<|en|>", "<|mixedcode|>", "<|transcribe|>", "<|notimestamps|>",
    )
    sot, hi, en, mixedcode, transcribe, notimestamps = (tokenizer.convert_tokens_to_ids(t) for t in token_names)
    prefixes = {
        "mixedcode": [sot, hi, mixedcode, transcribe, notimestamps],
        "hi": [sot, hi, transcribe, notimestamps],
        "en": [sot, en, transcribe, notimestamps],
    }
    mode = "en" if LANGUAGE == "en" else args.mode
    prefix = prefixes[mode]
    print(f"Transcription mode: {mode}")

    def transcribe_batch(audios):
        features = processor(audios, sampling_rate=SAMPLING_RATE, return_tensors="pt").input_features
        features = features.to(device, dtype)
        decoder_input_ids = torch.tensor([prefix] * len(audios), dtype=torch.long, device=device)
        with torch.no_grad():
            output_ids = model.generate(
                input_features=features,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=MAX_TARGET_POSITIONS - len(prefix),
            )
        return tokenizer.batch_decode(output_ids, skip_special_tokens=True)

    def load_eval_dataset():
        dataset = load_dataset(
            args.dataset,
            CONFIG_NAME,
            split=SPLIT_NAME,
            streaming=args.streaming,
            token=True,
            revision=args.dataset_revision,
        )
        dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
        if args.max_eval_samples is not None and args.max_eval_samples > 0:
            if args.streaming:
                dataset = dataset.take(args.max_eval_samples)
            else:
                dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))
        return dataset

    def benchmark(batch):
        audios = [np.asarray(audio["array"], dtype=np.float32) for audio in batch["audio"]]
        minibatch_size = len(audios)
        batch["audio_length_s"] = [
            len(audio["array"]) / audio["sampling_rate"] for audio in batch["audio"]
        ]
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(
            batch, minibatch_size
        )

        # START TIMING
        on_cuda = device.type == "cuda"
        if on_cuda:
            torch.cuda.synchronize(device=device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            start_time = time.perf_counter()

        pred_text = transcribe_batch(audios)

        # END TIMING
        if on_cuda:
            end_event.record()
            torch.cuda.synchronize(device=device)
            runtime = start_event.elapsed_time(end_event) / 1000.0
        else:
            runtime = time.perf_counter() - start_time

        # normalize by minibatch size since we want the per-sample time
        batch["transcription_time_s"] = minibatch_size * [runtime / minibatch_size]

        batch["predictions"] = pred_text  # raw; normalization applied at scoring time
        if "lattice" in batch:
            # Lattice reference (e.g. VoiceArena/Monsoon_hi_test): store the
            # lattice JSON-encoded in the reference field; scoring decodes it
            # and uses voi_oiwer (see normalizer/eval_utils.py).
            batch["references"] = [json.dumps(lat, ensure_ascii=False) for lat in batch["lattice"]]
        else:
            batch["references"] = batch["text"]  # raw; normalization applied at scoring time

        return batch

    if args.warmup_steps is not None and args.warmup_steps > 0:
        # Warm up on silence so nothing about the test set is used.
        print(f"Running {args.warmup_steps} warmup steps...")
        dummy = [np.zeros(SAMPLING_RATE * 10, dtype=np.float32)] * args.batch_size
        for _ in range(args.warmup_steps):
            transcribe_batch(dummy)

    print(f"Loading dataset: {args.dataset} with config: {CONFIG_NAME}")
    dataset = load_eval_dataset()
    dataset = dataset.map(
        benchmark, batch_size=args.batch_size, batched=True, remove_columns=["audio"]
    )

    all_results = {
        "audio_length_s": [],
        "transcription_time_s": [],
        "predictions": [],
        "references": [],
        "audio_filepath": [],
    }

    result_iter = iter(dataset)
    for result in tqdm(result_iter, desc="Samples..."):
        for key in all_results:
            all_results[key].append(result[key])

    # Filter empty references (consistent with English pipeline)
    filtered = [
        (ref, pred, dur, time_s, fpath)
        for ref, pred, dur, time_s, fpath in zip(
            all_results["references"],
            all_results["predictions"],
            all_results["audio_length_s"],
            all_results["transcription_time_s"],
            all_results["audio_filepath"],
        )
        if data_utils.is_target_text_in_range(ref)
    ]
    if filtered:
        (
            all_results["references"],
            all_results["predictions"],
            all_results["audio_length_s"],
            all_results["transcription_time_s"],
            all_results["audio_filepath"],
        ) = zip(*filtered)
        all_results = {k: list(v) for k, v in all_results.items()}

    # Write manifest results (WER and RTFX)
    manifest_path = data_utils.write_manifest(
        all_results["references"],
        all_results["predictions"],
        args.model_id,
        args.dataset,
        CONFIG_NAME or "",
        args.split,
        audio_length=all_results["audio_length_s"],
        transcription_time=all_results["transcription_time_s"],
        audio_filepaths=all_results["audio_filepath"],
    )
    print("Results saved at path:", os.path.abspath(manifest_path))

    from normalizer.eval_utils import OIWER_LANGUAGES, score_oiwer

    if LANGUAGE in OIWER_LANGUAGES:
        # Lattice-based, orthography-aware scoring (voi_oiwer applies its own
        # normalization internally).
        manifest = [
            {"text": ref, "pred_text": pred}
            for ref, pred in zip(all_results["references"], all_results["predictions"])
        ]
        wer, _ins, _del, _sub = score_oiwer(manifest, OIWER_LANGUAGES[LANGUAGE])
        wer = round(100 * wer, 2)
    else:
        norm_refs = [data_utils.ml_normalizer(r, lang=LANGUAGE) for r in all_results["references"]]
        norm_preds = [data_utils.ml_normalizer(p, lang=LANGUAGE) for p in all_results["predictions"]]
        wer_refs, wer_preds = normalize_compound_pairs(norm_refs, norm_preds)
        wer = wer_metric.compute(references=wer_refs, predictions=wer_preds)
        wer = round(100 * wer, 2)
    rtfx = round(sum(all_results["audio_length_s"]) / sum(all_results["transcription_time_s"]), 2)
    print("WER:", wer, "%", "RTFx:", rtfx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_id",
        type=str,
        default="Trelis/tara",
        help="Model identifier. Should be loadable with WhisperForConditionalGeneration.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="3708497252b89dd54e37b011792273598d3dec8a",
        help="Model revision (commit SHA) to evaluate.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="mixedcode",
        choices=["mixedcode", "hi"],
        help="Hindi transcription mode: 'mixedcode' (default; English words in Latin script) or "
        "'hi' (Devanagari only). English datasets always use the English prefix.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name. *E.g.* `'VoiceArena/Monsoon_hi_test'`",
    )
    parser.add_argument(
        "--dataset_revision",
        type=str,
        default=None,
        help="Dataset repo revision (commit sha) to load; default: the latest.",
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=None,
        help="Config name for the dataset. *E.g.* `'fleurs_hi'` for Hindi FLEURS. "
        "Omit for single-config dataset repos (e.g. 'VoiceArena/Monsoon_hi_test').",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code ('hi' or 'en'). If not provided, extracted from config_name.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split of the dataset. *E.g.* `'test'` for the test split.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="The device to run the pipeline on. -1 for CPU (default), 0 for the first GPU and so on.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Number of samples to go through each batch. Use 1 for exact model-card fidelity "
        "(see the module docstring).",
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=None,
        help="Number of samples to be evaluated. Put a lower number e.g. 64 for testing this script.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream the dataset lazily over the network instead of downloading it in full before the evaluation. Off by default for reproducible benchmark timings.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="Compute dtype. The checkpoint is stored in bfloat16, which is also the model card's setting.",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=2,
        help="Number of warm-up steps to run before launching the timed runs.",
    )
    args = parser.parse_args()

    main(args)
