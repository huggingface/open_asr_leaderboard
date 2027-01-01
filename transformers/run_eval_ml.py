import argparse
import json
import os
import re
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoConfig, AutoModelForSpeechSeq2Seq, AutoModelForMultimodalLM, AutoModelForCTC, AutoModelForRNNT, AutoModelForTDT, AutoProcessor, GenerationConfig, MODEL_FOR_TDT_MAPPING, MODEL_FOR_MULTIMODAL_LM_MAPPING, MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING, MODEL_FOR_CTC_MAPPING, MODEL_FOR_RNNT_MAPPING, CompileConfig
from normalizer import data_utils
from normalizer.eval_utils import score_manifest
from tqdm import tqdm
from datasets import IterableDataset, load_dataset, Audio
import random
import numpy as np

torch.set_float32_matmul_precision('high')

MODEL_LANGUAGE_CODES = {
    "en": "eng",
    "de": "deu",
    "fr": "fra",
    "it": "ita",
    "es": "spa",
    "pt": "por",
    "nl": "nld",
    "hy": "hye",
    "hi": "hin",
    "vi": "vie",
    "ur": "urd",
    "zh": "cmn",
    "ko": "kor",
    "ne": "npi",
    "pl": "pol",
    "tr": "tur",
    "tl": "tgl",
}

# Nemotron 3.5 ASR prompt keys for languages that have no bare 2-letter entry.
RNNT_LANGUAGE_LOCALES = {
    "zh": "zh-CN",
    "vi": "vi-VN",
}

# Qwen3-ASR lists Filipino as "fil" and rejects "tl".
QWEN3_ASR_LANGUAGE_CODES = {"tl": "fil"}


def remove_brackets(text):
    """
    Remove parentheses from text, replacing them with spaces.

    Some models (e.g. Cohere ASR) output parentheses that would cause the
    normalizer to delete the enclosed text entirely, leading to false
    deletion errors in the predictions.
    """
    text = text.replace("(", " ").replace(")", " ")
    # replace spans of multiple spaces as a single space
    text = re.sub(r"\s+", " ", text)
    return text


# Gemma 4 is a general multimodal LLM, not a dedicated ASR model: the task has to
# come from an explicit instruction in the chat template.
GEMMA4_LANGUAGE_NAMES = {
    "hy": "Armenian",
    "zh": "Chinese",
    "ne": "Nepali",
    "pl": "Polish",
    "tr": "Turkish",
    "tl": "Filipino",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "nl": "Dutch",
    "pt": "Portuguese",
    "vi": "Vietnamese",
    "ur": "Urdu",
    "ko": "Korean",
}


def gemma4_transcribe_prompt(language):
    """Build the Gemma 4 transcription instruction for `language` (a code)."""
    name = GEMMA4_LANGUAGE_NAMES.get(language, language)
    return (
        f"Write out, word for word, exactly what is said in this audio. "
        f"The speech is in {name}; write the transcript in {name}, using that language's normal script. "
        f"Do not answer, explain, translate, continue, or comment on it. "
        f"The audio may be only one or two words long; in that case output just those words. "
        f"Output nothing but the transcript."
    )



def main(args):

    # Set seed for reproducibility
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

    torch_dtype = getattr(torch, args.dtype)

    config = AutoConfig.from_pretrained(args.model_id, revision=args.revision)
    is_seamless_m4t_v2 = config.model_type == "seamless_m4t_v2"
    if type(config) in MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING:
        cls_model = AutoModelForSpeechSeq2Seq
    elif type(config) in MODEL_FOR_MULTIMODAL_LM_MAPPING:
        cls_model = AutoModelForMultimodalLM
    elif type(config) in MODEL_FOR_CTC_MAPPING:
        cls_model = AutoModelForCTC
    elif type(config) in MODEL_FOR_RNNT_MAPPING:
        cls_model = AutoModelForRNNT
    elif type(config) in MODEL_FOR_TDT_MAPPING:
        cls_model = AutoModelForTDT
    else:
        raise ValueError(f"Model config of type {type(config)} not recognized in Transformers mappings.")
    is_ctc = cls_model == AutoModelForCTC

    # Determine language before loading language-specific model components such
    # as the MMS tokenizer and adapter.
    if args.language is not None:
        norm_language = args.language
    else:
        source = args.config_name if args.config_name else os.path.basename(args.dataset)
        lang_match = re.search(r"_([a-z]{2})(?:_test)?$", source)
        norm_language = lang_match.group(1) if lang_match else "en"
        print(f"Language not specified, extracted '{norm_language}' from '{source}'")
    model_language = MODEL_LANGUAGE_CODES.get(norm_language, norm_language)

    if "vibevoice" in args.model_id.lower():
        model = cls_model.from_pretrained(
            args.model_id,
            dtype=torch_dtype,
            revision=args.revision,
            attn_implementation={
                "acoustic_tokenizer_encoder_config": "eager",
                "semantic_tokenizer_encoder_config": "eager",
                "text_config": "sdpa",
            },
        )
    else:
        model = cls_model.from_pretrained(
            args.model_id,
            dtype=torch_dtype,
            revision=args.revision,
            attn_implementation=args.attn_implementation,
        )
    # set small chunk size to avoid OOM
    if "vibevoice" in args.model_id.lower():
        model.config.acoustic_tokenizer_chunk_size = args.vibevoice_tokenizer_chunk_size

    print(f"Model size: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")
    is_mms = args.model_id.lower() == "facebook/mms-1b-all"
    if is_mms:
        model.load_adapter(model_language)
        processor = AutoProcessor.from_pretrained(
            args.model_id, revision=args.revision, target_lang=model_language
        )
    elif args.processor_id:
        # Checkpoint published without processor / generation files: take them from the companion repo
        processor = AutoProcessor.from_pretrained(args.processor_id)
        model.generation_config = GenerationConfig.from_pretrained(args.processor_id)
    else:
        processor = AutoProcessor.from_pretrained(args.model_id, revision=args.revision)
    # MMS adapter loading replaces language-specific parameters, so move the
    # complete model only after the adapter has been selected.
    model.to(args.device)
    model.eval()
    has_transcription_processor = hasattr(processor, "apply_transcription_request")
    is_cohere = "cohere" in args.model_id.lower() and "transcribe" in args.model_id.lower()
    is_nemotron = any(m in args.model_id.lower() for m in ("nemotron-speech-streaming", "nemotron-3.5-asr-streaming"))
    # Token-and-duration transducers (Parakeet TDT) use the transducer generate/decode path; they detect the language themselves
    is_tdt = cls_model == AutoModelForTDT
    is_vibevoice = "vibevoice" in args.model_id.lower()
    is_qwen3_asr = "qwen3-asr" in args.model_id.lower()
    is_omniasr_alm = config.model_type == "omniasr"
    # Voxtral Realtime uses a simple processor call (no apply_transcription_request / prompt)
    is_voxtral_realtime = "voxtral" in args.model_id.lower() and "realtime" in args.model_id.lower()
    # Gemma 4 (incl. the E2B/E4B variants): multimodal chat model, audio goes
    # through the chat template rather than apply_transcription_request.
    is_gemma4 = "gemma-4" in args.model_id.lower()

    # Extract sampling rate from processor
    if hasattr(processor, "feature_extractor") and processor.feature_extractor is not None:
        sampling_rate = processor.feature_extractor.sampling_rate
    elif hasattr(processor, "audio_processor") and processor.audio_processor is not None:
        sampling_rate = processor.audio_processor.sampling_rate
    else:
        sampling_rate = 16_000

    # Set generate arguments (only for auto-regressive models)
    if model.can_generate():
        gen_kwargs = {}
        if args.max_new_tokens is not None:
            gen_kwargs["max_new_tokens"] = args.max_new_tokens

        # For multilingual models, set task to transcribe and pass language (None = auto-detect)
        if is_seamless_m4t_v2:
            gen_kwargs["tgt_lang"] = model_language
        elif getattr(model.generation_config, "is_multilingual", False):
            gen_kwargs["task"] = "transcribe"
            if args.language is not None:
                gen_kwargs["language"] = args.language
        if is_gemma4:
            gen_kwargs["do_sample"] = False
            channel_token_id = processor.tokenizer.convert_tokens_to_ids("<|channel>")
            suppressed = list(getattr(model.generation_config, "suppress_tokens", None) or [])
            if isinstance(channel_token_id, int) and channel_token_id >= 0:
                if channel_token_id not in suppressed:
                    suppressed.append(channel_token_id)
            gen_kwargs["suppress_tokens"] = suppressed
    elif args.max_new_tokens:
        raise ValueError("`max_new_tokens` should only be set for auto-regressive models, but got a CTC model.")

    CONFIG_NAME = args.config_name  # None for single-config dataset repos (e.g. VoiceArena/Monsoon_hi_test)
    SPLIT_NAME = args.split

    if args.torch_compile is not None:
        if model.can_generate():
            gen_kwargs["compile_config"] = CompileConfig(mode=args.torch_compile, fullgraph=args.compile_fullgraph)
            model.generation_config.cache_implementation = "static"
        else:
            model = torch.compile(model, mode=args.torch_compile, fullgraph=args.compile_fullgraph)

        # Ensure warm-up runs when using torch.compile
        if args.warmup_steps is None or args.warmup_steps < 1:
            print("`--torch_compile` is enabled; forcing `--warmup_steps=10` to trigger compilation before timed runs.")
            args.warmup_steps = 10

    # Load dataset
    # Chunked sets (e.g. the "chunked" config of BrunoHays/eslo-telephony-fr): each chunk
    # carries its parent's transcript, chunk predictions are joined per parent before scoring.
    is_chunked = data_utils.is_chunked_dataset(args.dataset, CONFIG_NAME)

    def load_eval_dataset():
        if is_chunked:
            return data_utils.load_chunked_data(
                argparse.Namespace(dataset_path=args.dataset, split=SPLIT_NAME, dataset_revision=args.dataset_revision), CONFIG_NAME
            )
        return load_dataset(
            args.dataset,
            CONFIG_NAME,
            split=SPLIT_NAME,
            streaming=args.streaming,
            token=True,
            revision=args.dataset_revision,
        )

    print(f"Loading dataset: {args.dataset} with config: {CONFIG_NAME}")
    dataset = load_eval_dataset()
    dataset = dataset.cast_column("audio", Audio(sampling_rate=sampling_rate))

    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        print(f"Subsampling dataset to first {args.max_eval_samples} samples!")
        # A chunked set is loaded as a regular Dataset even with --streaming.
        if isinstance(dataset, IterableDataset):
            dataset = dataset.take(args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))

    from normalizer.fleurs import reference_column
    ref_column = reference_column(args.dataset, CONFIG_NAME)

    def benchmark(batch, min_new_tokens=None):
        audios = [audio["array"] for audio in batch["audio"]]
        minibatch_size = len(audios)
        sampling_rate = batch["audio"][0]["sampling_rate"]
        batch["audio_length_s"] = [len(audio) / sampling_rate for audio in audios]
        batch["audio_filepath"] = data_utils.extract_audio_filepaths_from_batch(batch, minibatch_size)

        # START TIMING
        torch.cuda.synchronize(device=args.device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()

        # 1. Pre-Processing
        # Pad audios to max batch size if using torch compile to prevent re-compilations
        padding_size = None
        if minibatch_size != args.batch_size and args.torch_compile is not None:
            padding_size = args.batch_size - minibatch_size
            padding_audios = [audios[-1] for _ in range(padding_size)]
            audios.extend(padding_audios)

        if is_tdt:
            inputs = processor(audios, sampling_rate=sampling_rate, padding=True, return_tensors="pt")
        elif is_nemotron:
            # Cap very long clips at 30s: with padding="longest", a single long
            # clip can push the padded conv input past torch's 32-bit indexing
            # limit (canUse32BitIndexMath -> RuntimeError)
            max_samples = int(30 * sampling_rate)
            audios = [a[:max_samples] for a in audios]
            rnnt_processor_kwargs = dict(
                sampling_rate=sampling_rate,
                padding=True,
                return_tensors="pt",
            )
            # Multilingual RNNT models accept a language prompt;
            # English-only models (e.g. nemotron-speech-streaming-en) do not.
            if "-en" not in args.model_id.lower():
                # Some languages are only in the prompt dictionary as a locale (e.g. "zh-CN", "vi-VN").
                rnnt_processor_kwargs["language"] = RNNT_LANGUAGE_LOCALES.get(norm_language, norm_language)
            inputs = processor(audios, **rnnt_processor_kwargs)
        elif is_cohere:
            # Cohere ASR requires an explicit language and does not use apply_transcription_request
            inputs = processor(
                audios,
                sampling_rate=sampling_rate,
                return_tensors="pt",
                language=norm_language,
                punctuation=norm_language != "en",
            )
        elif is_voxtral_realtime:
            # Realtime model uses a plain processor call — no prompt, no apply_transcription_request
            inputs = processor(audios, return_tensors="pt")
        elif is_gemma4:
            # No apply_transcription_request: build a chat turn per sample with the
            # audio and a language-specific instruction. The tokenizer left-pads, so
            # every prompt ends at the same column and prompt_len slices uniformly.
            prompt = gemma4_transcribe_prompt(norm_language)
            conversations = [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": audio},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                for audio in audios
            ]
            inputs = processor.apply_chat_template(
                conversations,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            )
            prompt_len = inputs["input_ids"].shape[1]
        elif has_transcription_processor:
            if "voxtral" in args.model_id.lower():
                inputs = processor.apply_transcription_request(
                    language=args.language,
                    audio=audios,
                    model_id=args.model_id,
                    sampling_rate=sampling_rate,
                    format=["wav"] * len(audios),
                )
            elif is_qwen3_asr:
                inputs = processor.apply_transcription_request(
                    audios, language=QWEN3_ASR_LANGUAGE_CODES.get(args.language, args.language)
                )
            elif is_omniasr_alm:
                inputs = processor.apply_transcription_request(audios, language=args.language)
            else:
                inputs = processor.apply_transcription_request(audios)
            prompt_len = inputs["input_ids"].shape[1]
        elif is_seamless_m4t_v2:
            # SeamlessM4T's first positional processor argument is text, so
            # audio must be passed explicitly by keyword.
            inputs = processor(
                audio=audios,
                sampling_rate=sampling_rate,
                return_tensors="pt",
                padding=True,
                return_attention_mask=True,
            )
        elif not model.can_generate() or config.model_type == "omniasr_ctc":
            # CTC pre-processing: normalize to mean 0, std 1 (OmniASR CTC can generate() but needs no 30 s padding)
            inputs = processor(
                audios,
                sampling_rate=sampling_rate,
                truncation=False,
                padding="longest",
                return_tensors="pt",
                return_attention_mask=True,
            )
        else:
            # Standard Whisper processing: pad audios to 30-seconds and convert to log-mel
            inputs = processor(
                audios,
                sampling_rate=sampling_rate,
                return_tensors="pt",
                padding="max_length",
                return_attention_mask=True,
                device=args.device,
            )

        inputs = inputs.to(args.device, dtype=torch_dtype)

        # 2. Model Inference
        if args.torch_compile is not None:
            sdpa_backends = [SDPBackend.MATH]
        else:
            sdpa_backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        with sdpa_kernel(sdpa_backends):
            if is_nemotron or is_tdt:
                # RNNT/TDT generation (cache-aware FastConformer-RNNT)
                rnnt_output = model.generate(**inputs, **gen_kwargs, return_dict_in_generate=True)
                pred_ids = rnnt_output.sequences
            elif model.can_generate():
                pred_ids = model.generate(**inputs, **gen_kwargs, min_new_tokens=min_new_tokens)
            else:
                # Single forward pass for CTC
                with torch.no_grad():
                    logits = model(**inputs).logits
                    pred_ids = logits.argmax(-1)

        # 3. Post-processing
        # Strip padded ids from predictions
        if padding_size is not None:
            pred_ids = pred_ids[:-padding_size, ...]

        # Convert token ids to text transcription
        if is_nemotron or is_tdt:
            pred_text = processor.decode(pred_ids, skip_special_tokens=True)
        elif is_vibevoice:
            # VibeVoice: strip the input prompt tokens then use the model's own decode API
            generated_ids = pred_ids[:, prompt_len:]
            try:
                pred_text = processor.decode(generated_ids, return_format="transcription_only")
            except Exception as e:
                print(f"Batch decoding failed with error: {e}. Falling back to individual sample decoding.")
                pred_text = []
                for i, sample_ids in enumerate(generated_ids):
                    try:
                        decoded = processor.decode(sample_ids.unsqueeze(0), return_format="transcription_only")
                        pred_text.append(decoded[0] if isinstance(decoded, list) else decoded)
                    except Exception as sample_error:
                        print(f"Sample {i} decoding failed with error: {sample_error}. Setting to empty transcript.")
                        pred_text.append("")
        elif is_cohere:
            audio_chunk_index = inputs.get("audio_chunk_index")
            pred_text = processor.decode(
                pred_ids,
                skip_special_tokens=True,
                audio_chunk_index=audio_chunk_index,
                language=norm_language,
            )
            pred_text = [remove_brackets(t) for t in pred_text]
        elif is_voxtral_realtime:
            # No prompt tokens to strip — decode directly
            pred_text = processor.batch_decode(pred_ids, skip_special_tokens=True)
        elif is_gemma4:
            # Left padding means prompt_len is the same column for every sample.
            pred_text = processor.batch_decode(pred_ids[:, prompt_len:], skip_special_tokens=True)
        elif is_qwen3_asr:
            # Structured decode strips the "language <NAME><asr_text>" prefix.
            pred_text = processor.decode(pred_ids[:, prompt_len:], return_format="transcription_only")
        elif has_transcription_processor:
            pred_text = processor.batch_decode(pred_ids[:, prompt_len:], skip_special_tokens=True)
        elif is_ctc:
            if config.model_type == "omniasr_ctc":
                pred_text = processor.batch_decode(pred_ids, skip_special_tokens=True)
            else:
                # don't use skip_special_tokens as it collapses double letters
                pred_text = processor.batch_decode(pred_ids)
        else:
            pred_text = processor.batch_decode(pred_ids, skip_special_tokens=True)

        # END TIMING
        end_event.record()
        torch.cuda.synchronize(device=args.device)
        runtime = start_event.elapsed_time(end_event) / 1000.0

        batch["transcription_time_s"] = minibatch_size * [runtime / minibatch_size]

        batch["predictions"] = pred_text  # raw; normalization applied at scoring time
        if "lattice" in batch:
            # Lattice reference (e.g. VoiceArena/Monsoon_hi_test): store the
            # lattice JSON-encoded in the reference field; scoring decodes it
            # and uses voi_oiwer (see normalizer/eval_utils.py).
            batch["references"] = [json.dumps(lat, ensure_ascii=False) for lat in batch["lattice"]]
        else:
            column = "transcription" if ref_column == "text" and "text" not in batch else ref_column
            batch["references"] = batch[column]  # raw; normalization applied at scoring time

        return batch

    if args.warmup_steps is not None and args.warmup_steps > 0:
        print(f"Running {args.warmup_steps} warmup steps...")
        num_warmup_samples = args.warmup_steps * args.batch_size
        if isinstance(dataset, IterableDataset):
            warmup_dataset = dataset.take(num_warmup_samples)
        else:
            warmup_dataset = dataset.select(range(min(num_warmup_samples, len(dataset))))
        warmup_dataset = iter(warmup_dataset.map(
            benchmark, batch_size=args.batch_size, batched=True,
            fn_kwargs={"min_new_tokens": args.max_new_tokens}
        ))
        for _ in tqdm(warmup_dataset, desc="Warming up..."):
            continue

    # Reload dataset for actual evaluation (reset streaming pointer)
    dataset = load_eval_dataset()
    dataset = dataset.cast_column("audio", Audio(sampling_rate=sampling_rate))

    if args.max_eval_samples is not None and args.max_eval_samples > 0:
        # A chunked set is loaded as a regular Dataset even with --streaming.
        if isinstance(dataset, IterableDataset):
            dataset = dataset.take(args.max_eval_samples)
        else:
            dataset = dataset.select(range(min(args.max_eval_samples, len(dataset))))

    dataset = dataset.map(
        benchmark, batch_size=args.batch_size, batched=True, remove_columns=["audio"],
    )

    all_results = {
        "audio_length_s": [],
        "transcription_time_s": [],
        "predictions": [],
        "references": [],
        "audio_filepath": [],
    }
    metadata_keys = data_utils.CHUNK_METADATA_KEYS if is_chunked else []
    all_results.update({key: [] for key in metadata_keys})

    result_iter = iter(dataset)
    for result in tqdm(result_iter, desc="Samples..."):
        for key in all_results:
            all_results[key].append(result[key])

    # Filter empty references (consistent with English pipeline)
    keys = list(all_results)
    filtered = [
        row for row in zip(*(all_results[key] for key in keys))
        if data_utils.is_target_text_in_range(row[keys.index("references")])
    ]
    if filtered:
        all_results = {key: list(values) for key, values in zip(keys, zip(*filtered))}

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
        extra_fields={key: all_results[key] for key in metadata_keys},
    )
    print("Results saved at path:", os.path.abspath(manifest_path))

    if is_chunked:
        # Score whole calls: chunk predictions joined against the call transcript.
        sessions = data_utils.merge_chunked_manifest(data_utils.read_manifest(manifest_path))
        all_results["references"] = [session["text"] for session in sessions]
        all_results["predictions"] = [session["pred_text"] for session in sessions]

    from normalizer.eval_utils import CER_LANGUAGES, OIWER_LANGUAGES, print_ml_cer, score_oiwer
    if norm_language in CER_LANGUAGES:
        print_ml_cer(all_results, norm_language)
        return
    if norm_language in OIWER_LANGUAGES:
        # Lattice-based, orthography-aware scoring (voi_oiwer applies its own
        # normalization internally).
        manifest = [
            {"text": ref, "pred_text": pred}
            for ref, pred in zip(all_results["references"], all_results["predictions"])
        ]
        wer, _ins, _del, _sub = score_oiwer(manifest, OIWER_LANGUAGES[norm_language])
        wer = round(100 * wer, 2)
    else:
        # Use the leaderboard alignment, including compound-word matching.
        wer = score_manifest(
            data_utils.read_manifest(manifest_path), language=norm_language, multilingual=True, num_workers=1
        )["wer"]
    rtfx = round(sum(all_results["audio_length_s"]) / sum(all_results["transcription_time_s"]), 2)
    print("WER:", wer, "%", "RTFx:", rtfx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_id",
        type=str,
        required=True,
        help="Model identifier. Should be loadable with Transformers",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Model revision to use (e.g. 'refs/pr/11' for a PR branch). Defaults to the main branch.",
    )
    parser.add_argument(
        "--processor_id",
        type=str,
        default=None,
        help="Load the processor (feature extractor and tokenizer) and the generation config from this repo instead of "
        "--model_id, for checkpoints published without those files. Defaults to --model_id.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset name or local directory. David AI configs default to the private cache.",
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
        help="Config name for the dataset. E.g. 'fleurs_de' for German FLEURS. "
             "Omit for single-config dataset repos.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code, e.g. 'de' for German. If not set, the model will auto-detect the language.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split of the dataset.",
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
        help="Number of samples to go through each batch.",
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
        "--max_new_tokens",
        type=int,
        default=None,
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--vibevoice_tokenizer_chunk_size",
        type=int,
        default=64000,
        help="VibeVoice acoustic-tokenizer chunk size, set on the model config "
             "(config.acoustic_tokenizer_chunk_size). The model default is 1440000 "
             "(60s @ 24kHz); a smaller value (multiple of the acoustic tokenizer "
             "hop length) avoids the 32-bit conv indexing overflow on long clips.",
    )
    parser.add_argument(
        "--torch_compile",
        type=str,
        default=None,
        help="Mode for torch compiling model forward pass. Can be either 'default', 'reduce-overhead', 'max-autotune' or 'max-autotune-no-cudagraphs'.",
    )
    parser.add_argument(
        "--compile_fullgraph",
        action="store_true",
        help="Whether to do full graph compilation.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="The dtype to use for model loading and inference. E.g. 'bfloat16', 'float16', 'float32'.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="sdpa",
        help="Attention implementation to use for model loading (e.g. 'sdpa', 'eager', 'flash_attention_2').",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=10,
        help="Number of warm-up steps to run before launching the timed runs.",
    )
    args = parser.parse_args()
    if args.dataset is None:
        if not data_utils.davidai.is_config(args.config_name):
            parser.error("--dataset is required unless --config_name is a David AI configuration")
        args.dataset = data_utils.davidai.REPO

    main(args)
