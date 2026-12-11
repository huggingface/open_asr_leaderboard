import os
from typing import Optional

import assemblyai as aai

from . import APIProvider, PermanentError, register

# Transcription mode (the checklist's one per-dataset exception), for assemblyai-stt-3-7 only: verbatim by default
# (the model's API default, disfluencies=true: keeps repetitions, stutters, false starts and filler words); prompt
# "clean" sets disfluencies=false (the convention of SPGISpeech's references). run_api.sh sets it for spgispeech only.
# Otherwise the model takes no prompt.
MODE_VARIANTS = {"assemblyai-stt-3-7"}


@register("assembly")
class AssemblyAIProvider(APIProvider):
    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        aai.settings.api_key = os.getenv("ASSEMBLYAI_API_KEY")
        transcriber = aai.Transcriber()

        if prompt not in (None, ""):
            if model_variant not in MODE_VARIANTS or prompt != "clean":
                raise PermanentError(
                    f"assembly/{model_variant} takes no prompt other than the transcription mode 'clean'"
                    if model_variant in MODE_VARIANTS
                    else f"assembly/{model_variant} takes no prompt"
                )

        # Models like "universal-3-pro" use the newer speech_models (list) API
        MULTI_MODEL_VARIANTS = {"universal-3-pro", "universal-3-5-pro", "assemblyai-stt-3-7"}
        if model_variant in MULTI_MODEL_VARIANTS:
            config = aai.TranscriptionConfig(
                speech_models=[model_variant],
                language_code=language,
            )
            if model_variant in MODE_VARIANTS:
                config.disfluencies = prompt != "clean"
        else:
            config = aai.TranscriptionConfig(
                speech_model=model_variant,
                language_code=language,
            )

        if use_url:
            audio_url = sample["row"]["audio"][0]["src"]
            audio_duration = sample["row"]["audio_length_s"]
            if audio_duration < 0.160:
                print(f"Skipping audio duration {audio_duration}s")
                return "."
            transcript = transcriber.transcribe(audio_url, config=config)
        else:
            audio_duration = (
                len(sample["audio"]["array"]) / sample["audio"]["sampling_rate"]
            )
            if audio_duration < 0.160:
                print(f"Skipping audio duration {audio_duration}s")
                return "."
            transcript = transcriber.transcribe(audio_file_path, config=config)

        if transcript.status == aai.TranscriptStatus.error:
            raise PermanentError(
                f"AssemblyAI transcription error: {transcript.error}"
            )
        return transcript.text or ""
