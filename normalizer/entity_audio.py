"""SoundFile fallback for runners whose TorchCodec cannot seek in Voice Arena WAVs."""

import io

DATASET = "VoiceArena/Entity_ASR_Dataset"


def prepare(dataset, dataset_path):
    if dataset_path != DATASET:
        return dataset

    from datasets import Audio

    return dataset.cast_column("audio", Audio(decode=False))


def decode(audio):
    """Decode one raw clip on demand, leaving other datasets' audio untouched."""
    if not isinstance(audio, dict) or "bytes" not in audio:
        return audio

    import soundfile
    from scipy.signal import resample_poly

    source = io.BytesIO(audio["bytes"]) if audio["bytes"] else audio["path"]
    samples, rate = soundfile.read(source, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate != 16000:
        samples = resample_poly(samples, 16000, rate)
    return {"array": samples, "sampling_rate": 16000}
