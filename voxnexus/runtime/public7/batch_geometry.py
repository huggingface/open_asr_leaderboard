"""cuDNN descriptor limits for the pinned FP32 offline Zipformer encoder.

Verified against ONNX shape inference, not a GPU memory-capacity estimate.
The widest frontend tensor is [B,384,(T-7)//2,19]. Sherpa's 16 kHz,
10 ms fbank has at most ceil(samples/160) frames, without model-side padding.
"""

MAX_CUDNN_ELEMENTS = 2**31 - 1
SAMPLE_RATE = 16000
FRAME_SHIFT_SAMPLES = 160
MIN_AUDIO_SAMPLES = 8000


def frontend_elements(batch, max_samples):
    frames = (max(MIN_AUDIO_SAMPLES, int(max_samples)) + FRAME_SHIFT_SAMPLES - 1) // FRAME_SHIFT_SAMPLES
    return int(batch) * 384 * max(1, (frames - 7) // 2) * 19


def plan_groups(lengths, policy='fixed'):
    """Return ordered index groups. Never truncate/reorder an utterance."""
    if policy not in ('fixed', 'length_safe') or not lengths or any(n <= 0 for n in lengths):
        raise ValueError('Expected nonempty positive waveform lengths and a known batch policy')
    maximum = max(lengths)
    requested = len(lengths)
    if policy == 'fixed':
        elements = frontend_elements(requested, maximum)
        if elements > MAX_CUDNN_ELEMENTS:
            supported = MAX_CUDNN_ELEMENTS // frontend_elements(1, maximum)
            raise ValueError(
                f'Offline CUDA batch rejected before decoding: batch={requested}, '
                f'longest_audio_s={maximum / SAMPLE_RATE:.4f}, frontend_elements={elements}, '
                f'cuDNN_limit={MAX_CUDNN_ELEMENTS}, descriptor_safe_batch_at_this_length={supported}. '
                'Choose a smaller batch or explicitly enable --batch_policy length_safe. '
                'No automatic batch change was applied. This check does not guarantee sufficient GPU memory.'
            )
        return [list(range(requested))]
    groups = []
    current = []
    longest = 0
    for index, samples in enumerate(lengths):
        if frontend_elements(1, samples) > MAX_CUDNN_ELEMENTS:
            raise ValueError('A single utterance exceeds the cuDNN descriptor limit; audio was not split')
        proposed_longest = max(longest, samples)
        if current and frontend_elements(len(current) + 1, proposed_longest) > MAX_CUDNN_ELEMENTS:
            groups.append(current)
            current = []
            longest = 0
        current.append(index)
        longest = max(longest, samples)
    if current:
        groups.append(current)
    return groups
