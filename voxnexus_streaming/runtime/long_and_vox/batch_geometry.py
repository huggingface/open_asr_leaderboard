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


def attention_elements(batch, max_samples):
    """Largest relative-position tensor, verified from the pinned graph/source.

    Also bounds GatherElements' [4*B*T,T] output and its CUDA index space.
    Keep each indexed tensor below signed32-bit size; do not infer this bound
    from VRAM alone. Other encoder stages have downsampled attention lengths.
    """
    frames = (max(MIN_AUDIO_SAMPLES, int(max_samples)) + FRAME_SHIFT_SAMPLES - 1) // FRAME_SHIFT_SAMPLES
    steps = max(1, (frames - 7) // 2)
    return int(batch) * 4 * steps * (2 * steps - 1)


def largest_tensor_elements(batch, max_samples):
    return max(frontend_elements(batch, max_samples), attention_elements(batch, max_samples))


def plan_groups(lengths, policy='fixed'):
    """Return ordered index groups. Never truncate/reorder an utterance."""
    if policy not in ('fixed', 'length_safe') or not lengths or any(n <= 0 for n in lengths):
        raise ValueError('Expected nonempty positive waveform lengths and a known batch policy')
    maximum = max(lengths)
    requested = len(lengths)
    if policy == 'fixed':
        elements = largest_tensor_elements(requested, maximum)
        if elements > MAX_CUDNN_ELEMENTS:
            supported = MAX_CUDNN_ELEMENTS // largest_tensor_elements(1, maximum)
            raise ValueError(
                f'Offline CUDA batch rejected before decoding: batch={requested}, '
                f'longest_audio_s={maximum / SAMPLE_RATE:.4f}, largest_indexed_tensor_elements={elements}, '
                f'cuDNN_limit={MAX_CUDNN_ELEMENTS}, descriptor_safe_batch_at_this_length={supported}. '
                'Choose a smaller batch or explicitly enable --batch_policy length_safe. '
                'No automatic batch change was applied. This check does not guarantee sufficient GPU memory.'
            )
        return [list(range(requested))]
    groups = []
    current = []
    longest = 0
    for index, samples in enumerate(lengths):
        if largest_tensor_elements(1, samples) > MAX_CUDNN_ELEMENTS:
            raise ValueError('A single utterance exceeds the cuDNN descriptor limit; audio was not split')
        proposed_longest = max(longest, samples)
        if current and largest_tensor_elements(len(current) + 1, proposed_longest) > MAX_CUDNN_ELEMENTS:
            groups.append(current)
            current = []
            longest = 0
        current.append(index)
        longest = max(longest, samples)
    if current:
        groups.append(current)
    return groups


def decode_groups(lengths, groups, decode, allow_memory_backoff=False):
    """Preserve rows while backing off only confirmed native allocation failures.

    A failed call learns a smaller quadratic length budget; there is no new
    hand-picked batch cap. Failures count toward the caller's timed inference.
    Every retry has fewer rows; a single-row failure is terminal and is never
    dropped. Leave exception handlers before retrying so traceback-held native
    streams and intermediate tensors can be released.
    """
    from collections import deque
    import gc
    pending = deque(groups)
    result, successful, failures = [], [], []
    quadratic_budget = None
    while pending:
        indices = pending.popleft()
        longest = max(lengths[i] for i in indices)
        if quadratic_budget is not None:
            limit = max(1, quadratic_budget // (longest * longest))
            if len(indices) > limit:
                pieces = [indices[i:i + limit] for i in range(0, len(indices), limit)]
                pending.extendleft(reversed(pieces))
                continue
        allocation_failure = None
        try:
            values = decode(indices)
        except RuntimeError as exc:
            message = str(exc)
            is_allocation = ('Failed to allocate memory for requested buffer' in message
                             or 'CUDA out of memory' in message
                             or 'cudaErrorMemoryAllocation' in message)
            if not allow_memory_backoff or not is_allocation or len(indices) == 1:
                raise
            allocation_failure = message
        if allocation_failure is not None:
            half = len(indices) // 2
            bound = half * longest * longest
            quadratic_budget = bound if quadratic_budget is None else min(bound, quadratic_budget)
            failures.append({'failed_batch': len(indices), 'longest_samples': longest,
                             'error': allocation_failure, 'next_quadratic_budget': quadratic_budget})
            gc.collect()
            pending.appendleft(indices[half:])
            pending.appendleft(indices[:half])
            continue
        if len(values) != len(indices):
            raise RuntimeError('Native decode returned the wrong number of predictions')
        result.extend(values)
        successful.append(indices)
    return result, successful, failures
