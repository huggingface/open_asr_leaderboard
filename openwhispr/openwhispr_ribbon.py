"""Load OpenWhispr Ribbon 1 (`OpenWhispr/ribbon-1`): a 0.63B FastConformer-TDT model built from
`nvidia/parakeet-tdt-0.6b-v3` with an 8,198-token SentencePiece BPE vocabulary.

By default `load()` restores the Verbatim `.nemo` checkpoint at the root of the Hub repository.
With `clean_mode=True` (used for edited-reference benchmarks such as SPGISpeech and FLEURS),
`load()` folds the low-rank Clean Mode adapter (`clean/clean_mode_adapter.safetensors` from the
same repository and revision) into the base weights before transcribing.
"""

import os

import torch
from nemo.collections.asr.models import ASRModel
from safetensors.torch import load_file

BEAM_STRATEGY = "malsd_batch"
BEAM_SIZE = 4
ADAPTER_FILENAME = "clean/clean_mode_adapter.safetensors"
LORA_PREFIX = "clean_mode.lora."
DELTA_PREFIX = "clean_mode.delta."


def resolve_nemo(model_id: str, revision: str | None = None) -> str:
    """Return a local `.nemo` path, or download the Hub repo's single root `.nemo` file at `revision`."""
    if os.path.exists(model_id):
        return model_id
    from huggingface_hub import hf_hub_download, list_repo_files

    root_nemos = [
        f for f in list_repo_files(model_id, revision=revision) if "/" not in f and f.endswith(".nemo")
    ]
    assert len(root_nemos) == 1, f"expected one root .nemo file in {model_id}, found {root_nemos}"
    return hf_hub_download(model_id, root_nemos[0], revision=revision)


def resolve_clean_adapter(model_id: str, revision: str | None = None) -> str:
    """Download `clean/clean_mode_adapter.safetensors` from `model_id` at `revision`."""
    if os.path.exists(model_id):
        local_adapter = os.path.join(os.path.dirname(model_id), ADAPTER_FILENAME)
        if os.path.exists(local_adapter):
            return local_adapter
    from huggingface_hub import hf_hub_download

    return hf_hub_download(model_id, ADAPTER_FILENAME, revision=revision)


def fold_clean_mode(
    state: dict[str, torch.Tensor], adapter: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Fold encoder low-rank factors (`B @ A`) and decoder/joint deltas into `state` in fp32."""
    lora_layers = sorted(
        {k[len(LORA_PREFIX) : -2] for k in adapter if k.startswith(LORA_PREFIX)}
    )
    for layer in lora_layers:
        key = f"encoder.{layer}.weight"
        assert key in state, f"clean mode adapts {key}, which the model does not have"
        b = adapter[f"{LORA_PREFIX}{layer}.B"].to(device=state[key].device, dtype=torch.float32)
        a = adapter[f"{LORA_PREFIX}{layer}.A"].to(device=state[key].device, dtype=torch.float32)
        delta = (b @ a).reshape_as(state[key])
        state[key] = (state[key].float() + delta).to(state[key].dtype)

    for key, delta in adapter.items():
        if key.startswith(DELTA_PREFIX):
            target_key = key[len(DELTA_PREFIX) :]
            assert target_key in state, f"clean mode adapts {target_key}, which the model does not have"
            d = delta.to(device=state[target_key].device, dtype=torch.float32)
            state[target_key] = (state[target_key].float() + d).to(state[target_key].dtype)
    return state


def configure_decoding(model: ASRModel, longform: bool = False) -> None:
    """Apply 4-beam modified ALSD TDT decoding for short-form, or greedy_batch for unchunked long-form."""
    if longform:
        model.cfg.decoding.strategy = "greedy_batch"
    else:
        model.cfg.decoding.strategy = BEAM_STRATEGY
        model.cfg.decoding.beam.beam_size = BEAM_SIZE
    model.change_decoding_strategy(model.cfg.decoding)


def load(
    model_id: str,
    map_location: torch.device | str | None = None,
    clean_mode: bool = False,
    revision: str | None = None,
) -> ASRModel:
    nemo_path = resolve_nemo(model_id, revision=revision)
    model = ASRModel.restore_from(nemo_path, map_location=map_location)
    if clean_mode:
        adapter_path = resolve_clean_adapter(model_id, revision=revision)
        state = fold_clean_mode(model.state_dict(), load_file(adapter_path))
        model.load_state_dict(state, strict=True)
    return model.eval()
