"""Load a TranscribePsy2 model (qvac/TranscribePsy2-0.6B, qvac/TranscribePsy2-250M-EU-sub).

TranscribePsy2-0.6B holds both transcription modes in one checkpoint: verbatim (the default) and clean mode, which
gives edited text without repeated words and filler words. A plain `ASRModel.restore_from` / `from_pretrained` refuses
that checkpoint instead of quietly loading only one mode. TranscribePsy2-250M-EU-sub has only the verbatim mode.

    import transcribepsy2
    model = transcribepsy2.load("qvac/TranscribePsy2-0.6B")                    # Hub repo id, or a local .nemo path
    model = transcribepsy2.load("qvac/TranscribePsy2-0.6B", clean_mode=True)   # edited, non-verbatim text
    model = transcribepsy2.load("qvac/TranscribePsy2-250M-EU-sub")
"""
import os
import tarfile
import tempfile

import torch
from nemo.collections.asr.models import ASRModel

CLEAN_MODE_PREFIX = "clean_mode."
LSTM = "decoder.prediction.dec_rnn.lstm"


def state_dict_of(nemo_path):
    with tarfile.open(nemo_path) as tar, tempfile.TemporaryDirectory() as tmp:
        member = next(m for m in tar.getmembers() if os.path.basename(m.name) == "model_weights.ckpt")
        tar.extract(member, tmp, filter="data")
        return torch.load(os.path.join(tmp, member.name), map_location="cpu", weights_only=True)


def resolve(model_id, revision=None):
    """Local .nemo path, or the repo's single .nemo file at `revision` (a commit sha pins it)."""
    if os.path.exists(model_id):
        return model_id
    from huggingface_hub import hf_hub_download, list_repo_files
    nemo_files = [f for f in list_repo_files(model_id, revision=revision) if f.endswith(".nemo")]
    assert len(nemo_files) == 1, f"expected one .nemo file in {model_id}, found {nemo_files}"
    return hf_hub_download(model_id, nemo_files[0], revision=revision)


def split_clean_mode(state):
    """Separate the clean-mode tensors from the model's state dict."""
    keys = [k for k in state if k.startswith(CLEAN_MODE_PREFIX)]
    adapter = {k[len(CLEAN_MODE_PREFIX):]: state.pop(k) for k in keys}
    return state, adapter


def fold_clean_mode(state, adapter, scale):
    """Add the clean-mode weights into the model's state dict."""
    decoder_input, joint_hidden = adapter.pop("decoder_input"), adapter.pop("joint_hidden")
    state[f"{LSTM}.bias_ih_l0"] = state[f"{LSTM}.bias_ih_l0"] + state[f"{LSTM}.weight_ih_l0"] @ decoder_input
    state["joint.pred.bias"] = state["joint.pred.bias"] + joint_hidden
    for name in sorted({k.rsplit(".", 1)[0] for k in adapter}):
        key = f"encoder.{name}.weight"
        assert key in state, f"clean mode adapts {key}, which the model does not have"
        delta = scale * (adapter[f"{name}.B"] @ adapter[f"{name}.A"])
        state[key] = state[key] + delta.view_as(state[key]).to(state[key].dtype)
    return state


def load(model_id, map_location=None, clean_mode=False, revision=None):
    path = resolve(model_id, revision)
    model = ASRModel.restore_from(path, map_location=map_location, strict=False)
    state, adapter = split_clean_mode(state_dict_of(path))
    if clean_mode:
        assert adapter, f"{model_id} has no clean mode"
        spec = model.cfg.transcribepsy2.clean_mode
        state = fold_clean_mode(state, adapter, float(spec.alpha) / int(spec.rank))
    model.load_state_dict(state, strict=True)
    return model.eval()
