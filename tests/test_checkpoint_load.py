"""StrandsDeciderModel.load: a complete checkpoint loads unchanged. An incomplete or ambiguous one
is refused before the torso loads, and the head pickle is read with weights_only.

CPU only: a tiny random Qwen3 torso stands in for the base model, so nothing is
downloaded."""

import copy
import json
import os
import shutil

import pytest
import torch

from strands_decider.modeling import StrandsDeciderConfig, StrandsDeciderModel


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(["<pad>", "<eos>", "<unk>", "a", "b", "c"])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )


@pytest.fixture
def ckpt(tmp_path, monkeypatch):
    """(checkpoint dir, the saved model, the torso loads that StrandsDeciderModel.load made)."""
    from transformers import Qwen3Config, Qwen3Model

    base = Qwen3Model(
        Qwen3Config(
            vocab_size=6,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    )
    loads = []

    def load_torso(config, device_map, attn_implementation, cache_dir=None):
        loads.append(config.base_model)
        return copy.deepcopy(base)

    monkeypatch.setattr(StrandsDeciderModel, "_load_torso", staticmethod(load_torso))
    cfg = StrandsDeciderConfig(base_model="tiny", pointer_dim=16, lora_r=2, torch_dtype="float32")
    model = StrandsDeciderModel(cfg, copy.deepcopy(base), _tokenizer())
    model.attach_lora()
    with torch.no_grad():  # lora_B starts at zero: make the adapter change the torso
        for n, p in model.torso.named_parameters():
            if "lora_B" in n:
                p.normal_()
    path = tmp_path / "ckpt"
    model.save_pretrained(str(path))
    return path, model, loads


def _same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return set(sa) == set(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_a_complete_checkpoint_and_its_safetensors_head_load_unchanged(ckpt):
    path, model, loads = ckpt
    assert _same(StrandsDeciderModel.load(str(path)), model)
    assert loads == ["tiny"]


def test_the_adapter_loads_when_torch_reports_an_accelerator_safetensors_cannot_address(
    ckpt, monkeypatch
):
    """In the AWS Neuron Deep Learning Container torch autoloads torch_neuronx, so
    torch.accelerator reports "neuron" and PEFT's device inference picks it; safetensors
    refuses that device. The adapter must still load, onto the CPU torso it belongs to."""
    import peft.peft_model
    import peft.utils.save_and_load

    for module in (peft.peft_model, peft.utils.save_and_load):
        monkeypatch.setattr(module, "infer_device", lambda: "neuron", raising=False)
    path, model, _ = ckpt
    loaded = StrandsDeciderModel.load(str(path))
    assert _same(loaded, model)
    assert {p.device.type for p in loaded.parameters()} == {"cpu"}


def test_a_missing_adapter_is_refused_before_the_torso_loads(ckpt):
    path, _, loads = ckpt
    shutil.rmtree(path / "lora")
    with pytest.raises(FileNotFoundError, match="lora"):
        StrandsDeciderModel.load(str(path))
    assert loads == []


def test_a_missing_head_file_is_refused_before_the_torso_loads(ckpt):
    path, _, loads = ckpt
    os.remove(path / "head.safetensors")
    with pytest.raises(FileNotFoundError, match="head"):
        StrandsDeciderModel.load(str(path))
    assert loads == []


def test_load_head_state_falls_back_to_slot_head_pt_with_warning(tmp_path):
    """A local pointer checkpoint saved before the slot-head removal wrote weights to
    slot_head.pt. load_head_state reads it with a UserWarning and weights_only=True."""
    import warnings

    from strands_decider.modeling import load_head_state

    torch.save({"q.weight": torch.randn(4, 8)}, tmp_path / "slot_head.pt")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = load_head_state(str(tmp_path))
    assert "q.weight" in state
    assert any("slot_head.pt" in str(w.message) for w in caught)


def test_load_head_state_prefers_head_safetensors_when_both_exist(tmp_path):
    """A directory holding both files reads head.safetensors; the fallback is for the
    pre-pointer-only shape where only slot_head.pt is on disk."""
    from safetensors.torch import save_file

    from strands_decider.modeling import load_head_state

    save_file({"q.weight": torch.zeros(4, 8)}, str(tmp_path / "head.safetensors"))
    torch.save({"q.weight": torch.ones(4, 8)}, tmp_path / "slot_head.pt")
    assert torch.equal(load_head_state(str(tmp_path))["q.weight"], torch.zeros(4, 8))


def test_a_hub_repo_id_loads_from_the_downloaded_snapshot(ckpt, monkeypatch):
    """A path that is not a local directory is a Hub repo id: snapshot_download gives the
    folder. No network here: the download is stubbed, and a failure names both readings."""
    import strands_decider.modeling as modeling

    path, model, loads = ckpt
    asked = []

    def download(repo_id, revision=None, cache_dir=None):
        asked.append(repo_id)
        return str(path)

    monkeypatch.setattr(modeling, "snapshot_download", download)
    assert _same(StrandsDeciderModel.load("org/hobson-test"), model)
    assert asked == ["org/hobson-test"] and loads == ["tiny"]

    def refuse(repo_id, revision=None, cache_dir=None):
        raise OSError("offline")

    monkeypatch.setattr(modeling, "snapshot_download", refuse)
    with pytest.raises(
        FileNotFoundError,
        match="not a local directory, and could not be "
        "downloaded from the Hugging Face Hub: OSError: offline",
    ):
        StrandsDeciderModel.load(str(path / "typo"))
    assert loads == ["tiny"]


def test_a_local_directory_named_like_a_repo_id_is_not_downloaded(ckpt, monkeypatch, tmp_path):
    import strands_decider.modeling as modeling

    path, model, loads = ckpt
    local = tmp_path / "org" / "hobson-test"
    shutil.copytree(path, local)
    monkeypatch.setattr(
        modeling,
        "snapshot_download",
        lambda repo_id, revision=None, cache_dir=None: pytest.fail(f"downloaded {repo_id}"),
    )
    monkeypatch.chdir(tmp_path)
    assert _same(StrandsDeciderModel.load("org/hobson-test"), model)
    assert loads == ["tiny"]


def test_hobson_info_accepts_a_repo_id(ckpt, monkeypatch):
    from typer.testing import CliRunner

    import strands_decider.modeling as modeling
    from strands_decider.cli import app

    path, _, loads = ckpt
    monkeypatch.setattr(
        modeling, "snapshot_download", lambda repo_id, revision=None, cache_dir=None: str(path)
    )
    res = CliRunner().invoke(app, ["info", "org/hobson-test"])
    assert res.exit_code == 0, res.output
    assert '"base_model": "tiny"' in res.output and loads == []


def test_calibration_refuses_a_repo_id_before_the_fit(ckpt, monkeypatch):
    """calibrate_checkpoint writes hobson_config.json into the checkpoint at the end, so a
    downloaded snapshot would lose the fit. It is refused before anything loads."""
    from training.evaluate import calibrate_checkpoint

    _, _, loads = ckpt
    with pytest.raises(FileNotFoundError, match="needs a local directory"):
        calibrate_checkpoint("org/hobson-test", [])
    assert loads == []


@pytest.mark.parametrize(
    ("provenance", "pinned"),
    [
        ({"base_model": "tiny", "base_model_revision": "abc123"}, "abc123"),
        ({"base_model": "other", "base_model_revision": "abc123"}, None),
    ],
)
def test_the_base_revision_comes_from_provenance_for_the_same_base(
    ckpt, monkeypatch, provenance, pinned
):
    """A Hugging Face export records the base revision in provenance.json, not in the config.
    load pins the torso to it, unless provenance.json describes another base model."""
    path, _, _ = ckpt
    (path / "provenance.json").write_text(json.dumps(provenance))
    revisions, load_torso = [], StrandsDeciderModel._load_torso

    def record(config, *args):
        revisions.append(config.base_revision)
        return load_torso(config, *args)

    monkeypatch.setattr(StrandsDeciderModel, "_load_torso", staticmethod(record))
    StrandsDeciderModel.load(str(path))
    assert revisions == [pinned]


def test_the_torso_config_and_weights_load_at_the_pinned_revision(monkeypatch):
    """The base is downloaded once at the pinned revision, into the decider's cache, and the
    torso's config and weights load from that snapshot."""
    import transformers

    import strands_decider.modeling as modeling

    loads = []

    def download(repo_id, revision=None, cache_dir=None):
        loads.append(("download", repo_id, revision, cache_dir))
        return "/snapshot"

    def fake_config(name, **kwargs):
        loads.append(("config", name))
        return transformers.Qwen3Config()

    def fake_model(name, **kwargs):
        loads.append(("model", name))
        model = transformers.Qwen3Model(
            transformers.Qwen3Config(
                vocab_size=6,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
        )
        return model, {"missing_keys": []}

    monkeypatch.setattr(modeling, "snapshot_download", download)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fake_config)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", fake_model)
    config = StrandsDeciderConfig(base_model="tiny", base_revision="abc123", torch_dtype="float32")
    StrandsDeciderModel._load_torso(config, None, None, "/cache")
    assert loads == [
        ("download", "tiny", "abc123", "/cache"),
        ("config", "/snapshot"),
        ("model", "/snapshot"),
    ]
