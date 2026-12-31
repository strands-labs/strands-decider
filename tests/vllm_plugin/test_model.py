"""The trained readout replaces the LM head without changing its arithmetic."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch
from torch import nn

from strands_decider.vllm import model as plugin
from strands_decider.vllm.model import StrandsDeciderForConditionalGeneration

IDS = list(range(1000, 1255))


def readout_only(weight, temperature=1.0):
    model = object.__new__(StrandsDeciderForConditionalGeneration)
    nn.Module.__init__(model)
    model.softcap, model.temperature, model.vocab_size = 30.0, temperature, 1300
    model.register_buffer("code_ids", torch.tensor(IDS), persistent=False)
    model.readout = nn.Linear(weight.shape[1], 255, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        model.readout.weight.copy_(weight)
    return model


def test_logits_match_the_v2_readout_at_code_ids():
    torch.manual_seed(0)
    weight = (torch.randn(255, 32) * 0.5).to(torch.bfloat16)
    hidden = (torch.randn(3, 32) * 4).to(torch.bfloat16)
    output = readout_only(weight, temperature=2.0).compute_logits(hidden)
    values = nn.functional.linear(hidden, weight).float()
    assert torch.equal(output[:, IDS], torch.tanh(values / 30.0) * 30.0 / 2.0)
    other = torch.ones(1300, dtype=torch.bool)
    other[IDS] = False
    assert torch.isneginf(output[:, other]).all()


@pytest.fixture
def parent_loads(monkeypatch):
    received = []

    def load_weights(self, weights):
        names = [name for name, _ in weights]
        received.extend(names)
        return set(names)

    monkeypatch.setattr(
        StrandsDeciderForConditionalGeneration.__mro__[2], "load_weights", load_weights
    )
    return received


def test_readout_loads_from_its_own_weight_source(parent_loads):
    tensor, readout = torch.zeros(1), torch.randn(255, 4)
    model = readout_only(torch.zeros(255, 4, dtype=torch.bfloat16))
    loaded = model.load_weights(
        [("model.language_model.x", tensor), ("weight", tensor), ("readout.weight", readout)]
    )
    assert parent_loads == ["model.language_model.x"]
    assert "readout.weight" in loaded
    assert torch.equal(model.readout.weight, readout.to(torch.bfloat16))


def test_missing_readout_is_refused(parent_loads):
    model = readout_only(torch.zeros(255, 4, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match=r"readout\.safetensors was not loaded"):
        model.load_weights([("model.norm.weight", torch.zeros(1))])


@pytest.fixture
def construct(checkpoint, monkeypatch):
    """Builds the model as `vllm serve` with the plugin does, without `settings`; returns it and
    whether vLLM's own model was built. `files` is what the Hub lists."""
    parent = StrandsDeciderForConditionalGeneration.__mro__[2]
    monkeypatch.setattr(plugin, "_check_config", lambda config: None)

    def build(model=checkpoint, revision=None, files=None):
        built, asked = [], []

        def parent_init(self, **kwargs):
            built.append(model)
            nn.Module.__init__(self)

        def list_repo_files(self, repo, *, revision=None):
            asked.append((repo, revision))
            return files

        def read(name, repo, revision):
            return json.loads((Path(checkpoint) / name).read_text())

        monkeypatch.setattr(parent, "__init__", parent_init)
        monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", list_repo_files)
        monkeypatch.setattr(plugin, "get_hf_file_to_dict", read)
        text = SimpleNamespace(vocab_size=1300, hidden_size=8)
        config = SimpleNamespace(
            model_config=SimpleNamespace(model=model, revision=revision, hf_text_config=text)
        )
        try:
            StrandsDeciderForConditionalGeneration(vllm_config=config)
        except ValueError as error:
            return str(error), built, asked
        return None, built, asked

    return build


QUANT_FILES = [["quant.json", "weights.safetensors"], ["weights.safetensors"], ["quant.json"]]


@pytest.mark.parametrize("names", QUANT_FILES)
def test_a_quantized_directory_is_refused_without_the_cli(names, checkpoint, construct):
    assert construct() == (None, [checkpoint], [])
    (Path(checkpoint) / "quant").mkdir()
    for name in names:
        (Path(checkpoint) / "quant" / name).write_text("{}")
    error, built, _ = construct()
    assert "has a quant/ folder" in error and not built


@pytest.mark.parametrize("names", QUANT_FILES)
def test_a_quantized_hub_revision_is_refused_without_the_cli(names, construct):
    ordinary = ["config.json", "decision_config.json", "model.safetensors"]
    asked = [("org/m", "v2")]
    assert construct("org/m", "v2", ordinary) == (None, ["org/m"], asked)
    error, *rest = construct("org/m", "v2", [*ordinary, *(f"quant/{name}" for name in names)])
    assert "org/m has a quant/ folder" in error and rest == [[], asked]
