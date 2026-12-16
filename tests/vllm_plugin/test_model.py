"""The trained readout replaces the LM head without changing its arithmetic."""

from __future__ import annotations

import sys
import types

import pytest
import torch
from torch import nn

from strands_decider.vllm import model as model_module
from strands_decider.vllm.model import (
    StrandsDeciderForConditionalGeneration,
    StrandsDeciderForUnifiedConditionalGeneration,
    _without_sliding_windows,
)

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


def test_unified_plugin_class_mixes_the_decider_over_the_unified_base():
    """The 12B path subclasses `Gemma4UnifiedForConditionalGeneration` with `_Decider` first,
    so attribute lookup resolves `compute_logits` / `load_weights` to the decider override."""
    from vllm.model_executor.models.gemma4_unified import Gemma4UnifiedForConditionalGeneration

    mro = StrandsDeciderForUnifiedConditionalGeneration.__mro__
    assert mro[1].__name__ == "_Decider"
    assert Gemma4UnifiedForConditionalGeneration in mro
    assert StrandsDeciderForUnifiedConditionalGeneration.compute_logits is mro[1].compute_logits


def test_without_sliding_windows_drops_the_per_layer_window(monkeypatch):
    """Inside the context, constructing the patched `Attention` must forward with
    `per_layer_sliding_window=None` — that's the point of the wrapper, since the prefix-
    bidirectional split needs the full-length mask that the sliding window would truncate."""
    captured: list[dict] = []

    def fake_attention(*args, **kwargs):
        captured.append(dict(kwargs))
        return object()

    gemma4 = sys.modules["vllm.model_executor.models.gemma4"]
    monkeypatch.setattr(gemma4, "Attention", fake_attention)

    with _without_sliding_windows():
        gemma4.Attention(per_layer_sliding_window=1024)

    assert captured == [{"per_layer_sliding_window": None}]
    # Context manager restored our fake; monkeypatch will restore the real class after.
    assert gemma4.Attention is fake_attention


def test_without_sliding_windows_skips_a_module_without_an_attention_attr(monkeypatch):
    """A trimmed vLLM build may ship `gemma4_unified` without the `Attention` symbol; the
    context manager must skip that entry instead of blowing up before it reaches `gemma4`."""
    stub = types.ModuleType("vllm.model_executor.models.gemma4_unified")  # no Attention attr
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.gemma4_unified", stub)
    with _without_sliding_windows():
        pass  # reached without raising


def test_sliding_window_module_list_covers_both_gemma4_variants():
    """Both layouts the plugin registers must appear in the sliding-window patch list, so
    neither can accidentally start running with the per-layer local attention mask on."""
    assert set(model_module._SLIDING_WINDOW_MODULES) == {"gemma4", "gemma4_unified"}
