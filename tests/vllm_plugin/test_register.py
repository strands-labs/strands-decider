"""The vLLM version gate: on any vLLM but 0.36.x the plugin warns and registers nothing, since vLLM
doesn't catch a plugin's exception and raising would stop every model it serves."""

from __future__ import annotations

import logging
import sys
import types

import pytest

from strands_decider.vllm import PLUGIN_ARCHITECTURES, register


def fake_vllm(monkeypatch, version):
    fake = types.ModuleType("vllm")  # no ModelRegistry: past the gate, register fails to import it
    fake.__version__ = version
    monkeypatch.setitem(sys.modules, "vllm", fake)


@pytest.mark.parametrize(
    "version", ["0.34.0", "0.35.0", "0.37.0", "0.36.0rc1", "0.36.1.dev12+g1a2b", "1.36.0"]
)
def test_another_vllm_registers_nothing(monkeypatch, caplog, version):
    fake_vllm(monkeypatch, version)
    with caplog.at_level(logging.WARNING, logger="vllm.strands_decider"):
        register()
    assert f"needs vLLM 0.36.x, not {version}" in caplog.text


@pytest.mark.parametrize("version", ["0.36.0", "0.36.12", "0.36.0+cpu", "0.36.0+cu130"])
def test_vllm_036_passes_the_gate(monkeypatch, version):
    fake_vllm(monkeypatch, version)
    with pytest.raises(ImportError, match="ModelRegistry"):
        register()


def test_register_without_opt_in_is_no_op(monkeypatch):
    """Without STRANDS_DECIDER_VLLM_PLUGIN=1 the plugin returns before importing vllm."""
    monkeypatch.delenv("STRANDS_DECIDER_VLLM_PLUGIN", raising=False)
    # Install a sentinel in place of `vllm`; if register() reached the import it would be used,
    # but the opt-in gate should return first.
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    register()  # must not raise, must not touch vllm


def test_the_plugins_backends_replace_vllms_flash_and_triton_attention(monkeypatch):
    """`register_backend` actually lands: both enum members resolve to our subclasses."""
    monkeypatch.setenv("STRANDS_DECIDER_VLLM_PLUGIN", "1")
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from strands_decider.vllm.attention import FlashBackend, TritonBackend

    register()
    assert AttentionBackendEnum.FLASH_ATTN.get_class() is FlashBackend
    assert AttentionBackendEnum.TRITON_ATTN.get_class() is TritonBackend


def test_both_gemma4_layouts_register(monkeypatch):
    """With real vLLM installed in CI, both plugin arches register and MODELS_CONFIG_MAP
    mirrors each base entry under its plugin name so vLLM resolves the plugin arch the same
    way as its base."""
    monkeypatch.setenv("STRANDS_DECIDER_VLLM_PLUGIN", "1")
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    register()
    for base, plugin in PLUGIN_ARCHITECTURES.items():
        assert plugin in ModelRegistry.get_supported_archs()
        assert MODELS_CONFIG_MAP[plugin] is MODELS_CONFIG_MAP[base]
