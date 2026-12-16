"""The vLLM version gate: on any vLLM but 0.36.x the plugin warns and registers nothing, since vLLM
doesn't catch a plugin's exception and raising would stop every model it serves."""

from __future__ import annotations

import logging
import sys
import types
from types import SimpleNamespace

import pytest

from strands_decider.vllm import (
    BASE_ARCHITECTURE,
    BASE_ARCHITECTURE_UNIFIED,
    PLUGIN_ARCHITECTURES,
    register,
)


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


def _complete_fake_vllm(monkeypatch, bases, supported=()):
    """Install just enough of a fake vllm surface for register() to run through end-to-end.

    `bases` lists which base architectures appear in MODELS_CONFIG_MAP; register() should
    register exactly their plugin counterparts. `supported` lists archs already known to
    ModelRegistry.get_supported_archs() — when it includes PLUGIN_ARCHITECTURE the loop is
    skipped entirely.
    """
    registered: list[tuple[str, str]] = []
    backends: list[tuple[object, str]] = []
    models_config = {name: SimpleNamespace() for name in bases}

    class FakeModelRegistry:
        @staticmethod
        def get_supported_archs():
            return set(supported)

        @staticmethod
        def register_model(name, path):
            registered.append((name, path))

    def register_backend(backend, path):
        backends.append((backend, path))

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__version__ = "0.34.0"
    fake_vllm.ModelRegistry = FakeModelRegistry

    config_mod = types.ModuleType("vllm.model_executor.models.config")
    config_mod.MODELS_CONFIG_MAP = models_config

    registry_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    registry_mod.AttentionBackendEnum = SimpleNamespace(
        FLASH_ATTN="flash_attn", TRITON_ATTN="triton_attn"
    )
    registry_mod.register_backend = register_backend

    for name, module in [
        ("vllm", fake_vllm),
        ("vllm.model_executor", types.ModuleType("vllm.model_executor")),
        ("vllm.model_executor.models", types.ModuleType("vllm.model_executor.models")),
        ("vllm.model_executor.models.config", config_mod),
        ("vllm.v1", types.ModuleType("vllm.v1")),
        ("vllm.v1.attention", types.ModuleType("vllm.v1.attention")),
        ("vllm.v1.attention.backends", types.ModuleType("vllm.v1.attention.backends")),
        ("vllm.v1.attention.backends.registry", registry_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, module)

    # engine.install() needs vllm.v1.core and vllm.v1.engine.core, which the CPU wheel has
    # but which are not worth faking here; the registration surface is what this test covers.
    import strands_decider.vllm.engine as engine_module

    installed: list[bool] = []
    monkeypatch.setattr(engine_module, "install", lambda: installed.append(True))

    return SimpleNamespace(
        registered=registered,
        backends=backends,
        models_config=models_config,
        installed=installed,
    )


def test_register_covers_every_base_in_the_model_config_map(monkeypatch):
    """With both Gemma4 bases present, both plugin arches register and MODELS_CONFIG_MAP mirrors
    each base entry under its plugin name so vLLM resolves the plugin arch the same way."""
    state = _complete_fake_vllm(monkeypatch, [BASE_ARCHITECTURE, BASE_ARCHITECTURE_UNIFIED])
    register()
    assert sorted(name for name, _ in state.registered) == sorted(PLUGIN_ARCHITECTURES.values())
    for name, path in state.registered:
        assert path == f"strands_decider.vllm.model:{name}"
    for base, plugin in PLUGIN_ARCHITECTURES.items():
        assert state.models_config[plugin] is state.models_config[base]
    assert state.backends == [
        ("flash_attn", "strands_decider.vllm.attention.FlashBackend"),
        ("triton_attn", "strands_decider.vllm.attention.TritonBackend"),
    ]
    assert state.installed == [True]


def test_register_skips_a_base_that_the_vllm_build_does_not_ship(monkeypatch):
    """A vLLM build that lacks `Gemma4UnifiedForConditionalGeneration` (older minor, trimmed
    build) must not blow up — register() simply skips that entry and carries on."""
    state = _complete_fake_vllm(monkeypatch, [BASE_ARCHITECTURE])
    register()
    assert [name for name, _ in state.registered] == [PLUGIN_ARCHITECTURES[BASE_ARCHITECTURE]]


def test_register_is_idempotent_when_plugin_arch_is_already_registered(monkeypatch):
    """Second-call guard: if vLLM already shows our plugin arch, re-running register() does
    nothing — no duplicate ModelRegistry entries, no second engine.install()."""
    state = _complete_fake_vllm(
        monkeypatch,
        [BASE_ARCHITECTURE, BASE_ARCHITECTURE_UNIFIED],
        supported=[PLUGIN_ARCHITECTURES[BASE_ARCHITECTURE]],
    )
    register()
    assert state.registered == []
    assert state.backends == []
    assert state.installed == []
