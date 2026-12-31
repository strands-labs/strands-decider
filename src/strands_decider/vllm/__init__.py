"""Strands Decider V2 support for stock vLLM 0.36: text, and images when the checkpoint takes them.

This subpackage is gated by the `vllm` extra (`pip install strands-decider[vllm]`): it is
never imported from the base package, so a library consumer that does not install the extra
never pays vLLM's import cost nor the engine monkey-patches that `register()` installs.
"""

from __future__ import annotations

import logging
import os
import re

BASE_ARCHITECTURE = "Gemma4ForConditionalGeneration"
BASE_ARCHITECTURE_UNIFIED = "Gemma4UnifiedForConditionalGeneration"
PLUGIN_ARCHITECTURE = "StrandsDeciderForConditionalGeneration"
PLUGIN_ARCHITECTURE_UNIFIED = "StrandsDeciderForUnifiedConditionalGeneration"
PLUGIN_ARCHITECTURES = {
    BASE_ARCHITECTURE: PLUGIN_ARCHITECTURE,
    BASE_ARCHITECTURE_UNIFIED: PLUGIN_ARCHITECTURE_UNIFIED,
}
PREFIX_END_KEY = "prefix_end"
OPT_IN_ENV = "STRANDS_DECIDER_VLLM_PLUGIN"
logger = logging.getLogger("vllm.strands_decider")


def register() -> None:
    """Register the model, attention backend, and request checks in vLLM processes.

    Discovered by vLLM through the ``vllm.general_plugins`` entry point declared in the main
    ``strands-decider`` distribution. No-op unless ``STRANDS_DECIDER_VLLM_PLUGIN=1`` is set:
    the entry point ships on the base distribution, so a user with vLLM installed for an
    unrelated workload would otherwise have its engine monkey-patched. The ``serve-vllm``
    CLI sets the env var before importing vLLM; it propagates to every worker subprocess.
    """
    if os.environ.get(OPT_IN_ENV) != "1":
        return

    import vllm

    if not re.fullmatch(r"0\.36\.\d+(\+\w+)?", vllm.__version__):
        logger.warning(
            "strands-decider vllm plugin needs vLLM 0.36.x, not %s; registering nothing",
            vllm.__version__,
        )
        return

    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    from . import engine

    if PLUGIN_ARCHITECTURE in ModelRegistry.get_supported_archs():
        return
    # Both bases ship in vLLM 0.36's MODELS_CONFIG_MAP and the version gate above refuses
    # anything else, so a missing key here is a real break in vLLM, not something to paper
    # over — let the KeyError surface.
    for base, plugin in PLUGIN_ARCHITECTURES.items():
        ModelRegistry.register_model(
            plugin,
            f"strands_decider.vllm.model:{plugin}",
        )
        MODELS_CONFIG_MAP[plugin] = MODELS_CONFIG_MAP[base]
    register_backend(
        AttentionBackendEnum.FLASH_ATTN,
        "strands_decider.vllm.attention.FlashBackend",
    )
    # Triton attention runs on Ampere (A100, A10G) and Ada (L40, L40S) where FlashAttention's
    # Hopper kernels do not, and ``--attention-backend TRITON_ATTN`` can also pick it on Hopper.
    register_backend(
        AttentionBackendEnum.TRITON_ATTN,
        "strands_decider.vllm.attention.TritonBackend",
    )
    engine.install()
