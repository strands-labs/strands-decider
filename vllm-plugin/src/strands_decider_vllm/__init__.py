"""Text-only Strands Decider V2 support for stock vLLM 0.34."""

from __future__ import annotations

import logging
import re

__version__ = "0.1.0"
BASE_ARCHITECTURE = "Gemma4ForConditionalGeneration"
PLUGIN_ARCHITECTURE = "StrandsDeciderForConditionalGeneration"
PREFIX_END_KEY = "prefix_end"
logger = logging.getLogger("vllm.strands_decider")


def register() -> None:
    """Register the model, attention backend, and request checks in vLLM processes."""
    import vllm

    if not re.fullmatch(r"0\.34\.\d+(\+\w+)?", vllm.__version__):
        logger.warning(
            "strands-decider-vllm %s needs vLLM 0.34.x, not %s; registering nothing",
            __version__,
            vllm.__version__,
        )
        return

    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    from . import engine

    if PLUGIN_ARCHITECTURE in ModelRegistry.get_supported_archs():
        return
    ModelRegistry.register_model(
        PLUGIN_ARCHITECTURE,
        f"strands_decider_vllm.model:{PLUGIN_ARCHITECTURE}",
    )
    MODELS_CONFIG_MAP[PLUGIN_ARCHITECTURE] = MODELS_CONFIG_MAP[BASE_ARCHITECTURE]
    register_backend(
        AttentionBackendEnum.FLASH_ATTN,
        "strands_decider_vllm.attention.FlashBackend",
    )
    engine.install()
